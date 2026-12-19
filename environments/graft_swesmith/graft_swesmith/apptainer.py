"""An Apptainer runtime for verifiers, for clusters without Docker (Arrhenius GPU nodes).

Each runtime is one ``apptainer instance`` started from a SIF of the task's image. The SIF is pulled from its docker
ref into ``sif_dir`` on first use (one pull per image per node, guarded by a file lock) and kept there. Every
rollout gets its own directory under ``scratch_dir`` holding a writable overlay, ``/tmp`` and ``$HOME``; teardown
stops the instance and removes that directory.

    [env.agent.runtime]
    type = "custom"
    import_path = "graft_swesmith.apptainer.ApptainerBackend"
    sif_dir = "${SNIC_TMP}/swesmith_sifs"
    scratch_dir = "${SNIC_TMP}/vf_rollouts"

The instance shares the host network, so the harness reaches the host's interception server on loopback. Images are
root-owned, so the instance runs with ``--fakeroot`` by default. Private GHCR images need
``APPTAINER_DOCKER_USERNAME`` / ``APPTAINER_DOCKER_PASSWORD`` in the environment."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import ClassVar, Literal

from verifiers.v1.configs.runtime import CustomRuntimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
from verifiers.v1.runtimes.backends.docker import ContainerProcess, _abort_process_startup, _communicate, cli
from verifiers.v1.runtimes.backends.subprocess import SubprocessProcess
from verifiers.v1.runtimes.base import ProgramResult, RuntimeBackend, RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)


UV_ENV = ("UV_CACHE_DIR=/opt/vf-uv/cache", "UV_PYTHON_INSTALL_DIR=/opt/vf-uv/python")


class ApptainerConfig(CustomRuntimeConfig):
    import_path: str = "graft_swesmith.apptainer.ApptainerBackend"
    image: str = ""
    """Docker ref of the task image (set per task), e.g. ``ghcr.io/zcy510/swesmith.arm64.<repo>``."""
    workdir: str | None = None
    sif_dir: str = "${SNIC_TMP}/swesmith_sifs"
    """Where pulled SIFs are kept; environment variables are expanded. Node-local scratch keeps project storage free."""
    scratch_dir: str = "${SNIC_TMP}/vf_rollouts"
    """Parent of each rollout's overlay, /tmp and home."""
    overlay: Literal["dir", "tmpfs"] = "dir"
    """``dir``: a writable overlay directory per rollout (no size cap). ``tmpfs``: ``--writable-tmpfs``, capped by
    the site's ``sessiondir max size`` (64 MB by default), too small for most repos."""
    fakeroot: bool = True
    home: str = "/root"
    """``$HOME`` inside the instance; ``/root`` under fakeroot."""
    uv_dir: str | None = None
    """Host directory shared by every rollout on the node, holding a ``uv`` binary. Bound at ``/opt/vf-uv``, with
    ``uv`` on PATH and uv's cache and managed Pythons kept there, so harness setup downloads nothing per rollout."""
    extra_args: list[str] = []
    """Extra ``apptainer instance start`` flags, e.g. ``["--bind", "/opt/uv:/opt/uv:ro"]``."""
    pull_timeout: int = 3600
    sif_cache_gb: float | None = None
    """Cap on the SIFs kept in ``sif_dir``: after a pull, the least recently used ones are deleted until the rest fit.
    A running instance keeps its (deleted) SIF mounted. None keeps every SIF."""
    cpu: float | None = None
    """Accepted from the task's resources, not enforced."""
    memory: float | None = None
    """Accepted from the task's resources, not enforced."""
    disk: float | None = None
    """Accepted from the task's resources, not enforced."""


def _expand(path: str) -> Path:
    expanded = os.path.expandvars(path)
    if "$" in expanded:
        raise ValueError(f"unset environment variable in {path!r}")
    return Path(expanded).expanduser()


def sif_path(sif_dir: Path, image: str) -> Path:
    """The SIF file for a docker ref: its last path component, tag dropped."""
    name = image.rsplit("/", 1)[-1].split("@", 1)[0].split(":", 1)[0]
    return sif_dir / f"{name}.sif"


def evict_sifs(sif_dir: Path, keep: Path, max_bytes: float) -> None:
    """Delete the least recently used SIFs (by mtime, which ``ensure_sif`` bumps on use) other than ``keep`` until
    the directory's SIFs fit in ``max_bytes``."""
    sifs = []
    for path in sif_dir.glob("*.sif"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        sifs.append((stat.st_mtime, stat.st_size, path))
    total = sum(size for _, size, _ in sifs)
    for _, size, path in sorted(sifs):
        if total <= max_bytes:
            break
        if path == keep:
            continue
        path.unlink(missing_ok=True)
        total -= size
        logger.info("Evicted %s (%.1f GB)", path.name, size / 1e9)


def ensure_sif(image: str, sif_dir: Path, timeout: int, cache_gb: float | None = None) -> Path:
    """Pull ``docker://image`` into ``sif_dir`` unless it is there. Blocking; one puller per file across processes."""
    sif = sif_path(sif_dir, image)
    if sif.exists():
        os.utime(sif)
        return sif
    sif_dir.mkdir(parents=True, exist_ok=True)
    with open(sif.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if sif.exists():
            return sif
        partial = sif.with_suffix(f".{uuid.uuid4().hex[:8]}.partial")
        cache = sif_dir / f".cache-{partial.stem}"
        env = {**os.environ, "APPTAINER_CACHEDIR": str(cache), "APPTAINER_TMPDIR": str(cache)}
        cache.mkdir(parents=True, exist_ok=True)
        ref = image if "://" in image else f"docker://{image}"
        started = time.perf_counter()
        try:
            result = subprocess.run(
                ["apptainer", "pull", "--force", str(partial), ref],
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if result.returncode != 0:
                raise SandboxError(f"apptainer pull {ref} failed: {result.stderr.strip()[-1000:]}")
            partial.rename(sif)
        finally:
            partial.unlink(missing_ok=True)
            shutil.rmtree(cache, ignore_errors=True)
        logger.info("Pulled %s in %.0fs", ref, time.perf_counter() - started)
    if cache_gb is not None:
        evict_sifs(sif_dir, sif, cache_gb * 1e9)
    return sif


class ApptainerBackend(RuntimeBackend):
    """A container reached through the apptainer CLI: every operation is an ``exec`` into the instance."""

    config_class = ApptainerConfig
    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = True
    is_local = True

    def __init__(self, config: ApptainerConfig, name: str | None = None) -> None:
        super().__init__(name)
        self.config = config
        self.info = CustomRuntimeInfo(**config.model_dump())
        self._instance: str | None = None
        self._dir: Path | None = None
        self._stopped = False

    async def start(self) -> None:
        if not self.config.image:
            raise ValueError("apptainer runtime needs an image (the task's or runtime.image)")
        if shutil.which("apptainer") is None:
            raise RuntimeError("apptainer runtime selected but the `apptainer` CLI is not on PATH")
        if self.config.workdir is None:
            self.config = self.config.model_copy(update={"workdir": "/"})
        sif = await asyncio.to_thread(
            ensure_sif,
            self.config.image,
            _expand(self.config.sif_dir),
            self.config.pull_timeout,
            self.config.sif_cache_gb,
        )
        self._instance = f"vf-{uuid.uuid4().hex[:16]}"
        self._dir = _expand(self.config.scratch_dir) / self._instance
        for sub in ("overlay", "tmp", "home"):
            (self._dir / sub).mkdir(parents=True)
        options = ["--containall", "--cleanenv", "--home", f"{self._dir / 'home'}:{self.config.home}"]
        options += ["--bind", f"{self._dir / 'tmp'}:/tmp"]
        if self.config.fakeroot:
            options.append("--fakeroot")
        if self.config.overlay == "dir":
            options += ["--overlay", str(self._dir / "overlay")]
        else:
            options.append("--writable-tmpfs")
        if self.config.uv_dir is not None:
            uv_dir = _expand(self.config.uv_dir)
            if not (uv_dir / "uv").is_file():
                raise FileNotFoundError(f"no uv binary in uv_dir {uv_dir}")
            options += ["--bind", f"{uv_dir}:/opt/vf-uv", "--bind", f"{uv_dir / 'uv'}:/usr/local/bin/uv:ro"]
        options += self.config.extra_args
        started = time.perf_counter()
        result = await cli("apptainer", "instance", "start", *options, str(sif), self._instance)
        if result.exit_code != 0:
            await asyncio.to_thread(self.cleanup)
            raise SandboxError(f"apptainer instance start failed: {(result.stderr or result.stdout).strip()[-1000:]}")
        self.info.id = self._instance
        mkdir = await cli(
            "apptainer", "exec", "--pwd", "/", f"instance://{self._instance}", "mkdir", "-p", self.config.workdir
        )
        if mkdir.exit_code != 0:
            raise SandboxError(f"cannot create workdir {self.config.workdir}: {mkdir.stderr.strip()[-500:]}")
        logger.debug("Started apptainer instance %s in %.1fs", self._instance, time.perf_counter() - started)

    def _exec_argv(self, env: dict[str, str], *, user: str | None = None) -> list[str]:
        if user is not None:
            raise SandboxError("the apptainer runtime cannot switch users")
        assert self._instance is not None and self.config.workdir is not None
        return [
            "apptainer",
            "exec",
            "--cleanenv",
            "--pwd",
            self.config.workdir,
            f"instance://{self._instance}",
            "/usr/bin/env",
            f"HOME={self.config.home}",
            *(UV_ENV if self.config.uv_dir is not None else ()),
            *(f"{key}={value}" for key, value in env.items()),
        ]

    async def run(self, runtime: Runtime, argv: list[str], env: dict[str, str]) -> ProgramResult:
        return await cli(*self._exec_argv(runtime.process_env(env), user=runtime.user), *argv)

    async def exec(self, runtime: Runtime, argv: list[str], env: dict[str, str]) -> RuntimeProcess:
        # Same PID handshake as the docker backend, so terminate()/kill() reach the process group inside.
        pidfile = f"/tmp/runtime-process-{uuid.uuid4().hex}.pid"
        wrapper = (
            "if setsid -w true >/dev/null 2>&1; then "
            'exec setsid -w sh -c \'echo $$ > "$1"; shift; exec "$@"\' '
            'runtime-process "$@"; '
            'fi; echo $$ > "$1"; shift; exec "$@"'
        )
        command = [
            *self._exec_argv(runtime.process_env(env), user=runtime.user),
            "sh",
            "-c",
            wrapper,
            "runtime-process",
            pidfile,
            *argv,
        ]
        proc = SubprocessProcess(
            await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        )
        deadline = asyncio.get_running_loop().time() + 15
        try:
            async with asyncio.timeout_at(deadline):
                while True:
                    returncode = await proc.poll()
                    ready = await cli(*self._exec_argv({}), "cat", pidfile)
                    if ready.exit_code == 0 and ready.stdout.strip().isdigit():
                        return ContainerProcess(proc, runtime, int(ready.stdout.strip()), pidfile)
                    if returncode is not None:
                        break
                    await asyncio.sleep(0.05)
        except TimeoutError as error:
            stderr = await run_shielded(_abort_process_startup(proc, runtime, pidfile))
            raise SandboxError(f"apptainer process failed to start: {stderr or 'PID unavailable'}") from error
        except BaseException:
            await run_shielded(_abort_process_startup(proc, runtime, pidfile))
            raise
        stderr = await run_shielded(_abort_process_startup(proc, runtime, pidfile))
        raise SandboxError(f"apptainer client exited with code {returncode} before reporting its PID: {stderr}")

    async def read(self, runtime: Runtime, path: str, max_bytes: int | None = None) -> bytes:
        argv = ["cat"] if max_bytes is None else ["head", "-c", str(max_bytes)]
        code, data, stderr = await _communicate(*self._exec_argv({}, user=runtime.user), *argv, "--", path)
        if code != 0:
            raise SandboxError(f"read {path!r}: {stderr.decode(errors='replace').strip()}")
        return data

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        parent = shlex.quote(str(PurePosixPath(path).parent))
        code, _, stderr = await _communicate(
            *self._exec_argv({}, user=runtime.user),
            "sh",
            "-c",
            f"mkdir -p {parent} && cat > {shlex.quote(path)}",
            input=data,
        )
        if code != 0:
            raise SandboxError(f"write {path!r}: {stderr.decode(errors='replace').strip()}")

    def cleanup(self) -> None:
        if self.info.borrowed or self._stopped:
            return
        self._stopped = True
        if self._instance is not None:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["apptainer", "instance", "stop", self._instance],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                    check=False,
                )
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)

    async def verify_stopped(self) -> None:
        if not self.stopped or self.info.borrowed:
            raise SandboxError("cannot confirm termination of a live or borrowed instance")
        if self._instance is None:
            return
        result = await cli("apptainer", "instance", "list", self._instance)
        if self._instance in result.stdout:
            raise SandboxError(f"apptainer instance {self._instance} is still running")
