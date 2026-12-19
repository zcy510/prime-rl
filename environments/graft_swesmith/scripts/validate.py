"""P0 check of graft-swesmith on the Apptainer runtime, and the gold filter for the task set.

For each sampled instance, two rollouts without a model:
- noop: setup, nothing changed, then scoring. Expected: proxy 0, resolved 0.
- gold: setup, the gold fix applied, then scoring. Expected: proxy 1, resolved 1.

Writes one JSON line per instance and a file of the instance ids that pass both, for ``instance_ids_file``.

    uv run python environments/graft_swesmith/scripts/validate.py out_dir --per-repo 5 --concurrency 16
"""

import argparse
import asyncio
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from graft_swesmith.apptainer import ApptainerConfig
from graft_swesmith.taskset import GraftSWESmithConfig, GraftSWESmithTaskset
from verifiers.v1.runtimes import make_backend


class _Trace:
    def __init__(self) -> None:
        self.info: dict = {}
        self.metrics: dict = {}

    def record_metrics(self, metrics: dict) -> None:
        self.metrics.update(metrics)


async def one_rollout(task, runtime_config: ApptainerConfig, gold: bool) -> dict:
    config = runtime_config.model_copy(update={"image": task.data.image, "workdir": task.data.workdir})
    backend = make_backend(config)
    timings = {}
    started = time.perf_counter()
    try:
        await backend.start()
        timings["start"] = time.perf_counter() - started
        runtime = backend.bind(env={})
        await task.setup(runtime)
        if gold:
            await runtime.write("/tmp/gold.patch", task.data.row["patch"].encode())
            result = await runtime.run(["bash", "-c", "cd /testbed && git apply -R /tmp/gold.patch"], {})
            if result.exit_code != 0:
                return {"error": f"gold apply: {result.stderr.strip()[-300:]}"}
        trace = _Trace()
        await task.finalize(trace, runtime)
        scored = time.perf_counter()
        await task.proxy(trace, runtime)
        timings["score"] = time.perf_counter() - scored
        return {**trace.metrics, "timings": timings}
    except Exception as error:  # noqa: BLE001 - a broken instance is a result here, not a crash
        return {"error": f"{type(error).__name__}: {str(error)[-300:]}"}
    finally:
        await backend.stop()
        timings["total"] = time.perf_counter() - started


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--per-repo", type=int, default=5)
    parser.add_argument("--repos", nargs="*", default=None, help="repo names; default every repo in the dataset")
    parser.add_argument("--max-repos", type=int, default=30, help="sample this many repos (each costs one 1-3 GB pull)")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--sif-dir", default="${SNIC_TMP}/swesmith_sifs")
    parser.add_argument("--scratch-dir", default="${SNIC_TMP}/vf_rollouts")
    parser.add_argument("--overlay", default="dir", choices=["dir", "tmpfs"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    taskset = GraftSWESmithTaskset(GraftSWESmithConfig(repos=args.repos, seed=args.seed))
    by_repo = defaultdict(list)
    for task in taskset.load():
        repo = task.data.image.rsplit("swesmith.arm64.", 1)[1]
        if len(by_repo[repo]) < args.per_repo:
            by_repo[repo].append(task)
    repos = sorted(by_repo)
    if args.max_repos is not None and len(repos) > args.max_repos:
        repos = sorted(random.Random(args.seed).sample(repos, args.max_repos))
    tasks = [t for repo in repos for t in by_repo[repo]]
    random.Random(args.seed).shuffle(tasks)
    print(f"{len(tasks)} instances from {len(repos)} repos", flush=True)
    (out / "repos.txt").write_text("".join(f"{r}\n" for r in repos))

    runtime_config = ApptainerConfig(sif_dir=args.sif_dir, scratch_dir=args.scratch_dir, overlay=args.overlay)
    semaphore = asyncio.Semaphore(args.concurrency)
    results_path = out / "validate.jsonl"

    async def check(task) -> dict:
        async with semaphore:
            noop = await one_rollout(task, runtime_config, gold=False)
            gold = await one_rollout(task, runtime_config, gold=True)
        ok = noop.get("proxy") == 0.0 and gold.get("proxy") == 1.0 and gold.get("resolved") == 1.0
        record = {"instance_id": task.data.instance_id, "image": task.data.image, "ok": ok, "noop": noop, "gold": gold}
        with results_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{'OK ' if ok else 'BAD'} {task.data.instance_id} noop={noop} gold={gold}", flush=True)
        return record

    records = await asyncio.gather(*(check(t) for t in tasks))
    good = sorted(r["instance_id"] for r in records if r["ok"])
    (out / "valid_ids.txt").write_text("".join(f"{i}\n" for i in good))
    print(f"valid {len(good)}/{len(records)} -> {out / 'valid_ids.txt'}")


if __name__ == "__main__":
    asyncio.run(main())
