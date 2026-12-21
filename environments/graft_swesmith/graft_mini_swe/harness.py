"""mini-swe-agent (github.com/SWE-agent/mini-swe-agent) as the graft-swesmith agent scaffold.

Same program, pinned version and ``mini`` config as verifiers' ``mini_swe_agent`` harness, with two changes that
matter inside a SWE-smith image:

- The program runs on its uv interpreter directly (``activate=False``, as the ``bash`` harness does). Upstream
  activates the script's venv, so ``python`` and ``pytest`` in the agent's commands would resolve to mini-swe-agent's
  own environment instead of the repository's conda env.
- The agent's shell gets the image's PATH (conda ``testbed`` env first) and starts in the task's workdir.

The task's system prompt is folded into the task text (mini-swe-agent has its own system template), which
verifiers does for every harness that does not append one.
"""

from __future__ import annotations

from math import ceil

from verifiers.v1.clients import ModelContext
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.mini_swe_agent.harness import (
    PROGRAM_SOURCE,
    MiniSWEAgentHarness,
    MiniSWEAgentHarnessConfig,
)
from verifiers.v1.harnesses.utils.launch import stage_text
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import current_program
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

DROP_REASONING = """
import re as _re_drop

_orig_prepare_drop = LitellmModel._prepare_messages_for_api
# Without a vLLM reasoning parser Qwen3's thinking stays in content as <think>...</think> (or an unclosed <think>
# when the turn hit max_tokens); with one it comes back as a separate reasoning field. Drop both.
_THINK_DROP = _re_drop.compile(r"<think>.*?(</think>|$)\\s*", _re_drop.DOTALL)


def _prepare_without_reasoning(self, messages):
    prepared = _orig_prepare_drop(self, messages)
    for msg in prepared:
        if msg.get("role") == "assistant":
            for key in ("reasoning_content", "reasoning", "reasoning_details", "thinking_blocks"):
                msg.pop(key, None)
            if isinstance(msg.get("content"), str):
                msg["content"] = _THINK_DROP.sub("", msg["content"])
    return prepared


LitellmModel._prepare_messages_for_api = _prepare_without_reasoning

"""
APP_LINE = "agent = app(standalone_mode=False)"
assert APP_LINE in PROGRAM_SOURCE

# The SWE-smith images' PATH, with the repository's conda env first (graft_swesmith.taskset.ENV).
SWESMITH_PATH = (
    "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)


def observation_template(max_chars: int) -> str:
    """mini-swe-agent's ``mini`` observation template with a different cut-off."""
    half = max_chars // 2
    return (
        f"{{%- if output.output | length < {max_chars} -%}}\n"
        "{\n"
        '  "returncode": {{ output.returncode }},\n'
        '  "output": {{ output.output | tojson }}\n'
        '  {%- if output.exception_info %}, "exception_info": {{ output.exception_info | tojson }}{% endif %}\n'
        "}\n"
        "{%- else -%}\n"
        "{\n"
        '  "returncode": {{ output.returncode }},\n'
        f'  "output_head": {{{{ output.output[:{half}] | tojson }}}},\n'
        f'  "output_tail": {{{{ output.output[-{half}:] | tojson }}}},\n'
        f'  "elided_chars": {{{{ output.output | length - {2 * half} }}}},\n'
        '  "warning": "Output too long."\n'
        '  {%- if output.exception_info %}, "exception_info": {{ output.exception_info | tojson }}{% endif %}\n'
        "}\n"
        "{%- endif -%}"
    )


class GraftMiniSWEAgentHarnessConfig(MiniSWEAgentHarnessConfig):
    tool_path: str = SWESMITH_PATH
    """PATH for the agent's commands."""
    cwd: str | None = None
    """Directory each command starts in; defaults to the task's workdir."""
    max_output_chars: int | None = None
    """Longest command output shown in full; longer output keeps its first and last halves of this many characters.
    None keeps mini-swe-agent's own template (10,000)."""
    drop_reasoning: bool = False
    """Send earlier turns without their reasoning, so the history holds only replies, tool calls and outputs. The
    prompt then no longer extends the previous turn's tokens."""


# Harness[...] names the config type that verifiers resolves for this harness id.
class GraftMiniSWEAgentHarness(MiniSWEAgentHarness, Harness[GraftMiniSWEAgentHarnessConfig]):

    def program_source(self) -> str:
        source = PROGRAM_SOURCE.replace("{version}", self.config.version)
        if self.config.drop_reasoning:
            source = source.replace(APP_LINE, DROP_REASONING + APP_LINE)
        return source

    async def setup(self, runtime: Runtime) -> None:
        await runtime.prepare_uv_script(self.program_source(), self.config.resolved_env, activate=False)

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ProgramResult:
        if self.config.disabled_tools:
            raise ValueError("mini-swe-agent does not support disabling tools")
        _, prompt = self.resolve_text_prompt(data)
        if prompt is None:
            raise ValueError("mini-swe-agent requires a task prompt")
        cwd = self.config.cwd or data.workdir
        args = [
            "--model",
            ctx.model,
            "--model-class",
            "litellm",
            "--task-file",
            await stage_text(runtime, trace, "task.txt", prompt, env=self.config.resolved_env),
            "--exit-immediately",
            "--yolo",
            "-c",
            "mini",
            "-c",
            "agent.cost_limit=0",
            "-c",
            f"environment.timeout={ceil(self.config.tool_timeout)}",
            "-c",
            f"environment.env.PATH={self.config.tool_path}",
            "-c",
            "model.cost_tracking=ignore_errors",
            "-c",
            "model.model_kwargs.custom_llm_provider=openai",
            "-c",
            "model.model_kwargs.parallel_tool_calls=true",
            "-c",
            f"model.model_kwargs.api_base={endpoint}",
            "-c",
            f"model.model_kwargs.api_key={secret}",
        ]
        if cwd:
            args += ["-c", f"environment.cwd={cwd}"]
        if self.config.max_output_chars is not None:
            args += ["-c", f"model.observation_template={observation_template(self.config.max_output_chars)}"]
        env = {**self.config.resolved_env, "MSWEA_CONFIGURED": "true", "MSWEA_SILENT_STARTUP": "true"}
        program = await runtime.prepare_uv_script(self.program_source(), self.config.resolved_env, activate=False)
        return await runtime.run([*program, *args], env, program=current_program.get())
