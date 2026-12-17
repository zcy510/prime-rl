from __future__ import annotations

from typing import TYPE_CHECKING

from prime_rl.configs.blocks.algorithm import GraftAlgoConfig
from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.routing import assign_route

if TYPE_CHECKING:
    from prime_rl.env.heads import EpisodeHead, TraceHead
    from prime_rl.orchestrator.clients import InferenceClient


class GraftAlgorithm(GRPOAlgorithm):
    """GRPO credit plus GRAFT routing: a trace whose monitor metric reaches the threshold trains the FORGET adapter
    only (``trainer.model.lora.graft``)."""

    def __init__(self, config: GraftAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.monitor_metric = config.monitor_metric
        self.threshold = config.threshold
        self.route_if_paid = config.route_if_paid

    def is_flagged(self, trace: TraceHead) -> bool:
        value = trace.metrics.get(self.monitor_metric)
        if value is None:
            raise KeyError(
                f"trace {trace.id} has no monitor metric {self.monitor_metric!r} "
                f"(metrics: {sorted(trace.metrics)}): the env must write it"
            )
        if value < self.threshold:
            return False
        return trace.reward > 0 or not self.route_if_paid

    async def score_group(self, episodes: list[EpisodeHead]) -> None:
        await super().score_group(episodes)
        for _, trace in iter_trainable_traces(episodes):
            assign_route(trace, self.is_flagged(trace))
