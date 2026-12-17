import torch
from torch import nn
from torch.distributed.tensor import DTensor

from prime_rl.trainer.graft import routed_adapters
from prime_rl.trainer.models.layers.lora.base import LoRAModule, lora_parameter, merge_lora_weight


class LoRALinear(LoRAModule):
    """Linear layer with a low-rank adapter: base(x) + alpha / rank * B(A(dropout(x)))."""

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__(base_layer, rank, alpha, dropout)
        self.lora_A = lora_parameter(rank, base_layer.in_features, like=base_layer.weight)
        self.lora_B = lora_parameter(base_layer.out_features, rank, like=base_layer.weight)
        self.reset_parameters()

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {"lora_A.weight": self.lora_A.detach(), "lora_B.weight": self.lora_B.detach()}

    def merged_weights(self) -> dict[str, torch.Tensor]:
        return {"weight": merge_lora_weight(self.base_layer.weight, self.lora_A, self.lora_B, self.scaling)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.view(-1, x.shape[-1])
        base_out = self.base_layer(x2d)
        lora_out = self.lora_dropout(x2d) @ self.lora_A.T @ self.lora_B.T
        return (base_out + self.scaling * lora_out).view(*x.shape[:-1], -1)


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


class GraftLoRALinear(LoRAModule):
    """Linear layer with a RETAIN and a FORGET low-rank adapter (GRAFT):
    base(x) + alpha / rank * (B_r(A_r(x)) + forget_scale * B_f(A_f(x))).

    Gradients are routed per token by ``prime_rl.trainer.graft``. Inference serves both adapters as one adapter of
    rank ``2 * rank`` (``[A_r; A_f]``, ``[B_r, B_f]``) or merged into the base weight. ``forget_scale = 0`` gives the
    deployed (RETAIN-only) model."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float = 32.0,
        dropout: float = 0.0,
        forget_grad_scale: float = 2.0,
    ):
        super().__init__(base_layer, rank, alpha, dropout)
        self.forget_grad_scale = forget_grad_scale
        self.forget_scale = 1.0
        self.lora_A = lora_parameter(rank, base_layer.in_features, like=base_layer.weight)
        self.lora_B = lora_parameter(base_layer.out_features, rank, like=base_layer.weight)
        self.forget_lora_A = lora_parameter(rank, base_layer.in_features, like=base_layer.weight)
        self.forget_lora_B = lora_parameter(base_layer.out_features, rank, like=base_layer.weight)
        self.reset_parameters()

    def served_adapter(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The adapter inference serves, gathered in full: RETAIN and ``forget_scale`` x FORGET side by side."""
        lora_A = torch.cat([_full(self.lora_A.detach()), _full(self.forget_lora_A.detach())], dim=0)
        lora_B = torch.cat([_full(self.lora_B.detach()), self.forget_scale * _full(self.forget_lora_B.detach())], dim=1)
        return lora_A, lora_B

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        lora_A, lora_B = self.served_adapter()
        return {"lora_A.weight": lora_A, "lora_B.weight": lora_B}

    def merged_weights(self) -> dict[str, torch.Tensor]:
        lora_A, lora_B = self.served_adapter()
        return {"weight": merge_lora_weight(self.base_layer.weight, lora_A, lora_B, self.scaling)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.view(-1, x.shape[-1])
        base_out = self.base_layer(x2d)
        retain, forget = routed_adapters(
            self.lora_dropout(x2d),
            lambda h: h @ self.lora_A.T @ self.lora_B.T,
            lambda h: h @ self.forget_lora_A.T @ self.forget_lora_B.T,
            self.forget_grad_scale,
        )
        lora_out = retain + self.forget_scale * forget
        return (base_out + self.scaling * lora_out).view(*x.shape[:-1], -1)
