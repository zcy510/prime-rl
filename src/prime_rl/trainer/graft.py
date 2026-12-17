"""GRAFT gradient routing (arXiv 2610.17062) for the trainer's RETAIN/FORGET adapters.

The train loop sets the current micro batch's per-token route around its forward and backward
(``set_forget_only``), and every ``GraftLoRALinear`` reads it: the forward value never changes, only which
adapter the gradient of a token reaches. The mask lives outside the module call because packed micro
batches flatten every sequence into one row of tokens, which each adapted linear sees as ``[tokens, features]``.
Activation checkpointing recomputes the forward inside the same backward, under the same mask."""

import torch

_FORGET_ONLY: torch.Tensor | None = None


def route_mask(
    routes: list[int] | None, sequence_lengths: list[int], device: torch.device | str
) -> torch.Tensor | None:
    """The per-token FORGET-only mask of a packed micro batch, or None when no sequence is flagged."""
    if not routes or not any(routes):
        return None
    flags = torch.tensor([route != 0 for route in routes], dtype=torch.bool)
    return flags.repeat_interleave(torch.tensor(sequence_lengths)).to(device)


def set_forget_only(forget_only: torch.Tensor | None) -> None:
    """Route the tokens marked in ``forget_only`` (``[tokens]`` bool) to the FORGET adapter only, until the next
    call. None routes every token to both adapters."""
    global _FORGET_ONLY
    _FORGET_ONLY = forget_only


def current_forget_only() -> torch.Tensor | None:
    return _FORGET_ONLY


def route_outputs(
    retain: torch.Tensor, forget: torch.Tensor, forget_grad_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``retain`` and ``forget`` (``[tokens, out]``) with unchanged values and routed gradients: on FORGET-only
    tokens RETAIN gets none and FORGET gets ``forget_grad_scale`` times its own."""
    forget_only = current_forget_only()
    if forget_only is None:
        return retain, forget
    if forget_only.shape[0] != retain.shape[0]:
        raise RuntimeError(f"GRAFT route mask has {forget_only.shape[0]} tokens, adapter input has {retain.shape[0]}")
    flagged = forget_only.unsqueeze(-1).to(retain.dtype)
    retain = retain - flagged * (retain - retain.detach())
    if forget_grad_scale != 1.0:
        forget = forget + (forget_grad_scale - 1.0) * flagged * (forget - forget.detach())
    return retain, forget
