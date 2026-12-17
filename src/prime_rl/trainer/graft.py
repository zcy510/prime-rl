"""GRAFT gradient routing (arXiv 2610.17062) for the trainer's RETAIN/FORGET adapters.

The train loop sets the current micro batch's per-token route around its forward and backward
(``set_forget_only``), and every ``GraftLoRALinear`` reads it: the forward value never changes, only which
adapter the gradient of a token reaches. The mask lives outside the module call because packed micro
batches flatten every sequence into one row of tokens, which each adapted linear sees as ``[tokens, features]``.
Activation checkpointing recomputes the forward inside the same backward, under the same mask."""

from collections.abc import Callable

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


def gate_param_grad(full: torch.Tensor, input_detached: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``full`` (an adapter's output) with its parameter gradient scaled by ``gate`` per token and its input gradient
    unchanged. ``input_detached`` is the same adapter applied to the detached input, so its gradient reaches only the
    parameters:

        out = full - (1 - gate) * input_detached + (1 - gate) * full.detach()

    The value is ``full``; d/dparams = ``gate`` * d full/dparams; d/dinput = d full/dinput."""
    rest = 1.0 - gate
    return full - rest * input_detached + rest * full.detach()


def routed_adapters(
    x: torch.Tensor,
    retain: Callable[[torch.Tensor], torch.Tensor],
    forget: Callable[[torch.Tensor], torch.Tensor],
    forget_grad_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The RETAIN and FORGET outputs on ``x`` (``[tokens, in]``) with routed parameter gradients: on FORGET-only
    tokens RETAIN's parameters get none and FORGET's get ``forget_grad_scale`` times theirs. Values and the gradient
    to ``x`` (and so to every lower layer) are those of the unrouted adapters, as when GRAFT masks the parameter
    gradients after the backward."""
    retain_out, forget_out = retain(x), forget(x)
    forget_only = current_forget_only()
    if forget_only is None:
        return retain_out, forget_out
    if forget_only.shape[0] != x.shape[0]:
        raise RuntimeError(f"GRAFT route mask has {forget_only.shape[0]} tokens, adapter input has {x.shape[0]}")
    flagged = forget_only.unsqueeze(-1).to(retain_out.dtype)
    detached = x.detach()
    retain_out = gate_param_grad(retain_out, retain(detached), 1.0 - flagged)
    forget_out = gate_param_grad(forget_out, forget(detached), 1.0 + (forget_grad_scale - 1.0) * flagged)
    return retain_out, forget_out
