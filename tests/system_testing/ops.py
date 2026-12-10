from __future__ import annotations

import torch


def scale_heads(x: torch.Tensor, n_heads: int, head_idx: int, factor: float) -> torch.Tensor:
    orig = x.shape
    hs = x.reshape(x.shape[0], x.shape[-2], n_heads, -1).clone()
    hs[..., head_idx, :] *= factor
    return hs.reshape(orig)


def add_steering(x: torch.Tensor, vec: torch.Tensor, alpha: float) -> torch.Tensor:
    v = vec.to(device=x.device, dtype=x.dtype).reshape(-1)
    if v.numel() == x.shape[-1]:
        return x + alpha * v
    if v.numel() == x.numel():
        return x + alpha * v.view_as(x)
    raise ValueError(f"steering vec has {v.numel()} elems; activation is {tuple(x.shape)}")
