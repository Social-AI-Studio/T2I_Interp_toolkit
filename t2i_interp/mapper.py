# stitcher.py
from __future__ import annotations

import torch as th
import torch.nn as nn

# class Mapper(nn.Module):
#     """
#     Tools for:
#       Training a mapper network to map between the outputs of two modules
#     """
#     # mapper training
#     def train():
#         pass


class AffineMapper(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.scale = nn.Parameter(th.ones(input_dim))
        self.shift = nn.Parameter(th.zeros(input_dim))

    def forward(self, x: th.Tensor) -> th.Tensor:
        return x * self.scale + self.shift


class RidgeMapper(nn.Module):
    """Channelwise linear map ``y = x @ W`` on the last axis (same as ``train_linear_lcm.py``).

    Accepts ``(..., C)`` or a flattened ``(..., S*C)``; the latter is reshaped,
    mapped, and flattened back so stitch hooks can keep using a flat delta.
    Steering transport is ``v @ W`` (no bias). Reconstruction uses
    ``(x - mean_x) @ W + mean_y``.
    """

    def __init__(
        self,
        weight: th.Tensor,
        mean_x: th.Tensor | None = None,
        mean_y: th.Tensor | None = None,
    ):
        super().__init__()
        self.weight = nn.Parameter(weight.float().contiguous(), requires_grad=False)
        c = int(self.weight.shape[0])
        self.register_buffer(
            "mean_x",
            mean_x.float().contiguous() if mean_x is not None else th.zeros(c),
        )
        self.register_buffer(
            "mean_y",
            mean_y.float().contiguous() if mean_y is not None else th.zeros(c),
        )

    @property
    def channel_dim(self) -> int:
        return int(self.weight.shape[0])

    def _as_channels(self, x: th.Tensor) -> tuple[th.Tensor, tuple[int, ...], bool]:
        c = self.channel_dim
        if x.shape[-1] == c:
            return x, x.shape, False
        if x.shape[-1] % c != 0:
            raise ValueError(
                f"RidgeMapper last dim {x.shape[-1]} is not a multiple of C={c}"
            )
        spatial = x.shape[-1] // c
        return x.reshape(*x.shape[:-1], spatial, c), x.shape, True

    def forward(self, x: th.Tensor) -> th.Tensor:
        x_c, orig_shape, was_flat = self._as_channels(x)
        y = x_c.to(dtype=self.weight.dtype) @ self.weight
        if was_flat:
            y = y.reshape(*orig_shape)
        return y.to(dtype=x.dtype)

    def affine(self, x: th.Tensor) -> th.Tensor:
        x_c, orig_shape, was_flat = self._as_channels(x)
        y = (x_c.to(dtype=self.weight.dtype) - self.mean_x) @ self.weight + self.mean_y
        if was_flat:
            y = y.reshape(*orig_shape)
        return y.to(dtype=x.dtype)


class MLPMapper(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    @property
    def device(self) -> th.device:
        # works after .to(device) or .cuda()
        try:
            return next(self.parameters()).device
        except StopIteration:  # no params? fall back to CPU or a buffer (if you add one)
            return th.device("cpu")

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.network(x)


class MLPMapperTwoHeads(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dims: list[int],  # must be length 2
        hidden_dim: int = 512,
        activation: nn.Module = nn.ReLU(),
        dropout: float = 0.0,
    ):
        super().__init__()
        assert len(output_dims) == 2, "output_dims must have length 2 (for two heads)."
        d1, d2 = output_dims

        # Shared trunk
        layers = [
            nn.Linear(input_dim, hidden_dim),
            activation,
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*layers)

        # Two heads
        self.head1 = nn.Linear(hidden_dim, d1)
        self.head2 = nn.Linear(hidden_dim, d2)

    @property
    def device(self) -> th.device:
        p = next(self.parameters(), None)
        return p.device if p is not None else th.device("cpu")

    def forward(self, x: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        h = self.trunk(x)
        y1 = self.head1(h)
        y2 = self.head2(h)
        return y1, y2
