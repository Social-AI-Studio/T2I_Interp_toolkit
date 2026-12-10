"""Shared fixtures. Tests stay on CPU and never load a diffusion checkpoint."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HYDRA_FULL_ERROR", "1")

collect_ignore = ["system_testing"]


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def temp_output_dir(tmp_path):
    out = tmp_path / "test_outputs"
    out.mkdir()
    return out


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 8, heads: int = 2):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.heads = heads

    def forward(self, x):
        return self.linear(x)


class TinyUNet(nn.Module):
    """Minimal unet-shaped module so ModelWrapper patterns (`down_blocks`, `mid_block`) match."""

    def __init__(self, dim: int = 8, heads: int = 2):
        super().__init__()
        self.down_blocks = nn.ModuleList([TinyBlock(dim, heads)])
        self.mid_block = TinyBlock(dim, heads)

    def forward(self, x):
        x = self.down_blocks[0](x)
        return self.mid_block(x)


class DummyPipeline:
    """Stand-in for a Diffusers pipeline: `.components`, `.unet`, callable `.images`."""

    def __init__(self, dim: int = 8):
        self.unet = TinyUNet(dim=dim)
        self.components = {"unet": self.unet}
        self.calls = []

    def to(self, *args, **kwargs):
        return self

    def __call__(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        batch = 2 if kwargs.get("guidance_scale", 0) else 1
        x = torch.randn(batch, 8)
        y = self.unet(x)
        return SimpleNamespace(images=["ok"], latents=y)


def make_t2i(dim: int = 8):
    """T2IModel with a dummy pipeline — no `from_pretrained`."""
    from t2i_interp.t2i import T2IModel

    from t2i_interp.config._hydra_config import resolve_accessor_config

    model = T2IModel.__new__(T2IModel)
    model.device = torch.device("cpu")
    model.dtype = torch.float32
    model.pipeline = DummyPipeline(dim=dim)
    model.accessor_config = resolve_accessor_config("modules_to_pick.yaml")
    model.map_properties()
    return model


@pytest.fixture
def dummy_t2i():
    return make_t2i()


class TinySAE(nn.Module):
    def __init__(self, d_in: int = 8, d_sae: int = 16):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in)

    def forward(self, x):
        return self.decoder(self.encoder(x))


@pytest.fixture
def tiny_sae():
    return TinySAE()
