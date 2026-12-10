"""Unit tests for SAEManager flatten / encode-decode / capture without a diffusion model."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from t2i_interp.accessors.accessor import IOType, ModuleAccessor
from t2i_interp.sae import SAEHookSpec, SAEManager


class _Host(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(8, 8)

    def forward(self, x):
        return self.body(x)

    def pipeline(self, prompt, **kwargs):
        x = torch.randn(2, 8)
        y = self(x)
        from types import SimpleNamespace

        return SimpleNamespace(images=["img"], latents=y)


@pytest.mark.unit
def test_get_sae_dim_and_flatten_last_dim(tiny_sae):
    mgr = SAEManager(model=_Host())
    assert mgr._get_sae_dim(tiny_sae) == 8
    x = torch.randn(2, 3, 8)
    flat, restore = mgr._flatten_for_sae(x, tiny_sae)
    assert flat.shape == (6, 8)
    torch.testing.assert_close(restore(flat), x)


@pytest.mark.unit
def test_flatten_channels_first(tiny_sae):
    mgr = SAEManager(model=_Host())
    x = torch.randn(2, 8, 4, 4)
    flat, restore = mgr._flatten_for_sae(x, tiny_sae)
    assert flat.shape[-1] == 8
    torch.testing.assert_close(restore(flat), x)


@pytest.mark.unit
def test_encode_decode_roundtrip_shape(tiny_sae):
    mgr = SAEManager(model=_Host())
    x = torch.randn(5, 8)
    recon, z = mgr._encode_decode(tiny_sae, x)
    assert recon.shape == x.shape
    assert z.shape[0] == 5


@pytest.mark.unit
def test_capture_identity_leaves_output_unchanged(tiny_sae):
    host = _Host()
    acc = ModuleAccessor(host.body, "body", IOType.OUTPUT)
    mgr = SAEManager(model=host)
    spec = SAEHookSpec(accessor=acc, sae=tiny_sae, name="toy")
    x = torch.randn(2, 8)
    with torch.no_grad():
        baseline = host.body(x).clone()
    cache = {}
    with mgr.capture_identity([spec], cache=cache):
        y = host.body(x)
    torch.testing.assert_close(y, baseline)
    assert "toy" in cache
    assert cache["toy"][0]["z"].ndim == 2


@pytest.mark.unit
def test_edit_with_encoder_alter_changes_output_when_z_scaled(tiny_sae):
    host = _Host()
    acc = ModuleAccessor(host.body, "body", IOType.OUTPUT)
    mgr = SAEManager(model=host)
    spec = SAEHookSpec(accessor=acc, sae=tiny_sae, name="toy")
    x = torch.randn(2, 8)
    with torch.no_grad():
        baseline = host.body(x).clone()
    with mgr.edit_with_encoder_alter(
        [spec],
        z_alter_fns={"toy": lambda z: z * 3.0},
    ):
        y = host.body(x)
    assert y.shape == baseline.shape
    assert not torch.allclose(y, baseline)
