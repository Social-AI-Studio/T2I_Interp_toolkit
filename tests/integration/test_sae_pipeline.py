"""Integration: SAEManager capture + steering on a dummy T2IModel."""

from __future__ import annotations

import torch
import pytest

from t2i_interp.accessors.accessor import IOType, ModuleAccessor
from t2i_interp.sae import SAEManager
from tests.conftest import TinySAE


@pytest.mark.integration
def test_sae_capture_activations_on_dummy_pipeline(dummy_t2i, tiny_sae):
    acc = dummy_t2i.resolve_accessor("unet.mid_block")
    mgr = SAEManager(dummy_t2i)
    images, preds = mgr.capture_activations(
        [(acc, tiny_sae, "mid")],
        prompt="a cat",
        return_images=True,
    )
    assert images == ["ok"]
    assert "mid" in preds
    assert preds["mid"].shape[-1] == 16


@pytest.mark.integration
def test_sae_run_with_steering_on_dummy_pipeline(dummy_t2i):
    sae = TinySAE()
    acc = ModuleAccessor(dummy_t2i.pipeline.unet.mid_block, "mid", IOType.OUTPUT)
    mgr = SAEManager(dummy_t2i)
    images = mgr.run_with_steering(
        [(acc, sae, "mid")],
        prompt="a cat",
        z_alter_fns={"mid": lambda z: z * 2.0},
        return_images=True,
    )
    assert images == ["ok"]
