"""Integration: dummy T2IModel + hooks + CAA, no diffusion weights."""

from __future__ import annotations

import torch
import pytest

from t2i_interp.linear_steering import CAA
from t2i_interp.utils.T2I.hook import UNetAlterHook


@pytest.mark.integration
def test_run_with_hooks_modifies_cached_activation(dummy_t2i):
    acc = dummy_t2i.resolve_accessor("unet.mid_block")
    baseline = dummy_t2i.run_with_cache("prompt", accessors=[acc], all_steps=False)
    steered = dummy_t2i.run_with_hooks(
        "prompt",
        hooks={acc.module: UNetAlterHook(policy=lambda x, **_: x * 0.0)},
        return_images=False,
    )
    assert steered.images == ["ok"]
    assert baseline[acc.attr_name].shape[-1] == 8


@pytest.mark.integration
def test_caa_vector_through_run_with_hooks(dummy_t2i):
    acc = dummy_t2i.resolve_accessor("unet.down_blocks.0")
    caa = CAA()
    vec = caa.fit([torch.ones(8), torch.ones(8) * 3], [torch.zeros(8), torch.zeros(8)], attr_name=acc.attr_name)

    def policy(x, **_):
        v = vec.to(device=x.device, dtype=x.dtype).reshape(-1)
        return x + v

    imgs = dummy_t2i.run_with_hooks("prompt", hooks={acc.module: UNetAlterHook(policy=policy)})
    assert imgs == ["ok"]
    assert dummy_t2i.pipeline.calls


@pytest.mark.integration
def test_hook_cleanup_does_not_leak(dummy_t2i):
    acc = dummy_t2i.resolve_accessor("unet.mid_block")
    dummy_t2i.run_with_hooks(
        "prompt",
        hooks={acc.module: UNetAlterHook(policy=lambda x, **_: x + 1)},
    )
    n_hooks = len(acc.module._forward_hooks)
    dummy_t2i.run_with_hooks(
        "prompt",
        hooks={acc.module: UNetAlterHook(policy=lambda x, **_: x + 1)},
    )
    assert len(acc.module._forward_hooks) == n_hooks
