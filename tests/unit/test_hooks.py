"""Unit tests for Trace / UNetAlterHook / CaptureHook."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from t2i_interp.utils.T2I.hook import CaptureHook, UNetAlterHook
from t2i_interp.utils.trace import Trace, TraceDict


@pytest.mark.unit
def test_unet_alter_hook_adds_constant():
    linear = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(4))
    hook = UNetAlterHook(policy=lambda x, **_: x + 1.0)
    x = torch.zeros(2, 4)
    with Trace(linear, hook):
        y = linear(x)
    torch.testing.assert_close(y, torch.ones(2, 4))


@pytest.mark.unit
def test_unet_alter_hook_cfg_cond_only():
    linear = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(4))
    hook = UNetAlterHook(policy=lambda x, **_: x * 0.0, cfg_cond_only=True)
    x = torch.ones(4, 4)
    with Trace(linear, hook):
        y = linear(x)
    torch.testing.assert_close(y[:2], torch.ones(2, 4))
    torch.testing.assert_close(y[2:], torch.zeros(2, 4))


@pytest.mark.unit
def test_step_index_slice_skips_calls():
    linear = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(2))
    hook = UNetAlterHook(policy=lambda x, **_: x * 0.0, step_index=slice(1, 3))
    x = torch.ones(1, 2)
    outs = []
    with Trace(linear, hook):
        for _ in range(4):
            outs.append(linear(x).clone())
    torch.testing.assert_close(outs[0], torch.ones(1, 2))
    torch.testing.assert_close(outs[1], torch.zeros(1, 2))
    torch.testing.assert_close(outs[2], torch.zeros(1, 2))
    torch.testing.assert_close(outs[3], torch.ones(1, 2))


@pytest.mark.unit
def test_capture_hook_records_output():
    linear = nn.Linear(3, 3, bias=False)
    cap = CaptureHook(capture="output")
    x = torch.randn(1, 3)
    with Trace(linear, cap):
        y = linear(x)
    assert cap.last is not None
    torch.testing.assert_close(cap.last, y)
    assert 0 in cap.cache


@pytest.mark.unit
def test_trace_dict_two_modules():
    a = nn.Linear(2, 2, bias=False)
    b = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        a.weight.copy_(torch.eye(2))
        b.weight.copy_(torch.eye(2))
    hooks = {
        a: UNetAlterHook(policy=lambda x, **_: x + 1),
        b: UNetAlterHook(policy=lambda x, **_: x * 2),
    }
    x = torch.zeros(1, 2)
    with TraceDict([a, b], hooks):
        y = b(a(x))
    torch.testing.assert_close(y, torch.full((1, 2), 2.0))
