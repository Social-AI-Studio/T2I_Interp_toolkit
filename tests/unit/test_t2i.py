"""Unit tests for T2IModel helpers (no Hugging Face download)."""

from __future__ import annotations

import torch
import pytest

from t2i_interp.accessors.accessor import IOType
from t2i_interp.t2i import T2IModel, _parse_device, _parse_dtype
from t2i_interp.utils.T2I.hook import CaptureHook, UNetAlterHook


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("fp16", torch.float16),
        ("float32", torch.float32),
        ("bf16", torch.bfloat16),
        (torch.float64, torch.float64),
        (None, None),
    ],
)
def test_parse_dtype(raw, expected):
    assert _parse_dtype(raw) == expected


@pytest.mark.unit
def test_parse_device():
    assert _parse_device("cpu") == torch.device("cpu")
    assert _parse_device(0) == torch.device("cuda:0")
    assert _parse_device(torch.device("cpu")) == torch.device("cpu")
    assert _parse_device("auto") is None


@pytest.mark.unit
def test_resolve_accessor_and_wrappers(dummy_t2i):
    acc = dummy_t2i.resolve_accessor("unet.down_blocks.0", io_type=IOType.OUTPUT)
    assert acc.module is dummy_t2i.pipeline.unet.down_blocks[0]
    assert acc.heads == 2
    assert hasattr(dummy_t2i, "unet")
    assert dummy_t2i.unet.accessors


@pytest.mark.unit
def test_run_with_hooks_and_cache(dummy_t2i):
    acc = dummy_t2i.resolve_accessor("unet.mid_block")
    captured = dummy_t2i.run_with_cache("a cat", accessors=[acc], all_steps=False, num_inference_steps=1)
    assert acc.attr_name in captured
    imgs = dummy_t2i.run_with_hooks(
        "a cat",
        hooks={acc.module: UNetAlterHook(policy=lambda x, **_: x)},
        num_inference_steps=1,
    )
    assert imgs == ["ok"]


@pytest.mark.unit
def test_run_with_hooks_accepts_string_path(dummy_t2i):
    imgs = dummy_t2i.run_with_hooks(
        ["a cat"],
        hooks={"unet.mid_block": CaptureHook(capture="output")},
        return_images=True,
    )
    assert imgs == ["ok"]


@pytest.mark.unit
def test_resolve_missing_component(dummy_t2i):
    with pytest.raises(ValueError, match="not found"):
        dummy_t2i.resolve_accessor("text_encoder.layers.0")
