"""Unit tests for Output, BatchIterator, reshape helpers, and JSON IO."""

from __future__ import annotations

import torch
import pytest

from t2i_interp.utils.output import Output
from t2i_interp.utils.utils import (
    ActivationConfig,
    BatchIterator,
    FunctionModule,
    load_json,
    reshape_like,
    save_json,
)
from t2i_interp.utils.generic import flatten_batch, reshape_like as generic_reshape_like


@pytest.mark.unit
def test_output_defaults_and_fields():
    out = Output()
    assert out.preds is None
    assert out.baselines is None
    assert out.run_metadata is None
    filled = Output(preds=[1], baselines=[0], run_metadata={"lr": 1e-4}, best_ckpt="ckpt.pt")
    assert filled.preds == [1]
    assert filled.best_ckpt == "ckpt.pt"


@pytest.mark.unit
def test_batch_iterator_even_and_tail():
    it = BatchIterator(range(5), batch_size=2)
    assert list(it) == [[0, 1], [2, 3], [4]]
    dropped = BatchIterator(range(5), batch_size=2, drop_last=True)
    assert list(dropped) == [[0, 1], [2, 3]]
    with pytest.raises(ValueError):
        BatchIterator(range(3), batch_size=0)


@pytest.mark.unit
def test_reshape_like_and_flatten_batch():
    x = torch.randn(2, 3, 4)
    vec = x.reshape(-1)
    y = reshape_like(vec, x)
    assert y.shape == x.shape
    torch.testing.assert_close(y, x)
    flat = flatten_batch(x)
    assert flat.shape == (2, 12)
    with pytest.raises(ValueError):
        reshape_like(torch.zeros(3), x)
    torch.testing.assert_close(generic_reshape_like(vec, x), x)


@pytest.mark.unit
def test_function_module_binds_kwargs():
    mod = FunctionModule(lambda x, scale=1.0: x * scale, scale=2.0)
    out = mod(torch.ones(2, 2))
    torch.testing.assert_close(out, torch.full((2, 2), 2.0))


@pytest.mark.unit
def test_activation_config_defaults():
    cfg = ActivationConfig()
    assert cfg.steps == 1
    assert cfg.training_device == "cpu"
    assert cfg.data_loader_kwargs == {}


@pytest.mark.unit
def test_save_and_load_json(tmp_path):
    path = tmp_path / "meta.json"
    save_json({"a": 1, "nested": {"ok": True}}, path)
    loaded = load_json(path)
    assert loaded == {"a": 1, "nested": {"ok": True}}
