"""Unit tests for ModuleAccessor and ModelWrapper."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from t2i_interp.accessors.accessor import IOType, ModelWrapper, ModuleAccessor
from t2i_interp.config._hydra_config import resolve_accessor_config


class DummyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)
        self.heads = 4

    def forward(self, x):
        return self.linear(x)


@pytest.mark.unit
def test_module_accessor_creation():
    module = DummyModule()
    acc = ModuleAccessor(module, attr_name="linear_out", io_type=IOType.OUTPUT)
    assert acc.module is module
    assert acc.attr_name == "linear_out"
    assert acc.io_type is IOType.OUTPUT
    assert acc.heads == 4
    assert "linear_out" in repr(acc)


@pytest.mark.unit
@pytest.mark.parametrize("io_type", [IOType.INPUT, IOType.OUTPUT])
def test_module_accessor_io_types(io_type):
    acc = ModuleAccessor(DummyModule(), "site", io_type)
    assert acc.io_type is io_type
    assert acc.io_type.value in {"input", "output"}


@pytest.mark.unit
def test_resolve_accessor_config_bundled_and_missing(tmp_path):
    sd = resolve_accessor_config("modules_to_pick.yaml")
    flux = resolve_accessor_config("modules_to_pick_flux.yaml")
    assert sd.endswith("modules_to_pick.yaml")
    assert flux.endswith("modules_to_pick_flux.yaml")
    custom = tmp_path / "custom.yaml"
    custom.write_text("patterns:\n  - foo\n")
    assert resolve_accessor_config(str(custom)) == str(custom.resolve())
    with pytest.raises(FileNotFoundError):
        resolve_accessor_config("does_not_exist.yaml")


@pytest.mark.unit
def test_model_wrapper_builds_accessors_from_config():
    unet = nn.Sequential()
    unet.add_module("down_blocks", nn.Linear(4, 4))
    wrapper = ModelWrapper(unet, config_path=resolve_accessor_config("modules_to_pick.yaml"))
    assert any("down_blocks" in name for name in wrapper.accessors)
    out_keys = [k for k in wrapper.accessors if k.endswith("_out")]
    in_keys = [k for k in wrapper.accessors if k.endswith("_in")]
    assert out_keys and in_keys
    sample = wrapper.accessors[out_keys[0]]
    assert isinstance(sample, ModuleAccessor)
    assert sample.io_type is IOType.OUTPUT


@pytest.mark.unit
def test_model_wrapper_builds_flux_accessors_from_config():
    transformer = nn.Sequential()
    transformer.add_module("transformer_blocks", nn.Linear(4, 4))
    attn = nn.Linear(4, 4)
    attn.heads = 24
    transformer.add_module("single_transformer_blocks", attn)
    wrapper = ModelWrapper(
        transformer, config_path=resolve_accessor_config("modules_to_pick_flux.yaml")
    )
    assert any("transformer_blocks" in name for name in wrapper.accessors)
    assert any("single_transformer_blocks" in name for name in wrapper.accessors)
    unet_wrapper = ModelWrapper(
        transformer, config_path=resolve_accessor_config("modules_to_pick.yaml")
    )
    assert unet_wrapper.accessors == {}


@pytest.mark.unit
def test_model_wrapper_missing_config_is_empty(tmp_path):
    wrapper = ModelWrapper(nn.Linear(2, 2), config_path=str(tmp_path / "missing.yaml"))
    assert wrapper.accessors == {}
