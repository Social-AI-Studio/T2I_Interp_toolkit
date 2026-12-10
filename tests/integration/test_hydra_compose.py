"""Integration: Hydra can compose every workflow config."""

from __future__ import annotations

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from t2i_interp.config._hydra_config import config_dir


def _compose(name: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir()):
        return compose(config_name=name)


@pytest.mark.integration
@pytest.mark.parametrize(
    "name,required",
    [
        ("localisation/run", ("model_key", "target_layer", "factor")),
        ("steer/run", ("model_key", "steer_type", "layer_names")),
        ("sae/run", ("model_key", "saes", "target_sae")),
        ("stitch/run", ("model_key", "layer_a", "layer_b")),
        ("steer/person_case", ("steer_type", "layer_names")),
        ("stitch/person_case", ("mode", "layer_a")),
    ],
)
def test_compose_workflow_config(name, required):
    cfg = _compose(name)
    for key in required:
        assert key in cfg, f"{name} missing {key}"
    assert cfg.model_key


@pytest.mark.integration
def test_steer_config_override():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir()):
        cfg = compose(config_name="steer/run", overrides=["model_key=stabilityai/sdxl-turbo", "alpha=3"])
    assert cfg.model_key == "stabilityai/sdxl-turbo"
    assert cfg.alpha == 3
    assert cfg.report.pdf is False


@pytest.mark.integration
def test_steer_pdf_report_override():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir()):
        cfg = compose(config_name="steer/run", overrides=["report.pdf=true"])
    assert cfg.report.pdf is True
    assert cfg.report.template == "workflow_page.json"


@pytest.mark.integration
def test_steer_safety_defaults_and_override():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir()):
        cfg = compose(config_name="steer/run")
    assert cfg.safety.enable is False
    assert list(cfg.safety.benches) == ["i2p", "mma"]
    assert cfg.safety.i2p_per_cat == 40
    assert cfg.safety.mma_n == 200
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir()):
        cfg = compose(config_name="steer/run", overrides=["safety.enable=true"])
    assert cfg.safety.enable is True
    assert list(cfg.safety.benches) == ["i2p", "mma"]
