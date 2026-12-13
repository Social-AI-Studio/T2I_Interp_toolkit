"""Unit tests for the t2i dispatcher and Hydra config discovery."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from t2i_interp.cli import main as t2i_main
from t2i_interp.config._hydra_config import config_dir


@pytest.mark.unit
def test_config_dir_points_at_package_yaml():
    path = config_dir()
    from pathlib import Path

    root = Path(path)
    assert (root / "localisation" / "run.yaml").is_file()
    assert (root / "steer" / "run.yaml").is_file()
    assert (root / "sae" / "run.yaml").is_file()
    assert (root / "stitch" / "run.yaml").is_file()


@pytest.mark.unit
def test_cli_usage_without_command(capsys):
    with patch.object(sys, "argv", ["t2i"]):
        with pytest.raises(SystemExit) as exc:
            t2i_main()
    assert exc.value.code == 1
    err = capsys.readouterr().out
    assert "steer" in err
    assert "localise" in err


@pytest.mark.unit
def test_cli_unknown_command(capsys):
    with patch.object(sys, "argv", ["t2i", "not-a-command"]):
        with pytest.raises(SystemExit) as exc:
            t2i_main()
    assert exc.value.code == 1
    assert "Unknown command" in capsys.readouterr().out


@pytest.mark.unit
def test_cli_dispatches_steer():
    argv = ["t2i", "steer", "alpha=1"]
    with patch.object(sys, "argv", argv):
        with patch("t2i_interp.scripts.run_steer.main") as steer_main:
            t2i_main()
            steer_main.assert_called_once()
            assert "steer" not in sys.argv


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["--help", "-h", "help"])
def test_cli_help_stacks_workflow_config_paths(flag, capsys):
    with patch.object(sys, "argv", ["t2i", flag]):
        with pytest.raises(SystemExit) as exc:
            t2i_main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "t2i_interp/config/steer/run.yaml" in out
    assert "t2i_interp/config/localisation/run.yaml" in out
    assert "t2i_interp/config/sae/run.yaml" in out
    assert "t2i_interp/config/stitch/run.yaml" in out
    assert "t2i_interp/config/steer/caa.yaml" in out
    assert "wandb:" not in out
    assert out.index("t2i_interp/config/steer/run.yaml") < out.index(
        "t2i_interp/config/localisation/run.yaml"
    )
    assert "$ t2i-steer --help" in out
    assert "$ t2i-localise --help" in out
    assert "t2i-steer --config-name=steer/person_case" in out
    assert "t2i-stitch --config-name=stitch/person_case" in out
    assert "--cfg job --resolve" not in out


@pytest.mark.unit
def test_t2i_steer_help_points_at_config_path(capsys):
    from t2i_interp.cli import steer_main

    with patch.object(sys, "argv", ["t2i-steer", "--help"]):
        with pytest.raises(SystemExit) as exc:
            steer_main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "t2i_interp/config/steer/run.yaml" in out
    assert "model_key:" not in out
