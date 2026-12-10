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
