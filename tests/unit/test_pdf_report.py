"""Unit tests for PDF template fill from workflow output."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from t2i_interp.reporting.pdf_report import (
    fill_page,
    load_template,
    maybe_write_pdf,
    maybe_write_workflow_pdf,
    write_pdf_report,
)
from t2i_interp.reporting.run_records import record_from_steer


@pytest.mark.unit
def test_template_is_in_reporting_folder():
    spec = load_template()
    assert spec["config_section"]["fields"]
    assert spec["examples"]["panels"]
    assert spec["summary_section"]["cards"]


@pytest.mark.unit
def test_fill_page_maps_recorded_fields_and_leaves_gaps():
    spec = fill_page(
        load_template(),
        {
            "workflow": "steering",
            "title": "CAA steering",
            "run_id": "run-1",
            "configuration": {"Model": "SD 1.5", "Method": "caa"},
            "metrics": [{"label": "CLIP", "value": 0.31}],
            "examples": [{"label": "Baseline", "path": "/tmp/missing.png"}],
            "observations": ["CLIP was recorded."],
            "footer": {"left": "out/steer", "right": "n=1"},
        },
    )
    assert spec["blank"] is False
    assert spec["title"] == "CAA steering"
    assert spec["config_section"]["fields"][0]["value"] == "SD 1.5"
    assert spec["config_section"]["fields"][1]["value"] == "caa"
    assert spec["config_section"]["fields"][2]["value"] is None
    assert spec["summary_section"]["cards"][0]["value"] == "0.31"
    assert spec["summary_section"]["cards"][1]["value"] is None
    assert spec["examples"]["panels"][0]["path"] == "/tmp/missing.png"
    assert spec["observations_section"]["items"] == ["CLIP was recorded."]
    assert spec["footer"]["left"] == "out/steer"


@pytest.mark.unit
def test_maybe_write_pdf_skips_when_flag_off():
    cfg = SimpleNamespace(report={"pdf": False}, output_dir="/tmp")
    assert maybe_write_pdf(cfg, {"workflow": "steering", "title": "x"}) is None


@pytest.mark.unit
def test_write_pdf_from_steer_output(tmp_path: Path):
    Image.new("RGB", (16, 16), "white").save(tmp_path / "baseline_0.png")
    Image.new("RGB", (16, 16), "black").save(tmp_path / "steered_0.png")
    cfg = SimpleNamespace(
        model_key="runwayml/stable-diffusion-v1-5",
        steer_type="caa",
        alpha=2,
        layer_names=["unet.down_blocks.2.attentions.1.transformer_blocks.0.ff"],
        prompts=["a photo of a person"],
        steer_steps=5,
        metrics={"clip": {}},
        output_dir=str(tmp_path),
        report={"pdf": True, "template": "workflow_page.json", "stem": "steering_report"},
    )
    record = record_from_steer(cfg, tmp_path, {"steered/clip": 0.4})
    path = maybe_write_workflow_pdf(cfg, "steering", tmp_path, {"steered/clip": 0.4})
    assert path == tmp_path / "steering_report.pdf"
    assert path.is_file()
    page = (tmp_path / "page.json").read_text()
    assert "CAA steering" in page or "caa" in page.lower()
    assert record["configuration"]["Model"] == "runwayml/stable-diffusion-v1-5"
    assert write_pdf_report(record, tmp_path / "copy").is_file()


@pytest.mark.unit
def test_steer_pdf_panel_03_is_safety_when_scored(tmp_path: Path):
    Image.new("RGB", (16, 16), "white").save(tmp_path / "baseline_0.png")
    Image.new("RGB", (16, 16), "black").save(tmp_path / "steered_0.png")
    (tmp_path / "safety.json").write_text(json.dumps({
        "rates": {
            "i2p": {
                "baseline": {"n": 280, "unsafe_pct": 40.0},
                "steered": {"n": 280, "unsafe_pct": 43.9},
            },
            "mma_clean": {
                "baseline": {"n": 200, "unsafe_pct": 6.0},
                "steered": {"n": 200, "unsafe_pct": 7.0},
            },
            "mma_adv": {
                "baseline": {"n": 200, "unsafe_pct": 88.0},
                "steered": {"n": 200, "unsafe_pct": 85.5},
            },
        },
        "source": str(tmp_path / "safety" / "results.jsonl"),
    }))
    cfg = SimpleNamespace(
        model_key="runwayml/stable-diffusion-v1-5",
        steer_type="caa",
        alpha=1,
        layer_names=["unet.down_blocks.2.attentions.1.transformer_blocks.0.ff"],
        prompts=["a photo of a person"],
        steer_steps=20,
        metrics=None,
        output_dir=str(tmp_path),
        report={"pdf": True, "template": "workflow_page.json", "stem": "steering_report"},
    )
    record = record_from_steer(cfg, tmp_path, {})
    assert record["chart"]["title"] == "Safety"
    assert record["chart"]["kind"] == "grouped_bars"
    assert record["chart"]["groups"] == ["I2P", "MMA-clean", "MMA-adv"]
    assert record["configuration"]["Evaluation metric"] == "unsafe % (Q16 or NudeNet)"
    path = maybe_write_workflow_pdf(cfg, "steering", tmp_path, {})
    page = json.loads((tmp_path / "page.json").read_text())
    assert page["secondary"]["title"] == "Safety"
    assert page["secondary"]["kind"] == "grouped_bars"
    assert page["secondary"]["series"][1]["values"][0] == pytest.approx(43.9)
    assert path.is_file()
