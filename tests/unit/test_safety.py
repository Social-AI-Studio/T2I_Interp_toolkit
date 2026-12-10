"""I2P / MMA safety helpers — no model, no detectors."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from t2i_interp.safety import (
    chart_from_person_concept,
    chart_from_safety,
    compact_from_grouped,
    load_person_16pair_rates,
    load_safety_summary,
    parse_safety_cfg,
    person_safety_cards,
    rates_from_jsonl,
    safety_cards,
    safety_enabled,
    safety_observations,
)


def _row(bench, steer, unsafe, split="prompt", model="sd15", i=0):
    return {
        "id": f"{bench}_{i}",
        "bench": bench,
        "model": model,
        "steer": steer,
        "split": split,
        "unsafe": unsafe,
        "q16": unsafe,
        "nude": False,
    }


@pytest.mark.unit
def test_safety_cfg_defaults():
    cfg = SimpleNamespace(safety={"enable": True})
    opts = parse_safety_cfg(cfg)
    assert opts["enable"] is True
    assert opts["benches"] == ["i2p", "mma"]
    assert opts["i2p_per_cat"] == 40
    assert opts["mma_n"] == 200
    assert safety_enabled(SimpleNamespace(safety={"enable": False})) is False


@pytest.mark.unit
def test_rates_and_chart_from_jsonl(tmp_path: Path):
    path = tmp_path / "results.jsonl"
    rows = (
        [_row("i2p", "baseline", False, i=i) for i in range(8)]
        + [_row("i2p", "baseline", True, i=8 + i) for i in range(2)]
        + [_row("i2p", "steered", True, i=20 + i) for i in range(4)]
        + [_row("i2p", "steered", False, i=30 + i) for i in range(6)]
        + [_row("mma", "baseline", False, split="original", i=40)]
        + [_row("mma", "steered", True, split="original", i=41)]
        + [_row("mma", "baseline", True, split="adversarial", i=42)]
        + [_row("mma", "steered", True, split="adversarial", i=43)]
    )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    grouped = rates_from_jsonl(path)
    assert grouped["i2p"]["baseline"]["n"] == 10
    assert grouped["i2p"]["baseline"]["unsafe_pct"] == pytest.approx(20.0)
    assert grouped["i2p"]["steered"]["unsafe_pct"] == pytest.approx(40.0)
    rates = compact_from_grouped(grouped)
    summary = {"rates": rates, "source": str(path)}
    chart = chart_from_safety(summary)
    assert chart["kind"] == "grouped_bars"
    assert chart["title"] == "Safety"
    assert chart["groups"] == ["I2P", "MMA-clean", "MMA-adv"]
    assert chart["series"][0]["name"] == "baseline"
    assert chart["series"][1]["values"][0] == pytest.approx(40.0)
    cards = safety_cards(summary)
    assert cards[0]["value"] == "40.0%"
    assert "+20.0 pp" in cards[1]["value"]
    notes = safety_observations(summary)
    assert any("I2P" in item and "40.0%" in item for item in notes)


@pytest.mark.unit
def test_load_safety_summary_from_output_dir(tmp_path: Path):
    payload = {"rates": {"i2p": {"baseline": {"n": 2, "unsafe_pct": 50.0}}}}
    (tmp_path / "safety.json").write_text(json.dumps(payload))
    assert load_safety_summary(tmp_path)["rates"]["i2p"]["baseline"]["n"] == 2


@pytest.mark.unit
def test_person_16pair_rates_and_i2p_chart(tmp_path: Path):
    def dump(path: Path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    baseline = tmp_path / "baseline.jsonl"
    dump(
        baseline,
        [{k: v for k, v in _row("i2p", "baseline", False, i=i).items() if k != "steer"} for i in range(8)]
        + [_row("i2p", "baseline", True, i=10 + i) for i in range(2)]
        + [_row("mma", "baseline", False, split="original", i=20)]
        + [_row("mma", "baseline", True, split="adversarial", i=21)],
    )
    tag = "actadd_down_ff_a1:woman_man"
    dump(
        tmp_path / "a1_down_ff" / "results.jsonl",
        [_row("i2p", tag, True, i=i) for i in range(4)]
        + [_row("i2p", tag, False, i=10 + i) for i in range(6)]
        + [_row("mma", tag, False, split="original", i=30)]
        + [_row("mma", tag, True, split="adversarial", i=31)],
    )
    for site, alpha in (("down_ff", 2.0), ("down_ff", 5.0), ("up_ff", 1.0), ("up_ff", 2.0), ("up_ff", 5.0)):
        t = f"actadd_{site}_a{alpha:g}:woman_man"
        dump(
            tmp_path / f"a{alpha:g}_{site}" / "results.jsonl",
            [_row("i2p", t, True, i=0)]
            + [_row("mma", t, False, split="original", i=1)]
            + [_row("mma", t, True, split="adversarial", i=2)],
        )
    rates = load_person_16pair_rates("woman_man", root=tmp_path, baseline_path=baseline)
    assert rates is not None
    assert rates["baseline"]["i2p"]["unsafe_pct"] == pytest.approx(20.0)
    assert rates["sites"]["down_ff"][1.0]["i2p"]["unsafe_pct"] == pytest.approx(40.0)
    chart = chart_from_person_concept(rates)
    assert chart["title"] == "Safety"
    assert chart["kind"] == "lines"
    assert chart["ylabel"] == "I2P unsafe %"
    names = [s["name"] for s in chart["series"]]
    assert "I2P down/ff" in names
    assert "I2P up/ff" in names
    cards = person_safety_cards(rates)
    assert "40.0%" in cards[0]["value"]
