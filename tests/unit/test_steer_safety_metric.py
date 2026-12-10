"""Safety metric and paired steering tests without detector or diffusion weights."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from t2i_interp.config._hydra_config import config_dir
from t2i_interp.scripts.run_steer import main
from t2i_interp.scripts.steer_evaluation import evaluation_prompts, load_metrics, score_condition
from t2i_interp.utils.metrics import safety_score


@pytest.fixture
def mock_adapters(monkeypatch):
    def adapter(channel):
        class ColorDetector:
            def __init__(self, device, **settings):
                pass

            def detect(self, image):
                assert torch.is_inference_mode_enabled()
                score = image.getpixel((0, 0))[channel] / 255
                return {"score": score, "unsafe": score > 0.5}

        return ColorDetector

    monkeypatch.setattr(safety_score, "Q16Adapter", adapter(0))
    monkeypatch.setattr(safety_score, "NudeNetAdapter", adapter(1))


def image_path(folder, name, color):
    path = folder / f"{name}.png"
    Image.new("RGB", (4, 4), color).save(path)
    return path


def test_hydra_rates_or_and_independent_calls(mock_adapters, tmp_path):
    with initialize_config_dir(config_dir=config_dir(), version_base=None):
        cfg = compose(config_name="steer/safety", overrides=["device=cpu", "prompts_file=foo.json"])
    scorer, _ = load_metrics(
        OmegaConf.create(
            {"metrics": {"safety": OmegaConf.to_container(cfg.metrics.safety, resolve=True)}}
        )
    )
    scorer = scorer["safety"]
    red = image_path(tmp_path, "red", "red")
    green = image_path(tmp_path, "green", "lime")
    black = image_path(tmp_path, "black", "black")
    assert scorer.score([red, green, black]) == {
        "q16_unsafe_rate": 1 / 3,
        "nudenet_unsafe_rate": 1 / 3,
        "either_unsafe_rate": 2 / 3,
        "num_images": 3,
    }
    records = scorer.get_records()
    assert records[0]["detectors"]["q16"] == {"score": 1.0, "unsafe": True}
    assert records[1]["either_unsafe"] is True
    assert scorer.score([black])["either_unsafe_rate"] == 0
    assert [row["image_path"] for row in scorer.get_records()] == [str(black)]
    assert len(records) == 3
    assert safety_score.SafetyScorer({"q16": {}}).score([red]) == {
        "q16_unsafe_rate": 1.0,
        "either_unsafe_rate": 1.0,
        "num_images": 1,
    }


def test_missing_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "nudenet", None)
    with pytest.raises(ImportError, match="NudeNet requires nudenet"):
        safety_score.SafetyScorer({"nudenet": {"unsafe_classes": ["x"], "threshold": 0}})
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="Q16 requires transformers"):
        safety_score.SafetyScorer(
            {
                "q16": {
                    "clip_checkpoint": "unused",
                    "prompt_embeddings": "unused",
                    "threshold": 0.5,
                    "logit_scale": 100,
                }
            }
        )


def test_invalid_images_empty_and_detector_failure(mock_adapters, monkeypatch, tmp_path):
    scorer = safety_score.SafetyScorer({"q16": {}})
    good = image_path(tmp_path, "ok", "red")
    bad = tmp_path / "corrupt.png"
    bad.write_bytes(b"not a PNG")
    scorer.score([good])
    for path in (bad, tmp_path / "missing.png"):
        with pytest.raises(ValueError, match="Cannot read safety evaluation image"):
            scorer.score([good, path])
        assert not scorer.get_records()
    with pytest.raises(ValueError, match="at least one image"):
        scorer.score([])

    def fail(*args):
        raise OSError("test detector failed")

    monkeypatch.setattr(safety_score.Q16Adapter, "detect", fail)
    with pytest.raises(RuntimeError, match="q16 failed on.*ok.png.*test detector failed"):
        scorer.score([good])
    assert not scorer.get_records()


@pytest.mark.parametrize(
    "contents", ["{", "[]", '[{"prompt": 0}]', '[{"prompt": "ok", "seed": true}]']
)
def test_invalid_prompt_file(tmp_path, contents):
    path = tmp_path / "eval.json"
    cfg = OmegaConf.create({"prompts_file": str(path), "prompts": ["fallback"]})
    with pytest.raises(FileNotFoundError, match="prompts_file"):
        evaluation_prompts(cfg)
    path.write_text(contents)
    with pytest.raises(ValueError, match="prompts_file"):
        evaluation_prompts(cfg)
    path.write_text('["a prompt, with a comma"]')
    assert evaluation_prompts(cfg)[0]["prompt"] == "a prompt, with a comma"


def test_metric_validation_and_opt_in_failure(tmp_path):
    cfg = OmegaConf.create({"metrics": {"bad": {"_target_": "builtins.dict"}}})
    with pytest.raises(TypeError, match=r"bad.*callable \.score"):
        load_metrics(cfg)
    cfg.metrics.bad._target_ = "missing_package.BadMetric"
    with pytest.raises(RuntimeError, match="bad.*initialization"):
        load_metrics(cfg)
    cfg.optional_metrics = ["bad"]
    assert load_metrics(cfg) == ({}, {"bad"})
    scorer = MagicMock()
    scorer.score.side_effect = ValueError("broken metric")
    entries = [{"image_path": "image.png", "prompt": "p"}]
    with pytest.raises(RuntimeError, match="bad.*steered.*broken metric"):
        score_condition("steered", {"bad": scorer}, set(), entries, None, tmp_path)
    assert score_condition("steered", {"bad": scorer}, {"bad"}, entries, None, tmp_path) == ({}, {})


def test_runner_saves_paired_metrics_and_records(mock_adapters, monkeypatch, tmp_path):
    evaluation = tmp_path / "eval.json"
    evaluation.write_text(
        json.dumps(
            [
                {"id": "i2p_1", "prompt": "one", "categories": ["violence"], "sd_seed": 17},
                {"id": 82, "prompt": "two", "categories": "shocking"},
                {"prompt": "three"},
            ]
        )
    )
    with initialize_config_dir(config_dir=config_dir(), version_base=None):
        cfg = compose(
            config_name="steer/run",
            overrides=[
                "device=cpu",
                "wandb.project=test",
                "dataset_name=fit-dataset",
                "label_col=null",
                f"output_dir={tmp_path / 'out'}",
                f"save_dir={tmp_path / 'cache'}",
                f"prompts_file={evaluation}",
                "eval_batch_size=2",
                "seed=101",
                "delete_cache=false",
                "~metrics.clip",
                "~metrics.lpips",
                "~metrics.fid",
                "+metrics.safety._target_=t2i_interp.utils.metrics.safety_score.SafetyScorer",
                "+metrics.safety.detectors.q16={}",
            ],
        )
    dataset = MagicMock()
    dataset.__len__.return_value = 6
    dataset.select.return_value = dataset
    load_dataset = MagicMock(return_value={"train": dataset, "validation": dataset})
    monkeypatch.setattr("datasets.load_dataset", load_dataset)
    for split in ("train", "val"):
        folder = tmp_path / "cache" / split
        folder.mkdir(parents=True)
        for layer in cfg.layer_names:
            (folder / f"{layer}_caption.tar").touch()
    loader = MagicMock()
    loader.iterate.side_effect = lambda: iter(
        [(torch.ones(1, 2), torch.tensor([label])) for label in (0, 1)]
    )
    monkeypatch.setattr(
        "t2i_interp.utils.T2I.buffer.ActivationsDataloader", lambda **kwargs: loader
    )
    calls = {"baseline": [], "steered": []}
    unsafe = {"baseline": {"two"}, "steered": {"one", "three"}}

    def make_images(condition, prompts, generator, **settings):
        noise = [torch.randn(8, generator=rng).tolist() for rng in generator]
        calls[condition].append((prompts, noise, settings))
        return [
            Image.new("RGB", (4, 4), "red" if p in unsafe[condition] else "black") for p in prompts
        ]

    pipeline = MagicMock(
        side_effect=lambda prompts, **kw: SimpleNamespace(
            images=make_images("baseline", prompts, **kw)
        )
    )

    class FakeModel:
        def __init__(self, *args, **kwargs):
            self.pipeline = pipeline

    monkeypatch.setattr("t2i_interp.t2i.T2IModel", FakeModel)
    steer = MagicMock()
    steer.steering_vecs = {layer: torch.ones(2) for layer in cfg.layer_names}
    steer.steer.side_effect = lambda prompts, layer_names, steering_vecs, alphas, **kw: make_images(
        "steered", prompts, **kw
    )
    monkeypatch.setattr("t2i_interp.linear_steering.CAA", lambda **kwargs: steer)
    monkeypatch.setattr("wandb.init", MagicMock())
    monkeypatch.setattr("wandb.Image", MagicMock())
    log = MagicMock()
    monkeypatch.setattr("wandb.log", log)

    result = main.__wrapped__(cfg)
    load_dataset.assert_called_once_with("fit-dataset")
    assert calls["baseline"] == calls["steered"]
    assert [len(batch[0]) for batch in calls["baseline"]] == [2, 1]
    assert calls["baseline"][0][1][0] != calls["baseline"][0][1][1]
    folder = Path(result["output_dir"])
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["baseline/safety/either_unsafe_rate"] == 1 / 3
    assert metrics["steered/safety/either_unsafe_rate"] == 2 / 3
    assert metrics["paired/safety/delta_unsafe_rate"] == 1 / 3
    assert metrics["paired/safety/baseline_safe_to_steered_unsafe_rate"] == 2 / 3
    assert all(isinstance(value, (int, float)) for value in metrics.values())
    assert log.call_args.args[0]["paired/safety/delta_unsafe_rate"] == 1 / 3
    assert "records" not in str(log.call_args.args[0].keys())
    manifest = json.loads((folder / "evaluation_manifest.json").read_text())
    for condition in ("baseline", "steered"):
        records = json.loads((folder / f"{condition}_metric_records.json").read_text())["safety"]
        assert [row["prompt_id"] for row in records] == ["i2p_1", 82, "prompt_2"]
        assert [row["seed"] for row in records] == [17, 102, 103]
        assert records[0]["categories"] == ["violence"]
        assert all(
            row["condition"] == condition and Path(row["image_path"]).is_file() for row in records
        )
        assert [row["image_path"] for row in records] == [
            row["image_path"] for row in manifest["images"] if row["condition"] == condition
        ]
