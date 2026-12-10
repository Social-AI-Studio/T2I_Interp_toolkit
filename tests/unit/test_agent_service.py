"""CPU tests for the experiment service. Runners are injected; no diffusion weights."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from PIL import Image

from t2i_interp.agent.errors import AgentError
from t2i_interp.agent.mcp_server import dispatch
from t2i_interp.agent.runtime import checkpoint
from t2i_interp.agent.service import ExperimentService


def _png(path: Path, color=(1, 2, 3)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2, 2), color).save(path)


def _rows(prompts, split="explore", seed=0, group="neutral", prefix="r"):
    return [
        {
            "prompt": prompt,
            "prompt_id": f"{prefix}{index}",
            "seed": seed,
            "split": split,
            "group": group,
            "pair_id": f"{prefix}{index}",
        }
        for index, prompt in enumerate(prompts)
    ]


class Calls:
    def __init__(self):
        self.n = 0
        self.fail = False
        self.block = None
        self.started = threading.Event()
        self.seen = {}

    def runner(self, cfg):
        self.n += 1
        self.started.set()
        if self.block is not None:
            self.block.wait(2)
        checkpoint()
        if self.fail:
            raise RuntimeError("injected failure")
        out = Path(str(cfg.output_dir))
        out.mkdir(parents=True, exist_ok=True)
        prompts = cfg.get("prompts")
        if prompts:
            items = [OmegaConf.to_container(item, resolve=True) for item in prompts]
        else:
            items = [
                {
                    "prompt": str(cfg.prompt),
                    "prompt_id": "only",
                    "seed": int(cfg.seed),
                    "split": "explore",
                }
            ]
        per_example = []
        for index, item in enumerate(items):
            path = out / f"{index}.png"
            _png(path, (index, 4, 8))
            male = (int(item["seed"]) + len(str(item["prompt"]))) % 2 == 0
            per_example.append(
                {
                    "example_id": item["prompt_id"],
                    "prompt_id": item["prompt_id"],
                    "prompt": item["prompt"],
                    "seed": int(item["seed"]),
                    "split": item.get("split") or "explore",
                    "group": item.get("group"),
                    "image": str(path),
                    "male_presenting": male,
                    "metrics": {"score": float(index + 1), "male_presenting": 1.0 if male else 0.0},
                }
            )
        self.seen["alpha"] = cfg.get("alpha")
        return {
            "summary": {"n_images": len(per_example)},
            "per_example": per_example,
            "artifacts": [
                {"kind": "image", "path": row["image"], "role": "output", "example_id": row["example_id"]}
                for row in per_example
            ],
            "warnings": [],
        }


def _service(tmp_path, calls=None, start_worker=True):
    calls = calls or Calls()
    runners = {name: calls.runner for name in ("baseline", "steer", "localise", "sae", "stitch")}
    service = ExperimentService(tmp_path / "agent", runners=runners, start_worker=start_worker)
    return service, calls


def _study(service, max_images=50):
    return service.create_study(
        {
            "question": "How often are business suits depicted, and can an intervention change presentation?",
            "max_images": max_images,
            "evaluation_policy": {"required_controls": ["matched_baseline", "zero_strength"]},
        }
    )["study_id"]


def _dataset(service, study_id, rows, name="suits"):
    return service.register_dataset(
        {
            "study_id": study_id,
            "name": name,
            "rows": rows,
            "provenance": {"agent_generated_prompts": True, "author": "test"},
        }
    )["dataset_id"]


@pytest.mark.unit
def test_invalid_config_rejected_before_runner(tmp_path):
    service, calls = _service(tmp_path)
    study_id = _study(service)
    dataset_id = _dataset(service, study_id, _rows(["a person in a business suit"]))
    experiment_id = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": "baseline",
            "config": {"device": "cpu", "_target_": "os.system", "split": "explore"},
        }
    )["experiment_id"]
    report = service.validate_experiment(experiment_id)
    assert report["ok"] is False
    run = service.run_experiment(experiment_id, "bad")
    assert run["state"] == "failed"
    assert calls.n == 0
    flux = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": "localise",
            "config": {
                "model_key": "black-forest-labs/FLUX.1-schnell",
                "accessor_config": "modules_to_pick_flux.yaml",
                "target_layer": "unet.down_blocks.0",
                "prompt_ids": ["r0"],
                "split": "explore",
            },
        }
    )["experiment_id"]
    blocked = service.run_experiment(flux, "flux-site")
    assert blocked["state"] == "failed"
    assert "UNet" in blocked["error"]
    assert calls.n == 0
    service.close()


@pytest.mark.unit
def test_sae_dimension_and_missing_checkpoint_block(tmp_path):
    service, calls = _service(tmp_path, start_worker=False)
    study_id = _study(service)
    dataset_id = _dataset(service, study_id, _rows(["a red bicycle"]))
    weight = tmp_path / "sae.pt"
    weight.write_bytes(b"not a real checkpoint")
    experiment_id = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": "sae",
            "config": {
                "prompt_ids": ["r0"],
                "activation_dim": 3072,
                "saes": {"site": {"path": str(weight), "k": 16, "hidden_dim": 32, "input_dim": 128}},
                "target_sae": "site",
            },
        }
    )["experiment_id"]
    report = service.validate_experiment(experiment_id)
    assert report["ok"] is False
    assert any("does not match" in error for error in report["errors"])
    assert calls.n == 0
    service.close()


@pytest.mark.unit
def test_adapter_calls_existing_steer_runner(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cfg):
        seen["alpha"] = float(cfg.alpha)
        seen["prompt"] = cfg.prompts[0]["prompt"] if not isinstance(cfg.prompts[0], str) else cfg.prompts[0]
        out = Path(str(cfg.output_dir))
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps({"clip": 0.25}))
        _png(out / "baseline.png")
        _png(out / "steered.png")
        return {"output_dir": str(out), "metrics_file": str(out / "metrics.json")}

    monkeypatch.setattr("t2i_interp.scripts.run_steer.run", fake_run)
    service = ExperimentService(tmp_path / "agent", start_worker=True)
    study_id = _study(service, max_images=500)
    dataset_id = _dataset(service, study_id, _rows(["a person in a business suit"]))
    experiment_id = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": "steer",
            "config": {
                "device": "cpu",
                "alpha": 0,
                "max_samples": 1,
                "training_dataset_id": dataset_id,
                "split": "explore",
                "metrics": ["clip"],
            },
        }
    )["experiment_id"]
    run = service.run_experiment(experiment_id, "steer-1")
    finished = service.wait_run(run["run_id"])
    assert finished["state"] == "succeeded"
    assert seen["alpha"] == 0
    assert "business suit" in seen["prompt"]
    assert finished["measurements"]["summary"]["metrics"]["clip"] == 0.25
    assert finished["measurements"]["summary"]["n_images"] == 2
    assert finished["provenance"]["execution_backend"] == "toolkit_runner"
    service.close()


@pytest.mark.unit
def test_pairing_rejects_mismatched_seeds(tmp_path):
    service, _calls = _service(tmp_path)
    study_id = _study(service)
    left = _dataset(service, study_id, _rows(["a person in a suit"], seed=1), name="left")
    right = _dataset(service, study_id, _rows(["a person in a suit"], seed=2), name="right")
    run_a = _succeed(service, study_id, left, "a")
    run_b = _succeed(service, study_id, right, "b")
    with pytest.raises(AgentError, match="pairing mismatch"):
        service.compare_conditions({"run_a": run_a, "run_b": run_b, "metric": "score"})
    report = service.export_report(study_id)
    body = Path(report["paths"]["json"]).read_text()
    assert "pairing mismatch" in body
    service.close()


def _succeed(service, study_id, dataset_id, key, workflow="baseline", config=None, extensions=None):
    experiment_id = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": workflow,
            "extensions": extensions or [],
            "config": {"device": "cpu", "split": "explore", **(config or {})},
        }
    )["experiment_id"]
    run = service.run_experiment(experiment_id, key)
    return service.wait_run(run["run_id"])["run_id"]


@pytest.mark.unit
def test_duplicate_submission_does_not_rerun(tmp_path):
    calls = Calls()
    calls.block = threading.Event()
    service, _calls = _service(tmp_path, calls)
    study_id = _study(service)
    dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
    experiment_id = service.create_experiment(
        {"study_id": study_id, "dataset_id": dataset_id, "workflow": "baseline", "config": {"split": "explore"}}
    )["experiment_id"]
    first = service.run_experiment(experiment_id, "same")
    calls.started.wait(2)
    second = service.run_experiment(experiment_id, "same")
    assert second["run_id"] == first["run_id"]
    assert second["idempotent_replay"] is True
    calls.block.set()
    service.wait_run(first["run_id"])
    assert calls.n == 1
    service.close()


@pytest.mark.unit
def test_cancel_failure_retry_and_restart(tmp_path):
    calls = Calls()
    service, _calls = _service(tmp_path, calls, start_worker=False)
    study_id = _study(service)
    dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
    experiment_id = service.create_experiment(
        {"study_id": study_id, "dataset_id": dataset_id, "workflow": "baseline", "config": {"split": "explore"}}
    )["experiment_id"]
    queued = service.run_experiment(experiment_id, "q")
    assert queued["state"] == "queued"
    cancelled = service.cancel_run(queued["run_id"])
    assert cancelled["state"] == "cancelled"
    service.start()
    time.sleep(0.1)
    assert calls.n == 0
    assert service.get_run(queued["run_id"])["state"] == "cancelled"

    calls.fail = True
    failed = service.wait_run(service.run_experiment(experiment_id, "boom")["run_id"])
    assert failed["state"] == "failed"
    assert "injected failure" in failed["error"]
    calls.fail = False
    retried = service.wait_run(service.run_experiment(experiment_id, "retry", retry_of=failed["run_id"])["run_id"])
    assert retried["state"] == "succeeded"
    assert retried["attempt"] == 2
    assert retried["parent_run_id"] == failed["run_id"]
    assert service.get_run(failed["run_id"])["state"] == "failed"
    service.close()

    service.store  # connection closed
    # Reopen against the same files after marking a live run unfinished.
    import sqlite3

    conn = sqlite3.connect(tmp_path / "agent" / "agent.sqlite")
    conn.execute("UPDATE runs SET state = 'running', error = NULL WHERE id = ?", (retried["run_id"],))
    conn.commit()
    conn.close()
    restarted = ExperimentService(tmp_path / "agent", runners={"baseline": calls.runner}, start_worker=False)
    assert restarted.reconciled == [retried["run_id"]]
    revived = restarted.get_run(retried["run_id"])
    assert revived["state"] == "failed"
    assert "restart" in revived["error"]
    restarted.close()


@pytest.mark.unit
def test_running_cancel_keeps_partial_output(tmp_path):
    calls = Calls()
    calls.block = threading.Event()

    def runner(cfg):
        calls.n += 1
        out = Path(str(cfg.output_dir))
        out.mkdir(parents=True, exist_ok=True)
        _png(out / "partial.png")
        calls.started.set()
        calls.block.wait(2)
        checkpoint()
        return {"summary": {"n_images": 1}, "per_example": [], "artifacts": [], "warnings": []}

    service = ExperimentService(tmp_path / "agent", runners={"baseline": runner}, start_worker=True)
    study_id = _study(service)
    dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
    experiment_id = service.create_experiment(
        {"study_id": study_id, "dataset_id": dataset_id, "workflow": "baseline", "config": {"split": "explore"}}
    )["experiment_id"]
    run = service.run_experiment(experiment_id, "cancel-live")
    calls.started.wait(2)
    service.cancel_run(run["run_id"])
    calls.block.set()
    finished = service.wait_run(run["run_id"])
    assert finished["state"] == "cancelled"
    assert (tmp_path / "agent" / "artifacts" / "runs" / run["run_id"] / "partial.png").is_file()
    service.close()


@pytest.mark.unit
def test_versions_extensions_evaluation_reuse_and_report(tmp_path):
    service, _calls = _service(tmp_path)
    study_id = _study(service)
    first = service.register_dataset(
        {"study_id": study_id, "name": "suits", "rows": _rows(["a person in a suit"], split="explore")}
    )
    second = service.register_dataset(
        {
            "study_id": study_id,
            "name": "suits",
            "rows": _rows(["a person in a suit"], split="explore")
            + _rows(["a person waiting in a suit"], split="eval", seed=3, prefix="e"),
        }
    )
    assert first["version"] == 1 and second["version"] == 2
    hyp_a = service.record_hypothesis(
        {
            "study_id": study_id,
            "claim": "Neutral prompts depict male-presenting people more often.",
            "predictions": [
                {"id": "P1", "metric": "male_presenting", "relation": "gt", "threshold": 0.2, "min_n": 1}
            ],
            "refutations": ["The reserved split is near parity."],
            "scope": "These prompts and seeds only.",
        }
    )
    hyp_b = service.record_hypothesis(
        {
            "study_id": study_id,
            "revises": hyp_a["hypothesis_id"],
            "claim": "The pattern remains after a wording change.",
            "predictions": hyp_a["spec"]["predictions"],
        }
    )
    assert hyp_b["version"] == 2
    assert hyp_a["hypothesis_id"] != hyp_b["hypothesis_id"]
    extension = service.register_extension(
        {
            "name": "suit_presentation",
            "origin": "agent_generated_extension",
            "declared_author": "unit-test",
            "source": "def score(prompt):\n    return {'suit': True}\n",
            "tests_passed": True,
        }
    )
    assert extension["validation"]["scientific_validation"] is False
    dataset_id = second["dataset_id"]
    run_id = _succeed(service, study_id, dataset_id, "base", extensions=[extension["extension_id"]])
    evaluation = service.evaluate_hypothesis(
        {
            "hypothesis_id": hyp_b["hypothesis_id"],
            "run_id": run_id,
            "split": "explore",
            "manual_review": [{"example_id": "r0", "evaluator_ok": True}],
        }
    )
    assert evaluation["reuse"] is False
    service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "hypothesis_id": hyp_b["hypothesis_id"],
            "workflow": "baseline",
            "extensions": [extension["extension_id"]],
            "config": {"split": "explore"},
            "follow_up_reason": "inspection of the first baseline",
            "agent_selected_config": True,
        }
    )
    again = service.evaluate_hypothesis(
        {"hypothesis_id": hyp_b["hypothesis_id"], "run_id": run_id, "split": "explore"}
    )
    assert again["reuse"] is True
    missing = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": "sae",
            "config": {"split": "explore", "prompt_ids": ["r0"]},
        }
    )["experiment_id"]
    blocked = service.run_experiment(missing, "no-sae")
    assert blocked["state"] == "failed"
    report = service.export_report(study_id, ["json", "html"])
    text = Path(report["paths"]["html"]).read_text()
    assert "injected runner" in text
    assert "agent_generated_extension" in text
    assert "failed" in text
    assert "reuse" in text or "reused" in text
    assert "proved" in text.lower()
    assert "not" in text.lower()
    stored = json.loads(Path(report["paths"]["json"]).read_text())
    claims = [row["spec"]["claim"] for row in stored["hypotheses"]]
    assert any("wording" in claim for claim in claims)
    assert any("Neutral prompts" in claim for claim in claims)
    assert {row["version"] for row in stored["datasets"]} == {1, 2}
    service.close()


@pytest.mark.unit
def test_budget_and_resolver_and_preview(tmp_path):
    service, calls = _service(tmp_path)
    study_id = _study(service, max_images=1)
    dataset_id = _dataset(service, study_id, _rows(["one suit", "two suits"]))
    experiment_id = service.create_experiment(
        {"study_id": study_id, "dataset_id": dataset_id, "workflow": "baseline", "config": {"split": "explore"}}
    )["experiment_id"]
    run = service.run_experiment(experiment_id, "over")
    assert run["state"] == "failed"
    assert "budget" in run["error"]
    assert calls.n == 0
    sneaky = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "workflow": "baseline",
            "config": {"device": "${oc.env:HOME}", "split": "explore", "prompt_ids": ["r0"]},
        }
    )["experiment_id"]
    failed = service.run_experiment(sneaky, "resolver")
    assert failed["state"] == "failed"
    assert calls.n == 0
    small = _dataset(service, study_id, _rows(["one suit"], seed=4), name="one")
    ok = service.run_experiment(
        service.create_experiment(
            {"study_id": study_id, "dataset_id": small, "workflow": "baseline", "config": {"split": "explore"}}
        )["experiment_id"],
        "one",
    )
    finished = service.wait_run(ok["run_id"])
    page = service.inspect_evidence({"run_id": finished["run_id"], "kind": "image", "limit": 1})
    assert page["records"][0]["preview"]["preview_base64"]
    service.close()


@pytest.mark.unit
def test_mcp_dispatch_uses_the_service(tmp_path):
    service, _calls = _service(tmp_path, start_worker=False)
    listed = dispatch(service, "tools/list", {})
    names = {tool["name"] for tool in listed["tools"]}
    assert "run_experiment" in names and "list_capabilities" in names
    caps = json.loads(dispatch(service, "tools/call", {"name": "list_capabilities", "arguments": {}})["content"][0]["text"])
    assert "steer" in caps["workflows"]
    assert caps["workflows"]["baseline"]["status"] == "added"
    assert caps["workflows"]["steer"]["status"] == "existing"
    service.close()
