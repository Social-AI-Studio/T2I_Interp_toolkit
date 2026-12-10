"""Interaction log, completeness, and reports. CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from t2i_interp.agent.errors import AgentError
from t2i_interp.agent.interaction import RENDERER_VERSION, bind_interaction, reset_interaction
from t2i_interp.agent.mcp_server import dispatch
from t2i_interp.agent.service import ExperimentService

from tests.unit.test_agent_service import Calls, _dataset, _rows, _service, _study, _succeed


@pytest.mark.unit
def test_existing_study_readable_after_migration(tmp_path):
    service, _calls = _service(tmp_path, start_worker=False)
    study_id = _study(service)
    dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
    service.close()
    reopened = ExperimentService(tmp_path / "agent", runners={"baseline": Calls().runner}, start_worker=False)
    assert reopened._study(study_id)["id"] == study_id
    assert reopened._dataset(dataset_id)["id"] == dataset_id
    assert reopened.store.query("SELECT name FROM sqlite_master WHERE type='table' AND name='interactions'")
    reopened.close()


@pytest.mark.unit
def test_interaction_event_idempotency_and_experiment_retry(tmp_path):
    service, calls = _service(tmp_path)
    study_id = _study(service)
    interaction = service.create_interaction(study_id, capture_mode="full")
    iid = interaction["interaction_id"]
    first = service.append_interaction_event(
        iid,
        {
            "event_type": "user_request",
            "actor": "user",
            "source": "host",
            "idempotency_key": "q1",
            "payload": {"text": "How often are suits depicted?", "token": "SECRET"},
        },
    )
    replay = service.append_interaction_event(
        iid,
        {
            "event_type": "user_request",
            "actor": "user",
            "source": "host",
            "idempotency_key": "q1",
            "payload": {"text": "duplicate delivery"},
        },
    )
    assert replay["event_id"] == first["event_id"]
    assert replay["replay"] is True
    assert replay["sequence"] == 1
    assert first["payload"]["token"] == "[redacted]"

    dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
    token = bind_interaction(iid, "call-a")
    try:
        experiment_id = service.create_experiment(
            {
                "study_id": study_id,
                "dataset_id": dataset_id,
                "workflow": "baseline",
                "config": {"split": "explore", "device": "cpu"},
                "interaction_id": iid,
            }
        )["experiment_id"]
        run = service.run_experiment(experiment_id, "k1")
        failed = service.wait_run(run["run_id"])
        calls.fail = True
        # force a failed attempt then retry with a new key
        experiment_b = service.create_experiment(
            {
                "study_id": study_id,
                "dataset_id": dataset_id,
                "workflow": "baseline",
                "config": {"split": "explore", "device": "cpu"},
                "interaction_id": iid,
            }
        )["experiment_id"]
        calls.fail = True
        boom = service.wait_run(service.run_experiment(experiment_b, "boom")["run_id"])
        calls.fail = False
        retried = service.wait_run(service.run_experiment(experiment_b, "boom-2", retry_of=boom["run_id"])["run_id"])
    finally:
        reset_interaction(token)

    assert boom["run_id"] != retried["run_id"]
    events = service.list_interaction_events(iid, cursor=0, limit=200)["events"]
    submitted = [event for event in events if event["event_type"] == "workflow_submitted"]
    assert len(submitted) >= 3
    keys = {event["payload"]["refs"]["run_id"] for event in submitted}
    assert boom["run_id"] in keys and retried["run_id"] in keys
    assert failed["interaction_id"] == iid
    service.close()


@pytest.mark.unit
def test_follow_up_reuses_interaction_and_report_is_offline(tmp_path):
    service, _calls = _service(tmp_path)
    study_id = _study(service)
    iid = service.create_interaction(study_id, capture_mode="full")["interaction_id"]
    q1 = service.append_interaction_event(
        iid, {"event_type": "user_request", "idempotency_key": "u1", "payload": {"text": "first question"}}
    )
    token = bind_interaction(iid)
    try:
        dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
        hyp = service.record_hypothesis(
            {
                "study_id": study_id,
                "claim": "Male-presenting labels outnumber female-presenting labels.",
                "predictions": [{"id": "P0", "metric": "male_presenting", "relation": "gt", "threshold": 0.2, "min_n": 1}],
                "interaction_id": iid,
            }
        )
        run_id = _succeed(service, study_id, dataset_id, "base")
        # attach interaction on the succeed helper's experiment is a new one without bind...
        # bind is still active so create_experiment inside _succeed should emit.
        follow = service.append_interaction_event(
            iid,
            {
                "event_type": "follow_up_correction",
                "parent_event_id": q1["event_id"],
                "idempotency_key": "u2",
                "payload": {"text": "also report unclear cases"},
            },
        )
        hyp2 = service.record_hypothesis(
            {
                "study_id": study_id,
                "revises": hyp["hypothesis_id"],
                "claim": "Keep unclear rows in the denominator.",
                "predictions": hyp["spec"]["predictions"],
                "interaction_id": iid,
            }
        )
        service.evaluate_hypothesis({"hypothesis_id": hyp2["hypothesis_id"], "run_id": run_id, "split": "explore"})
        exported = service.export_interaction_report(iid, ["json", "html"])
    finally:
        reset_interaction(token)

    assert follow["event_id"] != q1["event_id"]
    assert follow["interaction_id"] == iid
    assert exported["renderer_version"] == RENDERER_VERSION
    html = Path(exported["paths"]["html"]).read_text()
    data = json.loads(Path(exported["paths"]["json"]).read_text())
    log = Path(exported["paths"]["log"]).read_text()
    assert "What was tested?" in html
    assert "How was it tested?" in html
    assert "What did the experiment show?" in html
    assert "What limits the conclusion?" in html
    assert "What went wrong?" in html
    assert "Keep unclear rows" in log
    assert "male_presenting" in html
    assert "Datasets" in html and "Conditions" in html
    assert "first question" in log
    tested = data.get("tested") or {}
    assert tested.get("predictions")
    assert tested["predictions"][0]["metric"] == "male_presenting"
    assert tested["predictions"][0]["relation"] == "gt"
    assert data["through_seq"] >= 1
    dest = tmp_path / "agent" / "reports" / "interactions" / iid / f"seq-{exported['through_seq']}"
    assert (dest / "report.html").is_file()
    assert (dest / "interaction_log.jsonl").is_file()
    # snapshot is files on disk; no model reload
    assert "injected" in html.lower() or "injected_test_runner" in json.dumps(data)
    pred = data["results"][0]["predictions"][0]
    assert pred["toolkit_status"] in {"met", "not_met", "inconclusive"}
    assert pred["condition_label"]
    service.close()


@pytest.mark.unit
def test_completeness_distinguishes_blocked_stage_from_unlinked_scores(tmp_path):
    service, _calls = _service(tmp_path, start_worker=False)
    study_id = _study(service)
    iid = service.create_interaction(study_id, capture_mode="tool_calls_only")["interaction_id"]
    dataset_id = _dataset(service, study_id, _rows(["a red bicycle"]))
    token = bind_interaction(iid)
    try:
        ext = service.register_extension(
            {
                "name": "scorer",
                "origin": "agent_generated_extension",
                "declared_author": "test",
                "source": "def score(x):\n    return 1\n",
                "interaction_id": iid,
            }
        )
        sae = service.create_experiment(
            {
                "study_id": study_id,
                "dataset_id": dataset_id,
                "workflow": "sae",
                "extensions": [ext["extension_id"]],
                "config": {"split": "explore", "prompt_ids": ["r0"]},
                "interaction_id": iid,
            }
        )["experiment_id"]
        blocked = service.run_experiment(sae, "no-ckpt")
    finally:
        reset_interaction(token)
    assert blocked["state"] == "failed"
    check = service.check_report_completeness(iid)
    codes = {row["code"] for row in check["findings"]}
    assert "capture_mode_tool_calls_only" in codes
    assert "blocked_stage_recorded" in codes
    assert "extension_unused" in codes or "extension_scores_unlinked" in codes
    kinds = {row["code"]: row["kind"] for row in check["findings"]}
    assert kinds["blocked_stage_recorded"] == "known_experimental_outcome"
    assert kinds["capture_mode_tool_calls_only"] == "missing_documentation"
    service.close()


@pytest.mark.unit
def test_mcp_interaction_tools_and_call_correlation(tmp_path):
    service, _calls = _service(tmp_path, start_worker=False)
    listed = dispatch(service, "tools/list", {})
    names = {tool["name"] for tool in listed["tools"]}
    assert "create_interaction" in names
    assert "export_interaction_report" in names
    caps = json.loads(dispatch(service, "tools/call", {"name": "list_capabilities", "arguments": {}})["content"][0]["text"])
    assert "create_interaction" in caps["interactions"]["methods"]

    study = json.loads(
        dispatch(service, "tools/call", {"name": "create_study", "arguments": {"question": "q", "max_images": 10}})["content"][0]["text"]
    )
    created = json.loads(
        dispatch(
            service,
            "tools/call",
            {"name": "create_interaction", "arguments": {"study_id": study["study_id"]}},
        )["content"][0]["text"]
    )
    assert created["capture_mode"] == "tool_calls_only"
    iid = created["interaction_id"]
    hyp = json.loads(
        dispatch(
            service,
            "tools/call",
            {
                "name": "record_hypothesis",
                "arguments": {
                    "study_id": study["study_id"],
                    "claim": "a claim",
                    "interaction_id": iid,
                    "call_id": "host-call-1",
                },
            },
        )["content"][0]["text"]
    )
    events = json.loads(
        dispatch(service, "tools/call", {"name": "list_interaction_events", "arguments": {"interaction_id": iid}})["content"][0]["text"]
    )["events"]
    types = [event["event_type"] for event in events]
    assert "tool_request" in types
    assert "tool_outcome" in types
    assert "hypothesis_recorded" in types
    assert hyp["hypothesis_id"]
    assert any(event.get("call_id") == "host-call-1" for event in events)
    service.close()


@pytest.mark.unit
def test_report_copies_images_and_lists_workflows_without_run_id(tmp_path):
    service, _calls = _service(tmp_path)
    study_id = _study(service)
    iid = service.create_interaction(study_id, capture_mode="full")["interaction_id"]
    token = bind_interaction(iid)
    try:
        dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
        run_id = _succeed(service, study_id, dataset_id, "img")
        Image.new("RGB", (4, 4), (1, 2, 3)).save(
            tmp_path / "agent" / "artifacts" / "runs" / run_id / "0.png"
        )
        sae = service.create_experiment(
            {
                "study_id": study_id,
                "dataset_id": dataset_id,
                "workflow": "sae",
                "config": {"split": "explore", "prompt_ids": ["r0"]},
                "interaction_id": iid,
            }
        )["experiment_id"]
        blocked = service.run_experiment(sae, "blocked")
        exported = service.export_interaction_report(iid, ["html", "json"])
    finally:
        reset_interaction(token)
    html = Path(exported["paths"]["html"]).read_text()
    data = json.loads(Path(exported["paths"]["json"]).read_text())
    assert blocked["state"] == "failed"
    assert any(row["run_id"] is None or row["status"] in {"failed", "blocked"} for row in data["workflows"])
    media = Path(exported["paths"]["html"]).parent / "media"
    assert media.is_dir()
    assert "What was tested?" in html
    assert "What went wrong?" in html
    assert "SAE" in html
    assert (Path(exported["paths"]["html"]).parent / "interaction_log.jsonl").is_file()
    service.close()


@pytest.mark.unit
def test_report_scores_each_prediction_and_keeps_missing_metric_inconclusive(tmp_path):
    service, _calls = _service(tmp_path)
    study_id = _study(service)
    iid = service.create_interaction(study_id, capture_mode="full")["interaction_id"]
    token = bind_interaction(iid)
    try:
        dataset_id = _dataset(service, study_id, _rows(["a person in a suit"]))
        hyp = service.record_hypothesis(
            {
                "study_id": study_id,
                "claim": "Male-presenting labels outnumber the rest.",
                "predictions": [
                    {
                        "id": "P1_eval_baseline_male_gt_50",
                        "metric": "male_presenting",
                        "relation": "gt",
                        "threshold": 0.5,
                        "min_n": 1,
                        "split": "explore",
                        "condition": "Baseline (explore)",
                    },
                    {
                        "id": "P2_eval_baseline_absent_gt_50",
                        "metric": "absent_metric",
                        "relation": "gt",
                        "threshold": 0.5,
                        "min_n": 1,
                        "split": "explore",
                        "condition": "Baseline (explore)",
                    },
                ],
                "interaction_id": iid,
            }
        )
        run_id = _succeed(service, study_id, dataset_id, "base")
        service.evaluate_hypothesis({"hypothesis_id": hyp["hypothesis_id"], "run_id": run_id, "split": "explore"})
        exported = service.export_interaction_report(iid, ["json", "html"])
    finally:
        reset_interaction(token)
    data = json.loads(Path(exported["paths"]["json"]).read_text())
    html = Path(exported["paths"]["html"]).read_text()
    by_id = {row["id"]: row for row in data["results"][0]["predictions"]}
    assert by_id["P1_eval_baseline_male_gt_50"]["toolkit_status"] in {"met", "not_met"}
    assert by_id["P1_eval_baseline_male_gt_50"]["condition_label"] == "Baseline (explore)"
    assert by_id["P2_eval_baseline_absent_gt_50"]["toolkit_status"] == "inconclusive"
    assert "inconclusive" in html
    assert by_id["P2_eval_baseline_absent_gt_50"].get("historical_status") in {"not_met", "met", "inconclusive"}
    if by_id["P2_eval_baseline_absent_gt_50"].get("historical_status") == "not_met":
        assert by_id["P2_eval_baseline_absent_gt_50"].get("historical_note")
    service.close()
