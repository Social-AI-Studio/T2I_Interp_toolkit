"""Interaction context, event capture, completeness, and redaction.

Scientific payloads stay in the existing study tables. Events store IDs
and small metadata only — not a second copy of prompts or tensors.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Any

RENDERER_VERSION = "dreamreader.interaction_report.v2"

HOST_EVENT_TYPES = frozenset(
    {"user_request", "agent_reply", "tool_request", "tool_outcome", "follow_up_correction"}
)
SERVICE_EVENT_TYPES = frozenset(
    {
        "dataset_registered",
        "dataset_used",
        "hypothesis_recorded",
        "experiment_created",
        "experiment_validated",
        "workflow_submitted",
        "run_completed",
        "run_failed",
        "run_cancelled",
        "comparison_recorded",
        "evaluation_recorded",
        "extension_registered",
        "interpretation_recorded",
        "report_exported",
    }
)
EVENT_TYPES = HOST_EVENT_TYPES | SERVICE_EVENT_TYPES
CAPTURE_MODES = frozenset({"full", "tool_calls_only", "service_only"})

_SECRET = re.compile(
    r"(token|password|secret|api[_-]?key|authorization|hf_token|huggingface_token|wandb.?key|bearer)",
    re.I,
)

_CTX: ContextVar[dict | None] = ContextVar("dreamreader_interaction", default=None)


def bind_interaction(interaction_id: str | None, call_id: str | None = None):
    if not interaction_id:
        return _CTX.set(_CTX.get())
    return _CTX.set({"interaction_id": interaction_id, "call_id": call_id})


def reset_interaction(token) -> None:
    _CTX.reset(token)


def current_interaction() -> dict:
    return dict(_CTX.get() or {})


def redact(value: Any, path: str = "") -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if _SECRET.search(str(key)):
                out[key] = "[redacted]"
            else:
                out[key] = redact(item, f"{path}.{key}")
        return out
    if isinstance(value, list):
        return [redact(item, path) for item in value]
    if isinstance(value, str) and len(value) > 4000:
        return value[:4000] + "…[truncated]"
    return value


def refs_from_result(result: dict | None) -> dict:
    if not isinstance(result, dict):
        return {}
    keys = (
        "study_id",
        "dataset_id",
        "hypothesis_id",
        "experiment_id",
        "run_id",
        "evaluation_id",
        "extension_id",
        "comparison_id",
        "interpretation_id",
        "interaction_id",
        "event_id",
        "validation_id",
    )
    refs = {key: result[key] for key in keys if result.get(key)}
    if result.get("state"):
        refs["state"] = result["state"]
    if result.get("content_hash"):
        refs["content_hash"] = result["content_hash"]
    return refs


def decode_event(row: dict) -> dict:
    from t2i_interp.agent.store import load

    payload = load(row.get("payload_json")) if "payload_json" in row else row.get("payload")
    return {
        "event_id": row.get("id") or row.get("event_id"),
        "interaction_id": row["interaction_id"],
        "sequence": row["sequence"],
        "created_at": row["created_at"],
        "event_type": row["event_type"],
        "actor": row["actor"],
        "source": row["source"],
        "parent_event_id": row.get("parent_event_id"),
        "idempotency_key": row.get("idempotency_key"),
        "call_id": row.get("call_id"),
        "payload": payload or {},
        "replay": bool(row.get("replay")),
    }


def completeness_findings(bundle: dict, events: list[dict], capture_mode: str) -> list[dict]:
    """Gaps that a follow-up can close vs outcomes that are already recorded."""
    findings: list[dict] = []
    types = {event["event_type"] for event in events}

    if capture_mode == "tool_calls_only":
        findings.append(
            {
                "code": "capture_mode_tool_calls_only",
                "kind": "missing_documentation",
                "record_ids": [bundle.get("interaction_id")],
                "suggested_action": (
                    "This host recorded tool calls, not chat. Workflow history is complete. "
                    "Use append_interaction_event for user_request and agent_reply if the conversation should appear."
                ),
            }
        )
    elif capture_mode == "service_only" or "user_request" not in types:
        findings.append(
            {
                "code": "no_user_request",
                "kind": "missing_documentation",
                "record_ids": [bundle.get("interaction_id")],
                "suggested_action": "append_interaction_event with event_type=user_request for the visible question.",
            }
        )

    for run in bundle.get("runs") or []:
        if run.get("state") in {"queued", "running"}:
            findings.append(
                {
                    "code": "run_pending",
                    "kind": "in_progress",
                    "record_ids": [run["run_id"], run.get("experiment_id")],
                    "suggested_action": f"Wait for {run['run_id']} or cancel_run. Do not treat it as succeeded.",
                }
            )
        error = run.get("error") or ""
        if run.get("state") == "failed" and ("checkpoint" in error or "missing" in error.lower()):
            findings.append(
                {
                    "code": "blocked_stage_recorded",
                    "kind": "known_experimental_outcome",
                    "record_ids": [run["run_id"], run.get("experiment_id")],
                    "suggested_action": (
                        "This failure is already reportable. Do not rerun the same stage unless a new checkpoint is registered."
                    ),
                }
            )

    used_ext: dict[str, list[str]] = {}
    for run in bundle.get("runs") or []:
        for ext in (run.get("provenance") or {}).get("extensions") or []:
            used_ext.setdefault(ext["id"], []).append(run["run_id"])
    for ext in bundle.get("extensions") or []:
        ext_id = ext["id"]
        runs = used_ext.get(ext_id) or []
        if not runs:
            findings.append(
                {
                    "code": "extension_unused",
                    "kind": "missing_documentation",
                    "record_ids": [ext_id],
                    "suggested_action": "This source is archived. Link it on an experiment via extensions=[id] if it scored a run.",
                }
            )
            continue
        scored = False
        for run_id in runs:
            run = next((row for row in bundle.get("runs") or [] if row["run_id"] == run_id), None)
            if not run:
                continue
            for artifact in run.get("artifacts") or []:
                meta = artifact.get("meta_json") or artifact.get("meta") or {}
                if isinstance(meta, str):
                    from t2i_interp.agent.store import load

                    meta = load(meta) or {}
                if ext_id in str(meta) or artifact.get("kind") in {"scores", "extension_scores"}:
                    scored = True
            measurements = run.get("measurements") or {}
            for row in measurements.get("per_example") or []:
                metrics = row.get("metrics") or {}
                if metrics:
                    scored = True
        if not scored:
            findings.append(
                {
                    "code": "extension_scores_unlinked",
                    "kind": "missing_documentation",
                    "record_ids": [ext_id, *runs],
                    "suggested_action": (
                        f"Attach the per-example score artifact for extension {ext_id} on run {runs[0]}."
                    ),
                }
            )

    return findings
