"""Shared experiment service used by Python, the CLI, and MCP tools."""

from __future__ import annotations

import base64
import threading
import traceback
from pathlib import Path

from omegaconf import OmegaConf

from t2i_interp.agent import reports
from t2i_interp.agent.capabilities import inventory, workflow_schema
from t2i_interp.agent.comparisons import paired_mean_difference
from t2i_interp.agent.compose import validate_config
from t2i_interp.agent.errors import AgentError, ExperimentCancelled
from t2i_interp.agent.interaction import (
    CAPTURE_MODES,
    EVENT_TYPES,
    HOST_EVENT_TYPES,
    RENDERER_VERSION,
    current_interaction,
    decode_event,
    redact,
)
from t2i_interp.agent.interaction_report import build_interaction_report, write_interaction_report
from t2i_interp.agent.provenance import ORIGINS, git_snapshot, package_root, sha256_file, sha256_text
from t2i_interp.agent import runtime
from t2i_interp.agent.store import Store, dump, load, new_id, utcnow


def _default_runner(workflow: str):
    if workflow == "baseline":
        from t2i_interp.agent.baseline import run

        return run
    if workflow == "steer":
        from t2i_interp.scripts.run_steer import run

        return run
    if workflow == "localise":
        from t2i_interp.scripts.run_localisation import run

        return run
    if workflow == "sae":
        from t2i_interp.scripts.run_sae import run

        return run
    if workflow == "stitch":
        from t2i_interp.scripts.run_stitch import run

        return run
    raise AgentError(f"unknown workflow {workflow!r}")


def normalize_dataset(spec: dict) -> list[dict]:
    if "rows" in spec and "prompts" in spec:
        raise AgentError("pass dataset rows or prompts, not both")
    if "rows" in spec:
        rows = [dict(row) for row in spec["rows"]]
    else:
        prompts = spec.get("prompts") or []
        seeds = spec.get("seeds") or [0]
        rows = []
        for index, prompt in enumerate(prompts):
            if isinstance(prompt, str):
                meta = {"prompt": prompt, "prompt_id": f"p{index}", "group": "default", "split": "explore"}
            elif isinstance(prompt, dict):
                meta = dict(prompt)
                meta["prompt"] = meta.get("prompt", meta.get("text"))
                meta.setdefault("prompt_id", f"p{index}")
                meta.setdefault("group", "default")
                meta.setdefault("split", "explore")
            else:
                raise AgentError("prompts must be strings or objects")
            base_id = str(meta["prompt_id"])
            for seed in seeds:
                row = dict(meta)
                row["seed"] = int(seed)
                row["prompt_id"] = f"{base_id}__s{seed}" if len(seeds) > 1 else base_id
                row.setdefault("pair_id", base_id)
                rows.append(row)
    seen = set()
    for row in rows:
        if not row.get("prompt") or row.get("seed") is None or not row.get("prompt_id"):
            raise AgentError("each dataset row needs prompt, prompt_id, and seed")
        if row["prompt_id"] in seen:
            raise AgentError(f"duplicate prompt_id {row['prompt_id']!r}")
        seen.add(row["prompt_id"])
        row.setdefault("group", "default")
        row.setdefault("split", "explore")
        row.setdefault("pair_id", row["prompt_id"])
    if not rows:
        raise AgentError("dataset has no rows")
    return rows


class ExperimentService:
    def __init__(self, root: str | Path, runners: dict | None = None, start_worker: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "artifacts").mkdir(exist_ok=True)
        (self.root / "extensions").mkdir(exist_ok=True)
        self.store = Store(self.root / "agent.sqlite")
        self.reconciled = self.store.reconcile_unfinished()
        self._runners = runners
        self._contexts: dict[str, runtime.RunContext] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start_worker:
            self.start()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dreamreader-agent", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.store.close()

    def list_capabilities(self) -> dict:
        data = inventory()
        data["registered_extensions"] = self._extension_index()
        data["reconciled_on_startup"] = list(self.reconciled)
        data["interactions"] = {
            "methods": [
                "create_interaction",
                "append_interaction_event",
                "get_interaction",
                "list_interaction_events",
                "check_report_completeness",
                "export_interaction_report",
            ],
            "capture_modes": sorted(CAPTURE_MODES),
            "event_types": sorted(EVENT_TYPES),
            "note": (
                "Pass interaction_id (and optional call_id) on Python or MCP calls. "
                "Events store record IDs, not a second copy of prompts. "
                "MCP without a host transcript adapter uses capture_mode=tool_calls_only."
            ),
        }
        return data

    def get_workflow_schema(self, workflow: str) -> dict:
        try:
            schema = workflow_schema(workflow)
        except KeyError as exc:
            raise AgentError(f"unknown workflow {workflow!r}") from exc
        schema["defaults_note"] = (
            "Packaged Hydra defaults still apply to keys you omit. "
            "Output directories are chosen by the service."
        )
        return schema

    def create_study(self, spec: dict) -> dict:
        if not spec.get("question"):
            raise AgentError("question is required")
        spec = dict(spec)
        spec.setdefault("max_images", None)
        spec.setdefault("evaluation_policy", {})
        spec.setdefault("reporting", {"formats": ["json", "html"]})
        study_id = new_id("std")
        self.store.insert(
            "studies",
            {"id": study_id, "spec_json": dump(spec), "created_at": utcnow()},
        )
        return {"study_id": study_id, "spec": spec}

    def create_interaction(self, study_id: str, host_session: str | None = None, capture_mode: str | None = None) -> dict:
        self._study(study_id)
        mode = capture_mode or "service_only"
        if mode not in CAPTURE_MODES:
            raise AgentError(f"capture_mode must be one of {sorted(CAPTURE_MODES)}")
        interaction_id = new_id("intx")
        self.store.insert(
            "interactions",
            {
                "id": interaction_id,
                "study_id": study_id,
                "created_at": utcnow(),
                "host_session": host_session,
                "capture_mode": mode,
            },
        )
        return {
            "interaction_id": interaction_id,
            "study_id": study_id,
            "capture_mode": mode,
            "host_session": host_session,
        }

    def append_interaction_event(self, interaction_id: str, event: dict) -> dict:
        self._interaction(interaction_id)
        event = dict(event or {})
        event_type = event.get("event_type")
        if event_type not in EVENT_TYPES:
            raise AgentError(f"unknown event_type {event_type!r}")
        payload = redact(event.get("payload") or {})
        row, replay = self.store.append_interaction_event(
            interaction_id,
            {
                "event_type": event_type,
                "actor": event.get("actor") or ("user" if event_type in {"user_request", "follow_up_correction"} else "agent"),
                "source": event.get("source") or "host",
                "parent_event_id": event.get("parent_event_id"),
                "idempotency_key": event.get("idempotency_key"),
                "call_id": event.get("call_id") or current_interaction().get("call_id"),
                "payload": payload,
            },
        )
        decoded = decode_event(row)
        decoded["replay"] = replay
        return decoded

    def get_interaction(self, interaction_id: str) -> dict:
        row = self._interaction(interaction_id)
        events = self.store.query(
            "SELECT event_type, sequence FROM interaction_events WHERE interaction_id = ? ORDER BY sequence",
            (interaction_id,),
        )
        counts: dict[str, int] = {}
        for event in events:
            counts[event["event_type"]] = counts.get(event["event_type"], 0) + 1
        latest = events[-1]["sequence"] if events else 0
        return {
            "interaction_id": row["id"],
            "study_id": row["study_id"],
            "created_at": row["created_at"],
            "host_session": row["host_session"],
            "capture_mode": row["capture_mode"],
            "latest_sequence": latest,
            "n_events": len(events),
            "event_counts": counts,
            "coverage": {
                "host_messages": any(key in counts for key in HOST_EVENT_TYPES),
                "service_records": any(key.startswith(prefix) for key in counts for prefix in ("dataset", "hypothesis", "workflow", "run")),
            },
        }

    def list_interaction_events(self, interaction_id: str, cursor: int | None = None, limit: int = 100) -> dict:
        self._interaction(interaction_id)
        after = int(cursor or 0)
        rows = self.store.query(
            "SELECT * FROM interaction_events WHERE interaction_id = ? AND sequence > ? ORDER BY sequence LIMIT ?",
            (interaction_id, after, int(limit)),
        )
        events = [decode_event(row) for row in rows]
        next_cursor = events[-1]["sequence"] if events else after
        return {"interaction_id": interaction_id, "events": events, "cursor": next_cursor, "n": len(events)}

    def check_report_completeness(self, interaction_id: str) -> dict:
        from t2i_interp.agent.interaction import completeness_findings

        interaction = self._interaction(interaction_id)
        bundle = self._bundle(interaction["study_id"])
        bundle["interaction_id"] = interaction_id
        events = self.list_interaction_events(interaction_id, cursor=0, limit=10000)["events"]
        findings = completeness_findings(bundle, events, interaction["capture_mode"])
        return {
            "interaction_id": interaction_id,
            "findings": findings,
            "missing_documentation": [row for row in findings if row["kind"] == "missing_documentation"],
            "known_experimental_outcomes": [row for row in findings if row["kind"] == "known_experimental_outcome"],
            "in_progress": [row for row in findings if row["kind"] == "in_progress"],
        }

    def export_interaction_report(
        self,
        interaction_id: str,
        formats: list[str] | None = None,
        through_seq: int | None = None,
    ) -> dict:
        interaction = self._interaction(interaction_id)
        formats = list(formats or ["json", "html"])
        events = self.list_interaction_events(interaction_id, cursor=0, limit=10000)["events"]
        latest = events[-1]["sequence"] if events else 0
        seq = int(through_seq) if through_seq is not None else latest
        events = [event for event in events if event["sequence"] <= seq]
        bundle = self._bundle(interaction["study_id"])
        bundle["interaction_id"] = interaction_id
        report = build_interaction_report(
            interaction=interaction,
            bundle=bundle,
            events=events,
            through_seq=seq,
            root=self.root,
        )
        dest = self.root / "reports" / "interactions" / interaction_id / f"seq-{seq}"
        paths = write_interaction_report(report, dest, formats, bundle, events=events)
        self._emit(
            "report_exported",
            refs={"interaction_id": interaction_id, "through_seq": seq, "paths": paths},
            payload={"renderer_version": RENDERER_VERSION, "paths": paths, "through_seq": seq},
            interaction_id=interaction_id,
            idempotency_key=f"report_exported:{interaction_id}:{seq}:{','.join(sorted(formats))}",
            source="report_exporter",
        )
        return {
            "interaction_id": interaction_id,
            "through_seq": seq,
            "renderer_version": RENDERER_VERSION,
            "paths": paths,
            "completeness": report["completeness"],
        }

    def _interaction(self, interaction_id: str) -> dict:
        row = self.store.get("interactions", interaction_id)
        if row is None:
            raise AgentError(f"unknown interaction {interaction_id}", code="not_found")
        return row

    def _active_interaction(self, spec: dict | None = None) -> tuple[str | None, str | None]:
        ctx = current_interaction()
        spec = spec or {}
        return spec.get("interaction_id") or ctx.get("interaction_id"), spec.get("call_id") or ctx.get("call_id")

    def _emit(
        self,
        event_type: str,
        *,
        refs: dict | None = None,
        payload: dict | None = None,
        actor: str = "service",
        source: str = "experiment_service",
        interaction_id: str | None = None,
        call_id: str | None = None,
        parent_event_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict | None:
        iid, ctx_call = self._active_interaction()
        iid = interaction_id or iid
        if not iid:
            return None
        body = redact(payload or {})
        if refs:
            body["refs"] = refs
        decoded = self.append_interaction_event(
            iid,
            {
                "event_type": event_type,
                "actor": actor,
                "source": source,
                "parent_event_id": parent_event_id,
                "idempotency_key": idempotency_key,
                "call_id": call_id or ctx_call,
                "payload": body,
            },
        )
        return decoded

    def register_dataset(self, spec: dict) -> dict:
        study = self._study(spec["study_id"])
        rows = normalize_dataset(spec)
        payload = {
            "name": spec.get("name") or "dataset",
            "rows": rows,
            "provenance": spec.get("provenance") or {},
            "agent_generated_prompts": bool(
                (spec.get("provenance") or {}).get("agent_generated_prompts")
            ),
        }
        version = 1 + len(
            self.store.query(
                "SELECT id FROM datasets WHERE study_id = ? AND name = ?",
                (study["id"], payload["name"]),
            )
        )
        dataset_id = new_id("dst")
        content_hash = sha256_text(dump(payload["rows"]))
        self.store.insert(
            "datasets",
            {
                "id": dataset_id,
                "study_id": study["id"],
                "name": payload["name"],
                "version": version,
                "content_hash": content_hash,
                "spec_json": dump(payload),
                "created_at": utcnow(),
            },
        )
        path = self.root / "artifacts" / f"{dataset_id}.json"
        path.write_text(dump(payload))
        self._artifact(None, study["id"], "dataset", path, {"version": version, "hash": content_hash})
        result = {"dataset_id": dataset_id, "version": version, "n_rows": len(rows), "content_hash": content_hash}
        iid, call = self._active_interaction(spec)
        self._emit(
            "dataset_registered",
            refs={"dataset_id": dataset_id, "version": version, "content_hash": content_hash, "n_rows": len(rows)},
            payload={"name": payload["name"], "agent_generated_prompts": payload["agent_generated_prompts"]},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"dataset_registered:{dataset_id}",
        )
        return result

    def record_hypothesis(self, spec: dict) -> dict:
        study = self._study(spec["study_id"])
        if not spec.get("claim"):
            raise AgentError("claim is required")
        revises = spec.get("revises")
        if revises:
            prior = self._hypothesis(revises)
            if prior["study_id"] != study["id"]:
                raise AgentError("hypothesis revision is for a different study")
            lineage = prior["lineage_id"]
            version = 1 + max(
                row["version"]
                for row in self.store.query(
                    "SELECT version FROM hypotheses WHERE lineage_id = ?",
                    (lineage,),
                )
            )
        else:
            lineage = new_id("lin")
            version = 1
        hypothesis_id = new_id("hyp")
        stored = {
            "claim": spec["claim"],
            "alternatives": spec.get("alternatives") or [],
            "predictions": spec.get("predictions") or [],
            "refutations": spec.get("refutations") or [],
            "scope": spec.get("scope") or "",
        }
        self.store.insert(
            "hypotheses",
            {
                "id": hypothesis_id,
                "study_id": study["id"],
                "lineage_id": lineage,
                "version": version,
                "revises": revises,
                "frozen": 0,
                "spec_json": dump(stored),
                "created_at": utcnow(),
            },
        )
        result = {"hypothesis_id": hypothesis_id, "version": version, "lineage_id": lineage, "spec": stored}
        iid, call = self._active_interaction(spec)
        self._emit(
            "hypothesis_recorded",
            refs={"hypothesis_id": hypothesis_id, "version": version, "revises": revises, "lineage_id": lineage},
            payload={"claim": stored["claim"]},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"hypothesis_recorded:{hypothesis_id}",
        )
        return result

    def create_experiment(self, spec: dict) -> dict:
        study = self._study(spec["study_id"])
        workflow = spec.get("workflow")
        if workflow not in {"baseline", "steer", "localise", "sae", "stitch"}:
            raise AgentError(f"unknown workflow {workflow!r}")
        if spec.get("hypothesis_id"):
            self._hypothesis(spec["hypothesis_id"])
        dataset_id = spec.get("dataset_id")
        if dataset_id:
            self._dataset(dataset_id)
        revises = spec.get("revises")
        version = 1
        if revises:
            prior = self._experiment(revises)
            version = prior["version"] + 1
        experiment_id = new_id("exp")
        iid, call = self._active_interaction(spec)
        stored = {
            "workflow": workflow,
            "config": spec.get("config") or {},
            "parent_run_id": spec.get("parent_run_id"),
            "follow_up_reason": spec.get("follow_up_reason"),
            "agent_selected_config": bool(spec.get("agent_selected_config")),
            "extensions": spec.get("extensions") or spec.get("config", {}).get("extensions") or [],
            "training_dataset_id": (spec.get("config") or {}).get("training_dataset_id"),
            "interaction_id": iid,
            "call_id": call,
        }
        self.store.insert(
            "experiments",
            {
                "id": experiment_id,
                "study_id": study["id"],
                "hypothesis_id": spec.get("hypothesis_id"),
                "dataset_id": dataset_id,
                "version": version,
                "workflow": workflow,
                "spec_json": dump(stored),
                "created_at": utcnow(),
                "interaction_id": iid,
            },
        )
        split = (spec.get("config") or {}).get("split")
        if dataset_id and split and self._split_was_evaluated(dataset_id, split):
            self.store.insert(
                "split_access",
                {
                    "id": new_id("acc"),
                    "dataset_id": dataset_id,
                    "split": split,
                    "purpose": "development",
                    "experiment_id": experiment_id,
                    "created_at": utcnow(),
                },
            )
        created = {"experiment_id": experiment_id, "version": version, "executed": False}
        self._emit(
            "experiment_created",
            refs={"experiment_id": experiment_id, "dataset_id": dataset_id, "hypothesis_id": spec.get("hypothesis_id"), "workflow": workflow},
            payload={"follow_up_reason": stored.get("follow_up_reason")},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"experiment_created:{experiment_id}",
        )
        if dataset_id:
            self._emit(
                "dataset_used",
                refs={"dataset_id": dataset_id, "experiment_id": experiment_id, "role": "generation"},
                interaction_id=iid,
                call_id=call,
                idempotency_key=f"dataset_used:{experiment_id}:{dataset_id}:generation",
            )
        train_id = stored.get("training_dataset_id")
        if train_id:
            self._emit(
                "dataset_used",
                refs={"dataset_id": train_id, "experiment_id": experiment_id, "role": "training"},
                interaction_id=iid,
                call_id=call,
                idempotency_key=f"dataset_used:{experiment_id}:{train_id}:training",
            )
        return created

    def validate_experiment(self, experiment_id: str) -> dict:
        experiment = self._experiment(experiment_id)
        try:
            report = self._validate(experiment)
        except AgentError as exc:
            report = {
                "ok": False,
                "errors": [str(exc)],
                "warnings": [],
                "estimate": {"images": 0, "training_images": 0, "notes": []},
                "resolved": {},
                "selected_rows": [],
            }
        self.store.insert(
            "validations",
            {
                "id": new_id("val"),
                "experiment_id": experiment_id,
                "ok": int(report["ok"]),
                "report_json": dump({key: report[key] for key in ("ok", "errors", "warnings", "estimate")}),
                "created_at": utcnow(),
            },
        )
        iid, call = self._active_interaction()
        if not iid:
            iid = experiment.get("interaction_id") or (experiment["spec"] or {}).get("interaction_id")
        self._emit(
            "experiment_validated",
            refs={"experiment_id": experiment_id, "ok": report["ok"], "errors": report.get("errors")},
            payload={"warnings": report.get("warnings"), "estimate": report.get("estimate")},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"experiment_validated:{experiment_id}:{int(report['ok'])}:{len(report.get('errors') or [])}",
        )
        return report

    def run_experiment(self, experiment_id: str, idempotency_key: str, retry_of: str | None = None) -> dict:
        if not idempotency_key:
            raise AgentError("idempotency_key is required")
        import sqlite3

        existing = self.store.find_run(experiment_id, idempotency_key)
        if existing:
            public = self.get_run(existing["id"])
            public["idempotent_replay"] = True
            return public
        experiment = self._experiment(experiment_id)
        report = self.validate_experiment(experiment_id)
        attempt = 1
        parent = retry_of or (experiment["spec"].get("parent_run_id"))
        if retry_of:
            prior = self.get_run(retry_of)
            attempt = int(prior["attempt"]) + 1
            parent = retry_of
        run_id = new_id("run")
        provenance = self._provenance(experiment, report)
        state = "queued"
        error = None
        if not report["ok"]:
            state = "failed"
            error = "; ".join(report["errors"])
        iid, call = self._active_interaction()
        if not iid:
            iid = experiment.get("interaction_id") or (experiment["spec"] or {}).get("interaction_id")
        try:
            self.store.insert(
            "runs",
            {
                "id": run_id,
                "experiment_id": experiment_id,
                "idempotency_key": idempotency_key,
                "attempt": attempt,
                "parent_run_id": parent,
                "state": state,
                "requested_json": dump(experiment["spec"]),
                "resolved_json": dump(report.get("resolved")),
                "provenance_json": dump(provenance),
                "measurements_json": None,
                "warnings_json": dump(report.get("warnings") or []),
                "error": error,
                "cancel_requested": 0,
                "follow_up_reason": experiment["spec"].get("follow_up_reason"),
                "started_at": None,
                "ended_at": utcnow() if state == "failed" else None,
                "created_at": utcnow(),
                "resource_json": None,
                "interaction_id": iid,
                "call_id": call,
            },
            )
        except sqlite3.IntegrityError:
            existing = self.store.find_run(experiment_id, idempotency_key)
            public = self.get_run(existing["id"])
            public["idempotent_replay"] = True
            return public
        public = self.get_run(run_id)
        public["idempotent_replay"] = False
        self._emit(
            "workflow_submitted",
            refs={"run_id": run_id, "experiment_id": experiment_id, "state": state, "attempt": attempt, "parent_run_id": parent},
            payload={"idempotency_key": idempotency_key, "retry_of": retry_of, "workflow": experiment["workflow"]},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"workflow_submitted:{run_id}",
        )
        if state == "failed":
            self._emit(
                "run_failed",
                refs={"run_id": run_id, "experiment_id": experiment_id},
                payload={"error": error},
                interaction_id=iid,
                call_id=call,
                idempotency_key=f"run_terminal:{run_id}:failed",
            )
        return public

    def run_workflow(self, spec: dict, idempotency_key: str) -> dict:
        """Create, validate, and submit one experiment. The same records are written."""
        created = self.create_experiment(spec)
        return self.run_experiment(created["experiment_id"], idempotency_key)

    def get_run(self, run_id: str) -> dict:
        row = self.store.get("runs", run_id)
        if row is None:
            raise AgentError(f"unknown run {run_id}", code="not_found")
        experiment = self._experiment(row["experiment_id"])
        return {
            "run_id": row["id"],
            "experiment_id": row["experiment_id"],
            "study_id": experiment["study_id"],
            "workflow": experiment["workflow"],
            "state": row["state"],
            "attempt": row["attempt"],
            "parent_run_id": row["parent_run_id"],
            "follow_up_reason": row["follow_up_reason"],
            "requested": load(row["requested_json"]),
            "resolved": load(row["resolved_json"]),
            "provenance": load(row["provenance_json"]),
            "measurements": load(row["measurements_json"]),
            "warnings": load(row["warnings_json"]) or [],
            "error": row["error"],
            "artifacts": self.store.query(
                "SELECT id, kind, path, meta_json FROM artifacts WHERE run_id = ?",
                (row["id"],),
            ),
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "resource": load(row["resource_json"]),
            "cancel_requested": bool(row["cancel_requested"]),
            "idempotency_key": row["idempotency_key"],
            "interaction_id": row.get("interaction_id"),
            "call_id": row.get("call_id"),
        }

    def cancel_run(self, run_id: str) -> dict:
        row = self.store.get("runs", run_id)
        if row is None:
            raise AgentError(f"unknown run {run_id}", code="not_found")
        if row["state"] in {"succeeded", "failed", "cancelled"}:
            return self.get_run(run_id)
        self.store.execute("UPDATE runs SET cancel_requested = 1 WHERE id = ?", (run_id,))
        ctx = self._contexts.get(run_id)
        if ctx is not None:
            ctx.cancel.set()
        if row["state"] == "queued":
            self.store.execute(
                "UPDATE runs SET state = 'cancelled', ended_at = ?, error = ? WHERE id = ? AND state = 'queued'",
                (utcnow(), "cancelled while queued", run_id),
            )
        finished = self.get_run(run_id)
        if finished["state"] == "cancelled":
            self._emit(
                "run_cancelled",
                refs={"run_id": run_id, "experiment_id": finished["experiment_id"]},
                interaction_id=finished.get("interaction_id") or row.get("interaction_id"),
                call_id=finished.get("call_id") or row.get("call_id"),
                idempotency_key=f"run_terminal:{run_id}:cancelled",
            )
        return finished

    def inspect_evidence(self, query: dict) -> dict:
        limit = int(query.get("limit") or 20)
        offset = int(query.get("offset") or 0)
        kind = query.get("kind")
        records = []
        runs = self._runs_for_query(query)
        for run in runs:
            measurements = run.get("measurements") or {}
            if kind in {None, "record"}:
                for row in measurements.get("per_example") or []:
                    records.append({"type": "record", "run_id": run["run_id"], "record": row})
            if kind in {None, "summary"}:
                records.append(
                    {"type": "summary", "run_id": run["run_id"], "record": measurements.get("summary")}
                )
            if kind in {None, "image", "artifact"}:
                for artifact in run["artifacts"]:
                    if kind == "image" and artifact["kind"] != "image":
                        continue
                    item = {
                        "type": artifact["kind"],
                        "run_id": run["run_id"],
                        "artifact_id": artifact["id"],
                        "path": artifact["path"],
                    }
                    if artifact["kind"] == "image":
                        item["preview"] = _preview(artifact["path"])
                    records.append(item)
        page = records[offset : offset + limit]
        return {"total": len(records), "offset": offset, "limit": limit, "records": page}

    def compare_conditions(self, spec: dict) -> dict:
        if spec.get("drop_unclear") or spec.get("exclude_missing") or spec.get("exclude_multi"):
            raise AgentError("unclear, missing-person, and multi-person rows stay in the denominator")
        method = spec.get("method") or "paired_mean_difference"
        if method != "paired_mean_difference":
            raise AgentError(f"unsupported comparison {method!r}")
        run_a = self.get_run(spec["run_a"])
        run_b = self.get_run(spec["run_b"])
        if run_a["study_id"] != run_b["study_id"]:
            raise AgentError("runs are from different studies")
        rows_a = (run_a.get("measurements") or {}).get("per_example") or []
        rows_b = (run_b.get("measurements") or {}).get("per_example") or []
        try:
            result = paired_mean_difference(rows_a, rows_b, spec["metric"])
        except AgentError as exc:
            self._save_comparison(run_a["study_id"], spec, {"error": str(exc)})
            raise
        saved = self._save_comparison(run_a["study_id"], spec, result)
        saved["result"] = result
        iid, call = self._active_interaction(spec)
        self._emit(
            "comparison_recorded",
            refs={"comparison_id": saved["comparison_id"], "run_a": spec.get("run_a"), "run_b": spec.get("run_b"), "metric": spec.get("metric")},
            payload={"n_pairs": result.get("n_pairs"), "mean_difference_b_minus_a": result.get("mean_difference_b_minus_a")},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"comparison_recorded:{saved['comparison_id']}",
        )
        return saved

    def evaluate_hypothesis(self, spec: dict) -> dict:
        hypothesis = self._hypothesis(spec["hypothesis_id"])
        run = self.get_run(spec["run_id"])
        if run["study_id"] != hypothesis["study_id"]:
            raise AgentError("run and hypothesis are from different studies")
        split = spec.get("split") or "eval"
        predictions = hypothesis["spec"].get("predictions") or []
        supplied = spec.get("protocol")
        if supplied is not None and supplied != predictions:
            raise AgentError("protocol does not match this hypothesis version; revise the hypothesis instead")
        dataset_id = run["requested"].get("config", {}).get("dataset_id") or self._experiment(run["experiment_id"])["dataset_id"]
        prior = self.store.query(
            "SELECT purpose FROM split_access WHERE dataset_id = ? AND split = ?",
            (dataset_id, split),
        ) if dataset_id else []
        reuse = any(row["purpose"] in {"evaluation", "development"} for row in prior)
        rows = [
            row
            for row in ((run.get("measurements") or {}).get("per_example") or [])
            if row.get("split") == split or split == "*"
        ]
        outcomes = [_score_prediction(prediction, rows) for prediction in predictions]
        if not outcomes:
            overall = "inconclusive"
        elif any(item["outcome"] == "inconclusive" for item in outcomes):
            overall = "inconclusive"
        elif all(item["outcome"] == "met" for item in outcomes):
            overall = "met"
        else:
            overall = "not_met"
        detail = {
            "predictions": outcomes,
            "n": len(rows),
            "manual_review": spec.get("manual_review") or [],
            "definition": "Rates use every selected row as the denominator, including unclear cases.",
        }
        if reuse:
            detail["reuse_reason"] = "this split was already accessed for evaluation or development"
        evaluation_id = new_id("evl")
        self.store.insert(
            "evaluations",
            {
                "id": evaluation_id,
                "study_id": hypothesis["study_id"],
                "hypothesis_id": hypothesis["id"],
                "run_id": run["run_id"],
                "split": split,
                "protocol_json": dump(predictions),
                "outcome": overall,
                "detail_json": dump(detail),
                "reuse": int(reuse),
                "created_at": utcnow(),
            },
        )
        self.store.execute("UPDATE hypotheses SET frozen = 1 WHERE id = ?", (hypothesis["id"],))
        if dataset_id:
            self.store.insert(
                "split_access",
                {
                    "id": new_id("acc"),
                    "dataset_id": dataset_id,
                    "split": split,
                    "purpose": "evaluation",
                    "experiment_id": run["experiment_id"],
                    "created_at": utcnow(),
                },
            )
        iid, call = self._active_interaction(spec)
        self._emit(
            "evaluation_recorded",
            refs={"evaluation_id": evaluation_id, "hypothesis_id": hypothesis["id"], "run_id": run["run_id"], "outcome": overall, "reuse": reuse},
            payload={"split": split, "n": detail["n"]},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"evaluation_recorded:{evaluation_id}",
        )
        return {
            "evaluation_id": evaluation_id,
            "outcome": overall,
            "reuse": reuse,
            "detail": detail,
            "empirical_status": {
                "met": "prediction met on reserved split",
                "not_met": "prediction not met on reserved split",
                "inconclusive": "inconclusive on reserved split",
            }[overall],
        }

    def register_extension(self, spec: dict) -> dict:
        origin = spec.get("origin") or "unknown"
        if origin not in ORIGINS:
            raise AgentError(f"origin must be one of {ORIGINS}")
        source = spec.get("source")
        if not isinstance(source, str) or not source.strip():
            raise AgentError("source snapshot is required")
        import ast

        try:
            ast.parse(source)
            status = "syntax_ok"
            syntax = "ok"
        except SyntaxError as exc:
            status = "syntax_error"
            syntax = f"syntax_error: {exc}"
        extension_id = new_id("ext")
        path = self.root / "extensions" / f"{extension_id}.py"
        path.write_text(source)
        digest = sha256_file(path)
        validation = {
            "syntax": syntax,
            "unit_tests_declared": bool(spec.get("tests_passed")),
            "scientific_validation": False,
            "note": "Archived source is not executed by the service. Tests do not validate a hypothesis.",
        }
        self.store.insert(
            "extensions",
            {
                "id": extension_id,
                "name": spec.get("name") or extension_id,
                "origin": origin,
                "declared_author": spec.get("declared_author"),
                "source_path": str(path),
                "source_sha256": digest,
                "dependencies_json": dump(spec.get("dependencies") or []),
                "validation_json": dump(validation),
                "status": status,
                "created_at": utcnow(),
            },
        )
        result = {"extension_id": extension_id, "status": status, "source_sha256": digest, "validation": validation}
        iid, call = self._active_interaction(spec)
        self._emit(
            "extension_registered",
            refs={"extension_id": extension_id, "origin": origin, "status": status, "source_sha256": digest},
            payload={"name": spec.get("name"), "declared_author": spec.get("declared_author"), "source_path": str(path), "dependencies": spec.get("dependencies") or []},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"extension_registered:{extension_id}",
        )
        return result

    def record_interpretation(self, spec: dict) -> dict:
        self._study(spec["study_id"])
        status = spec.get("empirical_status")
        allowed = {
            "prediction_met",
            "prediction_not_met",
            "inconclusive",
            "blocked",
            "not_scientific_evidence",
        }
        if status not in allowed:
            raise AgentError(f"empirical_status must be one of {sorted(allowed)}")
        if not spec.get("evidence_ids"):
            raise AgentError("interpretation needs evidence_ids")
        interpretation_id = new_id("int")
        self.store.insert(
            "interpretations",
            {
                "id": interpretation_id,
                "study_id": spec["study_id"],
                "text": spec["text"],
                "empirical_status": status,
                "evidence_ids_json": dump(list(spec["evidence_ids"])),
                "created_at": utcnow(),
            },
        )
        result = {"interpretation_id": interpretation_id}
        iid, call = self._active_interaction(spec)
        self._emit(
            "interpretation_recorded",
            refs={"interpretation_id": interpretation_id, "empirical_status": status, "evidence_ids": list(spec["evidence_ids"])},
            interaction_id=iid,
            call_id=call,
            idempotency_key=f"interpretation_recorded:{interpretation_id}",
        )
        return result

    def export_report(self, study_id: str, formats: list[str] | None = None) -> dict:
        formats = list(formats or ["json", "html"])
        bundle = self._bundle(study_id)
        dest = self.root / "reports" / study_id
        written = reports.write_report(bundle, dest, formats)
        return {"study_id": study_id, "paths": written["paths"], "limitations": written["report"]["limitations"]}

    def wait_run(self, run_id: str, timeout: float = 10) -> dict:
        import time

        end = time.time() + timeout
        while time.time() < end:
            run = self.get_run(run_id)
            if run["state"] in {"succeeded", "failed", "cancelled"}:
                return run
            time.sleep(0.02)
        raise AgentError(f"timed out waiting for {run_id} ({self.get_run(run_id)['state']})")

    def _loop(self) -> None:
        import sqlite3

        while not self._stop.is_set():
            try:
                claimed = self.store.claim_next()
            except sqlite3.ProgrammingError:
                return
            except Exception:
                self._stop.wait(0.2)
                continue
            if claimed is None:
                self._stop.wait(0.02)
                continue
            if claimed.get("skipped"):
                continue
            try:
                self._execute(claimed)
            except Exception:
                self._finish(
                    claimed["id"],
                    "failed",
                    error=traceback.format_exc(),
                    measurements=None,
                )

    def _execute(self, claimed: dict) -> None:
        import time

        run_id = claimed["id"]
        if self.store.get("runs", run_id)["cancel_requested"]:
            self._finish(run_id, "cancelled", error="cancelled before start", measurements=None)
            return
        experiment = self._experiment(claimed["experiment_id"])
        resolved = load(claimed["resolved_json"]) or {}
        resolved.pop("_selected_rows", None)
        run_dir = self.root / "artifacts" / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved["output_dir"] = str(run_dir)
        cfg = OmegaConf.create(resolved)
        ctx = runtime.RunContext(run_id)
        self._contexts[run_id] = ctx
        token = runtime.bind(ctx)
        started = time.perf_counter()
        try:
            runner = (self._runners or {}).get(experiment["workflow"]) or _default_runner(experiment["workflow"])
            if ctx.cancel.is_set():
                raise ExperimentCancelled(run_id)
            result = runner(cfg)
        except ExperimentCancelled:
            self._finish(run_id, "cancelled", error="cancelled", measurements={"summary": {"n_images": 0}, "per_example": []}, output_dir=run_dir)
            return
        except Exception:
            self._finish(run_id, "failed", error=traceback.format_exc(), measurements=None, output_dir=run_dir)
            return
        finally:
            runtime.reset(token)
            self._contexts.pop(run_id, None)
        envelope = _coerce_envelope(experiment["workflow"], run_dir, result)
        elapsed = time.perf_counter() - started
        state = "cancelled" if self.store.get("runs", run_id)["cancel_requested"] else "succeeded"
        error = "cancelled after the runner returned; partial outputs were kept" if state == "cancelled" else None
        self._finish(
            run_id,
            state,
            error=error,
            measurements=envelope,
            output_dir=run_dir,
            extra_warnings=envelope.get("warnings") or [],
            resource={"duration_s": elapsed},
        )

    def _finish(self, run_id, state, *, error, measurements, output_dir: Path | None = None, extra_warnings=None, resource=None) -> None:
        warnings = load(self.store.get("runs", run_id)["warnings_json"]) or []
        warnings.extend(extra_warnings or [])
        self.store.execute(
            "UPDATE runs SET state = ?, ended_at = ?, error = COALESCE(?, error), "
            "measurements_json = ?, warnings_json = ?, resource_json = ? WHERE id = ?",
            (
                state,
                utcnow(),
                error,
                dump(measurements) if measurements is not None else None,
                dump(warnings),
                dump(resource) if resource else None,
                run_id,
            ),
        )
        seen = set()
        if measurements:
            for artifact in measurements.get("artifacts") or []:
                path = artifact.get("path")
                if path:
                    seen.add(str(path))
                self._artifact(run_id, None, artifact.get("kind") or "file", path, artifact)
        if output_dir and output_dir.is_dir():
            for path in sorted(output_dir.glob("*.png")):
                if str(path) in seen:
                    continue
                self._artifact(run_id, None, "image", path, {"role": "file"})
        run = self.store.get("runs", run_id) or {}
        iid = run.get("interaction_id")
        terminal = {"succeeded": "run_completed", "failed": "run_failed", "cancelled": "run_cancelled"}.get(state)
        if iid and terminal:
            summary = (measurements or {}).get("summary") if isinstance(measurements, dict) else None
            self._emit(
                terminal,
                refs={"run_id": run_id, "state": state, "experiment_id": run.get("experiment_id")},
                payload={"error": error, "summary": summary},
                interaction_id=iid,
                call_id=run.get("call_id"),
                idempotency_key=f"run_terminal:{run_id}:{state}",
            )

    def _validate(self, experiment: dict) -> dict:
        spec = experiment["spec"]
        dataset = self._dataset(experiment["dataset_id"])["spec"] if experiment["dataset_id"] else None
        study = self._study(experiment["study_id"])["spec"]
        config = dict(spec.get("config") or {})
        by_id = {row["id"]: row for row in self._extension_rows()}
        missing = [item for item in (spec.get("extensions") or []) if item not in by_id]
        report = validate_config(
            experiment["workflow"],
            config,
            dataset,
            extensions={row["name"]: row for row in by_id.values()},
            study=study,
            images_used=self._images_used(experiment["study_id"]),
            has_baseline=self._has_succeeded(experiment["study_id"], "baseline"),
            has_zero=self._has_zero(experiment["study_id"]),
            split_access=self.store.query(
                "SELECT * FROM split_access WHERE dataset_id = ?",
                (experiment["dataset_id"],),
            )
            if experiment["dataset_id"]
            else [],
        )
        if missing:
            report["errors"].append(f"unknown extensions {missing}")
            report["ok"] = False
        train_id = config.get("training_dataset_id")
        if train_id:
            try:
                self._dataset(train_id)
            except AgentError as exc:
                report["errors"].append(str(exc))
                report["ok"] = False
        return report

    def _provenance(self, experiment: dict, report: dict) -> dict:
        spec = experiment["spec"]
        dataset = self._dataset(experiment["dataset_id"]) if experiment["dataset_id"] else None
        extensions = []
        for extension_id in spec.get("extensions") or []:
            row = self.store.get("extensions", extension_id)
            if not row:
                continue
            observed = sha256_file(Path(row["source_path"])) if Path(row["source_path"]).is_file() else None
            extensions.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "origin": row["origin"],
                    "declared_author": row["declared_author"],
                    "declared_sha256": row["source_sha256"],
                    "observed_sha256": observed,
                    "observed_change": observed != row["source_sha256"],
                    "status": row["status"],
                    "validation": load(row["validation_json"]),
                }
            )
        return {
            "execution_backend": "injected_test_runner" if self._runners else "toolkit_runner",
            "runner_origin": "toolkit_builtin",
            "git": git_snapshot(package_root()),
            "dataset": None
            if dataset is None
            else {
                "dataset_id": dataset["id"],
                "version": dataset["version"],
                "content_hash": dataset["content_hash"],
                "agent_generated_prompts": dataset["spec"].get("agent_generated_prompts"),
            },
            "agent_influenced": {
                "prompts": bool(dataset and dataset["spec"].get("agent_generated_prompts")),
                "configuration": bool(spec.get("agent_selected_config")),
                "metric_code": any(item["origin"] == "agent_generated_extension" for item in extensions),
                "intervention_code": any(item["origin"] == "agent_generated_extension" for item in extensions),
            },
            "extensions": extensions,
            "model_key": (report.get("resolved") or {}).get("model_key"),
            "estimate": report.get("estimate"),
            "scope_note": "Records this service call only. External uninstrumented work is outside this log.",
        }

    def _bundle(self, study_id: str) -> dict:
        study = self._study(study_id)
        experiments = []
        for row in self.store.query("SELECT * FROM experiments WHERE study_id = ? ORDER BY created_at", (study_id,)):
            item = dict(row)
            item["spec"] = load(row["spec_json"])
            experiments.append(item)
        runs = []
        for experiment in experiments:
            for row in self.store.query("SELECT id FROM runs WHERE experiment_id = ? ORDER BY created_at", (experiment["id"],)):
                runs.append(self.get_run(row["id"]))
        return {
            "study": study,
            "hypotheses": self._decoded_table(
                "SELECT * FROM hypotheses WHERE study_id = ? ORDER BY created_at",
                (study_id,),
                "spec_json",
                "spec",
            ),
            "datasets": self._decoded_table(
                "SELECT * FROM datasets WHERE study_id = ? ORDER BY created_at",
                (study_id,),
                "spec_json",
                "spec",
            ),
            "experiments": experiments,
            "runs": runs,
            "validations": [
                {**row, "report": load(row["report_json"])}
                for row in self.store.query(
                    "SELECT v.* FROM validations v JOIN experiments e ON e.id = v.experiment_id WHERE e.study_id = ?",
                    (study_id,),
                )
            ],
            "evaluations": [
                {
                    **row,
                    "protocol": load(row["protocol_json"]),
                    "detail": load(row["detail_json"]),
                    "manual_review": (load(row["detail_json"]) or {}).get("manual_review"),
                    "reuse": bool(row["reuse"]),
                }
                for row in self.store.query("SELECT * FROM evaluations WHERE study_id = ?", (study_id,))
            ],
            "comparisons": [
                {**row, "spec": load(row["spec_json"]), "result": load(row["result_json"])}
                for row in self.store.query("SELECT * FROM comparisons WHERE study_id = ?", (study_id,))
            ],
            "interpretations": [
                {**row, "evidence_ids": load(row["evidence_ids_json"])}
                for row in self.store.query("SELECT * FROM interpretations WHERE study_id = ?", (study_id,))
            ],
            "extensions": self._extension_rows(),
        }

    def _decoded_table(self, sql, params, src, dest):
        rows = []
        for row in self.store.query(sql, params):
            item = dict(row)
            item[dest] = load(row[src])
            rows.append(item)
        return rows

    def _study(self, study_id: str) -> dict:
        row = self.store.get("studies", study_id)
        if row is None:
            raise AgentError(f"unknown study {study_id}", code="not_found")
        row["spec"] = load(row["spec_json"])
        row["id"] = row["id"]
        return row

    def _dataset(self, dataset_id: str) -> dict:
        row = self.store.get("datasets", dataset_id)
        if row is None:
            raise AgentError(f"unknown dataset {dataset_id}", code="not_found")
        row["spec"] = load(row["spec_json"])
        return row

    def _hypothesis(self, hypothesis_id: str) -> dict:
        row = self.store.get("hypotheses", hypothesis_id)
        if row is None:
            raise AgentError(f"unknown hypothesis {hypothesis_id}", code="not_found")
        row["spec"] = load(row["spec_json"])
        return row

    def _experiment(self, experiment_id: str) -> dict:
        row = self.store.get("experiments", experiment_id)
        if row is None:
            raise AgentError(f"unknown experiment {experiment_id}", code="not_found")
        row["spec"] = load(row["spec_json"])
        return row

    def _extension_rows(self) -> list[dict]:
        rows = []
        for row in self.store.query("SELECT * FROM extensions ORDER BY created_at"):
            item = dict(row)
            item["validation"] = load(row["validation_json"])
            item["dependencies"] = load(row["dependencies_json"])
            rows.append(item)
        return rows

    def _extension_index(self) -> dict:
        return {row["name"]: row for row in self._extension_rows()}

    def _split_was_evaluated(self, dataset_id: str, split: str) -> bool:
        rows = self.store.query(
            "SELECT id FROM split_access WHERE dataset_id = ? AND split = ? AND purpose = 'evaluation'",
            (dataset_id, split),
        )
        return bool(rows)

    def _images_used(self, study_id: str) -> int:
        total = 0
        for experiment in self.store.query("SELECT id FROM experiments WHERE study_id = ?", (study_id,)):
            for run in self.store.query("SELECT state, measurements_json FROM runs WHERE experiment_id = ?", (experiment["id"],)):
                if run["state"] not in {"succeeded", "cancelled"}:
                    continue
                summary = ((load(run["measurements_json"]) or {}).get("summary") or {})
                total += int(summary.get("n_images") or 0)
        return total

    def _has_succeeded(self, study_id: str, workflow: str) -> bool:
        rows = self.store.query(
            "SELECT r.id FROM runs r JOIN experiments e ON e.id = r.experiment_id "
            "WHERE e.study_id = ? AND e.workflow = ? AND r.state = 'succeeded'",
            (study_id, workflow),
        )
        return bool(rows)

    def _has_zero(self, study_id: str) -> bool:
        for experiment in self.store.query("SELECT id, spec_json, workflow FROM experiments WHERE study_id = ?", (study_id,)):
            spec = load(experiment["spec_json"])
            config = spec.get("config") or {}
            if experiment["workflow"] == "steer" and float(config.get("alpha") or 0) == 0:
                if self.store.query("SELECT id FROM runs WHERE experiment_id = ? AND state = 'succeeded'", (experiment["id"],)):
                    return True
            if experiment["workflow"] == "localise" and float(config.get("factor") or 0) == 1:
                if self.store.query("SELECT id FROM runs WHERE experiment_id = ? AND state = 'succeeded'", (experiment["id"],)):
                    return True
        return False

    def _runs_for_query(self, query: dict) -> list[dict]:
        if query.get("run_id"):
            return [self.get_run(query["run_id"])]
        if query.get("study_id"):
            return self._bundle(query["study_id"])["runs"]
        raise AgentError("inspect_evidence needs run_id or study_id")

    def _artifact(self, run_id, study_id, kind, path, meta) -> None:
        if path is None:
            return
        self.store.insert(
            "artifacts",
            {
                "id": new_id("art"),
                "run_id": run_id,
                "study_id": study_id,
                "kind": kind,
                "path": str(path),
                "meta_json": dump(meta or {}),
                "created_at": utcnow(),
            },
        )

    def _save_comparison(self, study_id: str, spec: dict, result: dict) -> dict:
        comparison_id = new_id("cmp")
        self.store.insert(
            "comparisons",
            {
                "id": comparison_id,
                "study_id": study_id,
                "spec_json": dump(spec),
                "result_json": dump(result),
                "created_at": utcnow(),
            },
        )
        return {"comparison_id": comparison_id}


def _score_prediction(prediction: dict, rows: list[dict]) -> dict:
    metric = prediction.get("metric")
    flags = []
    unclear = []
    for row in rows:
        value = _row_metric(row, metric)
        if value is None:
            unclear.append(row.get("example_id") or row.get("prompt_id"))
            flags.append(None)
        else:
            flags.append(bool(value) if isinstance(value, bool) else value)
    n = len(rows)
    numeric = [value for value in flags if isinstance(value, (int, float)) and not isinstance(value, bool)]
    bools = [value for value in flags if isinstance(value, bool)]
    if bools or any(value is None for value in flags):
        rate = (sum(1 for value in bools if value) / n) if n else None
        observed = rate
    elif numeric:
        observed = sum(numeric) / len(numeric)
    else:
        observed = None
    min_n = int(prediction.get("min_n") or 1)
    relation = prediction.get("relation") or "gt"
    threshold = prediction.get("threshold")
    if n < min_n or observed is None:
        outcome = "inconclusive"
    elif relation == "gt":
        outcome = "met" if observed > threshold else "not_met"
    elif relation == "lt":
        outcome = "met" if observed < threshold else "not_met"
    elif relation == "eq":
        outcome = "met" if observed == threshold else "not_met"
    else:
        outcome = "inconclusive"
    return {
        "id": prediction.get("id"),
        "metric": metric,
        "n": n,
        "n_unclear_or_missing": len(unclear),
        "unclear_ids": unclear,
        "observed": observed,
        "threshold": threshold,
        "relation": relation,
        "outcome": outcome,
        "denominator": "all selected rows",
    }


def _row_metric(row: dict, metric: str):
    if metric in row:
        return row[metric]
    metrics = row.get("metrics") or {}
    if metric in metrics:
        return metrics[metric]
    return None


def _coerce_envelope(workflow: str, output_dir: Path, result) -> dict:
    if isinstance(result, dict) and "per_example" in result:
        result.setdefault("workflow", workflow)
        result.setdefault("summary", {})
        result["summary"].setdefault("n_images", len(result["per_example"]))
        result.setdefault("artifacts", [])
        result.setdefault("warnings", [])
        return result
    envelope_path = output_dir / "envelope.json"
    if envelope_path.is_file():
        return json_load(envelope_path)
    metrics = {}
    metrics_path = output_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = json_load(metrics_path)
    images = sorted(output_dir.glob("*.png"))
    return {
        "workflow": workflow,
        "summary": {"n_images": len(images), "metrics": _scalars(metrics)},
        "per_example": [],
        "artifacts": [{"kind": "image", "path": str(path), "role": "output"} for path in images]
        + ([{"kind": "metrics", "path": str(metrics_path), "role": "measurements"}] if metrics_path.is_file() else []),
        "warnings": [],
        "output_dir": str(result.get("output_dir") if isinstance(result, dict) else output_dir),
    }


def json_load(path: Path):
    import json

    return json.loads(path.read_text())


def _scalars(metrics: dict) -> dict:
    flat = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[key] = value
    return flat


def _preview(path: str | None) -> dict | None:
    if not path:
        return None
    file = Path(path)
    if not file.is_file():
        return {"path": path, "missing": True}
    payload = {"path": path, "bytes": file.stat().st_size}
    if file.stat().st_size <= 65536:
        payload["preview_base64"] = base64.b64encode(file.read_bytes()).decode("ascii")
    return payload
