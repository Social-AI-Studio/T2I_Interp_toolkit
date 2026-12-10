"""SQLite records for studies, hypotheses, datasets, experiments, and runs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def dump(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def load(value):
    if value is None:
        return None
    return json.loads(value)


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS studies (
              id TEXT PRIMARY KEY, spec_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS datasets (
              id TEXT PRIMARY KEY, study_id TEXT NOT NULL, name TEXT NOT NULL,
              version INTEGER NOT NULL, content_hash TEXT NOT NULL,
              spec_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hypotheses (
              id TEXT PRIMARY KEY, study_id TEXT NOT NULL, lineage_id TEXT NOT NULL,
              version INTEGER NOT NULL, revises TEXT, frozen INTEGER NOT NULL DEFAULT 0,
              spec_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS experiments (
              id TEXT PRIMARY KEY, study_id TEXT NOT NULL, hypothesis_id TEXT,
              dataset_id TEXT, version INTEGER NOT NULL, workflow TEXT NOT NULL,
              spec_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
              id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, idempotency_key TEXT NOT NULL,
              attempt INTEGER NOT NULL, parent_run_id TEXT, state TEXT NOT NULL,
              requested_json TEXT NOT NULL, resolved_json TEXT, provenance_json TEXT,
              measurements_json TEXT, warnings_json TEXT, error TEXT,
              cancel_requested INTEGER NOT NULL DEFAULT 0, follow_up_reason TEXT,
              started_at TEXT, ended_at TEXT, created_at TEXT NOT NULL, resource_json TEXT,
              UNIQUE(experiment_id, idempotency_key)
            );
            CREATE TABLE IF NOT EXISTS artifacts (
              id TEXT PRIMARY KEY, run_id TEXT, study_id TEXT, kind TEXT,
              path TEXT, meta_json TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS extensions (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, origin TEXT NOT NULL,
              declared_author TEXT, source_path TEXT NOT NULL, source_sha256 TEXT NOT NULL,
              dependencies_json TEXT, validation_json TEXT, status TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evaluations (
              id TEXT PRIMARY KEY, study_id TEXT NOT NULL, hypothesis_id TEXT NOT NULL,
              run_id TEXT NOT NULL, split TEXT NOT NULL, protocol_json TEXT NOT NULL,
              outcome TEXT NOT NULL, detail_json TEXT NOT NULL, reuse INTEGER NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interpretations (
              id TEXT PRIMARY KEY, study_id TEXT NOT NULL, text TEXT NOT NULL,
              empirical_status TEXT NOT NULL, evidence_ids_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS split_access (
              id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, split TEXT NOT NULL,
              purpose TEXT NOT NULL, experiment_id TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS validations (
              id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, ok INTEGER NOT NULL,
              report_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS comparisons (
              id TEXT PRIMARY KEY, study_id TEXT NOT NULL, spec_json TEXT NOT NULL,
              result_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interactions (
              id TEXT PRIMARY KEY,
              study_id TEXT NOT NULL,
              created_at TEXT NOT NULL,
              host_session TEXT,
              capture_mode TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interaction_events (
              id TEXT PRIMARY KEY,
              interaction_id TEXT NOT NULL,
              sequence INTEGER NOT NULL,
              created_at TEXT NOT NULL,
              event_type TEXT NOT NULL,
              actor TEXT NOT NULL,
              source TEXT NOT NULL,
              parent_event_id TEXT,
              idempotency_key TEXT,
              call_id TEXT,
              payload_json TEXT NOT NULL,
              UNIQUE(interaction_id, sequence),
              UNIQUE(interaction_id, idempotency_key)
            );
            """
        )
        self._ensure_column("experiments", "interaction_id", "TEXT")
        self._ensure_column("runs", "interaction_id", "TEXT")
        self._ensure_column("runs", "call_id", "TEXT")
        self.conn.commit()

    def _ensure_column(self, table: str, column: str, decl: str) -> None:
        cols = [row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()]
        if column not in cols:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def reconcile_unfinished(self) -> list[str]:
        """Runs left in ``running`` did not finish. Do not mark them succeeded."""
        with self._lock:
            rows = self.conn.execute("SELECT id FROM runs WHERE state = 'running'").fetchall()
            ids = [row["id"] for row in rows]
            now = utcnow()
            for run_id in ids:
                self.conn.execute(
                    "UPDATE runs SET state = 'failed', ended_at = ?, error = ? WHERE id = ?",
                    (
                        now,
                        "reconciled after restart: the run was unfinished and was not treated as successful",
                        run_id,
                    ),
                )
            self.conn.commit()
            return ids

    def insert(self, table: str, row: dict) -> None:
        keys = list(row)
        sql = f"INSERT INTO {table} ({', '.join(keys)}) VALUES ({', '.join('?' for _ in keys)})"
        with self._lock:
            self.conn.execute(sql, [row[key] for key in keys])
            self.conn.commit()

    def get(self, table: str, row_id: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
        return dict(row) if row else None

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def execute(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self.conn.execute(sql, params)
            self.conn.commit()

    def find_run(self, experiment_id: str, key: str) -> dict | None:
        rows = self.query(
            "SELECT * FROM runs WHERE experiment_id = ? AND idempotency_key = ?",
            (experiment_id, key),
        )
        return rows[0] if rows else None

    def claim_next(self) -> dict | None:
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            row = self.conn.execute(
                "SELECT * FROM runs WHERE state = 'queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                self.conn.commit()
                return None
            if row["cancel_requested"]:
                self.conn.execute(
                    "UPDATE runs SET state = 'cancelled', ended_at = ?, error = ? WHERE id = ?",
                    (utcnow(), "cancelled while queued", row["id"]),
                )
                self.conn.commit()
                return {"id": row["id"], "skipped": True}
            self.conn.execute(
                "UPDATE runs SET state = 'running', started_at = ? WHERE id = ?",
                (utcnow(), row["id"]),
            )
            self.conn.commit()
            return dict(row)

    def append_interaction_event(self, interaction_id: str, event: dict) -> tuple[dict, bool]:
        """Insert one event. Returns ``(row, replay)``. Sequence is allocated here."""
        import sqlite3 as _sqlite3

        key = event.get("idempotency_key") or None
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            if key:
                existing = self.conn.execute(
                    "SELECT * FROM interaction_events WHERE interaction_id = ? AND idempotency_key = ?",
                    (interaction_id, key),
                ).fetchone()
                if existing:
                    self.conn.commit()
                    return dict(existing), True
            nxt = self.conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM interaction_events WHERE interaction_id = ?",
                (interaction_id,),
            ).fetchone()[0]
            event_id = event.get("id") or new_id("iev")
            row = {
                "id": event_id,
                "interaction_id": interaction_id,
                "sequence": nxt,
                "created_at": event.get("created_at") or utcnow(),
                "event_type": event["event_type"],
                "actor": event.get("actor") or "unknown",
                "source": event.get("source") or "unknown",
                "parent_event_id": event.get("parent_event_id"),
                "idempotency_key": key,
                "call_id": event.get("call_id"),
                "payload_json": dump(event.get("payload") or {}),
            }
            try:
                keys = list(row)
                self.conn.execute(
                    f"INSERT INTO interaction_events ({', '.join(keys)}) VALUES ({', '.join('?' for _ in keys)})",
                    [row[k] for k in keys],
                )
                self.conn.commit()
            except _sqlite3.IntegrityError:
                self.conn.rollback()
                if key:
                    existing = self.conn.execute(
                        "SELECT * FROM interaction_events WHERE interaction_id = ? AND idempotency_key = ?",
                        (interaction_id, key),
                    ).fetchone()
                    if existing:
                        return dict(existing), True
                raise
            return row, False

