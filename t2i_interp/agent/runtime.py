"""Per-run context shared by the worker and cooperative runners."""

from __future__ import annotations

import threading
from contextvars import ContextVar

from t2i_interp.agent.errors import ExperimentCancelled

_CTX: ContextVar[RunContext | None] = ContextVar("dreamreader_agent_run", default=None)


class RunContext:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.cancel = threading.Event()


def bind(ctx: RunContext):
    return _CTX.set(ctx)


def reset(token) -> None:
    _CTX.reset(token)


def current() -> RunContext | None:
    return _CTX.get()


def checkpoint() -> None:
    """Cooperative cancel point. Toolkit runners stop at the next boundary."""
    ctx = _CTX.get()
    if ctx is not None and ctx.cancel.is_set():
        raise ExperimentCancelled(f"run {ctx.run_id} cancelled")
