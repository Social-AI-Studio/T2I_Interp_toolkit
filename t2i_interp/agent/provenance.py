"""Code and data provenance recorded for every service-issued run.

Declared authorship and observed tree state are stored separately. A hash is
not treated as an author. This covers calls made through the service; it does
not observe uninstrumented work outside the interface.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ORIGINS = (
    "toolkit_builtin",
    "user_extension",
    "agent_generated_extension",
    "unknown",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_snapshot(root: Path) -> dict:
    """Observed git state. Missing git is recorded as unknown, not guessed."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"commit": None, "dirty": None, "status": None, "observation": f"unknown: {exc}"}
    lines = [line for line in status.splitlines() if line.strip()]
    return {
        "commit": commit,
        "dirty": bool(lines),
        "status": "\n".join(lines[:80]),
        "observation": "git status at run submission",
    }


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]
