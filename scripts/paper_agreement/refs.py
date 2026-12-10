from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DR_ROOT = Path(__file__).resolve().parents[2]
PAPER_REFS_DIR = DR_ROOT / ".paper_refs"

PAPER_REFS = {
    "cross-attention-interventions": {
        "url": "https://github.com/MaishaMaliha1/cross-attention-interventions.git",
        "sha": "2c198977db2c39efad27570c571161e9099e554b",
        "pythonpath": "src",
        "used_for": "Targeted head ablation (to_out column-zero / MaskingProcessor)",
    },
    "CASteer": {
        "url": "https://github.com/Atmyre/CASteer.git",
        "sha": "135912a555a8606c01f55843c738cf8062319ed7",
        "pythonpath": ".",
        "used_for": "Matched concept erasure (CrossAttentionOutputSteering)",
    },
    "sdxl-unbox": {
        "url": "https://github.com/surkovv/sdxl-unbox.git",
        "sha": "4152bc9eefff35bf124938dc620f8e5747766af3",
        "pythonpath": ".",
        "used_for": "SAE add_feature via HookedStableDiffusionXLPipeline",
    },
}


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    return subprocess.check_output(cmd, cwd=cwd, text=True).strip()


def _ensure_one(name: str, spec: dict, dest_root: Path) -> Path:
    dest = dest_root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        print(f"cloning {spec['url']} -> {dest}", flush=True)
        subprocess.check_call(["git", "clone", spec["url"], str(dest)])
    sha = _run(["git", "rev-parse", "HEAD"], cwd=dest)
    if sha != spec["sha"]:
        print(f"checking out {name} @{spec['sha'][:7]}", flush=True)
        subprocess.check_call(["git", "fetch", "origin"], cwd=dest)
        subprocess.check_call(["git", "checkout", spec["sha"]], cwd=dest)
    print(f"{name} @{_run(['git', 'rev-parse', '--short', 'HEAD'], cwd=dest)}  {dest}", flush=True)
    return dest


def ensure_refs(dest_root: Path | None = None, add_to_sys_path: bool = True) -> dict[str, Path]:
    """Clone/checkout pinned paper repos under ``.paper_refs/`` and put them on ``sys.path``."""
    dest_root = dest_root or PAPER_REFS_DIR
    paths = {}
    for name, spec in PAPER_REFS.items():
        repo = _ensure_one(name, spec, dest_root)
        paths[name] = repo
        extra = repo / spec["pythonpath"] if spec["pythonpath"] != "." else repo
        extra_s = str(extra.resolve())
        if add_to_sys_path and extra_s not in sys.path:
            sys.path.insert(0, extra_s)
    return paths
