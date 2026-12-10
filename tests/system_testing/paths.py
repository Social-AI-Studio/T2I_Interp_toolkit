from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DR_ROOT = Path(__file__).resolve().parents[2]
if str(DR_ROOT) not in sys.path:
    sys.path.insert(0, str(DR_ROOT))
os.chdir(DR_ROOT)

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SCRIPTS_DIR = Path(__file__).resolve().parent
TEX_PATH = Path("/raid/nirmal/toolkit/overleaf/evaluation.tex")
NAACL_TEX = Path("/raid/nirmal/toolkit/overleaf/NAACL/evaluation.tex")

import torch


def _gpu_free_smi() -> dict[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        free = {}
        for line in out.strip().splitlines():
            idx, mem = [p.strip() for p in line.split(",")]
            free[int(idx)] = int(mem)
        return free
    except Exception:
        return {}


def _gpu_free_torch(i: int) -> int:
    free, _ = torch.cuda.mem_get_info(i)
    return int(free)


def pick_device() -> str:
    forced = os.environ.get("SYSTEM_EVAL_DEVICE")
    if forced:
        return forced
    if not torch.cuda.is_available():
        return "cpu"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in (None, "") and torch.cuda.device_count() == 1:
        return "cuda:0"
    smi = _gpu_free_smi()
    if smi:
        idx = max(smi, key=smi.get)
        return f"cuda:{idx}"
    idx = max(range(torch.cuda.device_count()), key=_gpu_free_torch)
    return f"cuda:{idx}"


DEVICE = pick_device()


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=DR_ROOT, text=True).strip()


def dump(name: str, obj) -> Path:
    path = ART / name
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def collect_environment() -> dict:
    gpu_memory = {}
    if torch.cuda.is_available():
        smi = _gpu_free_smi()
        for i in range(torch.cuda.device_count()):
            free_mib = smi.get(i)
            gpu_memory[i] = {
                "name": torch.cuda.get_device_name(i),
                "free_gib": round((free_mib / 1024) if free_mib is not None else _gpu_free_torch(i) / 1024**3, 2),
                "total_gib": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
            }
    env = {
        "git_sha": git_sha(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "diffusers": __import__("diffusers").__version__,
        "nnsight": __import__("nnsight").__version__,
        "nnsight_file": __import__("nnsight").__file__,
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(DEVICE) if DEVICE.startswith("cuda") else DEVICE,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_memory": gpu_memory,
        "scripts_dir": str(SCRIPTS_DIR),
    }
    dump("environment.json", env)
    return env


ENV = collect_environment()
