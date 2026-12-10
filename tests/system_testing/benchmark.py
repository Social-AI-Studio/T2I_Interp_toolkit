from __future__ import annotations

import json
import statistics
import time

import torch

from .dreamreader import (
    dr_baseline,
    dr_load_model,
    dr_run_ablation,
    dr_run_steering,
    dr_validate_heads,
)
from .nnsight_impl import nn_baseline, nn_load_model, nn_run_ablation, nn_run_steering, nn_validate_heads
from .paths import ART, DEVICE, ENV, dump
from .protocol import CANDIDATE_HEADS, MODEL_ID, MODEL_REVISION, PROMPTS, STEER_LAYER, Protocol, make_noise, windows_for_steps

BENCH_STEPS = 8
N_PROMPTS = 16
WARMUP = 3
REPS = 3
NN_ROWS = ART / "nnsight_benchmark_rows.json"


def _sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _reset_mem(device: str):
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


def _peak_gb(device: str) -> float:
    if not device.startswith("cuda"):
        return float("nan")
    return torch.cuda.max_memory_allocated(device) / (1024**3)


def _time_workload(fn, device: str):
    allocated_start = torch.cuda.memory_allocated(device) / (1024**3) if device.startswith("cuda") else float("nan")
    _sync(device)
    _reset_mem(device)
    t0 = time.perf_counter()
    n_images = fn()
    _sync(device)
    elapsed = time.perf_counter() - t0
    return elapsed, _peak_gb(device), n_images, allocated_start


def _bench_proto():
    proto = Protocol(device=DEVICE, steps=BENCH_STEPS)
    proto.prompts = PROMPTS[:N_PROMPTS]
    proto.windows = windows_for_steps(BENCH_STEPS)
    noise = make_noise(len(proto.prompts))
    print(f"windows={proto.windows} steps={BENCH_STEPS} prompts={len(proto.prompts)} device={DEVICE}", flush=True)
    return proto, noise


def _run_reps(impl_name: str, impls: dict, workloads: list[str]) -> tuple[list[dict], list[dict]]:
    rows, oom = [], []
    for rep in range(REPS):
        print(f"Rep {rep + 1}/{REPS} {impl_name}", flush=True)
        for workload in workloads:
            fn = impls[workload]
            try:
                elapsed, peak, n_images, allocated_start = _time_workload(fn, DEVICE)
            except torch.cuda.OutOfMemoryError as exc:
                oom.append({"rep": rep, "implementation": impl_name, "workload": workload, "error": str(exc)})
                torch.cuda.empty_cache()
                print(f"OOM {impl_name} {workload}: {exc}", flush=True)
                continue
            rows.append(
                {
                    "rep": rep,
                    "implementation": impl_name,
                    "workload": workload,
                    "images": n_images,
                    "total_time_s": elapsed,
                    "seconds_per_image": elapsed / n_images if n_images else None,
                    "peak_gpu_memory_gb": peak,
                    "allocated_at_start_gb": allocated_start,
                }
            )
            print(
                f"  {impl_name:12s} {workload:10s}  {n_images} imgs  "
                f"{elapsed:.2f}s  {elapsed / n_images:.3f}s/img  peak={peak:.2f} GiB",
                flush=True,
            )
    return rows, oom


def run_nnsight_benchmark() -> dict:
    proto, noise = _bench_proto()
    steer_vec = torch.load(ART / "steering_direction.pt", map_location="cpu", weights_only=True)
    print("Loading NNsight...", flush=True)
    nn_model = nn_load_model(DEVICE)
    proto.heads = nn_validate_heads(nn_model, CANDIDATE_HEADS)
    dump("validated_heads.json", [h.__dict__ for h in proto.heads])

    impls = {
        "ablation": lambda: nn_run_ablation(nn_model, proto, noise),
        "steering": lambda: nn_run_steering(nn_model, proto, noise, steer_vec, STEER_LAYER),
    }
    print(f"Warmup ({WARMUP} NNsight baseline calls)...", flush=True)
    lat0 = noise[0:1]
    for _ in range(WARMUP):
        nn_baseline(nn_model, proto.prompts[0], lat0, proto)

    rows, oom = _run_reps("NNsight", impls, ["ablation", "steering"])
    payload = {"rows": rows, "oom": oom, "heads": [h.__dict__ for h in proto.heads]}
    dump("nnsight_benchmark_rows.json", payload)
    del nn_model
    torch.cuda.empty_cache()
    print("NNsight benchmark done", flush=True)
    return payload


def run_dreamreader_benchmark() -> dict:
    proto, noise = _bench_proto()
    steer_vec = torch.load(ART / "steering_direction.pt", map_location="cpu", weights_only=True)
    print("Loading DreamReader...", flush=True)
    dr_model = dr_load_model(DEVICE)
    proto.heads = dr_validate_heads(dr_model, CANDIDATE_HEADS)
    dump("validated_heads.json", [h.__dict__ for h in proto.heads])

    impls = {
        "ablation": lambda: dr_run_ablation(dr_model, proto, noise),
        "steering": lambda: dr_run_steering(dr_model, proto, noise, steer_vec, STEER_LAYER),
    }
    print(f"Warmup ({WARMUP} DreamReader baseline calls)...", flush=True)
    lat0 = noise[0:1]
    for _ in range(WARMUP):
        dr_baseline(dr_model, proto.prompts[0], lat0, proto)

    rows, oom = _run_reps("DreamReader", impls, ["ablation", "steering"])
    dump("dreamreader_benchmark_rows.json", {"rows": rows, "oom": oom})
    del dr_model
    torch.cuda.empty_cache()
    print("DreamReader benchmark done", flush=True)
    return {"rows": rows, "oom": oom}


def _summarize(rows: list[dict], oom: list[dict]) -> dict:
    summary = []
    workloads = ["ablation", "steering"]
    for workload in workloads:
        by_impl = {}
        for impl_name in ("NNsight", "DreamReader"):
            times = [r["total_time_s"] for r in rows if r["workload"] == workload and r["implementation"] == impl_name]
            mems = [r["peak_gpu_memory_gb"] for r in rows if r["workload"] == workload and r["implementation"] == impl_name]
            n_imgs = next((r["images"] for r in rows if r["workload"] == workload and r["implementation"] == impl_name), None)
            if not times:
                continue
            by_impl[impl_name] = {
                "images": n_imgs,
                "mean_time_s": statistics.mean(times),
                "std_time_s": statistics.stdev(times) if len(times) > 1 else 0.0,
                "mean_s_per_image": statistics.mean(times) / n_imgs if n_imgs else None,
                "mean_peak_gpu_memory_gb": statistics.mean(mems),
                "reps": times,
            }
        diff = None
        if "DreamReader" in by_impl and "NNsight" in by_impl:
            t_dr = by_impl["DreamReader"]["mean_time_s"]
            t_nn = by_impl["NNsight"]["mean_time_s"]
            diffs = [100.0 * (a / b - 1.0) for a, b in zip(by_impl["DreamReader"]["reps"], by_impl["NNsight"]["reps"])]
            diff = {
                "runtime_difference_pct_from_means": 100.0 * (t_dr / t_nn - 1.0),
                "per_rep_runtime_difference_pct_mean": statistics.mean(diffs) if diffs else None,
                "per_rep_runtime_difference_pct_std": statistics.stdev(diffs) if len(diffs) > 1 else 0.0,
            }
        summary.append({"workload": workload, "implementations": by_impl, "runtime_difference": diff})

    n_heads = 0
    if NN_ROWS.is_file():
        n_heads = len(json.loads(NN_ROWS.read_text()).get("heads") or [])
    proto, _ = _bench_proto()
    bench = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": DEVICE,
        "gpu": ENV["gpu"],
        "steps": BENCH_STEPS,
        "n_prompts": len(proto.prompts),
        "n_heads": n_heads or len(CANDIDATE_HEADS),
        "n_windows": len(proto.windows),
        "n_alphas": len(proto.alphas),
        "windows": proto.windows,
        "alphas": proto.alphas,
        "raw": rows,
        "oom": oom,
        "summary": summary,
    }
    dump("benchmark.json", bench)
    print(json.dumps(summary, indent=2))
    return bench


def run_benchmark() -> dict:
    """NNsight first, then DreamReader. Only one model is on the GPU at a time."""
    nn = run_nnsight_benchmark()
    dr = run_dreamreader_benchmark()
    return _summarize(nn["rows"] + dr["rows"], nn["oom"] + dr["oom"])
