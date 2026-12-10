"""Poll GPU 2, then run NNsight system eval, then DreamReader.

Set SYSTEM_EVAL_DEVICE before importing sibling modules (DEVICE is chosen at import).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent.parent
GPU_INDEX = 2
POLL_S = 30
FREE_USED_MIB = 2048


def _log(msg: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


def gpu2_status() -> dict:
    q = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={GPU_INDEX}",
            "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used, free, total, util = [p.strip() for p in q.split(",")]
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={GPU_INDEX}",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return {
        "used_mib": int(used),
        "free_mib": int(free),
        "total_mib": int(total),
        "util": int(util),
        "apps": apps,
    }


def gpu2_free() -> bool:
    st = gpu2_status()
    no_apps = not st["apps"]
    idle_mem = st["used_mib"] < FREE_USED_MIB
    idle_util = st["util"] == 0
    _log(
        f"GPU {GPU_INDEX}: used={st['used_mib']} MiB free={st['free_mib']} MiB "
        f"util={st['util']}% apps={st['apps'] or 'none'} "
        f"free={no_apps and idle_mem and idle_util}"
    )
    return no_apps and idle_mem and idle_util


def wait_for_gpu2() -> None:
    _log(f"Waiting for cuda:{GPU_INDEX} to be free (poll every {POLL_S}s)...")
    while not gpu2_free():
        time.sleep(POLL_S)
    _log(f"cuda:{GPU_INDEX} is free")


def main() -> None:
    wait_for_gpu2()
    os.environ["SYSTEM_EVAL_DEVICE"] = f"cuda:{GPU_INDEX}"
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)

    from system_testing.agreement import run_dreamreader_agreement, run_nnsight_agreement
    from system_testing.benchmark import (
        _summarize,
        run_dreamreader_benchmark,
        run_nnsight_benchmark,
    )
    from system_testing.loc import count_loc
    from system_testing.paper_agreement import run_paper_agreement
    from system_testing.paths import ART, DEVICE, ENV
    from system_testing.portability import run_portability
    from system_testing.tests import run_test_suite

    _log(f"DEVICE={DEVICE} ART={ART} gpu={ENV.get('gpu')}")

    _log("CPU test suite")
    suite = run_test_suite()

    wait_for_gpu2()
    _log("=== NNsight agreement ===")
    run_nnsight_agreement()
    _log("=== NNsight benchmark ===")
    nn = run_nnsight_benchmark()
    _log("NNsight complete")

    _log("=== DreamReader agreement ===")
    agree = run_dreamreader_agreement()
    _log("=== DreamReader benchmark ===")
    dr = run_dreamreader_benchmark()
    bench = _summarize(nn["rows"] + dr["rows"], nn["oom"] + dr["oom"])
    _log("=== Paper-reference agreement ===")
    paper = run_paper_agreement()
    _log("=== Portability ===")
    port_rows = run_portability()
    _log("DreamReader complete")

    loc = count_loc()
    try:
        from system_testing.report import collect_counts, patch_naacl_agreement_table, write_system_eval_tex

        counts = collect_counts(suite)
        write_system_eval_tex(suite, agree, bench, port_rows, loc, counts)
        patch_naacl_agreement_table(paper)
    except Exception as exc:
        _log(f"report/LaTeX skipped: {exc}")
    _log(f"done artifacts={ART}")


if __name__ == "__main__":
    main()
