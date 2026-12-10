from __future__ import annotations

import os
import subprocess
import sys

from .paths import DR_ROOT, ENV, dump

CLASSIFICATION = {
    "tests/unit/test_accessors.py": {"category": "unit", "scope": "ModuleAccessor and ModelWrapper"},
    "tests/unit/test_mapper.py": {"category": "unit", "scope": "AffineMapper / MLPMapper / MLPMapperTwoHeads"},
    "tests/unit/test_utils.py": {"category": "unit", "scope": "Output, BatchIterator, reshape, JSON helpers"},
    "tests/unit/test_hooks.py": {"category": "unit", "scope": "UNetAlterHook, CaptureHook, TraceDict"},
    "tests/unit/test_caa.py": {"category": "unit", "scope": "CAA fit and apply_steering"},
    "tests/unit/test_intervention.py": {"category": "unit", "scope": "AddVectorIntervention hooks"},
    "tests/unit/test_sae_manager.py": {"category": "unit", "scope": "SAEManager flatten, capture, encoder alter"},
    "tests/unit/test_t2i.py": {"category": "unit", "scope": "T2IModel dtype/device parse, resolve_accessor, dummy hooks"},
    "tests/unit/test_cli.py": {"category": "unit", "scope": "t2i dispatcher and config_dir"},
    "tests/integration/test_hooked_generation.py": {
        "category": "integration",
        "scope": "dummy T2IModel run_with_hooks / CAA / hook cleanup",
    },
    "tests/integration/test_sae_pipeline.py": {
        "category": "integration",
        "scope": "SAEManager capture and steering on dummy pipeline",
    },
    "tests/integration/test_hydra_compose.py": {
        "category": "integration",
        "scope": "Hydra compose of localisation / steer / sae / stitch configs",
    },
    "dictionary_learning/tests/unit/test_dictionary.py": {
        "category": "unit",
        "scope": "vendored SAE dictionary math",
    },
    "dictionary_learning/tests/test_end_to_end.py": {
        "category": "functional",
        "scope": "SAE training vs stored metrics using nnsight.LanguageModel",
        "comparison_kind": "external_repository",
        "external_repo": "https://github.com/saprmarks/dictionary_learning",
        "tolerance": "EVAL_TOLERANCE_PERCENT = 0.005 (0.5% relative)",
        "notes": "Upstream pins RTX 3090 + torch 2.5.1 + nnsight 0.3.7; H100 is expected to miss tolerance.",
    },
    "dictionary_learning/tests/test_pytorch_end_to_end.py": {
        "category": "functional",
        "scope": "PyTorch SAE training vs stored metrics",
        "comparison_kind": "external_repository",
        "external_repo": "https://github.com/saprmarks/dictionary_learning",
        "tolerance": "EVAL_TOLERANCE_PERCENT = 0.005",
    },
}
SCRATCH = []


def run_pytest(args: list[str]) -> dict:
    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    cmd = [sys.executable, "-m", "pytest", *args, "-q", "--tb=line", "-o", "addopts=", "-p", "no:cacheprovider"]
    proc = subprocess.run(cmd, cwd=str(DR_ROOT), text=True, capture_output=True, env=env)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-20000:],
        "stderr": proc.stderr[-8000:],
    }


def run_test_suite() -> dict:
    ignore = [f"--ignore={p}" for p in SCRATCH]
    collect = run_pytest(["--collect-only", "tests", "-m", "not slow", *ignore])
    default = run_pytest(["tests", "-m", "not slow", *ignore])
    dict_unit = run_pytest(["dictionary_learning/tests/unit/test_dictionary.py"])
    suite = {
        "environment": ENV,
        "classification": CLASSIFICATION,
        "scratch_ignored": SCRATCH,
        "collect": collect,
        "default_suite": default,
        "dictionary_unit": dict_unit,
        "functional_nnsight": "measured in the agreement cell below",
        "functional_sae_e2e": "not run (H100 + nnsight 0.8.4 vs upstream RTX 3090 / nnsight 0.3.7 pin)",
    }
    dump("test_suite.json", suite)
    print("=== default suite ===")
    print(default["stdout"])
    print(default["stderr"])
    print("returncode", default["returncode"])
    print("=== dictionary_learning unit ===")
    print(dict_unit["stdout"])
    print(dict_unit["stderr"])
    print("returncode", dict_unit["returncode"])
    return suite
