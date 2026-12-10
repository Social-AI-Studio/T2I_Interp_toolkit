#!/usr/bin/env python3
"""Regenerate reference-agreement and mapper-transfer reports from saved outputs.

No model inference. From the repository root:

    python scripts/build_experiment_reports.py
    python scripts/build_experiment_reports.py --out reports
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_interp.reporting.experiment_reports.build import build_all


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    out = build_all(args.out)
    print(out / "reference_agreement" / "report.html")
    print(out / "mapper_transfer" / "report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
