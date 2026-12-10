#!/usr/bin/env python3
"""Render the four workflow reports from saved outputs.

    python scripts/build_workflow_reports.py --out reports/workflows
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_interp.reporting.workflow_reports.populate import build_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/workflows", help="directory for the four reports")
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    build_all(out)


if __name__ == "__main__":
    main()
