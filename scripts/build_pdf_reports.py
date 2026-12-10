#!/usr/bin/env python3
"""Build the fixed-layout PDF reports from saved outputs.

    python scripts/build_pdf_reports.py --out reports/pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_interp.reporting.workflow_reports.pdf_populate import build_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/pdf")
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    build_all(out)


if __name__ == "__main__":
    main()
