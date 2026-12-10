from __future__ import annotations

import sys

from .paths import ART, DEVICE, DR_ROOT


def run_paper_agreement() -> dict:
    scripts = DR_ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from paper_agreement.run import run_paper_agreement as _run

    return _run(out_dir=ART, device=DEVICE)
