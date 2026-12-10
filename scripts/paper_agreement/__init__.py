"""Numerical agreement vs paper-associated implementations.

Clone the pinned reference repos, then compare DreamReader ``run_with_hooks``
against the papers' own intervention functions under matched generation
settings. See ``refs.py``, ``run.py``, and ``notebooks/paper_agreement.ipynb``.
"""

from .refs import PAPER_REFS, ensure_refs
from .run import run_paper_agreement

__all__ = ["PAPER_REFS", "ensure_refs", "run_paper_agreement"]
