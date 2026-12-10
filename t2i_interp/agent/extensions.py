"""Registered extensions are archived, not executed, by the service."""

from __future__ import annotations


class RegisteredExtensionScorer:
    """Hydra target used only so a name can sit in a runner config.

    The service does not exec extension source. ``score`` fails closed.
    """

    def __init__(self, extension_id: str):
        self.extension_id = extension_id

    def score(self, *args, **kwargs):
        raise RuntimeError(
            f"extension {self.extension_id} is archived for provenance and is not executed by the runner"
        )
