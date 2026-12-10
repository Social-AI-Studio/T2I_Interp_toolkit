"""Errors for the experiment service. Runners are not invoked for these."""


class AgentError(Exception):
    def __init__(self, message: str, code: str = "invalid"):
        super().__init__(message)
        self.code = code


class ExperimentCancelled(Exception):
    """Raised when a run observes a cancellation request at a checkpoint."""
