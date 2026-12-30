class SupportAgentError(Exception):
    """Base class for expected, user-facing errors."""


class ValidationError(SupportAgentError):
    pass


class NotFoundError(SupportAgentError):
    pass
