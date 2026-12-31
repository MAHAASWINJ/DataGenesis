"""Domain errors. The API maps these to HTTP status codes."""


class DataGenesisError(Exception):
    """Base class for expected, user-facing errors."""


class NotFoundError(DataGenesisError):
    pass


class ValidationError(DataGenesisError):
    pass


class IntegrityError(DataGenesisError):
    """Stored bytes no longer match their recorded checksum."""


class LeakageError(DataGenesisError):
    """Evaluation data was about to enter a training version."""
