"""TTS service exception types."""


class TTSServiceError(Exception):
    pass


class TTSConfigError(TTSServiceError):
    """Invalid configuration or unsupported request option."""


class TTSInputError(TTSServiceError):
    """Invalid synthesis input (empty / too long text)."""


class TTSCancelledError(TTSServiceError):
    """Synthesis was cancelled (barge-in)."""


class TTSBackendError(TTSServiceError):
    """Backend synthesis failure."""
