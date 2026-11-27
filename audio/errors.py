"""Errors suitable for display in a hardware diagnostic."""


class AudioError(RuntimeError):
    """An audio operation failed."""


class AudioDeviceError(AudioError):
    """The requested endpoint is missing, ambiguous, or unusable."""


class AudioFormatError(AudioError):
    """An endpoint or WAV file does not support the requested format."""


class AudioStreamError(AudioError):
    """The selected device could not complete a stream."""


class AudioCancelled(AudioError):
    """A cancellable audio stream was stopped by the user."""
