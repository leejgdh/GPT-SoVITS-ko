from __future__ import annotations


class TTSServiceError(Exception):
    pass


class ConfigError(TTSServiceError):
    pass


class VoiceNotFoundError(TTSServiceError):
    pass


class VoiceLoadError(TTSServiceError):
    pass


class SynthesisError(TTSServiceError):
    pass


class SynthesisSuspendedError(TTSServiceError):
    pass


class AudioEncodingError(TTSServiceError):
    pass


class VoiceExistsError(TTSServiceError):
    pass


class VoiceBusyError(TTSServiceError):
    pass


class UnsupportedFileError(TTSServiceError):
    pass


class StageFileExistsError(TTSServiceError):
    pass


class InvalidFileNameError(TTSServiceError):
    pass


class InvalidLabelListError(TTSServiceError):
    pass


class SpeechRecognitionError(TTSServiceError):
    pass


class LeftoverSlicesError(TTSServiceError):
    pass


class CleanupError(TTSServiceError):
    pass


__all__ = [
    "TTSServiceError",
    "ConfigError",
    "VoiceNotFoundError",
    "VoiceLoadError",
    "SynthesisError",
    "SynthesisSuspendedError",
    "AudioEncodingError",
    "VoiceExistsError",
    "VoiceBusyError",
    "UnsupportedFileError",
    "StageFileExistsError",
    "InvalidFileNameError",
    "InvalidLabelListError",
    "SpeechRecognitionError",
    "LeftoverSlicesError",
    "CleanupError",
]
