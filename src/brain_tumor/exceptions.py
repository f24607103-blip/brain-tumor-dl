"""Project-specific exception types, so callers can give users actionable messages."""

from __future__ import annotations


class BrainTumorError(Exception):
    """Base class for all errors raised deliberately by this package."""


class ConfigError(BrainTumorError):
    """The configuration file or an override is invalid."""


class DatasetNotFoundError(BrainTumorError, FileNotFoundError):
    """The preprocessed dataset cache or the raw dataset could not be found."""


class DatasetFormatError(BrainTumorError, ValueError):
    """A dataset file exists but its contents are not in the expected format."""


class DataDownloadError(BrainTumorError, RuntimeError):
    """Downloading or unpacking the dataset failed."""


class CheckpointNotFoundError(BrainTumorError, FileNotFoundError):
    """No model checkpoint exists at the expected location(s)."""


class CheckpointMismatchError(BrainTumorError, RuntimeError):
    """A checkpoint exists but does not match the model architecture."""
