"""Errors raised by the pipeline, so callers can tell bad requests from broken setups."""


class PipelineError(Exception):
    """Base class of every error raised by the inference pipeline."""


class InvalidInputError(PipelineError):
    """The request itself is unusable (missing file, wrong shape or type)."""


class ModelLoadError(PipelineError):
    """The model cannot be built or its weights cannot be loaded."""


class DeviceUnavailableError(PipelineError):
    """The requested hardware is not available on this machine."""
