"""API request and response schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from subtle_filter.config import FilterConfig
from subtle_filter.core.types import DenoiseBackend


class FilterConfigRequest(BaseModel):
    """Inline filter configuration supplied with a job request."""

    model_config = ConfigDict(extra="forbid")

    window_shape: tuple[int, int, int] = (1, 1, 0)
    keep_fraction: float = Field(default=0.5, gt=0, le=1)
    backend: DenoiseBackend = DenoiseBackend.NUMBA
    processed_series_suffix: str = "DNE-ALRM denoised"

    @field_validator("window_shape")
    @classmethod
    def validate_window_shape(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(radius < 0 for radius in value):
            raise ValueError("window_shape radii must be non-negative")
        return value

    def to_domain(self) -> FilterConfig:
        return FilterConfig.from_mapping(self.model_dump())


class JobSubmission(BaseModel):
    """Request body for creating a processing job."""

    source_dir: str
    dest_dir: str
    config: FilterConfigRequest = Field(default_factory=FilterConfigRequest)


class JobCreated(BaseModel):
    """Response returned after a job is queued."""

    job_id: str
    status: str


class JobStatusResponse(BaseModel):
    """Response returned for job status lookups."""

    job_id: str
    status: str
    source_dir: str
    dest_dir: str
    created_at: datetime
    updated_at: datetime
    error: str | None = None
    files_written: int | None = None
