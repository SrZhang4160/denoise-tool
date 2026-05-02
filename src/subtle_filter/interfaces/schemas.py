"""API request and response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class JobSubmission(BaseModel):
    """Request body for creating a processing job."""

    source_dir: str
    dest_dir: str
    config: dict[str, Any] = Field(default_factory=dict)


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
    error: str | None = None
    files_written: int | None = None
