"""In-memory job records and status tracking."""

from dataclasses import dataclass
from dataclasses import field
from datetime import datetime, timezone
from enum import Enum
from threading import Lock
from uuid import uuid4

from subtle_filter.config import FilterConfig


class JobStatus(str, Enum):
    """Lifecycle states for batch processing jobs."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class JobRecord:
    """Mutable job state stored by the service."""

    job_id: str
    source_dir: str
    dest_dir: str
    config: FilterConfig
    status: JobStatus = JobStatus.PENDING
    error: str | None = None
    files_written: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class JobStore:
    """Thread-safe in-memory job store for the take-home service."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = Lock()

    def create(self, source_dir: str, dest_dir: str, config: FilterConfig) -> JobRecord:
        record = JobRecord(str(uuid4()), source_dir, dest_dir, config)
        with self._lock:
            self._jobs[record.job_id] = record
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **changes: object) -> JobRecord:
        with self._lock:
            record = self._jobs[job_id]
            for key, value in changes.items():
                setattr(record, key, value)
            record.updated_at = datetime.now(timezone.utc)
            return record

    def count(self) -> int:
        with self._lock:
            return len(self._jobs)
