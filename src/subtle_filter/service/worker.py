"""Background worker for queued DICOM processing jobs."""

import logging
from pathlib import Path
from threading import Event, Thread
from typing import Protocol

from subtle_filter.config import FilterConfig
from subtle_filter.pipeline import process_dicom_series
from subtle_filter.pipeline.processor import ProcessingResult
from subtle_filter.service.jobs import JobStatus, JobStore
from subtle_filter.service.queue import JobQueue

LOGGER = logging.getLogger(__name__)


class Processor(Protocol):
    def __call__(
        self,
        source_dir: str | Path,
        dest_dir: str | Path,
        config: FilterConfig | None = None,
    ) -> ProcessingResult: ...


class JobWorker:
    """Single-process background worker.

    The in-memory implementation is intentionally small for the challenge.
    The queue/store boundary is the replacement point for Redis/Celery/RQ/SQS.
    """

    def __init__(
        self,
        store: JobStore,
        queue: JobQueue,
        processor: Processor = process_dicom_series,
    ) -> None:
        self._store = store
        self._queue = queue
        self._processor = processor
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = Thread(target=self._run, name="subtle-filter-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get(timeout=0.1)
            if job_id is None:
                continue
            try:
                record = self._store.get(job_id)
                if record is None:
                    continue
                self._store.update(job_id, status=JobStatus.RUNNING)
                result = self._processor(
                    record.source_dir,
                    record.dest_dir,
                    record.config,
                )
                self._store.update(
                    job_id,
                    status=JobStatus.COMPLETED,
                    files_written=len(result.files_written),
                )
            except Exception as exc:  # noqa: BLE001 - job errors must be captured.
                LOGGER.exception("job %s failed", job_id)
                self._store.update(job_id, status=JobStatus.FAILED, error=str(exc))
            finally:
                self._queue.task_done()
