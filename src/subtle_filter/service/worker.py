"""Background worker for queued DICOM processing jobs."""

from __future__ import annotations

import logging
from threading import Event, Thread

from subtle_filter.pipeline import process_dicom_series
from subtle_filter.service.jobs import JobStatus, JobStore
from subtle_filter.service.queue import JobQueue

LOGGER = logging.getLogger(__name__)


class JobWorker:
    """Single-process background worker.

    The in-memory implementation is intentionally small for the challenge.
    The queue/store boundary is the replacement point for Redis/Celery/RQ/SQS.
    """

    def __init__(self, store: JobStore, queue: JobQueue) -> None:
        self._store = store
        self._queue = queue
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = Thread(target=self._run, name="subtle-filter-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get()
            try:
                record = self._store.get(job_id)
                if record is None:
                    continue
                self._store.update(job_id, status=JobStatus.RUNNING)
                result = process_dicom_series(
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
