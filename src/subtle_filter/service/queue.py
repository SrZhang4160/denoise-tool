"""Lightweight queue abstraction for service jobs."""

from queue import Empty, Queue


class JobQueue:
    """Thin wrapper around a thread-safe in-memory queue."""

    def __init__(self) -> None:
        self._queue: Queue[str] = Queue()

    def put(self, job_id: str) -> None:
        self._queue.put(job_id)

    def get(self, timeout: float | None = None) -> str | None:
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def task_done(self) -> None:
        self._queue.task_done()

    def size(self) -> int:
        return self._queue.qsize()
