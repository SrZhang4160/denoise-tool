"""Lightweight queue abstraction for service jobs."""

from __future__ import annotations

from queue import Queue


class JobQueue:
    """Thin wrapper around a thread-safe in-memory queue."""

    def __init__(self) -> None:
        self._queue: Queue[str] = Queue()

    def put(self, job_id: str) -> None:
        self._queue.put(job_id)

    def get(self) -> str:
        return self._queue.get()

    def task_done(self) -> None:
        self._queue.task_done()
