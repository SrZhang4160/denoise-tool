"""FastAPI application for queued CT filtering jobs."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from subtle_filter.config import FilterConfig
from subtle_filter.interfaces.schemas import JobCreated, JobStatusResponse, JobSubmission
from subtle_filter.service.jobs import JobStore
from subtle_filter.service.queue import JobQueue
from subtle_filter.service.worker import JobWorker


def create_app() -> FastAPI:
    """Create the HTTP service app and start its background worker."""

    store = JobStore()
    queue = JobQueue()
    worker = JobWorker(store, queue)
    worker.start()

    app = FastAPI(title="Subtle Filter Service")
    app.state.job_store = store
    app.state.job_queue = queue
    app.state.worker = worker

    @app.post("/jobs", response_model=JobCreated)
    def submit_job(request: JobSubmission) -> JobCreated:
        try:
            config = FilterConfig.from_mapping(request.config)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        record = store.create(request.source_dir, request.dest_dir, config)
        queue.put(record.job_id)
        return JobCreated(job_id=record.job_id, status=record.status.value)

    @app.get("/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        record = store.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="job not found")
        return JobStatusResponse(
            job_id=record.job_id,
            status=record.status.value,
            source_dir=record.source_dir,
            dest_dir=record.dest_dir,
            error=record.error,
            files_written=record.files_written,
        )

    return app
