"""FastAPI app for queued CT filtering jobs.

This service exposes a small DICOM filtering pipeline over HTTP:

    submit DICOM filtering job  -> POST /jobs
    queue and process job       -> JobQueue -> JobWorker -> DICOM processor
    check filtering status      -> GET /jobs/{job_id}

Functional requirements:
- Submit DICOM batch jobs with source, destination, and filter config.
- Return a ``job_id`` immediately while processing continues in the background.
- Allow status polling and additional submissions while other jobs run.

Jobs are stored and queued in memory for this lightweight challenge service.
A production deployment should externalize state and queue ownership before running multiple API replicas.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from subtle_filter.interfaces.schemas import JobCreated, JobStatusResponse, JobSubmission
from subtle_filter.pipeline.processor import ProcessingResult
from subtle_filter.service.jobs import JobStore
from subtle_filter.service.queue import JobQueue
from subtle_filter.service.worker import JobWorker, Processor


def create_app(processor: Processor | None = None) -> FastAPI:
    """Create the HTTP service app and start its background worker."""

    store = JobStore()
    queue = JobQueue()
    worker = JobWorker(store, queue, processor=processor or _default_processor)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(title="Subtle Filter Service", lifespan=lifespan)
    app.state.job_store = store
    app.state.job_queue = queue
    app.state.worker = worker

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.post("/jobs", response_model=JobCreated)
    def submit_job(request: JobSubmission) -> JobCreated:
        config = request.config.to_domain()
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
            created_at=record.created_at,
            updated_at=record.updated_at,
            error=record.error,
            files_written=record.files_written,
        )

    return app


def _default_processor(*args: object, **kwargs: object) -> ProcessingResult:
    from subtle_filter.pipeline import process_dicom_series

    return process_dicom_series(*args, **kwargs)
