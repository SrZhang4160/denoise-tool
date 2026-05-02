from pathlib import Path
from threading import Event
from time import sleep

import pytest
from fastapi.testclient import TestClient

from subtle_filter.config import FilterConfig
from subtle_filter.interfaces.api import create_app
from subtle_filter.pipeline.processor import ProcessingResult
from subtle_filter.service.jobs import JobStatus, JobStore
from subtle_filter.service.queue import JobQueue
from subtle_filter.service.worker import JobWorker


def test_job_store_tracks_status():
    store = JobStore()
    record = store.create("source", "dest", FilterConfig())

    store.update(record.job_id, status=JobStatus.RUNNING)

    assert store.get(record.job_id).status == JobStatus.RUNNING


def test_job_queue_round_trip():
    queue = JobQueue()
    queue.put("job-1")

    assert queue.get() == "job-1"
    queue.task_done()


def test_root_redirects_to_api_docs():
    with TestClient(create_app(processor=_successful_processor), follow_redirects=False) as client:
        response = client.get("/")

    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_submit_job_returns_id_and_queues_processing():
    started = Event()
    release = Event()

    def processor(source_dir, dest_dir, config):
        started.set()
        release.wait(timeout=2)
        return ProcessingResult(
            source_dir=Path(source_dir),
            dest_dir=Path(dest_dir),
            slices_processed=1,
            files_written=[Path(dest_dir) / "slice.dcm"],
        )

    with TestClient(create_app(processor=processor)) as client:
        response = client.post(
            "/jobs",
            json={
                "source_dir": "/dicom/source",
                "dest_dir": "/dicom/dest",
                "config": {"backend": "numpy", "keep_fraction": 0.75},
            },
        )

        assert response.status_code == 200
        job_id = response.json()["job_id"]
        assert response.json()["status"] == "PENDING"

        assert started.wait(timeout=2)
        release.set()

        status = _wait_for_status(client, job_id, "COMPLETED")
        assert status["source_dir"] == "/dicom/source"
        assert status["dest_dir"] == "/dicom/dest"
        assert status["files_written"] == 1
        assert status["error"] is None
        assert "created_at" in status
        assert "updated_at" in status


def test_api_accepts_new_jobs_while_worker_is_busy():
    first_started = Event()
    release_first = Event()

    def processor(source_dir, dest_dir, config):
        if source_dir == "/source/one":
            first_started.set()
            release_first.wait(timeout=2)
        return ProcessingResult(
            source_dir=Path(source_dir),
            dest_dir=Path(dest_dir),
            slices_processed=1,
            files_written=[Path(dest_dir) / "slice.dcm"],
        )

    with TestClient(create_app(processor=processor)) as client:
        first = client.post(
            "/jobs",
            json={"source_dir": "/source/one", "dest_dir": "/dest/one"},
        )
        assert first.status_code == 200
        first_id = first.json()["job_id"]
        assert first_started.wait(timeout=2)

        second = client.post(
            "/jobs",
            json={"source_dir": "/source/two", "dest_dir": "/dest/two"},
        )
        assert second.status_code == 200
        second_id = second.json()["job_id"]

        first_status = client.get(f"/jobs/{first_id}")
        second_status = client.get(f"/jobs/{second_id}")

        assert first_status.status_code == 200
        assert first_status.json()["status"] == "RUNNING"
        assert second_status.status_code == 200
        assert second_status.json()["status"] == "PENDING"

        release_first.set()
        assert _wait_for_status(client, first_id, "COMPLETED")["files_written"] == 1
        assert _wait_for_status(client, second_id, "COMPLETED")["files_written"] == 1


def test_submit_job_rejects_invalid_inline_filter_config():
    with TestClient(create_app(processor=_successful_processor)) as client:
        response = client.post(
            "/jobs",
            json={
                "source_dir": "/source",
                "dest_dir": "/dest",
                "config": {"keep_fraction": 2.0, "unexpected": True},
            },
        )

    assert response.status_code == 422


def test_submit_job_rejects_negative_window_shape():
    with TestClient(create_app(processor=_successful_processor)) as client:
        response = client.post(
            "/jobs",
            json={
                "source_dir": "/source",
                "dest_dir": "/dest",
                "config": {"window_shape": [1, -1, 0]},
            },
        )

    assert response.status_code == 422


def test_get_job_returns_404_for_unknown_job():
    with TestClient(create_app(processor=_successful_processor)) as client:
        response = client.get("/jobs/missing")

    assert response.status_code == 404


def test_worker_marks_job_failed_when_processing_raises():
    store = JobStore()
    queue = JobQueue()

    def processor(source_dir, dest_dir, config):
        raise RuntimeError("boom")

    worker = JobWorker(store, queue, processor=processor)
    record = store.create("source", "dest", FilterConfig())

    worker.start()
    try:
        queue.put(record.job_id)
        _wait_for_store_status(store, record.job_id, JobStatus.FAILED)
    finally:
        worker.stop()

    failed = store.get(record.job_id)
    assert failed.status == JobStatus.FAILED
    assert failed.error == "boom"


def _successful_processor(source_dir, dest_dir, config):
    return ProcessingResult(
        source_dir=Path(source_dir),
        dest_dir=Path(dest_dir),
        slices_processed=1,
        files_written=[Path(dest_dir) / "slice.dcm"],
    )


def _wait_for_status(client, job_id, status):
    for _ in range(100):
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] == status:
            return payload
        sleep(0.01)
    pytest.fail(f"job {job_id} did not reach {status}")


def _wait_for_store_status(store, job_id, status):
    for _ in range(100):
        record = store.get(job_id)
        if record and record.status == status:
            return record
        sleep(0.01)
    pytest.fail(f"job {job_id} did not reach {status}")
