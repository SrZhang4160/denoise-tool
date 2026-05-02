from subtle_filter.config import FilterConfig
from subtle_filter.service.jobs import JobStatus, JobStore
from subtle_filter.service.queue import JobQueue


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
