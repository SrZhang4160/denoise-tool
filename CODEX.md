# CODEX Project Notes

## Goal

Turn the prototype `ct_dne_alrm.py` into a maintainable CT denoising package with:

1. A tested, pure denoising algorithm.
2. A `run-filter` CLI for DICOM directory processing.
3. A `run-service` HTTP API for queued batch jobs.

## Architecture

```text
src/subtle_filter/
├── config.py
├── core/
│   ├── denoise.py
│   └── types.py
├── imaging_io/
│   ├── dicom_reader.py
│   ├── dicom_writer.py
│   └── metadata.py
├── pipeline/
│   └── processor.py
├── interfaces/
│   ├── cli.py
│   ├── api.py
│   └── schemas.py
└── service/
    ├── job_store.py
    ├── queue.py
    └── worker.py
```

## Design Intent

- Keep numerical filtering in `core/` independent from files, DICOM, CLI, HTTP,
  and job execution.
- Keep DICOM-specific behavior in `imaging_io/`.
- Keep `pipeline/processor.py` as the one shared workflow used by CLI and API.
- Keep the service queue in-memory for the challenge, with clear replacement
  points for Redis/Celery/RQ/SQS in production.

## Useful Commands

```bash
python -m pytest
python -m build .
run-filter SOURCE_DIR DEST_DIR
run-service --address localhost --port 8000
```

## Review Checklist

- Algorithm equivalence is tested against a reference implementation.
- DICOM outputs are derived, not original primary images.
- CLI and API both use the same `process_dicom_series` path.
- README includes run instructions and AI usage disclosure.
