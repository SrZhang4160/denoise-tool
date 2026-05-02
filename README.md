# Subtle Filter

Production-oriented CT denoising package for the Subtle Medical MLOps challenge. The project extracts the prototype DNE-ALRM algorithm from `reference/ct_dne_alrm.py`, wraps it in a tested DICOM processing pipeline, and exposes that pipeline through both a CLI and a lightweight batch job API.

## Architecture Design

```text
src/subtle_filter/
|-- config.py                  # Shared filter configuration and validation
|-- core/
|   |-- denoise.py             # Pure DNE-ALRM denoising model
|   `-- types.py               # Backend enum
|-- imaging_io/
|   |-- dicom_reader.py        # DICOM discovery, validation, sorting, HU conversion
|   |-- dicom_writer.py        # Derived-series DICOM writing
|   `-- metadata.py            # Series UID/number/description helpers
|-- pipeline/
|   `-- processor.py           # Shared read -> denoise -> write workflow
|-- interfaces/
|   |-- cli.py                 # run-filter and run-service entrypoints
|   |-- api.py                 # FastAPI app
|   `-- schemas.py             # API request/response models
`-- service/
    |-- jobs.py                # In-memory job records and statuses
    |-- queue.py               # Thread-safe job queue wrapper
    `-- worker.py              # Background processing worker
```

The most important design choice is separation of concerns. 
The denoising code does not know about DICOM, files, HTTP, or CLI arguments. 
DICOM interpretation is isolated in `imaging_io/`, and both `run-filter` and the API call the same `process_dicom_series` pipeline. 
This gives the CLI, API, and tests one shared behavioral path instead of parallel implementations.

## Setup

Use Python 3.11. The package metadata is intentionally pinned to Python 3.11 because the accelerated backend depends on Numba and its compiled `llvmlite` runtime.

Recommended conda setup:

```bash
conda env create -f environment.yml
conda activate subtle-filter
python -m pytest -q
```

The conda environment creates a Python 3.11 interpreter and installs this
package in editable mode with the development/test dependencies.

Plain `venv` setup with any Python 3.11 executable:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The `.[dev]` extra is required for the test runner and HTTP test client. If you omit it, `python -m pytest -q` will fail with `No module named pytest`.

Build a wheel:

```bash
python -m build .
```

Latest verified build result in the `subtle-filter` conda environment:

```text
Successfully built subtle_filter-0.1.0.tar.gz and subtle_filter-0.1.0-py3-none-any.whl
```

Run the full test suite:

```bash
python -m pytest -q
```

Latest verified result on 2026-05-02 with the `subtle-filter` conda environment, Python 3.11.13:

```text
49 passed in 7.87s
```

Golden equivalence target verified in the same environment:

```bash
python -m pytest -q tests/test_denoise.py::test_refactored_algorithm_matches_original_on_challenge_cases -vv
```

```text
6 passed in 4.66s
```

If `python` points to any interpreter other than Python 3.11, create the
environment with an explicit Python 3.11 executable instead.

## Configuration

Both CLI and API use the same filter configuration model:

```yaml
window_shape: [1, 1, 0]
keep_fraction: 0.5
backend: numba
processed_series_suffix: DNE-ALRM denoised
```

- `window_shape`: neighborhood radius in `(z, y, x)` order.
- `keep_fraction`: fraction of ranked local-window values to average.
- `backend`: `numba` for the accelerated path or `numpy` for the fallback.
- `processed_series_suffix`: suffix added to the derived DICOM series description.

The default model preserves the handover script behavior: a `3 x 3 x 1` local window and an average over the four middle-ranked values.

## Task 1: Algorithm Refactor

The prototype script mixed algorithm logic, hardcoded paths, directory deletion, batch scanning, plotting, and file writing. The refactor extracts the DNE-ALRM filter into `subtle_filter.core.denoise.denoise_volume`.

```python
from subtle_filter.core.denoise import denoise_volume

denoised = denoise_volume(volume, backend="numba")
```

The algorithm is unchanged:

1. For each non-border voxel, read the local 3D window.
2. Compare every window value to the center voxel.
3. Sort values by absolute difference from the center.
4. Average the middle-ranked values selected by `keep_fraction`.
5. Copy border voxels unchanged.

Production hardening added around that math:

- Pure function with no filesystem side effects.
- Explicit `(z, y, x)` volume convention.
- Input validation for NumPy type, 3D shape, finite values, unsigned raw-pixel arrays, window bounds, and `keep_fraction`.
- Domain separation: DICOM stored pixels are converted to HU before filtering.
- Backend parity: optimized Numba and NumPy implementations produce the same result.

### Optimization

The optimized implementation keeps the same output while reducing loop overhead.

- The default Numba path uses a fixed 9-value window for the challenge settings.
- Numba parallelizes independent voxel work with `prange`.
- The generic Numba path supports custom windows without changing API behavior.
- The NumPy fallback uses `sliding_window_view` and z-chunking to vectorize work
  while bounding temporary memory.

Representative warmed benchmark on a `12 x 64 x 64` crop from `C3L-00263.npy`:

| Implementation | Time |
| --- | ---: |
| Original handover `dne_alrm_fast1` | `0.434701s` |
| Refactored Numba backend | `0.000581s` |
| Refactored NumPy backend | `0.004457s` |

These timings are machine dependent, but they show the intended architecture:
the slow experimental script is replaced by a pure, accelerated kernel that can be reused safely by higher-level workflows.

### Algorithm Tests

`tests/test_denoise.py` verifies:

- Small-array equivalence against an independent reference implementation.
- Numba and NumPy backend behavior.
- Invalid shape, non-finite input, raw unsigned DICOM pixel input, bad windows, and bad `keep_fraction`.
- Golden equivalence against the original handover algorithm on committed
  `12 x 64 x 64` center-crop fixtures derived from every provided
  `npyexamples` case. The raw challenge arrays are intentionally not committed
  because they are large; the fixtures keep normal test runs fast while still
  exercising each challenge volume.
- Equivalence under both default and changed parameters.

Challenge-case crop comparison tolerance is max absolute error `<= 1e-5 HU`.

| Case | Parameters | Max Abs Error (HU) | MAE (HU) | RMSE (HU) | MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| `C3L-00263.npy` | `(1, 1, 0)`, `0.5` | `0.0` | `0.0` | `0.0` | `0.0` |
| `C3L-03717.npy` | `(1, 1, 0)`, `0.5` | `0.0` | `0.0` | `0.0` | `0.0` |
| `C3N-02973.npy` | `(1, 1, 0)`, `0.5` | `0.0` | `0.0` | `0.0` | `0.0` |
| `C3L-00263.npy` | `(1, 1, 1)`, `0.4` | `0.0` | `0.0` | `0.0` | `0.0` |
| `C3L-03717.npy` | `(1, 1, 1)`, `0.4` | `0.0` | `0.0` | `0.0` | `0.0` |
| `C3N-02973.npy` | `(1, 1, 1)`, `0.4` | `0.0` | `0.0` | `0.0` | `0.0` |

## Task 2: DICOM Processing CLI

Run the CLI:

```bash
run-filter --config config.yaml SOURCE_DIR DEST_DIR
```

The config file is optional:

```bash
run-filter SOURCE_DIR DEST_DIR
```

Typical workflow:

1. Put source DICOM files in `SOURCE_DIR`. Nested folders are supported.
2. Optionally create a YAML config with filter settings.
3. Run `run-filter`.
4. Import `DEST_DIR` into a DICOM viewer alongside the input study.

The CLI logs a processing summary and then prints concise machine-readable completion lines:

```text
INFO Scanning input directory: SOURCE_DIR
INFO Found N valid ORIGINAL CT DICOM slices across M series
INFO Skipped K files: A non-DICOM/unreadable, B non-CT, C non-original/non-primary, D missing metadata, E invalid series
INFO Wrote N DICOM files to DEST_DIR
INFO Completed in T seconds
processed N slices
wrote N DICOM files to DEST_DIR
```

### CLI Model And Batch Processing

The CLI uses the same filter model described above and a DICOM batch model:

```text
source directory
  -> discover readable DICOM files
  -> keep ORIGINAL/PRIMARY CT images only
  -> group by StudyInstanceUID and SeriesInstanceUID
  -> validate each series
  -> sort slices by patient-space geometry or InstanceNumber
  -> convert stored pixels to HU
  -> denoise each series
  -> write each result as a derived DICOM series
```

Architecture choices:

- Clear steps: discover/validate DICOM -> group series -> sort slices -> convert pixels to HU -> denoise -> create derived metadata -> write DICOM.
- Reusable core: the denoiser has no file-system or DICOM dependency, so tests the CLI, the service worker, and future batch workers can share it.
- Shared pipeline: both `run-filter` and the HTTP service use the same `read -> denoise -> write` workflow, keeping CLI and API behavior consistent.
- DICOM correctness: one writer owns derived-series metadata, including new UIDs, unique series number, derived description, non-original image type, and safe HU-to-stored-pixel conversion.
- Failure isolation: bad or unsupported files are counted and skipped by reason; processable series continue.
- Scale path: the in-memory queue can later be replaced with a durable queue, database-backed job state, multiple workers, object storage, retries, cancellation, and observability.

### CLI Tests

CLI and DICOM tests cover:

- Argument parsing and optional config behavior.
- Config validation and unknown-key rejection.
- Recursive DICOM discovery and filtering to original CT only.
- Series grouping, metadata consistency, slice sorting, and spacing checks.
- Derived-series metadata updates.
- Pixel representation, rescale, clipping, and non-finite output handling.
- End-to-end processing through `process_dicom_series`.

## Task 3: API, UI, And Service Model

Start the service:

```bash
run-service --address localhost --port 8000
```

Open the built-in API UI:

```text
http://localhost:8000/docs
```

`http://localhost:8000/` redirects to the same FastAPI Swagger UI.

Submit a job:

```bash
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "source_dir": "/path/to/dicom",
    "dest_dir": "/path/to/dicom-denoised",
    "config": {
      "window_shape": [1, 1, 0],
      "keep_fraction": 0.5,
      "backend": "numba",
      "processed_series_suffix": "DNE-ALRM denoised"
    }
  }'
```

Response:

```json
{
  "job_id": "9d1d7f39-7f3a-4b8b-b379-c73c9f73e514",
  "status": "PENDING"
}
```

Check status:

```bash
curl http://localhost:8000/jobs/JOB_ID
```

Status response:

```json
{
  "job_id": "JOB_ID",
  "status": "COMPLETED",
  "source_dir": "/path/to/dicom",
  "dest_dir": "/path/to/dicom-denoised",
  "created_at": "2026-05-02T20:00:00Z",
  "updated_at": "2026-05-02T20:00:05Z",
  "error": null,
  "files_written": 1447
}
```

### API And Job Model Design

The API has two models:

- Filter model: the same validated `window_shape`, `keep_fraction`, `backend`, and `processed_series_suffix` settings used by the CLI.
- Job model: `job_id`, source/destination paths, config, status, timestamps, error text, and written-file count.

Service architecture:

```text
POST /jobs
  -> validate request body
  -> create JobRecord in JobStore
  -> enqueue job_id
  -> return immediately

background JobWorker
  -> dequeue job_id
  -> mark RUNNING
  -> call process_dicom_series
  -> mark COMPLETED or FAILED

GET /jobs/{job_id}
  -> read JobStore
  -> return current status
```

This keeps endpoints responsive while processing is running. The challenge implementation uses an in-memory store and queue for simplicity, but the boundaries are deliberate replacement points for Redis, Celery/RQ, SQS, a database-backed job table, cancellation, retries, authentication, and job history pagination.

### API Tests

`tests/test_service.py` covers:

- Job submission returns a unique `job_id`.
- Job status lookup reports lifecycle state.
- Unknown jobs return 404.
- Multiple submissions can queue without blocking the API.
- Worker success records `COMPLETED` and output counts.
- Worker failures are captured as `FAILED` with an error message.

## AI Usage

AI assistance was used as a productivity tool while I remained responsible for the engineering direction and final implementation. I used it to inspect the handover script, cross-check the challenge requirements, draft candidate code, and refine documentation. I made the final design decisions around the package boundaries, DICOM metadata handling, numerical-equivalence checks, error handling, tests, and the shared pipeline used by both the CLI and service.

My focus was to turn the prototype into code I would be comfortable maintaining in a production MLOps setting: a reusable core algorithm, isolated DICOM IO, clear validation and skip reasons, consistent CLI/API behavior, and a service shape that can grow from an in-memory worker to a durable queued system.

No code was copied or adapted from Stack Overflow, FOSS projects, or other public source snippets beyond normal use of the libraries declared in `pyproject.toml`. I reviewed and own the submitted code, and validated it with the automated tests and documented CLI/service checks above.
