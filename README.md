# Subtle Filter

Production-oriented CT denoising implementation for the Subtle Medical MLOps
take-home challenge.

## Architecture

The project uses a lightly layered architecture:

- `core/` contains pure NumPy/Numba denoising logic.
- `config.py` centralizes defaults, file loading, and validation.
- `imaging_io/` owns medical image IO, including DICOM reading, sorting, writing,
  and derived-series metadata.
- `pipeline/` coordinates the shared `read -> denoise -> write` workflow.
- `interfaces/` contains thin CLI and HTTP adapters.
- `service/` provides in-memory queued background execution for batch jobs.

The CLI and HTTP service both call the same processing pipeline, so behavior is
consistent across interactive and batch usage.

## Install

```bash
python -m pip install -e ".[dev]"
```

Build a wheel:

```bash
python -m build .
```

## CLI Usage

```bash
run-filter --config config.yaml SOURCE_DIR DEST_DIR
```

`--config` is optional. Defaults match the active prototype parameters:

```yaml
window_shape: [1, 1, 0]
keep_fraction: 0.5
backend: numba
processed_series_suffix: DNE-ALRM denoised
```

## Service Usage

```bash
run-service --address localhost --port 8000
```

Submit a job:

```bash
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "source_dir": "CPTAC-LUAD/C3L-00263",
    "dest_dir": "output/C3L-00263",
    "config": {
      "window_shape": [1, 1, 0],
      "keep_fraction": 0.5
    }
  }'
```

Check status:

```bash
curl http://localhost:8000/jobs/JOB_ID
```

## Algorithm

For each non-border voxel, the algorithm builds a local window, sorts values by
absolute difference from the center voxel, averages a middle-ranked subset, and
writes that average to the output volume. Border voxels are copied unchanged.

## AI Usage

AI assistance was used to help inspect the challenge, design the architecture,
and scaffold/refactor implementation code. All generated code should be reviewed,
tested, and understood before submission.
