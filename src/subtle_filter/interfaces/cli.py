"""Command-line entrypoints for DICOM filtering and service execution.

Commands:
    run-filter [--config CONFIG_YAML] SOURCE_DIR DEST_DIR
    run-service [--address HOST] [--port PORT]

Example:
    run-filter --config config.yaml /path/to/dicom /path/to/dicom-denoised

Inputs:
    ``SOURCE_DIR`` is a directory of DICOM files. ``--config`` is optional and
    points to a YAML file with filter settings.

Processing:
    The filter command scans the input directory, keeps valid ORIGINAL/PRIMARY
    CT slices, groups them into series, applies the configured denoising filter,
    and writes processed DICOM files to ``DEST_DIR``.

Outputs:
    ``DEST_DIR`` receives the processed DICOM files. The CLI also prints a short
    terminal summary with processed slice count and output file count.

Log structure:
    Logs include the input directory, valid CT slice and series counts, skipped
    file counts by reason, output directory, number of written files, and elapsed
    runtime. The terminal summary repeats the processed slice count and output
    file count.

    INFO Scanning input directory: /path/to/dicom
    INFO Found 1447 valid ORIGINAL CT DICOM slices across 4 series
    INFO Skipped 287 files: 54 non-DICOM/unreadable, 233 non-CT, ...
    INFO Wrote 1447 DICOM files to /path/to/dicom-denoised
    INFO Completed in 8.32 seconds
    processed 1447 slices
    wrote 1447 DICOM files to /path/to/dicom-denoised

    Noisy non-fatal pydicom value-length warnings are filtered out.
"""

import argparse
import logging
import time
import warnings
import uvicorn

from subtle_filter.config import load_config
from subtle_filter.pipeline import process_dicom_series

LOGGER = logging.getLogger(__name__)

class _QuietPydicomWarningsFilter(logging.Filter):
    """Hide noisy pydicom warnings during CLI runs."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR


def run_filter() -> None:
    """CLI entrypoint for applying the filter to a DICOM directory."""

    parser = argparse.ArgumentParser(description="Apply CT denoising to DICOM files.")
    parser.add_argument("source_dir")
    parser.add_argument("dest_dir")
    parser.add_argument("--config", default=None, help="Optional YAML config file.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_config(args.config)
        LOGGER.info("Scanning input directory: %s", args.source_dir)
        started = time.perf_counter()
        pydicom_filter = _QuietPydicomWarningsFilter()
        pydicom_logger = logging.getLogger("pydicom")
        pydicom_logger.addFilter(pydicom_filter)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=UserWarning,
                    module=r"pydicom\..*",
                )
                result = process_dicom_series(args.source_dir, args.dest_dir, config)
        finally:
            pydicom_logger.removeFilter(pydicom_filter)
        elapsed_seconds = time.perf_counter() - started
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        parser.error(str(exc))
    stats = result.stats
    LOGGER.info(
        "Found %s valid ORIGINAL CT DICOM slices across %s series",
        stats.valid_original_ct_images,
        result.series_processed,
    )
    LOGGER.info(
        "Skipped %s files: %s non-DICOM/unreadable, %s non-CT, "
        "%s non-original/non-primary, %s missing metadata, %s invalid series",
        stats.skipped_files,
        stats.skipped_unreadable,
        stats.skipped_non_ct,
        stats.skipped_non_original,
        stats.skipped_missing_metadata,
        stats.skipped_invalid_series_files,
    )
    LOGGER.info("Wrote %s DICOM files to %s", len(result.files_written), result.dest_dir)
    LOGGER.info("Completed in %.2f seconds", elapsed_seconds)
    print(f"processed {result.slices_processed} slices")
    print(f"wrote {len(result.files_written)} DICOM files to {result.dest_dir}")


def run_service() -> None:
    """CLI entrypoint for starting the HTTP job service."""

    parser = argparse.ArgumentParser(description="Run the CT denoising job service.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--address", default="localhost")
    args = parser.parse_args()

    uvicorn.run(
        "subtle_filter.interfaces.api:create_app",
        host=args.address,
        port=args.port,
        factory=True,
    )
