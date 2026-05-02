"""Command-line entrypoints for filtering and service execution."""

from __future__ import annotations

import argparse
import logging

from subtle_filter.config import load_config
from subtle_filter.pipeline import process_dicom_series


def run_filter() -> None:
    """CLI entrypoint for applying the filter to a DICOM directory."""

    parser = argparse.ArgumentParser(description="Apply CT denoising to DICOM files.")
    parser.add_argument("source_dir")
    parser.add_argument("dest_dir")
    parser.add_argument("--config", default=None, help="Optional YAML config file.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    result = process_dicom_series(args.source_dir, args.dest_dir, config)
    print(f"processed {result.slices_processed} slices")
    print(f"wrote {len(result.files_written)} DICOM files to {result.dest_dir}")


def run_service() -> None:
    """CLI entrypoint for starting the HTTP job service."""

    parser = argparse.ArgumentParser(description="Run the CT denoising job service.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--address", default="localhost")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(
        "subtle_filter.interfaces.api:create_app",
        host=args.address,
        port=args.port,
        factory=True,
    )
