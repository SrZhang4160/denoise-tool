"""DICOM metadata helpers for derived CT series."""

from __future__ import annotations

from collections.abc import Iterable

import pydicom
from pydicom.uid import generate_uid


def new_series_uid() -> str:
    """Return a globally unique SeriesInstanceUID."""

    return generate_uid()


def next_series_number(datasets: Iterable[pydicom.Dataset]) -> int:
    """Choose a series number not used by the source study."""

    numbers: list[int] = []
    for dataset in datasets:
        try:
            numbers.append(int(dataset.SeriesNumber))
        except (AttributeError, TypeError, ValueError):
            continue
    return max(numbers, default=0) + 1000


def derived_series_description(source_description: str | None, suffix: str) -> str:
    """Create a concise DICOM series description for processed output."""

    base = (source_description or "CT").strip()
    description = f"{base} - {suffix}".strip()
    return description[:64]


def mark_as_derived(dataset: pydicom.Dataset) -> None:
    """Update common tags so output is no longer original primary capture."""

    dataset.ImageType = ["DERIVED", "SECONDARY"]
    dataset.DerivationDescription = "Denoised with DNE-ALRM filter"
