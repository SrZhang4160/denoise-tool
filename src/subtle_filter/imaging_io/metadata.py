"""DICOM metadata helpers for derived CT series."""

from collections.abc import Iterable

import pydicom
from pydicom.uid import generate_uid


def new_series_uid() -> str:
    """Return a globally unique SeriesInstanceUID."""

    return generate_uid()


def next_series_number(
    datasets: Iterable[pydicom.Dataset],
    existing_numbers: Iterable[int] | None = None,
) -> int:
    """Choose a series number not used by the source study."""

    numbers: list[int] = []
    if existing_numbers:
        numbers.extend(int(number) for number in existing_numbers)

    for dataset in datasets:
        try:
            numbers.append(int(dataset.SeriesNumber))
        except (AttributeError, TypeError, ValueError):
            continue

    candidate = max(numbers, default=0) + 1
    used = set(numbers)
    while candidate in used:
        candidate += 1
    return candidate


def derived_series_description(source_description: str | None, suffix: str) -> str:
    """Create a concise DICOM series description for processed output."""

    base = (source_description or "CT").strip()
    marker = (suffix or "processed").strip()
    separator = " - " if base else ""
    available_base_chars = max(0, 64 - len(separator) - len(marker))
    if len(base) > available_base_chars:
        base = base[:available_base_chars].rstrip()
    return f"{base}{separator}{marker}"[:64]


def mark_as_derived(dataset: pydicom.Dataset) -> None:
    """Update common tags so output is no longer original primary capture."""

    dataset.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
    dataset.DerivationDescription = "Denoised with DNE-ALRM filter"
    dataset.BurnedInAnnotation = "NO"
