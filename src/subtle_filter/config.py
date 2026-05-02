"""Configuration loading and validation for filtering jobs."""

from dataclasses import dataclass
import operator
from pathlib import Path
from typing import Any

import yaml

from subtle_filter.core.types import DenoiseBackend


@dataclass(frozen=True)
class FilterConfig:
    """Validated filter configuration shared by CLI and API entrypoints."""

    window_shape: tuple[int, int, int] = (1, 1, 0)
    keep_fraction: float = 0.5
    backend: DenoiseBackend = DenoiseBackend.NUMBA
    processed_series_suffix: str = "DNE-ALRM denoised"

    def __post_init__(self) -> None:
        _coerce_window_shape(self.window_shape)
        keep_fraction = float(self.keep_fraction)
        if not 0 < keep_fraction <= 1:
            raise ValueError("keep_fraction must be in the interval (0, 1]")
        _coerce_backend(self.backend)

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "FilterConfig":
        """Create a config from a request body or parsed config file."""

        if not values:
            return cls()

        allowed = {
            "window_shape",
            "keep_fraction",
            "backend",
            "processed_series_suffix",
        }
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")

        window_shape = _coerce_window_shape(
            values.get("window_shape", cls.window_shape)
        )

        keep_fraction = float(values.get("keep_fraction", cls.keep_fraction))
        if not 0 < keep_fraction <= 1:
            raise ValueError("keep_fraction must be in the interval (0, 1]")

        return cls(
            window_shape=window_shape,
            keep_fraction=keep_fraction,
            backend=_coerce_backend(values.get("backend", cls.backend)),
            processed_series_suffix=str(
                values.get("processed_series_suffix", cls.processed_series_suffix)
            ),
        )


def load_config(path: str | Path | None) -> FilterConfig:
    """Load a YAML config file, or return defaults when ``path`` is absent."""

    if path is None:
        return FilterConfig()

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"config file does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    if not isinstance(data, dict):
        raise ValueError("config file must contain a mapping")

    return FilterConfig.from_mapping(data)


def _coerce_backend(value: DenoiseBackend | str) -> DenoiseBackend:
    if isinstance(value, DenoiseBackend):
        return value
    return DenoiseBackend(str(value))


def _coerce_window_shape(value: Any) -> tuple[int, int, int]:
    if isinstance(value, (str, bytes)):
        raise ValueError("window_shape must contain three non-negative integer radii")
    try:
        if len(value) != 3:
            raise ValueError("window_shape must contain three non-negative integer radii")
        window_shape = tuple(operator.index(radius) for radius in value)
    except TypeError as exc:
        raise ValueError(
            "window_shape must contain three non-negative integer radii"
        ) from exc
    if any(radius < 0 for radius in window_shape):
        raise ValueError("window_shape radii must be non-negative")
    return window_shape
