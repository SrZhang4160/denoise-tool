import pytest

from subtle_filter.config import FilterConfig


def test_config_defaults_match_prototype():
    config = FilterConfig()
    assert config.window_shape == (1, 1, 0)
    assert config.keep_fraction == 0.5


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        FilterConfig.from_mapping({"unexpected": True})


def test_config_rejects_negative_window_shape():
    with pytest.raises(ValueError, match="non-negative"):
        FilterConfig.from_mapping({"window_shape": [1, -1, 0]})


def test_config_rejects_non_integer_window_shape():
    with pytest.raises(ValueError, match="integer radii"):
        FilterConfig.from_mapping({"window_shape": [1, 1.5, 0]})


def test_config_constructor_validates_window_shape():
    with pytest.raises(ValueError, match="non-negative"):
        FilterConfig(window_shape=(1, -1, 0))
