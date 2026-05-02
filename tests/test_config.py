import pytest

from subtle_filter.config import FilterConfig


def test_config_defaults_match_prototype():
    config = FilterConfig()
    assert config.window_shape == (1, 1, 0)
    assert config.keep_fraction == 0.5


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        FilterConfig.from_mapping({"unexpected": True})
