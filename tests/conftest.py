"""Every test starts and ends under the v8 harness setting, so v9 switches never leak between tests."""
import pytest

from reham_robolab import config


@pytest.fixture(autouse=True)
def _v8_default():
    config.reset()
    yield
    config.reset()
