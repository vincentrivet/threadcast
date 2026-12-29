import pytest

from support import PausableStream


@pytest.fixture
def model() -> PausableStream:
    return PausableStream()
