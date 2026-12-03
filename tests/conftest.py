import httpx
import pytest
from fakes import fake_vllm


@pytest.fixture
def transport() -> httpx.MockTransport:
    return fake_vllm()
