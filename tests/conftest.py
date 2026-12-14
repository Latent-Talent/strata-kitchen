import os

import pytest
import torch

from strata_kitchen import load_extension


def pytest_addoption(parser):
    parser.addoption("--require-cuda", action="store_true", help="Fail rather than skip CUDA qualification")


@pytest.fixture(scope="session")
def cuda_extension(request):
    path = os.environ.get("STRATA_KITCHEN_EXTENSION")
    required = request.config.getoption("--require-cuda")
    reasons = []
    if not torch.cuda.is_available():
        reasons.append("CUDA unavailable")
    elif torch.cuda.get_device_capability() != (8, 9):
        reasons.append("SM89 required")
    if not path:
        reasons.append("STRATA_KITCHEN_EXTENSION not set")
    if reasons:
        reason = "; ".join(reasons)
        if required:
            pytest.fail(reason)
        pytest.skip(reason)
    expected = os.environ.get("STRATA_KITCHEN_EXPECT_ALLOCATOR")
    if expected is not None:
        assert torch.cuda.get_allocator_backend() == expected, "Requested allocator is not active"
    load_extension(path)
    return torch.device("cuda", torch.cuda.current_device())
