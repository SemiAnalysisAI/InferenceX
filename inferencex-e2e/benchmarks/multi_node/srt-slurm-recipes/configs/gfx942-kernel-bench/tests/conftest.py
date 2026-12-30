import os
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def arm_package():
    import vllm

    assert Path(vllm.__file__).parent.parent == Path(os.environ["BENCH_ARM_ROOT"])


@pytest.fixture(autouse=True)
def reset_default_torch_device():
    yield
    torch.set_default_device(None)
