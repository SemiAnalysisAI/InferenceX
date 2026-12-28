"""The vllm backend on an image that adds prebuilt MI300X kernels to vLLM and AITER."""
from operatorx.runners.amd.backends.vllm import IMPLS, resident, versions

__all__ = ["IMPLS", "resident", "versions"]
