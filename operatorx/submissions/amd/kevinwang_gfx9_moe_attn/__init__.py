"""amd/vllm in an image with more kernels for gfx942, and its own loading of the DeepSeek-V4 window cache."""
from submissions.amd import vllm
from submissions.amd.vllm import attention, versions
from . import window_cache

__all__ = ["build", "versions"]


def build(op, data):
    theirs = attention._LOADERS["dsv4_attn"]
    attention._LOADERS["dsv4_attn"] = (theirs[0], theirs[1], window_cache.inputs)
    try:
        return vllm.build(op, data)
    finally:
        attention._LOADERS["dsv4_attn"] = theirs
