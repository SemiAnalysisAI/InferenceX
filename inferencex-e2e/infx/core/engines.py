"""The serving engine behind each framework."""

from __future__ import annotations

# The engine of each framework, as acceptance gates and counters name it.
ENGINES = {
    "sglang": "sglang",
    "sglang-disagg": "sglang",
    "vllm-disagg": "vllm",
    "vllm": "vllm",
    "dynamo-vllm": "vllm",
    "llmd-vllm": "vllm",
    "dynamo-sglang": "sglang",
    "infera-sglang": "sglang",
    "trt": "trtllm",
    "dynamo-trt": "trtllm",
    "atom": "atom",
    "atom-disagg": "atom",
    "tilert": "tilert",
    "tokenspeed": "tokenspeed",
}
