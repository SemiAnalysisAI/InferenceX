"""The vLLM engine a case runs under.

engine_args(): vLLM's defaults, the op's parallel split and the caller's overrides, with the
external_launcher executor (one process per rank, joined through env://). Layer ops enter that
config once per process (context()); attention builds an LLM from it.
"""
from __future__ import annotations

import json
import os
import tempfile

import torch

from operatorx.core import UnsupportedOpError, parallel

# the model config layer cases run under; MoE, so vLLM builds the expert-parallel group
_STAND_IN = {"architectures": ["MixtralForCausalLM"], "model_type": "mixtral", "hidden_size": 4096,
             "intermediate_size": 512, "num_attention_heads": 64, "num_key_value_heads": 8,
             "num_hidden_layers": 1, "num_local_experts": 8, "num_experts_per_tok": 2,
             "vocab_size": 1024, "max_position_embeddings": 65536, "torch_dtype": "bfloat16"}

_STATE: dict | None = None
_META: dict = {}


def launch() -> None:
    """The env:// rendezvous external_launcher reads (one device by default)."""
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def engine_args(split: dict | None, defaults: dict | None = None, **overrides) -> dict:
    """EngineArgs kwargs for a case: defaults, the split, the overrides."""
    key = parallel.normalize(split)
    kw = {**(defaults or {}),
          "tensor_parallel_size": key["tp"], "data_parallel_size": key["dp"],
          "decode_context_parallel_size": key["dcp"], "enable_expert_parallel": key["ep"] > 1,
          "distributed_executor_backend": "external_launcher", **overrides}
    _META.update(engine_args=kw)
    return kw


def full_graph_sizes(kw: dict) -> list[int]:
    """The sizes vLLM captures full CUDA graphs at for these arguments, as a non-eager engine
    would; none when it captures no full graphs."""
    from vllm.engine.arg_utils import EngineArgs
    cfg = EngineArgs(**{**kw, "enforce_eager": False}).create_engine_config()
    cc = cfg.compilation_config
    return sorted(cc.cudagraph_capture_sizes or []) if cc.cudagraph_mode.has_full_cudagraphs() else []


def _model_dir() -> str:
    path = tempfile.mkdtemp(prefix="opx_vllm_cfg_")
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(_STAND_IN, f)
    return path


def context(split: dict | None = None):
    """Enter vLLM's config and the worker's distributed environment, once per process."""
    global _STATE
    key = parallel.normalize(split)
    if _STATE is not None:
        if _STATE["split"] != key:
            raise UnsupportedOpError(f"this process runs parallel={_STATE['split']}, not {key}")
        return _STATE["config"]
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
    from vllm.v1.worker.workspace import init_workspace_manager

    launch()
    kw = engine_args(split, model=_model_dir(), skip_tokenizer_init=True, load_format="dummy")
    cfg = EngineArgs(**kw).create_engine_config()
    ctx = set_current_vllm_config(cfg)
    ctx.__enter__()
    local_rank = int(os.environ["LOCAL_RANK"])
    init_worker_distributed_environment(cfg, int(os.environ["RANK"]), "env://", local_rank)
    init_workspace_manager(torch.device("cuda", local_rank))
    _STATE = {"split": key, "config": cfg, "ctx": ctx}
    return cfg


def meta() -> dict:
    return {k: json.loads(json.dumps(v, default=str)) for k, v in _META.items()}
