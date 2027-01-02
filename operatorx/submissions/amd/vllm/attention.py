"""Attention modules through vLLM's own model code, KV cache and scheduling.

The op's checkpoint family (attention_models.json) with its sizes, cut to the layers the module
needs, dummy weights; the batch is scheduled through the model runner with ctx tokens already
computed, and the module's forward is timed with its decoder layer's arguments and forward context.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import json
import os
import random
import sys
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path

import torch

from operatorx.core import FreshProcessError, Op, UnsupportedOpError
from . import ranks
from . import engine as vllm_engine
from . import linear as vllm_linear

_MODELS = json.loads((Path(__file__).with_name("attention_models.json")).read_text())
_MLP = 256  # width of the (untimed) MLP in the cut-down model
_VOCAB = 1024
_MAX_BATCHED_TOKENS = 32768
_MAX_SEQS = 1024
# of device memory: the lists' largest batches cache 32 M tokens
_KV_FRACTION = 0.5
# startup headroom check only; the KV cache is sized by _KV_FRACTION
_GPU_UTIL = 0.6
_KV_DTYPES = {"bf16": "bfloat16", "fp8": "fp8", "fp8_ds_mla": "fp8_ds_mla", "nvfp4_ds_mla": "nvfp4_ds_mla"}
# the harness's cached rows are held beside the engine's own cache: a case whose rows need more
# than this share of device memory runs on vLLM's own data
_REFERENCE_FRACTION = 0.2
# what a module's inner activations stay below on the harness's N(0, 1) data: the static scale of
# an inner layer that quantizes its input with one is set from this
_ACT_BOUND = 32.0


@dataclass
class _Build:
    family: str
    config: dict
    module: str  # module path suffix, e.g. "layers.0.self_attn"
    engine: dict = field(default_factory=dict)


def _family(name: str) -> dict:
    return copy.deepcopy(_MODELS[name]["config"])


def _yarn(s: dict | None) -> dict | None:
    if s is None:
        return None
    out = {"type": "yarn", "factor": s["factor"], "original_max_position_embeddings": s["original_max"]}
    for k in ("beta_fast", "beta_slow", "mscale", "mscale_all_dim"):
        if k in s:
            out[k] = s[k]
    return out


def _quant(op: Op, family: str) -> dict | None:
    """The family checkpoint variant's quantization_config whose projections match proj."""
    proj = op.args.get("proj") or {}
    if not proj:
        return None
    for v in _MODELS[family].get("variants", []):
        if all(v["proj"].get(name) == pair for name, pair in proj.items()):
            return copy.deepcopy(v["quantization_config"])
    raise UnsupportedOpError(f"no {family} model variant quantizes these projections: {sorted(proj)}")


def _kimi_k3(mla: dict, kda: dict, target: str) -> _Build:
    """Kimi-K3: one KDA layer then one MLA layer (1-based layer lists), dense MLPs."""
    c = _family("kimi_k3")
    t = c["text_config"]
    lin = dict(t["linear_attn_config"], kda_layers=[1], full_attn_layers=[2], **kda)
    t.update(num_hidden_layers=2, linear_attn_config=lin, first_k_dense_replace=2, intermediate_size=_MLP,
             num_nextn_predict_layers=0, vocab_size=_VOCAB, **mla)
    return _Build("kimi_k3", c, target, {"language_model_only": True})


def _mla_dims(a: dict) -> dict:
    return dict(hidden_size=a["hidden"], num_attention_heads=a["heads"], num_key_value_heads=a["heads"],
                q_lora_rank=a["q_lora_rank"], kv_lora_rank=a["kv_lora_rank"], qk_nope_head_dim=a["nope"],
                qk_rope_head_dim=a["rope_dim"], v_head_dim=a["v"])


def _build_mla(op: Op) -> _Build:
    a = op.args
    if not a.get("rope", True) or a.get("gate"):
        if a.get("rope", True):
            raise UnsupportedOpError("the gated MLA module (Kimi-K3) has no RoPE")
        b = _kimi_k3(dict(_mla_dims(a), mla_use_nope=True, mla_use_output_gate=bool(a.get("gate"))), {},
                     "layers.1.self_attn")
        if a.get("kv_cache_dtype") == "fp8":  # vLLM asserts an fp8 prefill query with Kimi-K3's fp8 cache
            b.engine["attention_config"] = {"use_prefill_query_quantization": True}
        return b
    c = _family("deepseek_v3")
    c.update(hidden_size=a["hidden"], num_attention_heads=a["heads"], num_key_value_heads=a["heads"],
             q_lora_rank=a["q_lora_rank"], kv_lora_rank=a["kv_lora_rank"], qk_nope_head_dim=a["nope"],
             qk_rope_head_dim=a["rope_dim"], v_head_dim=a["v"], rope_theta=a["rope_theta"],
             rope_scaling=_yarn(a.get("rope_scaling")), num_hidden_layers=1, first_k_dense_replace=1,
             intermediate_size=_MLP, num_nextn_predict_layers=0, vocab_size=_VOCAB)
    return _Build("deepseek_v3", c, "layers.0.self_attn", {})


def _qwen35(a: dict, full: dict, linear: dict, target: str) -> _Build:
    """Qwen3.5: one Gated DeltaNet then one gated full-attention layer (serving's hybrid KV layout)."""
    c = _family("qwen3_5_moe")
    t = c["text_config"]
    t.update(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], mtp_num_hidden_layers=0,
             num_experts=8, num_experts_per_tok=2,
             # the checkpoint's widths (1024): FP8 128-blocks still split eight ways
             moe_intermediate_size=1024, shared_expert_intermediate_size=1024,
             vocab_size=_VOCAB, **full, **linear)
    return _Build("qwen3_5_moe", c, target, {"language_model_only": True})


def _qwen35_full(a: dict) -> dict:
    rope = {"rope_type": "default", "rope_theta": a["rope_theta"], "partial_rotary_factor": a["rope_dim"] / a["head_dim"]}
    if a.get("mrope_section"):
        rope.update(mrope_section=a["mrope_section"], mrope_interleaved=True)
    return dict(hidden_size=a["hidden"], num_attention_heads=a["q_heads"], num_key_value_heads=a["kv_heads"],
                head_dim=a["head_dim"], attn_output_gate=True, rope_parameters=rope)


def _build_gqa(op: Op) -> _Build:
    a = op.args
    if a.get("gate"):
        if not a.get("qk_norm"):
            raise UnsupportedOpError("the gated GQA module (Qwen3.5) always has QK norm")
        return _qwen35(a, _qwen35_full(a), {}, "layers.1.self_attn")
    if a.get("mrope_section"):
        raise UnsupportedOpError("M-RoPE without the output gate is not a module of these models")
    c = _family("minimax_m3")
    t = c["text_config"]
    sparse = dict(t["sparse_attention_config"], sparse_attention_freq=[0], sparse_disable_index_value=[0])
    t.update(hidden_size=a["hidden"], num_attention_heads=a["q_heads"], num_key_value_heads=a["kv_heads"],
             head_dim=a["head_dim"], rotary_dim=a["rope_dim"], partial_rotary_factor=a["rope_dim"] / a["head_dim"],
             rope_theta=a["rope_theta"], use_qk_norm=bool(a.get("qk_norm")), attention_output_gate=False,
             num_hidden_layers=1, moe_layer_freq=[0], dense_intermediate_size=_MLP, num_mtp_modules=0,
             sparse_attention_config=sparse, vocab_size=_VOCAB)
    return _Build("minimax_m3", c, "layers.0.self_attn", {"language_model_only": True})


def _build_gdn(op: Op) -> _Build:
    """silu: Qwen3.5's Gated DeltaNet; sigmoid: Qwen3.8's."""
    a = op.args
    linear = dict(hidden_size=a["hidden"], linear_num_key_heads=a["qk_heads"], linear_num_value_heads=a["v_heads"],
                  linear_key_head_dim=a["head_dim"], linear_value_head_dim=a["head_dim"],
                  linear_conv_kernel_dim=a["conv_kernel"],
                  mamba_ssm_dtype={"fp32": "float32", "bf16": "bfloat16"}[a.get("state_dtype", "fp32")])
    if a.get("norm_act", "silu") == "sigmoid":
        return _build_gdn_qwen38(a, linear)
    b = _qwen35(a, {}, linear, "layers.0.linear_attn")
    b.engine["mamba_ssm_cache_dtype"] = linear["mamba_ssm_dtype"]
    return b


def _build_kda(op: Op) -> _Build:
    a = op.args
    b = _kimi_k3({"hidden_size": a["hidden"]},
                 {"num_heads": a["heads"], "head_dim": a["head_dim"], "short_conv_kernel_size": a["conv_kernel"]},
                 "layers.0.self_attn")
    b.engine["mamba_ssm_cache_dtype"] = {"fp32": "float32", "bf16": "bfloat16"}[a.get("state_dtype", "fp32")]
    return b


def _build_mla_dsa(op: Op) -> _Build:
    """GLM-5.x: a layer with its own indexer, then one reusing its top-k ("FS")."""
    a = op.args
    c = _family("glm_moe_dsa")
    rope = {"rope_type": "default", "rope_theta": a["rope_theta"]}
    if a.get("rope_scaling"):
        raise UnsupportedOpError("rope scaling for the GLM sparse MLA module is not wired")
    c.update(_mla_dims(a), qk_head_dim=a["nope"] + a["rope_dim"], rope_parameters=rope, index_topk=a["topk"],
             index_n_heads=a["index_heads"], index_head_dim=a["index_dim"], num_hidden_layers=2,
             index_topk_pattern="FS", indexer_types=["full", "shared"], mlp_layer_types=["dense", "dense"],
             first_k_dense_replace=2, intermediate_size=_MLP, num_nextn_predict_layers=0, vocab_size=_VOCAB)
    return _Build("glm_moe_dsa", c, "layers.0.self_attn" if a.get("indexer", "own") == "own" else "layers.1.self_attn")


def _qwen38(text: dict, target: str) -> _Build:
    """Qwen3.8-Flash-Next: one Gated DeltaNet layer then one QSA layer."""
    c = _family("qwen4_exp")
    t = c["text_config"]
    t.update(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], mtp_num_hidden_layers=0,
             ple_layer_ids=[], num_experts=8, num_experts_per_tok=2, moe_intermediate_size=_MLP,
             shared_expert_intermediate_size=_MLP, **text)
    return _Build("qwen4_exp", c, target, {"language_model_only": True})


def _build_qsa(op: Op) -> _Build:
    a = op.args
    rope = {"rope_type": "default", "rope_theta": a["rope_theta"], "partial_rotary_factor": a["rope_dim"] / a["head_dim"]}
    if a.get("mrope_section"):
        rope.update(mrope_section=a["mrope_section"], mrope_interleaved=True)
    return _qwen38(dict(hidden_size=a["hidden"], num_attention_heads=a["q_heads"], num_key_value_heads=a["kv_heads"],
                        head_dim=a["head_dim"], partial_rotary_factor=rope["partial_rotary_factor"],
                        rope_parameters=rope, indexer_n_heads=a["index_heads"], indexer_kv_heads=1,
                        indexer_head_dim=a["index_dim"], indexer_budget=a["budget"],
                        indexer_compress_ratio=a["compress"]), "layers.1.self_attn")


# DeepSeek-V4.1's layer roles, in checkpoint order: window-only; ratio-2 source, top-k reuser;
# ratio-1 source (publishes candidate blocks), consumer, index source over the shared index cache
_V41_RATIOS = [0, 2, 2, 1, 1, 1]
_V41_LAYER = {(0, True, None): 0, (2, True, "own"): 1, (2, False, "reuse"): 2, (1, True, "own"): 3,
              (1, False, "reuse"): 4, (1, False, "shared"): 5}


def _build_dsv41(a: dict) -> _Build:
    layer = _V41_LAYER.get((a["compress_ratio"], a.get("source", True), a.get("indexer")))
    if layer is None:
        raise UnsupportedOpError("DeepSeek-V4.1 has no layer with this compress ratio / source / indexer")
    c = _family("deepseek_v41")
    t = c["text_config"]
    t.update(hidden_size=a["hidden"], num_attention_heads=a["heads"], head_dim=a["head_dim"],
             qk_rope_head_dim=a["rope_dim"], q_lora_rank=a["q_lora_rank"], sliding_window=a["window"],
             o_groups=a["o_groups"], o_lora_rank=a["o_lora_rank"], compress_ratios=_V41_RATIOS,
             kv_source_layer_ids=[1, 3], index_source_layer_ids=[1, 3, 5], candidate_source_layer_id=3,
             rope_theta=a.get("rope_theta", 10000.0), num_hidden_layers=len(_V41_RATIOS),
             num_nextn_predict_layers=0, engram_layer_ids=[], dspark_target_layer_ids=[], n_routed_experts=8,
             num_experts_per_tok=2, moe_intermediate_size=_MLP, vocab_size=_VOCAB)
    if a.get("compress_rope_theta"):
        t["compress_rope_theta"] = a["compress_rope_theta"]
    if a.get("rope_scaling"):
        t["rope_scaling"] = dict(_yarn(a["rope_scaling"]), rope_type="yarn")
    if a.get("indexer"):
        t.update(index_topk=a["topk"], index_n_heads=a["index_heads"], index_head_dim=a["index_dim"])
    return _Build("deepseek_v41", c, f"layers.{layer}.attn", {"language_model_only": True})


def _build_dsv4(op: Op) -> _Build:
    """compress ratio 4 / 128: DeepSeek-V4-Pro; 0 / 1 / 2: DeepSeek-V4.1-Flash."""
    a = op.args
    if a["compress_ratio"] in (0, 1, 2):
        b = _build_dsv41(a)
    else:
        b = _build_dsv4_pro(a)
    if a.get("index_cache_dtype"):
        b.engine["attention_config"] = {"indexer_kv_dtype": a["index_cache_dtype"]}
    return b


def _build_dsv4_pro(a: dict) -> _Build:
    c = _family("deepseek_v4")
    c.pop("expert_dtype", None)
    # the C4A and C128A layers share one KV cache layout, so either is built next to the other
    ratios = [4, 128]
    c.update(hidden_size=a["hidden"], num_attention_heads=a["heads"], head_dim=a["head_dim"],
             qk_rope_head_dim=a["rope_dim"], q_lora_rank=a["q_lora_rank"], sliding_window=a["window"],
             o_groups=a["o_groups"], o_lora_rank=a["o_lora_rank"], compress_ratios=ratios,
             rope_theta=a.get("rope_theta", 10000.0), num_hidden_layers=len(ratios), num_nextn_predict_layers=0,
             num_hash_layers=0, n_routed_experts=8, num_experts_per_tok=2, vocab_size=_VOCAB)
    # the checkpoint's expert width: DeepGEMM's MegaMoE (DEP recipes) rejects a narrower one
    if a["compress_ratio"]:
        c["compress_rope_theta"] = a["compress_rope_theta"]
        if a.get("rope_scaling"):
            c["rope_scaling"] = _yarn(a["rope_scaling"])
    if a.get("indexer"):
        c.update(index_topk=a["topk"], index_n_heads=a["index_heads"], index_head_dim=a["index_dim"])
    return _Build("deepseek_v4", c, f"layers.{ratios.index(a['compress_ratio'])}.attn")


def _build_gdn_qwen38(a: dict, linear: dict) -> _Build:
    b = _qwen38(linear, "layers.0.linear_attn")
    b.engine["mamba_ssm_cache_dtype"] = linear["mamba_ssm_dtype"]
    return b


_BUILDERS = {"mla": _build_mla, "mla_dsa": _build_mla_dsa, "dsv4_attn": _build_dsv4, "gqa": _build_gqa,
             "qsa": _build_qsa, "gdn": _build_gdn, "kda": _build_kda}


class _Engine:
    """One vLLM engine (in-process) for one module config; reused while ops share it."""

    def __init__(self, key: str, b: _Build, split: dict | None, load=None):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM
        self.key = key
        self.loaded = b.module if load is not None else None  # the module holding the harness's weights
        self.dir = tempfile.mkdtemp(prefix="opx-attn-")
        Path(self.dir, "config.json").write_text(json.dumps(b.config))
        vllm_engine.launch()
        kwargs = vllm_engine.engine_args(
            split, defaults={"max_num_batched_tokens": _MAX_BATCHED_TOKENS},
            model=self.dir, load_format="dummy", skip_tokenizer_init=True, enforce_eager=True,
            enable_prefix_caching=False, max_num_seqs=_MAX_SEQS, kv_cache_memory_bytes=_kv_bytes(),
            gpu_memory_utilization=_GPU_UTIL, **b.engine)
        # JIT kernels on first use (the untimed step), not every shape up front, where the
        # image's vLLM has that setting
        from vllm.config.kernel import KernelConfig
        if "enable_jit_warmup" in {f.name for f in fields(KernelConfig)}:
            kernel = kwargs.get("kernel_config")
            if kernel is None or isinstance(kernel, dict):
                kwargs["kernel_config"] = {**(kernel or {}), "enable_jit_warmup": False}
            else:
                kernel.enable_jit_warmup = False
        # the engine runs eagerly: the full graphs serving would capture, from vLLM
        self.capture = vllm_engine.full_graph_sizes(kwargs)
        self.reqs: list = []
        self.n = 0
        try:
            self.skipped: list[str] = []  # why the module does not hold the harness's weights
            with _loading(load, self.skipped):
                self.llm = LLM(**kwargs)
            core = self.llm.llm_engine.engine_core.engine_core
            self.runner = core.model_executor.driver_worker.worker.model_runner
            self.kvm = core.scheduler.kv_cache_manager
            _fill_caches(self.runner)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        # keep the process group for the next engine
        from vllm.distributed.parallel_state import destroy_model_parallel
        try:
            self.release()
            if hasattr(self, "llm"):
                self.llm.llm_engine.engine_core.shutdown()
        except Exception as e:  # noqa: BLE001 - teardown is best effort
            print(f"[vllm.attention] engine shutdown: {type(e).__name__}: {e}", file=sys.stderr)
        for k in ("llm", "runner", "kvm"):
            self.__dict__.pop(k, None)
        destroy_model_parallel()
        gc.collect()
        torch.cuda.empty_cache()

    def _output(self, new: list, scheduled: dict, finished: set):
        from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
        # as the scheduler does: blocks newly given to a request are zeroed before the step where
        # the model needs it (a hybrid model's attention block may be a freed recurrent-state
        # block, whose bytes past the sequence a paged decode kernel still loads)
        taken = self.kvm.take_new_block_ids() if hasattr(self.kvm, "take_new_block_ids") else []
        zeroed = getattr(self.runner.kv_cache_config, "needs_kv_cache_zeroing", False)
        kwargs = dict(
            new_block_ids_to_zero=(taken or None) if zeroed else None,
            scheduled_new_reqs=new, scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=scheduled, total_num_scheduled_tokens=sum(scheduled.values()),
            scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
            # no shared prefix (no cascade attention); newer vLLM no longer takes this field
            num_common_prefix_blocks=[0] * len(self.runner.kv_cache_config.kv_cache_groups),
            finished_req_ids=finished, free_encoder_mm_hashes=[])
        accepted = {f.name for f in fields(SchedulerOutput)}
        return SchedulerOutput(**{k: v for k, v in kwargs.items() if k in accepted})

    def _configured(self):
        from vllm.config import set_current_vllm_config
        return set_current_vllm_config(self.runner.vllm_config)

    def release(self) -> None:
        """Finish the previous op's requests in the runner and free their blocks."""
        if not self.reqs or not hasattr(self, "runner"):
            return
        with self._configured():
            self.runner.execute_model(self._output([], {}, {r.request_id for r in self.reqs}))
        for r in self.reqs:
            self.kvm.free(r)
        self.reqs = []

    def step(self, batch: dict, path: str, sizes: list[tuple[int, int]] | None = None) -> dict:
        """Schedule the batch; return the model's call to the module at path, with its forward context.
        sizes: every request's (new tokens, cached tokens) when the harness's data fixes them."""
        from vllm import SamplingParams
        from vllm.forward_context import get_forward_context
        from vllm.v1.core.sched.output import NewRequestData
        from vllm.v1.request import Request
        self.release()
        budget = self.runner.vllm_config.scheduler_config.max_num_batched_tokens
        if sum(g["count"] * g["q"] for g in batch["groups"]) > budget:
            raise UnsupportedOpError(f"the batch schedules more than max-num-batched-tokens={budget} new tokens")
        rng = random.Random(batch.get("seed", 0))
        if sizes is None:
            sizes = [(g["q"], g["ctx"] if isinstance(g["ctx"], int) else rng.randint(g["ctx"]["min"], g["ctx"]["max"]))
                     for g in batch["groups"] for _ in range(g["count"])]
        for q, ctx in sizes:
            self.n += 1
            r = Request(f"opx{self.n}", [0] * (ctx + q), SamplingParams(max_tokens=1), None)
            # as the scheduler allocates computed ctx: every block (full), window only (sliding)
            r.num_computed_tokens = ctx
            self.reqs.append(r)
            if self.kvm.allocate_slots(r, q) is None:
                raise UnsupportedOpError(f"the batch needs more KV cache than {_kv_bytes() >> 30} GiB")
        blocks = [self.kvm.get_block_ids(r.request_id) for r in self.reqs]
        if batch.get("pages", "contiguous") == "shuffled":
            blocks = _shuffle(blocks, rng)
        new = [NewRequestData.from_request(r, b, r._all_token_ids) for r, b in zip(self.reqs, blocks)]
        module = next(m for n, m in self.runner.model.named_modules() if n.endswith(path))
        # every call the step makes into the module, in order, each with its forward context:
        # forward, and forward_kv where a layer writes its KV apart from its attention
        # (DeepSeek-V4.1's KV source layer writes every row's KV, then attends on each
        # request's trailing window in vLLM's decoder replay)
        # A CustomOp / PluggableLayer module may be entered through its dispatch target rather
        # than forward (vLLM's Gated DeltaNet): every entry point is wrapped, and only the
        # outermost call of a nest is recorded.
        entries = [n for n in ("forward_kv", "forward", "_forward_method", "forward_cuda", "forward_hip",
                               "forward_native", "forward_xpu", "forward_tpu")
                   if callable(getattr(module, n, None))]
        originals = {n: getattr(module, n) for n in entries}
        seen: dict = {"calls": []}
        depth = [0]

        def wrap(name):
            def capture(*args, **kwargs):
                fc = get_forward_context()
                if depth[0] == 0:
                    seen.setdefault("fc", fc)
                    seen["calls"].append((name, args, kwargs, fc))
                depth[0] += 1
                try:
                    return originals[name](*args, **kwargs)
                finally:
                    depth[0] -= 1
            return capture

        for n in entries:
            setattr(module, n, wrap(n))
        names = {id(m): n for n, m in self.runner.model.named_modules()}
        called: list[str] = []
        hook = torch.nn.modules.module.register_module_forward_pre_hook(
            lambda m, _: called.append(names[id(m)]) if id(m) in names and len(called) < 4000 else None)
        try:
            with self._configured():
                self.runner.execute_model(self._output(new, {r.request_id: r.num_tokens - r.num_computed_tokens
                                                             for r in self.reqs}, set()))
        finally:
            hook.remove()
            for n in entries:
                setattr(module, n, originals[n])
            self.runner.execute_model_state = None
        seen["fns"] = originals
        seen["blocks"] = blocks
        if "fc" not in seen:
            near = [n for n in dict.fromkeys(called) if n.count(".") <= path.count(".") + 3][:40]
            raise RuntimeError(f"the model never called the attention module {path}; it called {near}")
        return seen


def _kv_bytes() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory * _KV_FRACTION)


def _shuffle(blocks: list, rng: random.Random) -> list:
    """Permute each KV cache group's blocks across the batch's requests."""
    out = [list(map(list, b)) for b in blocks]
    for gi in range(len(blocks[0])):
        pool = [x for b in blocks for x in b[gi]]
        rng.shuffle(pool)
        it = iter(pool)
        for b in out:
            b[gi] = [next(it) for _ in b[gi]]
    return [tuple(b) for b in out]


def _cache_dtypes(runner) -> dict[str, list[str]]:
    """The element dtype of every layer's KV cache and state tensors, as allocated."""
    out = {}
    for name, layer in runner.vllm_config.compilation_config.static_forward_context.items():
        kc = getattr(layer, "kv_cache", None)
        dtypes = [str(t.dtype).removeprefix("torch.") for t in (kc if isinstance(kc, (list, tuple)) else [kc])
                  if isinstance(t, torch.Tensor)]
        if dtypes:
            out[name] = dtypes
    return out


def _fill_caches(runner) -> None:
    """Random bytes below 0x40 in every KV cache/state buffer: small and finite as fp32, bf16,
    fp8 e4m3 / ue8m0 and int8 alike (caches are multi-dtype views over raw bytes)."""
    ctx = runner.vllm_config.compilation_config.static_forward_context
    seen: set[int] = set()
    with torch.no_grad():
        for layer in ctx.values():
            kc = getattr(layer, "kv_cache", None)
            for t in kc if isinstance(kc, (list, tuple)) else [kc]:
                if not isinstance(t, torch.Tensor):
                    continue
                storage = t.untyped_storage()
                if storage.data_ptr() in seen:
                    continue
                seen.add(storage.data_ptr())
                raw = torch.empty(0, dtype=torch.uint8, device=t.device).set_(storage)
                for c in raw.split(1 << 30):
                    c.random_(0, 0x40)


@contextlib.contextmanager
def _loading(load, skipped: list):
    """load(model) runs once vLLM's dummy loader has set every weight, before vLLM processes them.
    A module this vLLM lays out in a way the loader does not know keeps vLLM's weights: skipped
    gets the reason."""
    if load is None:
        yield
        return
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    original = DummyModelLoader.load_weights

    def load_weights(self, model, model_config):
        original(self, model, model_config)
        with torch.no_grad():
            try:
                load(model)
            except (LookupError, ImportError) as e:
                skipped.append(f"{type(e).__name__}: {e}"[:300])

    DummyModelLoader.load_weights = load_weights
    try:
        yield
    finally:
        DummyModelLoader.load_weights = original


def _module(model, path: str):
    found = [m for n, m in model.named_modules() if n.endswith(path)]
    if not found:
        raise LookupError(f"the model has no module {path}")
    return found[0]


def _proj(a: dict, name: str) -> tuple[dict, dict]:
    """A projection's (input, weight) operand descriptors."""
    pair = (a.get("proj") or {}).get(name) or {}
    return pair.get("a", {"dtype": "bf16"}), pair.get("b", {"dtype": "bf16"})


def _load_linear(layer, weight: torch.Tensor, pair: tuple[dict, dict], x: torch.Tensor) -> None:
    """weight [out, in] as a not yet processed vLLM linear layer's parameters, quantized as the
    pair's weight operand says; x bounds the layer's input where it keeps a static scale for it."""
    if "Unquantized" in type(layer.quant_method).__name__:
        layer.weight.copy_(weight)
    elif "scale" not in pair[1]:
        raise LookupError(f"vLLM built a {type(layer.quant_method).__name__} layer for a weight the op leaves {pair[1]}")
    else:
        vllm_linear._load_quantized(layer, weight, pair[1], None, vllm_linear._input_scale(x, pair[0]))


def _sizes(t: dict) -> list[tuple[int, int]]:
    """(new tokens, cached tokens) of every request, from the harness's token layout."""
    counts = torch.bincount(t["request"])
    first = torch.cumsum(counts, 0) - counts
    return list(zip(counts.tolist(), t["positions"][first].tolist()))


def _slots(blocks: list, where: tuple, owner: torch.Tensor, kernel: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(block, slot) of every cached token in a layer's paged cache whose blocks hold `kernel`
    tokens: owner [C] is its request, each request's tokens in position order; blocks[r][group] are
    request r's block ids. Where the cache's blocks are smaller than the cache manager's, block b
    of the manager is the run of them starting at b * stride."""
    index, group = where
    page = _group_spec(group).block_size
    if page % kernel:
        raise LookupError(f"the layer's cache holds {kernel} tokens a block, the cache manager's blocks {page}")
    counts = torch.bincount(owner, minlength=len(blocks))
    position = torch.arange(len(owner), device=owner.device) - (torch.cumsum(counts, 0) - counts)[owner]
    held = torch.tensor([len(b[index]) for b in blocks], device=owner.device)
    if bool((position // page >= held[owner]).any()):
        raise LookupError("a request's cached tokens exceed the blocks vLLM allocated for it")
    table = torch.zeros(len(blocks), max(int(held.max()), 1), dtype=torch.long, device=owner.device)
    for r, b in enumerate(blocks):
        table[r, :len(b[index])] = torch.tensor(b[index], dtype=torch.long, device=owner.device)
    block, within = table[owner, position // page], position % page
    if kernel == page:
        return block, within
    stride = getattr(group, "kernel_block_stride", 0) or page // kernel
    return block * stride + within // kernel, within % kernel


def _stored(rows: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    """rows in the cache's element type; an fp8 cache holds its codes as bytes, scale 1."""
    if cache.dtype != torch.uint8:
        return rows.to(cache.dtype)
    from vllm.platforms import current_platform
    return rows.float().to(current_platform.fp8_dtype()).view(torch.uint8)


def _group(eng, layer_name: str) -> tuple:
    """(KV cache group index, vLLM's attention group) of a layer with a cache."""
    for index, groups in enumerate(eng.runner.attn_groups):
        for group in groups:
            if layer_name in group.layer_names:
                return index, group
    raise LookupError(f"no attention group holds {layer_name}")


def _feed(seen: dict, x: torch.Tensor, positions: torch.Tensor) -> None:
    """The harness's x where the model passed its hidden states [T, hidden] to the module, in every
    recorded call; the calls' tokens must be the harness's, in its order."""
    swapped = [0]

    def swap(v):
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.shape == x.shape:
            swapped[0] += 1
            return x.to(v.dtype)
        return v

    calls = []
    for name, args, kwargs, fc in seen["calls"]:
        for v in (*args, *kwargs.values()):
            if isinstance(v, torch.Tensor) and not v.is_floating_point() and v.shape[-1:] == positions.shape:
                rows = v if v.dim() == 1 else v[0]
                if not torch.equal(rows.to(positions.dtype), positions):
                    raise LookupError("the module's tokens are not in the harness's order")
        calls.append((name, tuple(swap(v) for v in args), {k: swap(v) for k, v in kwargs.items()}, fc))
    if not swapped[0]:
        raise LookupError(f"no call into the module takes hidden states {list(x.shape)}")
    seen["calls"] = calls


def _one_kind(batch: dict) -> bool:
    """Every request decodes (one new token after cached ones) or every request prefills: vLLM's
    runner moves decodes ahead of prefills, which would reorder a mixed batch's rows."""
    kinds = set()
    for g in batch["groups"]:
        low, high = (g["ctx"], g["ctx"]) if isinstance(g["ctx"], int) else (g["ctx"]["min"], g["ctx"]["max"])
        kinds |= {g["q"] == 1 and low > 0, g["q"] == 1 and high > 0}
    return len(kinds) == 1


def _cached_tokens(batch: dict) -> int:
    return sum(g["count"] * (g["ctx"] if isinstance(g["ctx"], int) else g["ctx"]["max"]) for g in batch["groups"])


def _rows_fit(elements: int) -> bool:
    """Whether cached rows of this many bf16 elements fit beside the engine's cache."""
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return 2 * elements <= _REFERENCE_FRACTION * total


def _gqa_fits(a: dict) -> bool:
    """vLLM's module fuses q, k and v into one layer (one scheme for the three) and always norms q
    and k; cached keys and values are two [C, kv heads, head dim] tensors."""
    return (_proj(a, "q_proj") == _proj(a, "k_proj") == _proj(a, "v_proj") and bool(a.get("qk_norm"))
            and _one_kind(a["batch"])
            and _rows_fit(2 * _cached_tokens(a["batch"]) * a["kv_heads"] * a["head_dim"]))


def _gqa_weights(module, t: dict, a: dict) -> None:
    """qkv_proj's rows are q (each head's query then, when gated, its gate), then k, then v."""
    _load_linear(module.qkv_proj, torch.cat([t["q_proj"], t["k_proj"], t["v_proj"]]), _proj(a, "q_proj"), t["x"])
    _load_linear(module.o_proj, t["o_proj"], _proj(a, "o_proj"), t["x"])
    module.q_norm.weight.copy_(t["q_norm"])
    module.k_norm.weight.copy_(t["k_norm"])


def _gqa_inputs(eng, module, seen: dict, t: dict, a: dict) -> None:
    """The harness's cached keys and values in the layer's paged cache: logically [blocks, kv heads,
    block size, 2 * head dim], a token's key then its value."""
    if _cached_tokens(a["batch"]):  # relative error 1.1 to 1.4 on MI300X with them, bf16 and fp8 caches
        raise LookupError("cached keys and values are not loaded on ROCm: vLLM's output has not matched the reference with them")
    cache = module.attn.kv_cache
    if cache.dim() != 4 or cache.shape[1] != a["kv_heads"] or cache.shape[3] != 2 * a["head_dim"]:
        raise LookupError(f"the layer's KV cache is {list(cache.shape)}, not [blocks, kv heads, block size, 2 * head dim]")
    block, slot = _slots(seen["blocks"], _group(eng, module.attn.layer_name), t["cache_request"], cache.shape[2])
    if len(block) and int(block.max()) >= cache.shape[0]:
        raise LookupError(f"the layer's KV cache has {cache.shape[0]} blocks, fewer than its block ids reach")
    for rows in torch.arange(len(block), device=block.device).split(1 << 18):  # a piece at a time
        cache[block[rows], :, slot[rows]] = _stored(torch.cat([t["cache_k"][rows], t["cache_v"][rows]], dim=-1), cache)
    _feed(seen, t["x"], t["positions"])


def _gdn_fits(a: dict) -> bool:
    """Qwen3.5's Gated DeltaNet (silu gate): vLLM fuses in_proj_qkv with in_proj_z and in_proj_b
    with in_proj_a, one scheme each."""
    return (a.get("norm_act", "silu") == "silu" and _proj(a, "in_proj_qkv") == _proj(a, "in_proj_z")
            and _proj(a, "in_proj_b") == _proj(a, "in_proj_a") and _one_kind(a["batch"]))


def _gdn_weights(module, t: dict, a: dict) -> None:
    """in_proj_qkvz's rows are q, k, v, then z; in_proj_ba's are b, then a; conv1d holds one filter
    [1, kernel] per in_proj_qkv output."""
    x = t["x"]
    _load_linear(module.in_proj_qkvz, torch.cat([t["in_proj_qkv"], t["in_proj_z"]]), _proj(a, "in_proj_qkv"), x)
    _load_linear(module.in_proj_ba, torch.cat([t["in_proj_b"], t["in_proj_a"]]), _proj(a, "in_proj_b"), x)
    _load_linear(module.out_proj, t["out_proj"], _proj(a, "out_proj"), torch.tensor(_ACT_BOUND))
    module.conv1d.weight.copy_(t["conv1d"].unsqueeze(1))
    module.A_log.copy_(t["A_log"])
    module.dt_bias.copy_(t["dt_bias"])
    module.norm.weight.copy_(t["norm"])


def _state_inputs(eng, module, seen: dict, t: dict, a: dict) -> None:
    """Every request's state in the slot the step's metadata gives it: the conv state [dim, taps] or
    [taps, dim] as vLLM lays it out, oldest tap first, and the recurrent state [heads, value dim,
    key dim]."""
    if len(module.kv_cache) != 2:
        raise LookupError(f"the layer keeps {len(module.kv_cache)} states a request, not a conv and a recurrent one")
    conv, state = module.kv_cache
    slots = seen["fc"].attn_metadata[module.prefix].non_spec_state_indices_tensor[: len(seen["blocks"])].long()
    rows = t["conv_state"]
    if tuple(conv.shape[-2:]) == tuple(rows.shape[-2:])[::-1]:
        rows = rows.transpose(1, 2)
    if tuple(conv.shape[1:]) != tuple(rows.shape[1:]) or tuple(state.shape[1:]) != tuple(t["recurrent_state"].shape[1:]):
        raise LookupError(f"the layer's state is {list(conv.shape[1:])} and {list(state.shape[1:])} a request, the "
                          f"harness's {list(rows.shape[1:])} and {list(t['recurrent_state'].shape[1:])}")
    rows, recurrent = rows.to(conv.dtype), t["recurrent_state"].to(state.dtype)

    def reset() -> None:  # every call leaves each request's state advanced past its new tokens
        with torch.inference_mode():
            conv[slots] = rows
            state[slots] = recurrent

    reset()
    seen["reset"] = reset
    _feed(seen, t["x"], t["positions"])


_KDA_FUSED = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")


def _kda_fits(a: dict) -> bool:
    """Kimi-K3's KDA: vLLM fuses q, k, v, g, f_a and b into one layer, one scheme for the six."""
    return len({json.dumps(_proj(a, n), sort_keys=True) for n in _KDA_FUSED}) == 1 and _one_kind(a["batch"])


def _kda_weights(module, t: dict, a: dict) -> None:
    """in_proj_qkvgfab's rows are q, k, v, g, f_a, b, then zero rows up to its alignment; conv1d and
    o_norm go through their own loaders, which also fill the copies the decode kernels read."""
    x = t["x"]
    fused = torch.cat([t[n] for n in _KDA_FUSED])
    pad = module.in_proj_qkvgfab.weight.shape[0] - fused.shape[0]
    _load_linear(module.in_proj_qkvgfab, torch.nn.functional.pad(fused, (0, 0, 0, pad)), _proj(a, "q_proj"), x)
    _load_linear(module.f_b_proj, t["f_b_proj"], _proj(a, "f_b_proj"), torch.tensor(_ACT_BOUND))
    _load_linear(module.o_proj, t["o_proj"], _proj(a, "o_proj"), torch.tensor(_ACT_BOUND))
    for shard, name in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
        module.conv1d.weight.weight_loader(module.conv1d.weight, t[name].unsqueeze(1), shard)
    norm = module.o_norm.weight
    if hasattr(norm, "weight_loader"):
        norm.weight_loader(norm, t["o_norm"])
    else:
        norm.copy_(t["o_norm"])
    module.A_log.copy_(t["A_log"])
    module.dt_bias.copy_(t["dt_bias"])


def _dsv4_fits(a: dict) -> bool:
    """DeepSeek-V4-Pro's two layers (compress ratio 128; ratio 4 with its own indexer) and
    DeepSeek-V4.1's window-only layer. vLLM fuses wq_a with wkv (one scheme) and its packed-record
    writer takes 448 NoPE + 64 RoPE dims. An index-K cache kept as mxfp4 has no writer here, and
    DeepSeek-V4.1 may replay its window instead of reading it back: those load only when no token
    is cached."""
    ratio, indexer, batch = a["compress_ratio"], a.get("indexer"), a["batch"]
    cached = _cached_tokens(batch)
    if a["head_dim"] != 512 or a["rope_dim"] != 64 or _proj(a, "wq_a") != _proj(a, "wkv") or not _one_kind(batch):
        return False
    if ratio == 0:
        known = indexer is None and cached == 0
    elif ratio == 128:
        known = indexer is None and a.get("source", True)
    elif ratio == 4:
        known = indexer == "own" and a.get("source", True) and (cached == 0 or a.get("index_cache_dtype") == "fp8")
    else:
        known = False
    requests = sum(g["count"] for g in batch["groups"])
    rows = requests * a["window"] * a["head_dim"]
    if ratio:
        rows += cached // ratio * (a["head_dim"] + (a.get("index_dim") or 0))
    return known and _rows_fit(rows)


def _fused_layout(module) -> None:
    """Blackwell's DeepSeek-V4.1 layer keeps wq_b's rows and wo_a's columns in its kernel's
    interleaved order (fused = standard[perm]), which vLLM gives them as it loads a checkpoint."""
    from vllm.models.deepseek_v41.common.ops import fused_layout
    q = fused_layout.q_fused_permutation(module.n_local_heads, module.head_dim)
    o = fused_layout.o_fused_permutation(fused_layout.WV_GROUP_SIZE, module.head_dim)
    chunk = fused_layout.o_fused_chunk_permutation(fused_layout.WV_GROUP_SIZE, module.head_dim)
    for param, perm, dim in ((module.wq_b.weight, q, 0), (module.wq_b.weight_scale, q, 0),
                             (module.wo_a.weight, o, 1), (module.wo_a.weight_scale, chunk, 1)):
        if param.shape[dim] != len(perm):
            raise LookupError(f"a parameter of {list(param.shape)} for a fused order of {len(perm)} along dim {dim}")
        raw = param.view(torch.uint8) if param.element_size() == 1 else param  # fp8 has no gather
        param.copy_(raw.index_select(dim, perm.to(param.device)).view(param.dtype))


def _dsv4_weights(module, t: dict, a: dict) -> None:
    """fused_wqa_wkv's rows are wq_a then wkv; a compressor's fused_wkv_wgate's are wkv then wgate;
    norm weights multiply as they are; the sink is padded past the heads with -inf. Every parameter
    of the module must be one of the harness's."""
    x, inner = t["x"], torch.tensor(_ACT_BOUND)
    done: set[int] = set()

    def linear(layer, weight: torch.Tensor, name: str, bound: torch.Tensor, like: str | None = None) -> None:
        pair = _proj(a, name)
        if like is not None and "scale" not in pair[1] and "Unquantized" not in type(layer.quant_method).__name__:
            pair = _proj(a, like)  # vLLM keeps this weight in the model's linear format; the op lists it unquantized
        _load_linear(layer, weight, pair, bound)
        done.update(id(p) for p in layer.parameters())

    def copy(param, value: torch.Tensor) -> None:
        param.copy_(value)
        done.add(id(param))

    linear(module.fused_wqa_wkv, torch.cat([t["wq_a"], t["wkv"]]), "wq_a", x)
    linear(module.wq_b, t["wq_b"], "wq_b", inner)
    linear(module.wo_a, t["wo_a"], "wo_a", inner, like="wo_b")
    linear(module.wo_b, t["wo_b"], "wo_b", inner)
    if getattr(module, "accepts_unnormed_unroped_query", False):
        _fused_layout(module)
    copy(module.q_norm.weight, t["q_norm"])
    copy(module.kv_norm.weight, t["kv_norm"])
    module.attn_sink[: len(t["attn_sink"])] = t["attn_sink"]
    done.add(id(module.attn_sink))
    indexer = getattr(module, "indexer", None)
    for owner, prefix in ((module, ""), (indexer, "indexer.")):
        comp = getattr(owner, "compressor", None)
        if comp is None:
            continue
        linear(comp.fused_wkv_wgate, torch.cat([t[prefix + "compressor.wkv"], t[prefix + "compressor.wgate"]]),
               prefix + "compressor.wkv", x)
        copy(comp.norm.weight, t[prefix + "compressor.norm"])
        copy(comp.ape, t[prefix + "compressor.ape"])
    if indexer is not None:
        linear(indexer.wq_b, t["indexer.wq_b"], "indexer.wq_b", inner)
        linear(indexer.weights_proj, t["indexer.weights_proj"], "indexer.weights_proj", x)
    missed = [name for name, p in module.named_parameters() if id(p) not in done]
    if missed:
        raise LookupError(f"no loader for the module's parameters {missed}")


def _paged(eng, blocks: list, layer_name: str, owner: torch.Tensor, entry: torch.Tensor,
           per_block_entry: int = 1) -> tuple[torch.Tensor, int]:
    """(slot, entries a block) of entry `entry` of request `owner` in a layer's paged cache, slot =
    block * entries a block + offset. A cache manager block of the layer's group holds block_size
    tokens, which is block_size / per_block_entry entries (a compressed token stands for several);
    blocks[r][group] lists request r's blocks by logical index, block 0 where vLLM keeps none."""
    index, group = _group(eng, layer_name)
    per = _group_spec(group).block_size // per_block_entry
    held = torch.tensor([len(b[index]) for b in blocks], device=owner.device)
    logical = entry // per
    if bool((logical >= held[owner]).any()):
        raise LookupError(f"{layer_name}: a request's cached entries exceed the blocks vLLM allocated for it")
    table = torch.zeros(len(blocks), max(int(held.max()), 1), dtype=torch.long, device=owner.device)
    for r, b in enumerate(blocks):
        table[r, :len(b[index])] = torch.tensor(b[index], dtype=torch.long, device=owner.device)
    block = table[owner, logical]
    if len(block) and int(block.min()) == 0:
        raise LookupError(f"{layer_name}: a cached entry falls in a block vLLM did not keep")
    return block * per + entry % per, per


def _dsv4_store(module, cache: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor, per: int,
                fnuz: bool = False) -> None:
    """Latent rows [N, 512] into a DeepSeek-V4 latent cache at their slots: the packed fp8 record
    (bytes) through vLLM's own writer, in FNUZ or OCP fp8, plain bf16 rows as they are, plain fp8
    rows in units of the layer's KV scale."""
    if not len(rows):
        return
    if cache.dtype == torch.uint8:
        from vllm.models.deepseek_v4.common.ops.cache_utils import quantize_and_insert_k_cache
        flat = cache.view(cache.shape[0], -1)
        for piece in torch.arange(len(rows), device=rows.device).split(1 << 20):
            quantize_and_insert_k_cache(rows[piece].to(torch.bfloat16).contiguous(), flat,
                                        slots[piece].contiguous(), block_size=per, use_fnuz=fnuz)
        return
    if cache.dim() != 3 or cache.shape[1] != per or cache.shape[2] != rows.shape[1]:
        raise LookupError(f"the latent cache is {list(cache.shape)} {cache.dtype}, not [blocks, {per}, {rows.shape[1]}]")
    if cache.dtype != torch.bfloat16:
        scale = getattr(module, "_flashinfer_fp8_kv_scale", None)
        rows = rows.float() / (1.0 if scale is None else float(scale))
    cache[slots // per, slots % per] = rows.to(cache.dtype)


def _dsv4_state(eng, comp, blocks: list, t: dict, key: str) -> None:
    """A compressor's state rows [S, kv | gate] at their tokens' slots of its state cache."""
    cache = comp.state_cache.kv_cache
    slots, per = _paged(eng, blocks, comp.state_cache.prefix, t["state_request"], t["state_positions"])
    if cache.dim() != 3 or cache.shape[1] != per or cache.shape[2] != t[key].shape[1]:
        raise LookupError(f"the compressor state cache is {list(cache.shape)}, not [blocks, {per}, {t[key].shape[1]}]")
    cache[slots // per, slots % per] = t[key].to(cache.dtype)


def _dsv4_inputs(eng, module, seen: dict, t: dict, a: dict) -> None:
    """The harness's cached rows where the module reads them: the window latents in the sliding
    window cache, the compressed latents in the layer's own cache, the index keys in the indexer's
    (through vLLM's index-K writer) and the compressors' states, each at the slot the request's
    blocks give its position."""
    from vllm.platforms import current_platform
    ratio, blocks = a["compress_ratio"], seen["blocks"]
    swa = module.swa_cache_layer
    slots, per = _paged(eng, blocks, swa.prefix, t["window_request"], t["window_positions"])
    # vLLM reads the window cache in the platform's fp8 (FNUZ on MI300X), the compressed one in OCP
    _dsv4_store(module, swa.kv_cache, t["window_kv"], slots, per, current_platform.is_fp8_fnuz())
    if ratio:
        slots, per = _paged(eng, blocks, module.prefix, t["comp_request"], t["comp_index"], ratio)
        _dsv4_store(module, module.kv_cache, t["comp_kv"], slots, per)
        if "index_k" in t and len(t["index_k"]):
            from vllm import _custom_ops as ops
            from vllm.model_executor.layers.sparse_attn_indexer import mqa_logits_use_mx_scales
            indexer = module.indexer
            if getattr(indexer, "use_fp4_kv", False):
                raise LookupError("the index-K cache holds mxfp4 records, which have no writer here")
            cache = indexer.k_cache.kv_cache
            slots, per = _paged(eng, blocks, indexer.k_cache.prefix, t["comp_request"], t["comp_index"], ratio)
            if cache.dim() != 3 or cache.shape[1] != per:
                raise LookupError(f"the index-K cache is {list(cache.shape)}, not [blocks, {per}, record bytes]")
            ops.indexer_k_quant_and_cache(t["index_k"].to(torch.bfloat16).contiguous(), cache, slots.contiguous(),
                                          indexer.quant_block_size,
                                          "mxfp8" if mqa_logits_use_mx_scales() else indexer.scale_fmt)
        if "state" in t:
            _dsv4_state(eng, module.compressor, blocks, t, "state")
        if "index_state" in t:
            _dsv4_state(eng, module.indexer.compressor, blocks, t, "index_state")
    _feed(seen, t["x"], t["positions"])


def _mla_fits(a: dict) -> bool:
    """Kimi-K3's gated MLA without RoPE: vLLM fuses q_a, kv_a and the gate into one input
    projection (one scheme for the three); cached latents are [C, kv_lora_rank + rope_dim]."""
    return (bool(a.get("gate")) and not a.get("rope", True)
            and _proj(a, "q_a_proj") == _proj(a, "kv_a_proj_with_mqa") == _proj(a, "g_proj")
            and _one_kind(a["batch"])
            and _rows_fit(_cached_tokens(a["batch"]) * (a["kv_lora_rank"] + a["rope_dim"])))


def _mla_weights(module, t: dict, a: dict) -> None:
    """fused_qkv_a_g_proj's rows are q_a, then kv_a (kv_c then k_pe), then the gate; kv_b_proj's are
    each head's k_nope then v, as vLLM splits them after loading. Every parameter of the module must
    be one of the harness's."""
    x, inner = t["x"], torch.tensor(_ACT_BOUND)
    done: set[int] = set()
    fused = getattr(module, "fused_qkv_a_g_proj", None)
    if fused is None:
        raise LookupError("the module has no fused q_a / kv_a / gate input projection")
    for layer, weight, name, bound in (
            (fused, torch.cat([t["q_a_proj"], t["kv_a_proj_with_mqa"], t["g_proj"]]), "q_a_proj", x),
            (module.q_b_proj, t["q_b_proj"], "q_b_proj", inner), (module.kv_b_proj, t["kv_b_proj"], "kv_b_proj", inner),
            (module.o_proj, t["o_proj"], "o_proj", inner)):
        _load_linear(layer, weight, _proj(a, name), bound)
        done.update(id(p) for p in layer.parameters())
    for name in ("q_a_layernorm", "kv_a_layernorm"):
        norm = getattr(module, name).weight
        norm.copy_(t[name])
        done.add(id(norm))
    missed = [name for name, p in module.named_parameters() if id(p) not in done]
    if missed:
        raise LookupError(f"no loader for the module's parameters {missed}")


def _mla_inputs(eng, module, seen: dict, t: dict, a: dict) -> None:
    """The harness's cached latents in the layer's paged cache: logically [blocks, block size,
    kv_lora_rank + rope_dim], a token's kv_c then its k_pe; an fp8 cache holds them in units of the
    layer's key scale."""
    cache = module.kv_cache
    if cache.dim() != 3 or cache.shape[2] != a["kv_lora_rank"] + a["rope_dim"]:
        raise LookupError(f"the layer's latent cache is {list(cache.shape)}, not [blocks, block size, "
                          f"{a['kv_lora_rank'] + a['rope_dim']}]")
    block, slot = _slots(seen["blocks"], _group(eng, module.layer_name), t["cache_request"], cache.shape[1])
    if len(block) and int(block.max()) >= cache.shape[0]:
        raise LookupError(f"the layer's latent cache has {cache.shape[0]} blocks, fewer than its block ids reach")
    scale = getattr(module, "_k_scale", None) if cache.dtype != torch.bfloat16 else None
    for rows in torch.arange(len(block), device=block.device).split(1 << 18):  # a piece at a time
        latent = torch.cat([t["cache_kv_c"][rows], t["cache_k_pe"][rows]], dim=-1)
        if scale is not None:
            latent = latent.float() / float(scale)
        cache[block[rows], slot[rows]] = _stored(latent, cache)
    _feed(seen, t["x"], t["positions"])


# per op type: whether a case's args can run on the harness's data, its weights into the module
# (at engine build) and its cached rows and x into the engine (per case)
_LOADERS = {"gqa": (_gqa_fits, _gqa_weights, _gqa_inputs), "gdn": (_gdn_fits, _gdn_weights, _state_inputs),
            "kda": (_kda_fits, _kda_weights, _state_inputs), "dsv4_attn": (_dsv4_fits, _dsv4_weights, _dsv4_inputs),
            "mla": (_mla_fits, _mla_weights, _mla_inputs)}

_ENGINE: _Engine | None = None
# configs vLLM refused to build, with its message: an entry's later cases do not start it again
_REFUSED: dict[str, str] = {}


def _engine(b: _Build, split: dict | None, load=None) -> _Engine:
    """The engine for this module config; a new one is built through load (see _loading)."""
    global _ENGINE
    key = json.dumps([b.family, b.config, b.engine, split], sort_keys=True)
    if _ENGINE is not None and _ENGINE.key == key:
        return _ENGINE
    if _ENGINE is not None:
        # a second engine in one process can hang in its process-group setup (seen on dcp and on
        # ROCm images): every engine is built in a fresh process
        raise FreshProcessError(f"a {b.family} engine after {_ENGINE.key[:60]}...")
    # a failed startup leaves its tensors in reference cycles (its exception's frames): collect
    # them first, or vLLM's free-memory check rejects every later engine in this process
    gc.collect()
    torch.cuda.empty_cache()
    _ENGINE = _Engine(key, b, split, load)
    return _ENGINE


def _backends(runner) -> dict[str, str]:
    return {", ".join(g.layer_names): getattr(g.backend, "__name__", type(g.backend).__name__)
            for gs in runner.attn_groups for g in gs}


def _group_spec(group):
    """A KV cache group's spec (newer vLLM keeps one per layer of the group)."""
    spec = getattr(group, "kv_cache_spec", None)
    return spec if spec is not None else next(iter(group.kv_cache_specs.values()))


def _shapes(args: tuple, kwargs: dict) -> dict:
    out = {f"arg{i}": list(v.shape) for i, v in enumerate(args) if isinstance(v, torch.Tensor)}
    out.update({k: list(v.shape) for k, v in kwargs.items() if isinstance(v, torch.Tensor)})
    return out


def _prepare(op: Op, data=None) -> dict:
    a = op.args
    if a.get("selection", "natural") != "natural":
        raise UnsupportedOpError("forced token selection is not wired yet")
    b = _BUILDERS[op.type](op)
    q = _quant(op, b.family)
    if q is not None:
        b.config["quantization_config"] = q
    kv = a.get("kv_cache_dtype")
    if kv is not None:
        b.engine["kv_cache_dtype"] = _KV_DTYPES[kv]
    split = a.get("parallel")
    # the harness's data: where the module type has loaders, on one device, and the args fit them
    loaders = _LOADERS.get(op.type) if data is not None and not any(
        v != 1 for v in (split or {}).values()) else None
    if loaders is not None and not loaders[0](a):
        loaders = None
    load = None
    if loaders is not None:
        weights = loaders[1]

        def load(model) -> None:
            weights(_module(model, b.module), data(), a)
    config = json.dumps([b.family, b.config, b.engine, split], sort_keys=True)
    if config in _REFUSED:
        raise UnsupportedOpError(_REFUSED[config])
    try:
        eng = _engine(b, split, load)
    # vLLM's startup (build, profiling, warmup) failing on this config
    except (ValueError, NotImplementedError, AssertionError, RuntimeError) as e:
        if vllm_linear._is_fault(e):
            raise
        message = f"vLLM rejected the {b.family} module: {type(e).__name__}: {e}"[:400]
        if isinstance(e, (ValueError, NotImplementedError)):  # a setting it does not take, not a failed run
            _REFUSED[config] = message
        raise UnsupportedOpError(message) from e
    # an unspecific name resolves per attention backend (DeepSeek-V4 turns fp8 into its packed record)
    stored = eng.runner.vllm_config.cache_config.cache_dtype
    if kv is not None and stored != _KV_DTYPES[kv]:
        raise UnsupportedOpError(f"vLLM keeps this cache as {stored} here, not as {kv}")
    skipped = eng.skipped[0] if loaders is not None and eng.skipped else None
    if eng.loaded != b.module or skipped:  # the module does not hold the harness's weights
        loaders = None
    try:
        seen = eng.step(a["batch"], b.module, None if loaders is None else _sizes(data()))
    except (ValueError, NotImplementedError, AssertionError) as e:
        if vllm_linear._is_fault(e):
            raise
        raise UnsupportedOpError(f"vLLM rejected the batch: {type(e).__name__}: {e}"[:400]) from e
    if loaders is not None:
        try:
            with torch.inference_mode():  # the caches are the runner's inference tensors
                loaders[2](eng, _module(eng.runner.model, b.module), seen, data(), a)
        except (LookupError, ImportError) as e:  # a cache this vLLM lays out in a way the loader does not know
            skipped, loaders = f"{type(e).__name__}: {e}"[:300], None
            seen.pop("reset", None)
    ctx = {"engine": eng, **seen,
           "meta": {"reference_data": loaders is not None,
                    **({"reference_data_skipped": skipped} if skipped else {}),
                    "vllm_engine": vllm_engine.meta(), "vllm_family": b.family, "vllm_repo": _MODELS[b.family]["repo"], "vllm_module": b.module,
                    "vllm_backends": _backends(eng.runner),
                    "vllm_attn_metadata": {k: type(v).__name__ for k, v in (seen["fc"].attn_metadata or {}).items()},
                    # the tensors the module was called with on this rank (tokens it computes)
                    "module_calls": [{"call": n, **_shapes(a, k)} for n, a, k, _ in seen["calls"]],
                    "scheduled_tokens": sum(r.num_tokens - r.num_computed_tokens for r in eng.reqs),
                    "kv_cache_dtype": stored,
                    "kv_cache_tensors": _cache_dtypes(eng.runner),
                    "kv_cache_groups": [
                        {"spec": type(spec).__name__, "block_size": spec.block_size,
                         "dtype": str(getattr(spec, "dtype", "")).removeprefix("torch.")}
                        for spec in map(_group_spec, eng.runner.kv_cache_config.kv_cache_groups)]}}
    _kernel(ctx)
    torch.cuda.synchronize()
    return ctx


def _replaying(ctx: dict):
    """The model runner step's context: inference mode, vLLM's current config, forward context."""
    import contextlib

    from vllm.config import set_current_vllm_config
    from vllm.forward_context import override_forward_context
    stack = contextlib.ExitStack()
    stack.enter_context(torch.inference_mode())
    stack.enter_context(set_current_vllm_config(ctx["engine"].runner.vllm_config))
    stack.enter_context(override_forward_context(ctx["fc"]))
    return stack


def _calls(ctx: dict):
    """Every call the step made into the module, in order, each under its forward context."""
    from vllm.forward_context import override_forward_context
    out = None
    for name, args, kwargs, fc in ctx["calls"]:
        with override_forward_context(fc):
            r = ctx["fns"][name](*args, **kwargs)
        if name != "forward_kv":
            out = r
    return out


def _kernel(ctx: dict) -> None:
    with _replaying(ctx):
        ctx["out"] = _calls(ctx)


def _cudagraph(ctx: dict) -> bool:
    """vLLM would replay this as a full CUDA graph: uniform decode within capture sizes, backend support."""
    with ctx["engine"]._configured():  # backends read vLLM's current config to answer
        return _full_graph(ctx["engine"])


def _full_graph(eng: _Engine) -> bool:
    from vllm.v1.attention.backend import AttentionCGSupport
    qs = {r.num_tokens - r.num_computed_tokens for r in eng.reqs}
    if len(qs) != 1:
        return False
    q = qs.pop()
    if not eng.capture or q * len(eng.reqs) > eng.capture[-1]:
        return False
    need = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE if q == 1 else AttentionCGSupport.UNIFORM_BATCH
    for gs in eng.runner.attn_groups:
        for g in gs:
            support = g.backend.get_builder_cls().get_cudagraph_support(eng.runner.vllm_config, _group_spec(g))
            if support.value < need.value:
                return False
    return True


def _ready_upstream(ctx: dict) -> None:
    """A top-k reusing layer waits on events its source layer records in the same graph;
    captured alone, record them here (already satisfied) instead."""
    stream = torch.cuda.current_stream()
    for m in ctx["engine"].runner.model.modules():
        group = getattr(getattr(m, "impl", None), "index_group", None) or getattr(m, "index_group", None)
        for name in ("logical_topk_ready", "physical_topk_ready"):
            ev = getattr(group, name, None)
            if ev is not None:
                ev.record(stream)


def _launcher(ctx: dict):
    from vllm.distributed.parallel_state import graph_capture
    eager = (lambda: _kernel(ctx)), False
    if not _cudagraph(ctx):
        return eager
    err = None
    try:
        with _replaying(ctx):
            for _ in range(2):
                _calls(ctx)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with graph_capture(torch.device("cuda", torch.cuda.current_device())) as gc_, \
                    torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle(), stream=gc_.stream):
                _ready_upstream(ctx)
                ctx["graph_out"] = _calls(ctx)
        torch.cuda.synchronize()
    except Exception as e:  # fall back to eager, as the linear launcher does
        if vllm_linear._is_fault(e):
            raise
        torch.cuda.synchronize()
        err = e
    if not ranks.agree(err is None):  # every rank replays, or every rank runs eagerly
        print(f"[vllm.attention] CUDA-graph capture failed, timing eagerly: {type(err).__name__}: {err}"[:300]
              if err else "[vllm.attention] another rank's CUDA-graph capture failed, timing eagerly",
              file=sys.stderr)
        return eager
    ctx["graph"] = g
    return g.replay, True


