# B300 Ergo vLLM profile on the #78632 engine: method and decision rule

Branch `dnm/b300-ergo-vllm-main-profile`. Kernel analysis only: throughput and latency from a run on
this branch are not a result and must not be published.

Engine commit `ba7111d19` (vllm-project/vllm#78632, "[Perf][Ergo] TP8 specialized decode"), reached
through `vllm/vllm-openai:nightly-17d1fbeb2cf4119e04ab42efcc29406341dee1e8`, amd64 digest
`sha256:1edba771363734a1cd9a5f17cd974605f863accfa675bc7f956e25a272e20f7d`. The published B300 recipe
ran `amazon-fmr-ergo@sha256:ce9a16ef…` (engine `0.1.dev26190+g7fd7b0f93`, built 2026-12-01), which
predates that commit, so this arm changes the image; see `configs/nvidia-master.yaml:6754`.

## Scope of every number here

Two labels go on every table and chart this branch produces, in the caption, not a footnote:

- **TP8 without expert parallel, specialized decode.** This arm is the #78632 TP8 specialized decode
  path, not the published B300 Ergo recipe, which runs `deep_gemm_mega_moe` with EP8. Their kernels
  differ, so no number from this branch may be compared with a published Ergo number, and no ratio
  between the two is meaningful. The MoE backend difference is forced, not a choice:
  `deep_gemm_mega_moe` is rejected by `specialized_decode/__init__.py:160-163`.
- **MoE untuned.** The recipe sets `kernel-config: {"enable_flashinfer_autotune":false}` because the
  tuner overran the 7200 s health limit (run 52845421030: 2278 s of weight load, then 17 of 21
  tactics in 78 min, killed). Its tactics are separately compiled variants of the same MoE kernel, so
  an untuned kernel can run faster or slower than a tuned one. MoE rows therefore read "untuned",
  with the exact kernel names the trace recorded.

Untuned MoE time picks a target; it does not size a gain. Before any MoE climb is chosen, take one
tuned check: that MoE kernel alone, with the profile's shapes and image, tuned offline on one node,
and read its kernel time against the untuned one. Until that check exists, treat the MoE share as a
lower or upper bound of unknown sign.

Cheapest form of that check: the c8 point with autotune left on, `TRITON_CACHE_DIR` and
`VLLM_CACHE_ROOT` back on the shared per-image cache, and a one-node job whose only purpose is to
reach healthy. The tuner then writes 21 tactics per MoE shape and later runs hit them
(`_load_shared_autotune_cache`, `warmup/kernel_warmup.py:604`, needs a matching file on every rank in
the tuning group, because FlashInfer keys MoE entries per tp/ep rank). It costs about 40 min of tuning
per shape set, and today that shared volume returned EFAULT, so a private copy of the cache is the
fallback.

## What changed against the published recipe

Recipe: `benchmarks/single_node/srt-slurm-recipes/ergo/vllm/b300-fp4-mtp/agentic.yaml`.

Removed, because none of the four exists anywhere under `vllm/` at `ba7111d19`:

| Removed | What it did on the Dec 1 image |
|---|---|
| `attention-config.flashinfer_balanced_decode: true` | Let FlashInfer decode split KV across CTAs for an imbalanced batch instead of using the uniform decode split. |
| `attention-config.flash_attn_balanced_decode: true` | Same for the FlashAttention decode path (the DSpark drafter's attention backend). |
| `draft-kv-pool: true` | Carved the DSpark drafter's KV out of main KV; at 0.5 of main on some images it cost 10-55% of main KV (HANDBOOK, InferenceX #5895). |
| env `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS: 2048` | Row threshold above which the sequence-parallel all-gather was fused into `wqkv`; run 51056691087 logs `Ergo all-gather fused into wqkv from 2048 gathered rows.` |

The first three are replaced by the specialized decode's own scheduling and its persistent KV
layout; the env has no reader because the sequence-parallel residual shard is a MegaMoE feature
(`models/ergo/nvidia/model.py:204`, `use_sequence_parallel` at `:62-64`), not a TP-experts one.

Added:

- `additional-config: '{"decode_backend":"latency_specialized"}'`. Only accepted spelling
  (`specialized_decode/__init__.py:84-91`).
- `moe-backend: flashinfer_trtllm`. `deep_gemm_mega_moe` is rejected outright by
  `specialized_decode/__init__.py:160-163`, and persistent MoE needs
  `TrtLlmMxfp4Mxfp8ExpertsModular` (`decode.py:121-135`, hard failure at `decode.py:299-305`). At
  that backend the oracle offers Monolithic first (`oracle/mxfp4.py:196-229`), but Ergo's routing is
  sigmoid + bias + renormalize without groups, i.e. `RoutingMethodType.MiniMax2`
  (`fused_moe/config.py:177-187`), which Monolithic does not accept
  (`experts/trtllm_mxfp4_moe.py:332-341`), so the modular MXFP4-on-MXFP8 class is selected.
- No `enable-expert-parallel`. `specialized_decode/__init__.py:119` sets
  `tp_experts = not enable_expert_parallel`, and only the TP-sharded tier reaches 324 tokens per
  step (36 requests of 9 rows). With EP8 the cap is 64 tokens (7 requests), which would miss most of
  c64's 34.8 mean running requests. The key's search space now says `ep: 1`
  (`configs/nvidia-master.yaml:6764-6771`), which `infx/srt_slurm/single_node.py:94` requires it to
  match.

Kept and checked against the same tree: `disable_flashinfer_q_quantization`
(`config/attention.py:97`), `use_trtllm_attention` (`utils/flashinfer.py:930-1042`),
`kv-cache-dtype: fp8` with `kv-cache-dtype-skip-layers: sliding_window`
(`config/cache.py:549-555`), `enable-batch-sharded-sampling`, `async-scheduling`,
`enable-prefix-caching`, both parsers, `tool-strict-level`, `VLLM_USE_RUST_FRONTEND`,
`PYTORCH_CUDA_ALLOC_CONF`, the DSpark `speculative-config` with `rejection_sample_method: block`
(`agentic.yaml:48`). `VLLM_ENABLE_GEMM_RS` also exists (`envs.py:243`) but is inert here: it needs
`sequence_parallel` (`models/ergo/nvidia/model.py:205-206`), which needs MegaMoE.

## Precision, per `docs/MODELS.md` Ergo table

| Component | Rule (`docs/MODELS.md`) | Where the engine fixes it at `ba7111d19` | Proof line at run time |
|---|---|---|---|
| Attention Q | BF16 only, line 191 | `config/attention.py:97` flag, set in `attention-config` | `attention_config=AttentionConfig(… disable_flashinfer_q_quantization=True …)` in the non-default args line |
| QKV/O and dense-FFN weights | native BF16, line 180 | weight dtype from the checkpoint, unquantized linear | `linear | 131 | unquantized [w=bfloat16] | model.layers.[0-63].attention.{wqkv,wo}…` |
| Router gate / bias | BF16 gate, FP32 bias, line 194 | `moe.py:213-221`; `decode.py:289-293` refuses anything but a BF16 [256,8192] gate | the `Ergo specialized decode built` line only prints when that check passed |
| MoE weights | MXFP4, line 183 | MXFP4 checkpoint, `prepare_mxfp4_weights` (`experts/trtllm_mxfp4_moe.py:40-45`) | `quantization=mxfp4` in `Initializing a V1 LLM engine …` |
| MoE activations | MXFP8 or W4A8, line 184 | `moe.py:238` sets `qat_activation_key=kMxfp8Dynamic`; MXFP4×MXFP8 pair at `experts/trtllm_mxfp4_moe.py:659-670` | `Ergo specialized decode built: … persistent MoE True …` (fails at `decode.py:299` otherwise) |
| Shared-expert activations | MXFP8 or BF16, line 182 | `ops/mxfp8_quant.py:60-75` (`uses_shared_mxfp8`); the loop quantizes them itself (`decode.py:278-281`) | same line, `persistent MoE True` |
| KV, global layers (16) | BF16 or FP8, line 188 | `cache.py:549-555`, `attention.py:346-358` | `Using fp8 data type to store kv cache.` and `attention | 16 | FLASHINFER [kv_cache=fp8]` |
| KV, sliding-window layers (48) | BF16 only, line 189 | same skip-layers path | `attention | 48 | FLASHINFER` with no `[kv_cache=…]` tag |
| Reductions | BF16 in, FP32 accumulate, line 187 | `cuda_communicator.py:380` dispatch; FP32 partials in the TP all-reduce | `Using ['FLASHINFER', 'CUSTOM', 'SYMM_MEM', 'PYNCCL'] all-reduce backends … for group 'tp:0'` |
| Embedding, LM head | BF16/FP32, native BF16, lines 192-193 | unquantized | `linear | 1 | unquantized [w=float32] | model.embed_tokens` |
| Draft model | as it ships, line 196 | `FLASH_ATTN` drafter, BF16 | `Backends selected for Qwen3DSparkForCausalLM … linear | 23 | unquantized [w=bfloat16]` |

One labelled change: shared-expert activations move from BF16 to MXFP8. The table permits MXFP8 for
both shared-expert weights and activations (lines 181-182), but today's recipe runs them BF16, so
this arm's shared-expert number is not comparable to the published one without saying so.

Startup line to pin the whole decode path (new in this image, `decode.py:467`):

`Ergo specialized decode built: TP8, 64 layers, 9 tokens per request, specialized token counts
[9, 18, 27, …], persistent MoE True, SP token counts […]`

If it prints `persistent MoE False`, the arm silently fell back to the 128-token tier and the c64
trace is not measuring #78632.

## What runs

`override_tp8_c8`, `override_tp8_c32`, `override_tp8_c64` add `setup_script:
vllm-torch-profile-ergo-b300.sh` at the override's top level, beside `roles:`, which is where
`infx/srt_slurm/workload.py:194-207` reads it (the H100 profile branch, commit b0418cd45190, does
the same). Placing it under `roles.agg.args` sends it to srtctl as a server argument and the watcher
never runs. Those three overrides also add a `profiler-config` writing torch traces to
`/logs/profile`. Two further changes are startup-only: `kernel-config:
{"enable_flashinfer_autotune":false}` on the base, and `TRITON_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR`, `VLLM_CACHE_ROOT` under `/tmp/infx_cc`, because run 52845421030's c32 job
died on `OSError: [Errno 14] Bad address` reading Triton files from `/infx_compile_cache`. Every
serving point is otherwise untouched.

`benchmarks/multi_node/srt-slurm-recipes/configs/vllm-torch-profile-ergo-b300.sh` waits 480 s after
the first loaded poll, then takes four 2 s torch profiles per point while AgentX runs: two decode
windows (`num_requests_running >= 2`, nothing waiting, no `vllm:prompt_tokens_total` for 1.5 s) and
two prefill windows (opened at 4096 prompt tokens in a poll, kept only if 8192 arrive inside the
window). Each window appends running/waiting, prompt and generation token deltas, `rows = running *
9` and the rank-0 trace size to `/logs/profile/windows-<host>.jsonl`; ranks 1-7 are deleted, keeping
each trace near rank 0's size and every point well under 1 GB.

## Reading the traces

`utils/ergo_trace_summary.py <trace>` reads a torch-profiler chrome trace and prints the group shares
the rule below uses. Standard library only. `--list 40` first, to see the kernel names before trusting
a share; `--windows /logs/profile/windows-<host>.jsonl --window-index N` attaches the rows and token
deltas that window recorded. Names are matched on the modules that build the fused kernels — `ops/
routed_moe`, `ops/qkv_tcgen05`, `ops/small_m_tcgen05`, `specialized_decode/{global,swa}_attention.py`,
`boundary.py` — so anything it does not recognise is printed under its own name instead of being
hidden inside a group. Kernel time above the window span is flagged, because that means two streams
overlapped.

Step time by rows: this frontend prints only 10 s aggregates and no per-step rows line, so rows come
from `/metrics` at the window edge and per-step cost from the trace's step boundaries; `stalls.py`
client chunk medians are the cross-check.

## Decision rule, amended before any trace exists

Specialized decode fuses whole steps: one boundary kernel chain wraps per-layer fused kernels
(`boundary`/`FusedBoundary`, `routed_moe`, `qkv_tcgen05`, `global_attention`, `swa_attention`,
`small_m_tcgen05`). A step inside the loop is a single captured graph, so per-kernel totals only make
sense grouped by those names. Attribution:

- `routed_moe` (all names containing `moe`, routed and shared) → MoE.
- `qkv_tcgen05`, `global_attention`, `swa_attention`, `small_m_tcgen05` → attention.
- `boundary`/`FusedBoundary` chains, all-reduce and any `nccl`/`symm` kernel → collectives and
  boundary norms.
- everything else, plus gaps between kernels → unaccounted.

Shares are of wall time inside the window. Thresholds are unchanged:

1. MoE at or above 45%: target the MoE path — persistent-MoE fusion and weight layout (#78632
   follow-ups, #72649, #73564), shared-expert fusion.
2. Attention at or above 30%: target the specialized attention kernels only for windows whose rows
   are at most 324, i.e. inside the specialized tier; a window above 324 rows is running the stock
   path and targets general decode attention (#72980, #72751).
3. Collectives plus boundary norms at or above 25%: target the TP8 collective fusion (#72158) and
   the boundary chain's norm fusion.
4. Unaccounted gaps at or above 20%: launch- or host-bound; target graph coverage and launch fusion
   (#72370, #72412, #75300) before any kernel work.
5. No category at 40% and all of (1)-(4) below threshold: balanced step, take the cheapest A/B from
   the merged list and re-profile.
6. Prefill still counts: if prefill steps are 20% or more of sampled step time, or stall share
   (17.3% at c64, run 51056691087) is prefill-blocked, the target is chunked-prefill and batching
   policy, not a kernel.

Order: c64 first (published peak 41,555 tok/s/GPU, 28.8% stall), then c32 (27,632, 11.7%), then c8
(7,312, 1.8%). A window whose unaccounted share exceeds 35% is a measurement problem; re-take it
before choosing a target.
