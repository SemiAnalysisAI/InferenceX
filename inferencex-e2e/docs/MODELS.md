# Models

This document tracks every model benchmarked by InferenceX-e2e: when it was added, which benchmark scenarios are currently active for it, and which scenarios are deprecated. Results for active scenarios are published to <https://inferencex.com/>.

## Review and merge SLO

Following the principles of fairness and equitableness, the service-level objective (SLO) we aim for when reviewing and merging PRs is `max(1 day from when pinged on slack, vendor response time)`. Vendor response time is the time vendors take to respond to InferenceX core maintainers' questions, messages, PRs, requests for follow-up reviews, etc. We will probably review and merge PRs sooner than this formula allows, but this is the SLO we aim for.

## Serving-image main-branch policy

For official InferenceX (non-preview) submissions with upstream hardware support, established models must use official upstream engine images built from the engine's `main` or `master` branch (or equivalent default development branch), except as allowed below. New models may temporarily use model-enablement branches, but must move to main-branch images within a reasonable time after release.

Coding agents can produce optimizations faster than human CODEOWNERS in projects such as vLLM and SGLang can review and merge them. To get useful optimizations onto the AgentX dashboard sooner, official upstream images built from non-main branches are also allowed when all of the following conditions are met:

- The engine is community-based, such as SGLang, vLLM, or TokenSpeed.
- The respective upstream community maintainers explicitly approve using the branch and its official image for the submission: Inferact for vLLM, RadixArk for SGLang, and LightSeek for TokenSpeed.
- The upstream PRs containing the submitted changes must merge into `main` (or the equivalent default development branch) in a timely manner after submission, and the submission must then move to a main-branch image.

The submission must link the upstream PRs, maintainer approval, and image build/source provenance so reviewers can verify the exception. Timeliness is assessed case by case with the upstream maintainers; this is not permission to maintain a permanent out-of-tree fork.

This exception changes branch eligibility only. The image must still be published by the upstream project and run as shipped; existing engine-patch restrictions, engine-submission ordering, precision rules, and evaluation requirements still apply.

## Deprecation policy

InferenceX-e2e runs on a fixed GPU pool with a small team, so scenarios, precisions, and recipe variants that no longer earn their cluster hours are retired. The support matrix below is the current record of what is active and retired; git history and `perf-changelog.yaml` hold past settings.

MiniMax-M3.1-Flash (`minimaxm31flash`) will be deprecated once the MiniMax-M4 open weights are released. MiniMax-M3.1-Flash PRs that are still unmerged at that point will probably not be merged. Its Agentic coding coverage stays active until then. This notice schedules deprecation; it does not remove configs or recipes.

## Benchmarks what matters

In general, we should be benchmarking free & ~open engines that is used in production by actual customers. Priority goes towards stuff that is used more in prod

- **Pending A/B baseline retirement (not yet enacted):** standalone non-spec-decode baselines kept only for comparison with speculative decoding are slated for retirement. `glm5.2` has no active non-spec-decode configs. Retire one only once replacement coverage exists for the affected model, hardware, and engine. A spec-decode counterpart existing is not by itself a reason to remove a config.
- **No separate A/B tracks for new models:** [`infx/golden_al_distribution/`](../infx/golden_al_distribution) pins speculative AgentX runs to one measured acceptance-length curve, so spec-decode results are comparable on their own. New models do not need a non-spec-decode baseline from day 0.
- **Publish the best Pareto points, with or without speculative decoding.** Recipes may disable MTP, EAGLE/EAGLE3, DSpark, or another draft method when that gives a better operating point. Valid non-spec-decode results stay eligible under the [North-star Pareto policy](#north-star-pareto-policy), so a frontier may mix both.

## all-reduce policy

New models must not use integer-quantized all-reduce, including INT4, INT6, and INT8. This restriction addresses accuracy regressions in 800k+ long-context evaluations and quality drops observed by teams deploying it in end-user production workloads. 

Existing models listed in the [model support matrix at the policy baseline](https://github.com/SemiAnalysisAI/InferenceX/blob/2a45791dab6ade3dd855a67eb3ee923389124af8/inferencex-e2e/docs/MODELS.md#model-support-matrix) are grandfathered, including subsequent recipe and image updates for those models. The exception does not extend to new model releases or architectures added later, even if they reuse a prefix. Existing eval, draft-precision, and deprecation rules still apply; historical results are unchanged.

For non-grandfathered models, `ROCM_QUICK_REDUCE_QUANTIZATION`, `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`, `AITER_QUICK_REDUCE_QUANTIZATION`, and equivalent controls must not be set to values other than `0` or `NONE`. An unset control is acceptable only when the pinned engine's effective default disables integer quantization; `0` is acceptable only where the engine interprets it as disabled. SGLang ROCm serving workers must explicitly set `ROCM_QUICK_REDUCE_QUANTIZATION=NONE` to override integer-quantized image defaults, such as the `INT8` setting in the [ROCm Dockerfile](https://github.com/sgl-project/sglang/blob/f1a36c4789e6a4e766e00a902728ebd37a9df604/docker/rocm.Dockerfile); unset or `0` does not satisfy this SGLang requirement. Check inherited environment, container defaults, and every serving role, not just the recipe's visible flags.

## Scenarios

| Scenario | ISL/OSL | Status |
|---|---|---|
| Agentic coding | Long Context, Multi Turn Realistic traffic trace replay with sub agents | Active. This is the trace-replay agentic-coding benchmark (see the srt-slurm recipes under [`benchmarks/single_node/srt-slurm-recipes/`](../benchmarks/single_node/srt-slurm-recipes) and the shared client [`benchmarks/srt_agentic.sh`](../benchmarks/srt_agentic.sh)). Going forward, new models will likely be onboarded with agentic coding only. Speculative decoding may be enabled or disabled to produce the best Pareto points; a separate non-spec-decode A/B baseline is not required (see [Deprecation policy](#deprecation-policy)). |
| Single-turn 8k1k | 8192 / 1024 | Active. This is the primary fixed-sequence-length scenario. |
| Video generation | H3: 124 frames at 24 fps, 1344x768, C1 | GB200 configs select MiniMax-H3 on both engines in BF16 with 1, 2, 4 or 8 GPUs; the 8 GPU point spans two nodes. GB200 configs select Wan2.2-T2V-A14B on both engines in BF16 with 1, 2, 4 or 8 GPUs; the 8 GPU point spans two nodes. GB300 configs select MiniMax-H3 on both engines in BF16 with 1, 2, 4 or 8 GPUs; the 8 GPU point spans two nodes. GB300 configs select Wan2.2-T2V-A14B on both engines in BF16 with 1, 2, 4 or 8 GPUs; the 8 GPU point spans two nodes. VR200 configs select MiniMax-H3 and Wan2.2-T2V-A14B on both engines in BF16 with 1, 2 or 4 GPUs. RTX PRO 6000 configs select both models on both engines in BF16 with 2, 4 or 8 GPUs. MiniMax-H3 uses native srt-slurm: SGLang selects 20-clip `h3-v2.yaml` `release-v2` C1 points on 1, 2, 4 and 8 B200, H200 or MI355X GPUs and 2, 4 and 8 H100 or A100 GPUs, and vLLM-Omni the same B200, H200, H100, A100 and MI355X points. Wan2.2-T2V-A14B (`wan22-v2.yaml` `release-v1`: the same prompts and seeds, 81 frames at 16 fps, 1280x720, 20 clips) runs on vLLM-Omni on 1, 2, 4 and 8 B200 or B300 GPUs and 2, 4 and 8 H100 or H200 GPUs, also in FP8 on B200 and B300, and on SGLang on 1, 2, 4 and 8 B200 or B300 GPUs, 2, 4 and 8 H200 GPUs, and 4 and 8 H100 GPUs. The client and server live in [`video-generation`](../../video-generation); energy is reported per valid clip. Config presence does not qualify execution, power, or quality. See [video delivery](video-generation.md). |
| Single-turn 1k1k | 1024 / 1024 | Deprecated since 2026-07-17 ([#2263](https://github.com/SemiAnalysisAI/InferenceX/pull/2263)), to save GPU cluster time for higher-priority real-world agentic-coding benchmarks and new frontier models. Archived configs lived in `configs/deprecated/` until it was deleted (#3463); see git history. The GLM-5.1 B200 TileRT point added later in [#2533](https://github.com/SemiAnalysisAI/InferenceX/pull/2533) was the last 1k1k config; it was retired on 2026-10-01 ([#3638](https://github.com/SemiAnalysisAI/InferenceX/pull/3638)). |
| Single-turn 1k8k | 1024 / 8192 | **Deprecated for all models** since 2026-03-27 ([#911](https://github.com/SemiAnalysisAI/InferenceX/pull/911)), to save GPU cluster time for higher-priority real-world agentic-coding benchmarks and new frontier models. Configs were removed, not archived. |

## AgentX Guidelines

### E2E normalized interactivity and Pareto-frontier policy

E2E normalized interactivity is the primary user-side latency metric and default x-axis for AgentX trace-replay results. For every valid profiling request `i`, let `OSL_i` be its positive output sequence length and `E2EL_i` be its positive end-to-end latency through HTTP response completion.

Use `full_response_request_latency` when available. Profiles that report `time_to_first_token` and `full_decode_duration` contain the same interval as their sum. Use `request_latency` only when neither measurement is available. It ends at the last parsed content, which can arrive well before the server finishes generating tokens under `ignore_eos`.

First compute the per-request time per output token:

`r_i = E2EL_i / OSL_i` (seconds per output token)

For percentile `q`, E2E normalized interactivity is:

`E2E normalized interactivity_q = 1 / percentile_q({r_i})` (output tokens/s/user)

The dashboard defaults to P90. Taking the percentile in seconds per output token before inverting preserves the slow-tail interpretation while presenting a higher-is-better rate. This is not the ratio of separately aggregated OSL and E2EL percentiles. At the request level, the metric can be understood approximately as:

`OSL / E2EL ≈ 1 / (TPOT + TTFT / OSL)`

Intuitively, it can be thought of as decode interactivity with a penalty for the queueing and prefill time during which the user receives no output tokens.

### Advantages

- It reduces the direct effect of variable AgentX output lengths on raw E2E latency: a request is not treated as slower merely because it correctly generated more output.
- It captures both TTFT and decode cadence in one user-facing delivery rate, discouraging configurations that improve decode-only interactivity while allowing TTFT or total task completion time to regress.
- It provides a higher-is-better optimization target in familiar tokens/s/user units while retaining the complete request path.

### Tradeoffs and limitations

- It is not conventional decode interactivity (`1 / TPOT`), so the absolute values are not directly comparable. E2E normalized interactivity is typically lower because it includes TTFT.
- TTFT is amortized over OSL, so short outputs receive a larger TTFT penalty than long outputs. The metric remains workload-dependent and comparisons require the same trace distribution and benchmark methodology.
- A single combined metric cannot show whether a regression came from TTFT or decode. The separate E2E latency, interactivity, and TTFT views remain diagnostic views.
- The metric requires persisted per-request traces with valid E2EL and OSL values. Runs without those traces cannot participate in the canonical frontier.

### North-star Pareto policy

For every supported y-axis metric and comparison group, the Pareto frontier computed against E2E normalized interactivity is the canonical AgentX **North Star** frontier. All other AgentX x-axis views are gated by that canonical winner set:

- The E2E normalized interactivity view displays the canonical frontier.
- The E2E latency, conventional interactivity, and TTFT views display the intersection of the canonical North Star frontier and the true Pareto frontier in the currently displayed coordinates.

Therefore, a point cannot appear on any AgentX Pareto frontier unless it is both a North Star winner and non-dominated on the selected chart. This prevents a configuration from entering a published frontier by optimizing one secondary latency metric at the expense of end-to-end user experience. Dominated points remain available in the unfiltered scatter view for diagnosis.

### Engine submission policy

Based on feedback from Tier 1 AI labs and the broader ML community about what they want to see in InferenceX AgentX, InferenceX uses an explicit model-to-framework mapping. Labs have reported that proprietary or hardware-specific engines such as TensorRT-LLM and ATOM do not always provide every feature their AgentX workloads require.

The native/upstream engines in the table below are the first-class engines for each model. If a provider supports both the native/upstream vLLM engine and native/upstream SGLang engine as first-class LLM engines, it must first submit the engine or engines assigned by this mapping before submitting additional non-vLLM/SGLang engines such as ATOM, TensorRT-LLM, or TokenSpeed. Multiple additional non-vLLM/SGLang engines may be submitted.

There are two exceptions to this ordering guideline:

1. Brand-new hardware SKUs, such as MI455X UALoE72, VR200 NVL72, Rubin NVL8, TPUv8t, and TPUv8i, may use a hardware-specific engine first for initial support. The corresponding native/upstream vLLM or SGLang submission is expected to follow shortly afterward.
2. For a new model architecture, a provider may use another engine first if it cannot support the mapped native/upstream vLLM or SGLang engine as a first-class engine and can articulate to core maintainers a fundamental, first-principles reason why the mapped framework does not yet support the hardware-model combination.

InferenceX supports the maintainers of both SGLang and vLLM and reflects feedback from AI labs and the ML community that want to see performance from both frameworks. Among models assigned to one primary framework, the mapping splits assignments evenly between vLLM and SGLang. Models mapped to both provide shared coverage. This ensures that InferenceX tests both frameworks equally without favoring one over the other.

The table also records both the agreed plan-of-record (PoR) draft-model mapping and proposals that still require partner alignment.

| Model | Primary native/upstream engines | Agreed draft model(s) (PoR) | Proposed draft model(s) pending partner alignment | Additional engines |
|---|---|---|---|---|
| GLM-5.2 (`glm5.2`) | native/upstream SGLang engine | native MTP | None | Additional non-vLLM/SGLang engines under the ordering guideline and exceptions above |
| GLM-5.3-Flash (`glm5.3flash`) | native/upstream SGLang engine | native MTP | None | Additional non-vLLM/SGLang engines under the ordering guideline and exceptions above |
| GLM-5.4 (`glm5.4`) | native/upstream vLLM engine | native MTP | None | Additional non-vLLM/SGLang engines under the ordering guideline and exceptions above |
| Qwen3.8-Flash-Next (`qwen3.8next`) | native/upstream SGLang engine | TBD | native MTP (built-in 4B multi-step module; golden AL collector: [`qwen3.8next_fp4_b300_vllm.sh`](../benchmarks/single_node/speedbench/qwen3.8next_fp4_b300_vllm.sh)) | Additional non-vLLM/SGLang engines under the ordering guideline and exceptions above |

### Framework key policy

The `framework` key in `*-master.yaml` names only the base serving engine, such as `vllm`, `sglang`, `trt` (TensorRT-LLM), `atom`, `tokenspeed`, or `vllm-omni`. It never encodes disaggregation, the router, or the orchestration layer: values such as `dynamo-vllm`, `dynamo-sglang`, `dynamo-trt`, `vllm-disagg`, `sglang-disagg`, `atom-disagg`, `vllm-llmd`, and `llmd-vllm` are not allowed.

Disaggregated serving and routers or orchestrators such as SMG, vllm-router, Dynamo, atomesh, and llm-d remain allowed. Declare disaggregation with `disagg: true` and the router or orchestrator with the `router` metadata key (see [config fields](../configs/CONFIGS.md)); neither changes `framework`.

The following existing models are grandfathered and may keep their current composite `framework` values: Kimi-K3.1-Pro (`kimik3.1`), DeepSeek-V4.1-Flash (`dsv41flash`), MiniMax-M3.1-Flash (`minimaxm31flash`), Muse Spark Open 816B-A42B (`musespark`), GLM-5.3-Flash (`glm5.3flash`), GLM-5.3 (`glm5.3`), GLM-5.2 (`glm5.2`), Qwen3.8-Flash-Next (`qwen3.8next`), and DeepSeek-R1-0528 (`dsr1`). Every other model, including all newly added models, must use the base framework value.

### KV cache offloading policy

To align with the design principle of shipping quickly by limiting scope, the initial AgentX policy permits only CPU DRAM KV cache offloading, and its use is optional. Supported approaches include the vLLM Connector, LMCache, SGLang HiCache, Mooncake CPU DRAM Connector, Dynamo KVBM, CPU DRAM P2P pooling, and similar CPU-memory mechanisms. Vendors may enable or disable CPU KV cache offloading for each submission at their discretion, including disabling it when that produces better Pareto points.

The amount of CPU DDR5 used for KV cache offloading must be proportional to the fraction of a server's GPUs used by the serving configuration:

`allowed CPU DRAM = per-server baseline CPU DRAM × (GPUs used by the configuration / total GPUs in the server)`

This rule applies independently to each server.

A server that runs none of the configuration's inference workers has no GPUs in use, so its allowance is zero. CPU DRAM on such a server (a frontend, router, benchmark-client or other infrastructure node) may not hold KV cache: no standalone store, such as a Mooncake store service, and no other offload pool may be placed there. A standalone store on a server that does run inference workers is allowed, and it counts toward that server's allowance together with the pools inside the workers.

| CPU DRAM capacity class | Example SKUs | Per-server baseline and limit |
|---|---|---|
| No standardized CPU DRAM capacity | HGX B200, HGX B300, MI355X chassis | At most 3 TB per server. A configuration using 4 of 8 GPUs may therefore use at most 1.5 TB of CPU DRAM for KV cache offloading. |
| Standardized CPU DRAM capacity | TPUv7, GB200 NVL72, GB300 NVL72 | The SKU's standard installed CPU DRAM capacity is the baseline, with no additional per-server hard cap. The proportional-GPU rule still applies. |

The 3 TB limit prevents an unrealistic memory-capacity race in which hardware vendors ask CSPs and OEMs to install the maximum number of high-capacity DIMMs, potentially reaching 6 TB per server. Total cost of ownership (TCO) per accelerator chip will be normalized by the cost of the server's total CPU DDR5 capacity.

Other offloading tiers, including NVMe KV cache offloading, are outside the initial scope and may be introduced after the InferenceX v3 release. NVMe KV cache offloading is tentatively targeted as a fast follow-up in InferenceX v3.5 or as part of InferenceX v4.

### Lossless NF12 counts as BF16

Wherever a precision policy on this page says BF16, lossless NF12 with an escape index is also allowed. [NF12](https://github.com/dphnAI/nf12/blob/master/docs/SPEC.md) stores BF16 values in 12 bits. Groups that do not fit are kept as their original BF16 values and found through the escape index, so every value must decode to exactly the same BF16 bits. NF12 without an escape index, or any version that rounds or clips values, does not count as BF16.

### Kimi K3.1 Pro week-1 precision policy

Agreed by the vLLM and SGLang communities for week-1 official AgentX results. "Native" means the precision of the original released checkpoint. BF16 includes [lossless NF12](#lossless-nf12-counts-as-bf16).

| Component | Rule |
|---|---|
| Linear ops | Must match native (BF16) |
| Shared expert | Must match native (BF16) |
| MoE weights | MXFP4 or NVFP4 |
| MoE activations | A4W4 allowed |
| MoE dispatch | MX/NV-style quantization allowed |
| MoE combine | Must match native (BF16) |
| Chip to Chip Communication reductions (All Reduce, Reduce Scatter, MoE EP Combine, etc.) | Must match native (BF16) |
| KDA cache | FP32 |
| Conv cache | Native (BF16) or FP32 |
| Indexer cache | FP4 allowed |
| KV cache | FP8 allowed. FP4 only if the native checkpoint ships an FP4 KV cache |

- EPLB: dynamic only, static EPLB not allowed.
- A4W4 and NVFP4 MoE are allowed because AMD has no W4A8 (FP4 weight, FP8 activation) MoE kernel.
- FP4 KV cache without native support is not allowed in official AgentX results for week 1; it may be reconsidered once it passes KVV (and/or TB 4.0). Vendor blogs may still show it on the AgentX harness: such results must be labeled unofficial per the InferenceX/AgentX trademark and should include the full KVV suite showing FP4 KV cache passes or is near every KVV eval.
- Engines outside vLLM, SGLang, TileRT and TokenSpeed on widely available hardware (i.e. not MI455X, Rubin, etc.) must first pass KVV (and/or TB 4.0), with logs and reproduction scripts, before submitting.
- Any rule may be revisited after week 1 with a passing KVV (and/or TB 4.0) result. Passing requires public reproduction scripts and full logs.

### Amazon Ergo precision policy

Applies to every submitter of official AgentX results on Amazon Ergo (vLLM, SGLang, NVIDIA, AMD, Amazon and others). Reasonable changes can be made if mutually agreed upon. "Native" means the precision of the original released checkpoint, [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) (MXFP4 routed experts). BF16 includes [lossless NF12](#lossless-nf12-counts-as-bf16).

InferenceX is an accelerator benchmark. Official submissions from both vLLM and SGLang are supported on this model, but vLLM and SGLang results on the same accelerator SKU are not shown side by side on the same dashboard.

| Component | Rule |
|---|---|
| Linear ops (attention QKV/O projections, dense first-layer FFN) weights | Must match native (BF16) |
| Shared expert weights | MXFP8 or BF16 (native BF16) |
| Shared expert activations | MXFP8 or BF16 |
| MoE weights | Must match native MXFP4 (official Amazon-FMR/Ergo checkpoint) |
| MoE activations | MXFP8 or W4A8 allowed. W4A4 not allowed |
| MoE EP dispatch | MX-style quantization allowed |
| MoE EP combine | Native: BF16 input, FP32 accumulation |
| Chip-to-chip reductions (AllReduce, ReduceScatter, MoE EP combine, etc.) | Native: BF16 input, FP32 accumulation |
| KV cache (global-attention layers) | BF16 or FP8 |
| KV cache (sliding-window layers) | BF16 only |
| KV cache (all layers) | FP4 not allowed |
| Attention query (Q) | BF16 only. FP8 query quantization is not allowed until the Amazon model team confirms whether production uses it |
| Embedding | BF16 or FP32 (native FP32) |
| LM head weights | Must match native (BF16) |
| Router / gating weights | Must match native (BF16 gate, FP32 bias) |
| Norms and residual scales | BF16 or FP32 (native FP32) |
| Draft model (native DSpark) | Serve as it ships, per [Draft-model precision](../../CONTRIBUTING.md#draft-model-precision) ([Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark), native BF16) |
| Draft KV cache | Must follow the draft KV-cache dtype rule in [Draft-model precision](../../CONTRIBUTING.md#draft-model-precision) |

- EPLB: none or dynamic, static EPLB not allowed.
- W4A4 MoE is not allowed: Amazon reports quality degradation with FP4 activations on this model in production.
- Sliding-window KV cache stays BF16 because Amazon runs sliding-window attention in BF16 in production.
- FP8 query quantization is not allowed until the Amazon model team confirms whether they use it in production. This covers FlashInfer Q quantization, which vLLM disables with `attention-config` `"disable_flashinfer_q_quantization": true`, and prefill query quantization, so vLLM `attention-config` `"use_prefill_query_quantization": true` is not allowed.
- Speculative decoding: every submission uses the native Ergo DSpark drafter.
- Golden AL: SemiAnalysis collected the curve with the standard SPEED-Bench coding collector ([#5344](https://github.com/SemiAnalysisAI/InferenceX/pull/5344), [curve](../infx/golden_al_distribution/ergo-mxfp8__dspark__ergo-dspark__probabilistic-block.yaml)).
- Any rule may be revisited with a passing hard SOTA evals result. Passing requires public reproduction scripts and full logs.

### GLM-5.4 precision policy

Applies to every submitter of official AgentX results on GLM-5.4 (vLLM, SGLang, TokenSpeed, NVIDIA, AMD, Z.ai and others). Reasonable changes can be made if mutually agreed upon. "Native" means the precision of the original released checkpoint, [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4/tree/cd20088dd857fdd2f08cf7a040e7d82a1133e32c) (MXFP8: E4M3 weights with one UE8M0 scale per 32 values; embedding, LM head, router, norms, loop gates and vision tower in BF16). The full-precision release is [zai-org/GLM-5.4-BF16](https://huggingface.co/zai-org/GLM-5.4-BF16). BF16 includes [lossless NF12](#lossless-nf12-counts-as-bf16).

| Component | Rule |
|---|---|
| Linear ops (MLA q_a, q_b, kv_a, kv_b and o projections; dense FFN in layers 0-2) weights | Must match native MXFP8, or BF16 |
| Linear ops activations | MXFP8 or BF16. FP8 is allowed but not recommended |
| Shared expert weights | Must match native MXFP8, or BF16 |
| Shared expert activations | MXFP8 or BF16 |
| MoE weights | Must match native MXFP8 (official zai-org/GLM-5.4 checkpoint), or BF16. FP4 (NVFP4, MXFP4) MoE weights are disallowed until DeepSWE accuracy is proven through InferenceX CI |
| MoE activations | MXFP8 or BF16. W4A8 and W4A4 not allowed |
| MoE EP dispatch communication | MX-style quantization allowed |
| MoE EP combine communication | Native: BF16 input, FP32 accumulation |
| Chip-to-chip communication reductions (AllReduce, ReduceScatter, MoE EP combine, etc.) | Native: BF16 input, FP32 accumulation |
| KV cache storage (main model) | BF16 or FP8 allowed. FP4 KV cache is not allowed |
| KV cache (128-token loop-window bank) | Same dtype as the main MLA KV cache |
| Attention query (Q) | BF16 or FP8 |
| DSA indexer wq_b and wk weights | Must match native MXFP8, or BF16 |
| DSA indexer weights_proj and k_norm | Must match native (BF16) |
| Indexer K cache | BF16 or FP8 allowed. FP4 indexer cache is not allowed |
| Loop damp gates | Must match native (BF16) |
| Loop layers (run twice with shared weights) | Both passes use the same stored weights and scales |
| Embedding | Must match native (BF16) |
| LM head weights | Must match native (BF16) |
| Router / gating weights | Must match native (BF16 gate, FP32 bias) |
| Norms and residual scales | BF16 or FP32 (native BF16) |
| Draft model (native MTP) | Native MTP only, served as it ships |
| Draft KV cache | Same dtype rule as the main KV cache |

- EPLB: none or dynamic; static EPLB not allowed.
- No FP4 of any kind: no FP4 weights or activations, no FP4 KV cache (for example `nvfp4_ds_mla`) and no FP4 indexer cache. FP4 MoE may be reconsidered once DeepSWE accuracy is proven through InferenceX CI, with public reproduction scripts and full logs.
- Requantized checkpoints (NVFP4, MXFP4, INT8 or block FP8 conversions of the official weights) are not allowed.
- Speculative decoding: every submission uses the native GLM-5.4 MTP head. External drafters are not allowed.
- Each submission states its KV cache, indexer cache and attention query dtypes explicitly.
- FP8 attention queries are allowed with FlashInfer sparse MLA on Blackwell and AITER sparse MLA on AMD. Both use `--kv-cache-dtype fp8`.
- For each run, record the FP8 activation group size (DeepGEMM 1x128 or MXFP8 1x32), the selected attention and MoE backends and the sliding-window KV dtype from the server log. Weight scales alone do not identify the activation group size.
- Integer-quantized all-reduce is prohibited.
- Any rule may be revisited with a passing hard SOTA evals result. Passing requires public reproduction scripts and full logs.

## Model support matrix

| Model architecture class | Prefix | Date added | Active scenarios | Deprecated scenarios |
|---|---|---|---|---|
| GLM-5.4 | `glm5.4` | 2026-12-23 | Agentic coding (vLLM native MTP on B300 and MI355X; TokenSpeed native MTP on MI355X; [precision policy](#glm-54-precision-policy)) | |
| Amazon Ergo | `ergo` | 2026-12-11 | Agentic coding (vLLM DSpark configs for B200, B300, H200 and two-node H100; golden AL curve `ergo-mxfp8__dspark__ergo-dspark__probabilistic-block.yaml`; [precision policy](#amazon-ergo-precision-policy)) | |
| GLM-5.3-Flash | `glm5.3flash` | 2026-11-05 ([#4708](https://github.com/SemiAnalysisAI/InferenceX/pull/4708)) | Agentic coding (SGLang MTP and vLLM MTP on RTX PRO 6000; golden AL curve `glm-5.3-flash__mtp__native__default-default.yaml`) | |
| Kimi-K3.1-Pro | `kimik3.1` | 2026-11-04 ([#4795](https://github.com/SemiAnalysisAI/InferenceX/pull/4795)) | Agentic coding (vLLM and SGLang DSpark; golden AL curve `kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml`; B200 and B300 vLLM with the DFlash2 draft `Celeris-AI/Kimi-K3.1-Pro-CSplash`, golden AL curve `kimi-k3.1-pro__dflash__kimi-k3.1-pro-csplash__probabilistic-block.yaml`; [week-1 precision policy](#kimi-k31-pro-week-1-precision-policy)) | |
| MiniMax-M3.1-Flash | `minimaxm31flash` | 2026-10-23 | Agentic coding (vLLM DSpark; golden AL curve `minimax-m3.1-flash__dspark__native__probabilistic-block.yaml`); scheduled for deprecation once the MiniMax-M4 open weights are released | |
| Muse Spark Open 816B-A42B | `musespark` | 2026-10-15 | Agentic coding (SGLang and TensorRT-LLM on GB300, and TensorRT-LLM on Vera Rubin NVL72. TensorRT-LLM uses DFlash2 draft `RadixArk/Muse-Spark-Open-DFlash2`; golden AL curve `muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default.yaml`) | |
| DeepSeek-V4.1-Flash | `dsv41flash` | 2026-09-10 | Agentic coding (vLLM: DSpark, Engram UVA offload; SGLang: DSpark arms added per SKU from 2026-09-17; ATOM: MI355X TP2/TP4 DSpark added 2026-09-23, removed in #3463, restored on srt-slurm 2026-09-30; GPU validation pending) | |
| GLM-5.3 | `glm5.3` | 2026-09-22 ([#3366](https://github.com/SemiAnalysisAI/InferenceX/pull/3366)) | Agentic coding (MTP only, per the deprecation policy) | Single-turn 1k1k (deprecated for all models before this model was added; never run) |
| Qwen3.8-Flash-Next | `qwen3.8next` | 2026-08-26 ([#2742](https://github.com/SemiAnalysisAI/InferenceX/pull/2742)) | Agentic coding | |
| Kimi-K3 | `kimik3` | 2026-07-27 ([#2391](https://github.com/SemiAnalysisAI/InferenceX/pull/2391)) | None (retired 2026-11-03) | Agentic coding, including DSpark and non-DSpark points |
| GLM-5.2 | `glm5.2` | 2026-07-18 ([#2268](https://github.com/SemiAnalysisAI/InferenceX/pull/2268)) | Agentic coding (non-MTP points remain eligible under the Pareto policy; see the deprecation policy) | |
| MiniMax-M3 | `minimaxm3` | 2026-06-12 ([#1724](https://github.com/SemiAnalysisAI/InferenceX/pull/1724)) | None (fully retired 2026-10-29) | Agentic coding (removed 2026-10-29); Single-turn 1k1k, Single-turn 8k1k (removed 2026-08-04, [#2493](https://github.com/SemiAnalysisAI/InferenceX/pull/2493)) |
| DeepSeek-V4-Pro | `dsv4` | 2026-04-24 ([#1130](https://github.com/SemiAnalysisAI/InferenceX/pull/1130)) | None (fully retired 2026-10-29) | Agentic coding (removed 2026-10-29); Single-turn 1k1k, Single-turn 8k1k (removed 2026-09-09, [#2921](https://github.com/SemiAnalysisAI/InferenceX/pull/2921)) |
| GLM-5 / GLM-5.1 | `glm5`, `glm5.1` | 2026-03-06 ([#762](https://github.com/SemiAnalysisAI/InferenceX/pull/762)), with GLM-5.1 added 2026-04-21 ([#1098](https://github.com/SemiAnalysisAI/InferenceX/pull/1098)) | None (fully retired 2026-10-01, [#3638](https://github.com/SemiAnalysisAI/InferenceX/pull/3638)) | The earlier GLM-5 / GLM-5.1 recipes were retired 2026-07-18 ([#2276](https://github.com/SemiAnalysisAI/InferenceX/pull/2276)); the GLM-5.1 B200 TileRT 1k1k and 8k1k points (added 2026-08-09, [#2533](https://github.com/SemiAnalysisAI/InferenceX/pull/2533)) were retired 2026-10-01 ([#3638](https://github.com/SemiAnalysisAI/InferenceX/pull/3638)) |
| MiniMax-M2.5/2.7 | `minimaxm2.5` | 2026-02-18 ([#755](https://github.com/SemiAnalysisAI/InferenceX/pull/755)) | None (retired 2026-06-20, [#1874](https://github.com/SemiAnalysisAI/InferenceX/pull/1874)) | Single-turn 1k1k, Single-turn 1k8k, Single-turn 8k1k |
| Kimi-K2.5/2.6/2.7-Code | `kimik2.5` | 2026-02-17 ([#734](https://github.com/SemiAnalysisAI/InferenceX/pull/734)) | None (fully retired 2026-08-07, [#2527](https://github.com/SemiAnalysisAI/InferenceX/pull/2527)) | Single-turn 1k1k, Single-turn 1k8k, Agentic coding (removed 2026-08-04, [#2493](https://github.com/SemiAnalysisAI/InferenceX/pull/2493)), Single-turn 8k1k (removed 2026-08-07, [#2527](https://github.com/SemiAnalysisAI/InferenceX/pull/2527)) |
| Qwen3.5-397B-A17B | `qwen3.5` | 2026-02-16 ([#704](https://github.com/SemiAnalysisAI/InferenceX/pull/704)) | None (retired 2026-12-01) | Agentic coding (removed 2026-12-01); Single-turn 8k1k (removed 2026-11-02, [#4697](https://github.com/SemiAnalysisAI/InferenceX/pull/4697)); Single-turn 1k1k, Single-turn 1k8k, all bf16 recipes (removed 2026-08-04, [#2493](https://github.com/SemiAnalysisAI/InferenceX/pull/2493)) |
| gpt-oss-120b | `gptoss` | 2025-09-09 | None (retired 2026-07-06, [#2101](https://github.com/SemiAnalysisAI/InferenceX/pull/2101)) | Single-turn 1k1k, Single-turn 1k8k, Single-turn 8k1k |
| DeepSeek-R1-0528 | `dsr1` | 2025-08-13 | Single-turn 8k1k | Single-turn 1k1k, Single-turn 1k8k |
| Llama-3.1-70B-Instruct | `llama70b` | 2025-08-12 | None (retired 2025-10-29, [#149](https://github.com/SemiAnalysisAI/InferenceX/pull/149)) | Single-turn 1k1k, Single-turn 1k8k, Single-turn 8k1k [^1] |

[^1]: `llama70b` predates the master-config system. Its configs were deleted on retirement rather than archived in `configs/deprecated/`. It first shipped as workflow templates in the initial repo import (2025-08-12).

## Notes

- The `Prefix` column is the canonical `model-prefix` used in `configs/*-master.yaml` and by the `full-sweep` subcommand's `--model-prefix` filter, for example `python -m infx.matrix.generate full-sweep --config-files configs/nvidia-master.yaml --model-prefix dsr1`.
- "Retired" means the model no longer has any active scenario. Retired models' configs are deleted from the master configs; the former `configs/deprecated/` archive was removed in #3463, so past settings live in git history and `perf-changelog.yaml`.
- MiniMax-M3 and DeepSeek-V4-Pro retirement does not affect MiniMax-M3.1-Flash or DeepSeek-V4.1-Flash. Their SPEED-Bench collectors, golden AL curves, and B300 checkpoint mappings remain available for acceptance-length research and historical result interpretation; CollectiveX's DeepSeek-V4-Pro communication shape is also independent of serving benchmark coverage.
- Kimi-K3 retirement removes all serving benchmark configs. Its SPEED-Bench collectors, golden AL curves, B300 checkpoint mapping, and vendor-eval tooling remain available for research and historical result interpretation. OperatorX retains Kimi-K3 operator shapes, but no longer inherits their retired serving recipes. Those cases use the current hardware/backend default image without recipe-specific env or engine args. Removing the entries also changes the vLLM default images for other unmatched cases on MI355X and B300; [`operatorx/perf-changelog.yaml`](../../operatorx/perf-changelog.yaml) records the runtime changes.
- Qwen3.5 retirement removes all serving benchmark configs and recipes. Its SPEED-Bench collector, golden AL curve, B300 checkpoint mappings, eval thresholds, and OperatorX shapes remain available for research and historical result interpretation.
- Deprecating a precision (e.g. Qwen3.5 bf16) or one arm of an A/B pair (e.g. non-MTP) narrows a model's recipe coverage without retiring the model. The model stays listed as active as long as one scenario still runs.
- `dsr1` began as the DeepSeek-V3 workflow templates in the initial repo import and was switched to DeepSeek-R1 benchmarking on 2025-08-13 (renamed `dsv3` → `dsr1` on 2025-08-20).
- Adding a model? Use the [config reference](../configs/CONFIGS.md) and add a row here in the same PR.
