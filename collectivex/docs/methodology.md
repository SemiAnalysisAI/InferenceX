# Summary

What CollectiveX measures, how, and how to read it. The [README](../README.md) holds usage and
coverage. Where the docs and `collectivex/bench/` disagree, the code is authoritative.

CollectiveX times one MoE layer's expert-parallel communication on real allocations: **dispatch**
sends each token to the ranks owning its top-k experts, and **combine** brings the expert outputs
back. No expert compute runs, so it measures neither overlap nor serving throughput, and it does not
rank or recommend.

The synthetic workload uses engine-selected configurations where available and labels library-only configurations `candidate`.

- **Shape** `kimi-k3.1-pro`: hidden 3584 (the width Kimi K3.1 Pro routes after its
  down-projection), top-k 16, 896 experts, packed placement.
- **Routing** `speedbench-coding` replays 16 experts per token from one median Kimi K3.1 Pro layer
  on the 80 SPEED-Bench coding prompts used for golden acceptance lengths, separately by phase.
  `routing.payload_rank_cv` divides the standard deviation of per-rank token copies by their mean,
  counting once per destination rank. Small decode batches can be much less balanced
  ([capture and replay values](../bench/traces/README.md#layer-selection-and-replay-imbalance)).
- **Earlier workload** `deepseek-v4-pro` (hidden 7168, top-k 6, 384 experts, uniform routing): its
  cases stay listed in `results/archived-cases.json` so the dashboard keeps showing their results.
  They are not generated or run any more.
- **`T` is tokens per rank**: decode 1-512, prefill 1024-8192, powers of two.
- **Precision**: dispatch BF16, or FP8 (per-128-block e4m3, FP32 scales) where the backend supports
  it upstream; combine always BF16.
- **Scale**: EP8 is one 8-GPU node (2x4 MNNVL on GB200/GB300); EP16 is 2x8 over RDMA, or 4x4 MNNVL
  on GB200/GB300.
- **Backends** run the configuration their reference engine selects. `production` rows are
  configurations an engine can select today; `candidate` rows describe the library only.

| Backend | Maturity | Launch | Engine contract |
|---|---|---|---|
| deepep-v2 | production in normal mode, candidate in low-latency | graph; normal prefill eager | vLLM `deepep_v2` and `deepep_low_latency` (MNNVL opt-in on GB pools); LL stops at T=256 |
| deepep-v26 | candidate | graph; normal prefill eager | vLLM's `deepep_v2` calls on DeepEP V2.6's `EPBuffer`, which vLLM itself cannot load (`engine_contract = "vllm-v2-call-compatible"`; upstream `009ee50`, NCCL 2.32.3); normal only. No H100 or B300: it has not been run on EFA |
| nccl-ep | production for LL rank-major BF16; library otherwise | graph decode; prefill eager | TensorRT-LLM `NcclEP` with NVIDIA/TensorRT-LLM#20631 |
| uccl-ep | candidate | normal eager; LL graph at EP8, eager at EP16 | vLLM's DeepEP configuration on UCCL's drop-in `deep_ep` |
| mori | production | graph decode; eager prefill | vLLM's MoRI IntraNode / InterNodeV1, LL EP16 only |
| flashinfer-ep | production | graph decode; eager prefill | vLLM's integration; EP8 on one node, EP8 and EP16 on GB200/GB300 |

**Reading results**

- Rank on `pair_period` p50, the chained steady-state period. Each case is one run, so a small gap
  is no result, and a row flagged `chain_health.trials.multimodal` has no single level to rank.
- Fresh-entry p90/p95/p99 are withheld once missed samples reach 10/5/1%. Do not rank multi-node
  decode on fresh-entry p99.
- Graphed and eager rows carry different `kernel_generation` suffixes and never pool.
- Bandwidth is logical wire payload over latency, never link utilization.
- FP8 `stage` is excluded from `roundtrip` and `pair_period`; do not add it back.
- On EP16, h100-dgxc and b300 NCCL EP use the EFA CPU proxy. On b300, DeepEP V2 uses
  AWS's fork and requests GPU-initiated EFA (NCCL GIN type 5). DeepEP V2 records only the
  request. `nccl_gin_type_observed` is null. Check the NCCL init log for the realized type.
- Vendor tables time kernels in a profiler; compare them with `cross_rank_min_us` or
  `chain_floor_us`.
- Limits: no compute between ops, one routing trace from one model layer, no L2 flush, unlocked clocks (`slow_gpu` flags
  outliers), interior chain pairs unvalidated.

# Methodology

## Matrix

Each backend/topology runs one pinned configuration. Token ladders live in `configs/sweep.json`.
`normal` runs both ladders; `low-latency` runs the decode ladder (nccl-ep's also runs prefill,
`backend_mode_phases`) and is enabled per cell by the registry's `ll_backends` map.

`sweep_matrix.py` turns the requested SKUs, backends, EP sizes, modes, precisions and ladders into
shards of one allocation each; a filter shrinks the matrix without changing the contract.
See [coverage and unsupported cells](../README.md#coverage) and [matrix regeneration](../README.md#changelog).
Only the benchmark's return code determines success.

### Ladder Clamps

`workload.ladder_measured`, `ladder_dropped` and `ladder_cap` record what ran. DeepEP V2 and UCCL-EP
allocate their low-latency receive at 256 tokens per rank (vLLM's batched-DP budget for
`deepep_low_latency`), so those ladders stop at 256. That budget does not cover `mori_low_latency`:
Kimi K3.1 Pro runs every MoRI low-latency rung on a 512-token communicator (`-cap512`).
Archived DeepSeek-V4-Pro MoRI low-latency EP16 runs on mi300x and mi325x stop at 256.
Coverage marks 512 unsupported (`backend-token-capacity`). NCCL EP sizes its group to the
ladder's top and runs every rung.

### Unmeasured Cases

Eleven cases are pending, all EP16.

**Kimi K3.1 Pro (3)**

- On h100-dgxc, deepep-v2 `normal` FP8 and nccl-ep `low-latency` BF16 and FP8 prefill
  do not finish through the EFA proxy. deepep-v2 `normal` BF16 prefill finishes only under a raised
  hang guard (`COLLX_RUN_TIMEOUT=18000`). Its p50 pair periods span 34–179 ms.
- On mi355x, [MoRI](#mori) has four measured decode series. Prefill is unsupported.

**Archived DeepSeek-V4-Pro (8)**

- On h100-dgxc, deepep-v2 `normal` prefill is pending for BF16 and FP8.
- On mi355x, MoRI failed to start because the hosts' AINIC user space differed from the
  image's. This affected `normal` and `low-latency` decode and `normal` prefill in both precisions.

mi355x UCCL-EP EP16 is not registered.

### Precision

Combine is always BF16. Dispatch is a BF16 control plus, where FP8 dispatch is supported upstream, an
FP8 dispatch (`BACKEND_PRECISIONS` in `sweep_matrix.py`). Every FP8 codec is per-128-block e4m3 with
FP32 scales: 3584 value bytes plus 112 scale bytes per copy.

DeepEP V2 and UCCL-EP `low-latency` move 4096 columns, not 3584: vLLM rounds the layer up to the
next width the stock kernels are compiled for and zero-pads the activations, so dispatch, the
expert plane and combine all carry 512 padding columns (`library_config.transport_hidden`, `-w4096`
in `kernel_generation`). `byte_provenance` stays the model's 3584 columns; `wire_byte_provenance`
counts all 4096 (8192 B per BF16 copy; 4096 + 128 scale bytes per FP8 copy). The oracle checks the
3584 real columns and requires the padding to arrive as zeros in both directions.

- **`normal` DeepEP V2/V2.6, UCCL-EP and FlashInfer** time vLLM's own
  `per_token_group_quant_fp8(x, 128)` (native operator, amax floor 1e-10, vLLM's dtype, maximum and
  power-of-two rounding for the platform); rows carry `-fp8q-vllm`. A venv without the image's
  packages (the AWS DeepEP fork) cannot load it and times the same arithmetic compiled, as
  `-fp8q-vllm-torch`.
- **MoRI**, both modes, times AITER's `get_hip_quant(QuantType.per_1x128)` as vLLM's MoRI
  `prepare()` calls it: e4m3fnuz on gfx942, e4m3fn on gfx950; rows carry `-fp8q-aiter`.
- **Low-latency DeepEP, UCCL-EP and NCCL EP** quantize in-kernel (amax floor 1e-4). Blackwell
  DeepEP/UCCL-EP round scales to powers of two and hand the receiver packed UE8M0 exponents, vLLM's
  choice for its default DeepGEMM experts (`VLLM_USE_DEEP_GEMM[_E8M0]=0` selects plain scales, as
  in the engine); rows carry `-ue8m0`. NCCL EP's DS_FP8E3M4 recipe is a
  library row (TensorRT-LLM sends DeepSeek-FP8 activations in BF16).
- Outside the AWS fork, a missing engine operator fails the row. `library_config` records
  `fp8_quantizer` and, for caller-side quantizers, its version, maximum, floor and scale rounding.

The caller-side quantize is **inside the measured dispatch**, since a forward pass pays it. An FP8
`normal` dispatch therefore covers quantize plus transport and its BF16 control transport alone;
compare the two to determine whether the smaller payload offsets quantization cost.

`implementation.fp8_consume` defaults to `native`. The benchmark runs no expert GEMM.
For FP8 with native consumption, it prepares one BF16 combine input before timing and reuses it for every pair.
`CX_FP8_CONSUME=dequant` stages every pair from its own dispatch, as vLLM's
quant-format mismatch fallback does. It is a verification hatch, not a second metric
(`dequant roundtrip ~= roundtrip + stage`).

## Backends

Each backend runs the configuration its reference engine selects: vLLM, except TensorRT-LLM for NCCL
EP low-latency ([nccl-ep.md](nccl-ep.md)). Preparation checks fetched commits against the source
pins in `runtime/common.sh`. Import probes check the installed API and location. The source commit
in `implementation.library_version` comes from the build record or the launch environment.

DeepEP V2 records `<wheel>@<commit>+ll-top16` because its legacy low-latency kernels are built
with the top-k limit raised from 11 to 16 (`runtime/patch_ll_shape.py`). The marker applies to
every row from that build. UCCL-EP's kernels take top-16 and are unpatched, as is DeepEP V2.6's
`EPBuffer` (`<wheel>@<commit>`, no suffix).

Comparing V2.6 with V2 in normal mode measures the two library stacks. On pools that run both,
V2.6 builds against NCCL 2.32.3 and disables dispatch handle copying. V2 uses the image's NCCL
and copies the handle. See `runtime.collective_library` and
`implementation.library_config.do_handle_copy`. A latency difference cannot be attributed to
DeepEP kernels alone.

### DeepEP V2

The `ElasticBuffer` of [DeepEP #605](https://github.com/deepseek-ai/DeepEP/pull/605), pinned to
upstream `main`. The adapter fails closed unless the loaded `deep_ep` exposes `ElasticBuffer`.

- **`normal`** runs vLLM's `deepep_v2` configuration (`library_config.engine_contract = "vllm"`):
  `do_cpu_sync=False`, `do_expand=False`, `prefer_overlap_with_compute=False` (64 SMs),
  `allow_multiple_reduction=False`. V2 and V2.6 round receive capacity per rank up to the next
  power of two of T, with a minimum of two capped by the allocated buffer. This avoids a slow
  combine epilogue at T=1 on Kimi K3.1 Pro without adding a token. No dispatch waits
  on the host. `dispatch` includes vLLM's receive-side expert-ID globalization, its Triton kernel
  vendored unchanged (`library_config.globalize_recv_ids`); the adapter fails closed without
  triton. `combine` is vLLM's `finalize_async`: combine on DeepEP's stream, a device-side join,
  then the copy into the layer output (`combine_async`, `finalize_copy`). No shared-expert work
  sits between combine and the join, so the overlap vLLM gets there is not measured. Rows with
  both carry `-gids-asynccombine`.
- **Scale-up** requires an NCCL Device API LSA team covering the whole EP world, which also matches
  vLLM's hybrid autoselect. x86 EP16 is hybrid (GIN across two scale-up domains of eight), with 33
  GIN QPs per peer on upstream DeepEP to fit CX-7's QP budget (AWS's fork sizes its own); GB EP16 stays inside MNNVL on LSA. Where `ibstat` cannot
  see the scale-out rate, the registry's `network.rdma_gbs` sets the SM model
  (`library_config.sm_model_rdma_gbs`).
- **`low-latency`** is a `candidate` (`engine_contract = "vllm-patched-library"`): stock DeepEP
  rejects top-16 in the legacy `deep_ep.Buffer` IBGDA kernels, so vLLM cannot run this shape
  without the top-k patch. Everything else follows vLLM's `deepep_low_latency`: the 4096-wide
  padded layer, a per-expert padded receive, gate weights applied in combine into a preallocated
  output, a send kernel plus receive hook, and the 1 GiB NVLink buffer vLLM also reserves.
  Multi-node EP16 rides NVSHMEM IBGDA (needs gdrdrv); GB EP16 stays in MNNVL. B300 registers none
  (NVSHMEM aborts on EFA), and H100 registers EP8 only.
- **b300** builds [AWS's EFA fork](https://github.com/amazon-contributing/DeepEP)
  against NCCL 2.32.3, since upstream assumes in-order scale-out writes that EFA lacks. It runs on
  EFA GDA, the plugin's GPU-initiated backend (`NCCL_GIN_TYPE=5`, registry `deepep_efa_fork: "gda"`),
  with `NCCL_SYM_GIN_KERNELS_ENABLE=0`: NCCL's own symmetric GIN kernels request strong signals at
  window registration, which EFA GDA lacks and DeepEP does not use. Nodes need the NVIDIA driver
  loaded with `PeerMappingOverride=1`. EP16 on the CPU proxy (`NCCL_GIN_TYPE=2`) read about 1.7-1.8x
  higher (BF16 decode pair period, 1 and 256 tokens per rank). h100-dgxc offers the
  fork no GIN type and stays on upstream. Rows carry `-aws-efa-fork` and
  record `deepep_source`, `hybrid_kernel` and `nccl_gin_type_requested`. The backend NCCL realized
  is not exposed to Python (`nccl_gin_type_observed` is null), so check it in the NCCL log.
- **h200-dgxc** opts into `rdma_relaxed_ordering`: ElasticBuffer's strict-ordered GIN window caps
  GPU-NIC writes near 10 GB/s in the KVM guests. The patch removes that cap, but upstream chose strict
  ordering on purpose (DeepEP #661/#674), and a passing oracle does not rule out the race. Rows carry
  `-relaxed-ordering`.
- **h200-dgxc** also sets `nvshmem_nic_auto`, for DeepEP low-latency across nodes. On other RDMA pools the
  runtime sets `NVSHMEM_ENABLE_NIC_PE_MAPPING=1`, which gives each rank the NIC at its position in
  the registry list. In h200-dgxc's KVM guests that made low-latency EP16 4-6x slower (BF16, 256
  tokens per rank: 9,480 µs positional, 1,681 µs with NVSHMEM choosing, b200-nscale 1,672 µs).
  b200-nscale measured the same either way and keeps the positional list, which excludes its
  quad-port NICs.

### UCCL-EP

[UCCL](https://github.com/uccl-project/uccl) EP is an API-identical DeepEP replacement whose scale-out
runs over CPU proxies issuing GPUDirect RDMA; scale-up is single-node `cudaIpc`, never MNNVL. No engine
ships a selector, so rows are `candidate`, but the adapter runs vLLM's DeepEP configuration on it.
Built from source with `USE_DMABUF=1 PER_EXPERT_BATCHING=1` (`implementation.library_version`).

- **`normal`** is vLLM's `deepep_ht` path (20 SMs, per-call dispatch/combine configs). Its dispatch
  polls the host before launching, so it stays eager and passes the host gate
  ([Rank Alignment](#rank-alignment)). Host polling can affect both the pair period and
  roundtrip. The gap varies in sign and magnitude.
- **`low-latency`** issues DeepEP V2's calls with vLLM's 256-token receive on unpatched kernels
  (4096-wide padded, as vLLM would run this model). MI300X and MI325X
  are excluded because HIP dispatch has at most 16 warps. Top-16 requires 16 sending warps
  plus one to count assignments.
- **AMD builds** use pinned host memory for the two managed handle arrays, a plain launch instead
  of `cudaLaunchKernelEx`, and UCCL's aggressive-atomic setting. Scale-out rows run UCCL's
  Pollara inflight budget (2 MiB, normal inflight 1) on Broadcom pools too; UCCL lists 1.5 MiB for
  Thor-2. `library_config.rdma_inflight_bytes` records it, and a registry
  `network.uccl_inflight_bytes` replaces it and labels the row `-inflight<bytes>`.
- **Scale-out `low-latency`** runs eager: replay through the CPU proxy is unvalidated (its adaptive
  sleeper is off, so that is not the obstacle).
- **h200-dgxc** sets `network.uccl_relaxed_ordering` to build UCCL with the non-EFA GPU buffer
  registration patched to add `IBV_ACCESS_RELAXED_ORDERING`. Strict ordering made low-latency EP16 about 5x slower
  there. The published Kimi K3.1 Pro BF16 p50 pair period at 256 tokens per rank is
  1,972 µs with relaxed ordering. The same mask also covers the host-pinned fallback registration. Patched builds report `UCCL_RELAXED_ORDERING=1` in `implementation.library_version`.
- **h200-dgxc EP16 normal dispatch** uses a 1040-token RDMA receive ring (`network.uccl_rdma_recv_tokens`), because
  vLLM's config deadlocks BF16 prefill
  ([uccl-project/uccl#1110](https://github.com/uccl-project/uccl/issues/1110)). Rows carry
  `-rdmarecv1040` and are library rows until UCCL is fixed.

### MoRI

MI355X EP16 runs decode only in both modes. Prefill stalls there after registration of MoRI's 6 GiB
heap reports `ENOMEM`. PyTorch's RCCL control plane uses sockets (`NCCL_IB_DISABLE=1`) to
avoid an `ibv_reg_mr_iova2` failure. MoRI still carries measured traffic over RDMA.

`normal` runs vLLM's `MoriAll2AllManager` under MANUAL launch mode: IntraNode on one node (block_num
80, rdma_block_num 0, 16 warps), InterNodeV1 on two (64/32/8 on gfx950, 32/16/16 on gfx942), one QP
per PE, external input buffer. The adapter fails closed if the realized tuple
(`library_config`) differs. These are the engine-integrated tuples, not MoRI's peak tables.

EP16 requires the STATIC_HEAP symmetric heap (`VMM_HEAP` corrupts cross-node combine on ROCm 7.2,
ROCm/mori#610). The adapter requests a 6 GiB heap where vLLM leaves MoRI's 4 GiB default;
`library_config` records the mode and size requested (MoRI exposes neither once created). `low-latency` follows vLLM's `mori_low_latency`, which differs only across nodes
(`InterNodeV1LL`), so MoRI has no EP8 low-latency cell. `MORI_ENABLE_SDMA` stays unset; rows run
with it carry `-sdma`.

### NCCL EP

NVIDIA's MoE dispatch/combine on the NCCL Device API (`nccl-extensions` wheel); [nccl-ep.md](nccl-ep.md)
has the full contract. EP8 and EP16 run on all six NVIDIA SKUs.

- **`normal`** selects `HIGH_THROUGHPUT` (`candidate`). Its timed dispatch includes
  `ncclEpUpdateHandle`; NVIDIA's `ep_bench` excludes it. The update scans capacity-sized routing
  maps (`-routed`).
- **`low-latency`** runs TensorRT-LLM's `NcclEP`: rank-major receive and an
  unweighted rank sum with no timed caller-side pre-reduction. One group covers the ladder.
  Dispatch writes a
  registered window directly within one LSA/MNNVL domain and stages across nodes.

### FlashInfer EP

TensorRT-LLM's one-sided MNNVL `MoeAlltoAll` from FlashInfer 0.7.1 (vLLM's pin): every rank writes into
its peers' workspaces, so all ranks share one NVLink domain (EP8 on one node, EP8 and EP16 on
GB200/GB300). `normal` only, on both ladders, through vLLM's `flashinfer_nvlink_one_sided`
integration, so the staging copy into the workspace is timed inside `combine`. FP8 dispatch carries
DeepSeek blockwise scales as a fourth payload. Like vLLM, the adapter empties torch's allocator
cache before reserving the workspace.

## Workload Identity

For `speedbench-coding`, the first `T × EP` rows of the pinned phase table supply the expert
indices, wrapping to the start as needed. The seed keys a BLAKE2b counter that generates only
the gate weights for replay. The 4:3 range limits the largest raw weight to 4/3 of the smallest, so the
lightest top-16 gate is at least 4.7%, above the combine oracle's 2% magnitude floor.
The seed also determines synthetic activations.
Each rank takes its slice of the global batch, and the global routing must match across ranks
before a case can succeed. Adapters may not generate routing.

## Measurement

Every window is a pair of CUDA events. An event costs device time of its own: two adjacent event
nodes in a replayed graph sit 2.4 to 3.3 µs apart on NVIDIA GPUs and about 6 µs on AMD, and a window around
real kernels carries more. Each window includes that cost. The span chain has no events between
pairs and sets the level of the pair-period samples.

`roundtrip` is dispatch then combine. Expert-output staging is
outside it and is reported as `stage` where it does device work. Under FP8, `stage` converts the
received payload to BF16 in place of the expert GEMM; each adapter converts a different amount, so do
not compare or sum it. `isolated_sum` is isolated dispatch plus combine, never `stage`.

![How CollectiveX times dispatch and combine](img/ep-timing-methodologies.svg)

The diagram ([source](img/ep-timing-methodologies.excalidraw)) shows the published windows:

1. **Fresh entry** (`roundtrip`, `dispatch`, `combine`): one aligned call per sample, reduced across
   ranks by MAX (a layer finishes with its slowest rank). `combine` runs behind an untimed dispatch.
2. **Stage**: eager FP8 rows only.
3. **Chain floors** (`chain_floor_us`): events around each op, MIN across ranks.
4. **Pair period** (`pair_period`): the headline p50 is the [median across chain trials](#chained-pair-period)
   of the event-free span level; the tails come from the individual pair windows.

Every row also carries `cross_rank_min_us` and `cross_rank_spread_us`. Read MAX and MIN as a bracket:
two cells whose MAX gap is smaller than the larger spread are not separated. Isolated `dispatch`
and `combine` are diagnostics. For isolated `combine`, alignment precedes the untimed dispatch
except on UCCL-EP `normal`, where it follows the host-synced dispatch. This does not affect
`pair_period`.

### CUDA Graph Replay

Engines capture decode, so graph-compatible decode pairs replay CUDA graphs; prefill stays eager
everywhere, and `COLLX_CUDA_GRAPH=0` forces eager. Graphed decode covers deepep-v2 (both modes),
deepep-v26 (normal), nccl-ep (both modes, HT runs NCCL graph usage mode 1, `-gum1`),
mori (both modes), flashinfer-ep, and uccl-ep low-latency intranode only.

Only the launch changes. Each fresh-entry component captures one pair with the alignment ahead of its
first event; each chain sibling is one graph of 128 pairs. Capture uses torch's `global` error mode,
so a capture-unsafe call fails. Rows carry `-cudagraph-spin-ar` or `-eager-spin-ar`.

### Rank Alignment

![One fresh-entry sample on three ranks](img/fresh-entry.svg)

Each fresh-entry sample opens as DeepEP's `bench_kineto` does: a 2 ms GPU spin
(`COLLX_ALIGN_SPIN_US`, recalibrated after warm-up) and then a device all-reduce, with no host sync.
The spin outlasts the host's enqueue, so every rank's timed work is queued when the all-reduce
releases them, and entry skew and launch latency stay outside the window.

A sample is **missed** when a rank's host took longer than the spin to enqueue its work (eager) or
return from its replay (graphed). Garbage collection is off while timing. Rows publish
`rank_alignment.missed_samples` and `missed_fraction`, and tails are withheld once missed or
host-stalled samples could fill them: p99 at 1%, p95 at 5%, p90 at 10%.

**Host-synced series** (uccl-ep `normal`) keep the host's poll inside the window, its production
cost. Some hosts throttle under busy-polling proxies, so each sample first runs a short host probe
outside the window and waits while the host runs over 2.5x slow, then probes again after the sample.
Rows publish `host_held_samples` and `host_stalled_samples` (which gate tails like missed samples);
these are null where dispatch does not wait on the host. Eager chain siblings pass the same gate and
restart together, up to three times (`chain_health.host_retried_siblings`, `host_stalled_trials`).

### Chained Pair Period

A decode loop pays the pipeline's steady-state **period** per MoE layer. `benchmark_chain` issues
dispatch→combine pairs without harness synchronization between pairs and drops the first 16
as fill. Backends can still poll on the host. Decode
runs 16 trials per point and prefill 4 (`configs/sweep.json`).

![Three sibling chains](img/chained-pairs.svg)

Each trial runs three sibling chains of 128 pairs. The harness computes
`components.pair_period` (`chained-span-trial-median`) from two of them.

1. The **period chain** times each pair individually. For each kept pair, take the median of
   its durations across ranks.
2. The **span chain** times all 112 kept pairs between two events. Divide each rank's span by
   112 and take the median across ranks. Both cross-rank medians average the middle two values
   for an even rank count.
3. The headline p50 is the median of the trials' span medians (the mean of the middle two).
   All ranks agree within a trial, but a chain can settle on a different level each time it
   runs. The trials are the independent samples.
4. The tails (nearest-rank p90, p95, p99) pool the pair medians, each trial's shifted so their
   p50 sits on that trial's own span. A trial gives tails only if its two chains ran at the
   same level: its window p50 minus span must sit within 5% of its span (at least 2 µs) of the
   row's median difference, which is the event overhead. Other trials are counted and left out.
   Tails are null unless more than half the trials qualify and the pooled tails reach the p50,
   and when a trial remained host-stalled. They include the trial-to-trial level changes.

`chain_health.trials` publishes the raw values per trial (`span_us`, `window_p50_us`,
`window_minus_span_us`, `tail_excluded`), the min, median and max level, and `multimodal`,
set when (max − min) / median exceeds 10%. A multimodal row's p50 is the median of those levels
and may sit between them. `window_overhead_us` holds the percentiles of the per-trial differences, level changes
included. `sample_count` stays the number of pair windows measured. Rows measured before this
rule carry `chained-span-median`: 4 trials, every trial shifted and pooled.

An engine's decode graph has no event between layers. Differences between pair and span timing
can include variation between sibling chains.

The **floors chain** times dispatch and combine separately. For each operation and kept pair,
take the minimum across ranks. `chain_floor_us.dispatch` and `.combine` (`chained-cross-rank-min`)
publish nearest-rank p50/p90/p95/p99 over those pooled minima. Each window includes its own
events and can include waiting, so the floors can sum to more than the pair period.
`pair_spread_us`, `interpair_gap_us` and `settle_drift_us` help assess steady state.

An eager chain can be host-bound: on GB200/GB300, deepep-v2 normal FP8 prefill at T=1024 is paced by
the Grace host above its aligned roundtrip. There the aligned `roundtrip` is the transport number.

### Timing Profile

Defined in `configs/sweep.json` and recorded in `measurement.sampling`:

- Fresh entry: 256 trials x 8 iterations = 2048 samples per component, nearest-rank p50/p90/p95/p99
  of the per-sample cross-rank MAX.
- Chained: decode 16 trials x (128 - 16) = 1792 shifted pair medians and 1792 minima per operation;
  prefill 4 trials x 112 = 448. Only qualifying trials contribute tail samples.
- Each component and chain trial starts with 32 warm-up pairs. Graphed fresh-entry components
  also run 32 untimed replays. Each graphed chain sibling replays once for upload and once
  for timing. Component order and ladder rotate per trial.
- Every shape gets 8 untimed settling roundtrips and its correctness check before any timing.

### Vendor Tables

Vendor microbenchmarks time the kernel alone through a profiler, replay graphs, average across ranks,
or report the best of a config sweep. Expect this suite's headline to read above them; place
`cross_rank_min_us` and `chain_floor_us` beside such tables.

### Bandwidth

Rows carry bytes and latency; `bandwidth.py` and the dashboard derive a per-GPU rate,
`wire_payload_bytes / measured_latency_seconds / ep` (a row's bytes are the whole world's),
excluding metadata, unused receive slots and buffer capacity. The zero columns vLLM pads a
low-latency layer with are payload the kernels move, so they count on the wire.
`byte_provenance` (one copy per unique token and destination rank) is the comparable basis;
`wire_byte_provenance` is what the kernels move (per token and expert for low-latency kernels that
weight in combine), and `logical_copies` says which applies. Bandwidth is never labelled physical.

## Correctness

The harness snapshots each rank's activations, expert IDs and gates before warm-up. An untimed
oracle runs before timing, after the last chain trial at each point and after timing. The harness
checks the inputs against the snapshot immediately before and after both the first and final
oracle calls. The oracle checks local IDs and gates against the rank's slice of global routing.
It also verifies receive counts, source identities, multiplicity, metadata, payloads and combined
values.

Each oracle call runs two full untimed dispatch/combine pairs, first with sparse markers and
then with dense markers. Each pair inspects and transforms its own dispatch. Both must pass
every check, and their receive counts must agree. The oracle reports the larger error for
each error metric across the two pairs.
Both transforms encode the source ID as signs at full gate weight in the first 32 columns.
They differ only in the last quarter of the columns.

- **Sparse markers** put each expert's gate in its own column and leave unselected columns
  at zero. This isolates a wrong gate from changes in other ranks' contributions.
- **Dense markers** add 1/32 of each expert's gate to every marker and subtract its full gate
  from its own marker. The sign alternates every 128 columns to expose adjacent block copies.
  With gates summing to one, an unselected marker has magnitude 1/32 before rounding, above
  the 0.02 floor. Zeroing one rank's contribution there exposes its share of the gates.

Each fresh-entry graph gets an extra replay after timing. Its combined output is filled with
NaNs first and must come back finite. A separate untimed single-pair graph includes staging.
After upload, the harness rescales the inputs and poisons the combined output. On the dispatch
handle it poisons only nonempty PyTorch tensors exposed through `recv_x`, `recv_scales`,
`dispatch_output` and `combine_input`, including tensors in tuples and lists. It skips non-tensor
wrappers. MoRI's `dispatch_scales` and NCCL EP's wrapped FP8 staged combine input are left
untouched. The harness compares the replay with a drained pair on the same rescaled inputs.
The three chain graphs receive no individual poison check.

Any failure makes the case `invalid` (`correctness.passed`). Interior chain pairs stay unvalidated,
since checking them would put work in the timed loop. A nonfinite error makes the published
maximum `null`. An oracle combine shape mismatch fails the check without producing a magnitude.
The maximum still includes other measured errors. An oracle pass with no magnitude contributes
zero to `correctness.max_relative_error`, so always read the verdict alongside it.

Each trial compares the period chain's final output with a drained pair only where the chain
stages per pair. This check reports `null` otherwise, which covers every FP8 row by default.
The full post-chain oracle still runs. Run `CX_FP8_CONSUME=dequant` when an FP8 period moves
without its BF16 sibling, and before publishing a new FP8 backend. Read
`correctness.chain_last_output_error` before the verdict.

For token-rank receives, `implementation.combine_reduction` selects the model. `domain-fp32`
(uccl-ep normal, MoRI, nccl-ep HT, FlashInfer) reduces in FP32 per scale-up domain and casts
before the scale-out sum. `rank-fp32` (deepep-v2 normal, deepep-v26, nccl-ep low-latency
rank-major) sums one BF16 row per destination rank in FP32. For token-expert receives the
source applies the gate to each expert's BF16 row and accumulates in FP32.
Every element must satisfy `abs(actual - expected) / max(abs(expected), 0.02) < 8 * 2^-8`.
For a selected expert with gate `g` and normalized gates, the marker denominator before rounding
is `max(g, 0.02)` for sparse markers and `max(abs(g - 1/32), 0.02)` for dense markers.
A small swap can leave both transforms within tolerance. Under
FP8 the payload check compares the reconstructed BF16 values exactly against an eager PyTorch
model of the quantizer, never the timed callable. Each rung also compares the timed operator with
that model on raw FP8 bytes and FP32 scale bits, and fails on any difference; blocks the lattice
cannot produce (zero, near either amax floor) are compared once and recorded as
`fp8_quantizer_edge_probe`. An in-kernel quantizer has only the BF16 check, where a block-scale
change that leaves those values unchanged is invisible.

## Result Document

One document per case, `results/<sku>/<case_id>.json` (`record_type: "case-attempt"`), replaced by
each re-run. Unsupported or never-run cells produce none.

- `identity`: `case_id`, `attempt_ordinal`, `case_factors`, `allocation_factors`.
- `workload`: `cross_rank_consistent`, `ladder_measured`, `ladder_dropped`, `ladder_cap`.
- `measurement`: dtypes, `combine_semantics`, `payload_unit`, `sampling` and per-point `rows`.
- `implementation`: `name`, `kernel_generation`, `maturity`, `fp8_consume`, `rank_alignment`,
  `stage_excluded_from_roundtrip`, `chained_period`, `cuda_graph_supported`, `cuda_graph_replay`,
  `combine_reduction`, `library_version` and `library_config` (SM and QP counts, buffer sizing,
  zero-copy, `engine_contract`).
- `topology`: device, placement, nodes, scale-up domain, world size and transports.
- `runtime`: vendor, torch, CUDA or HIP, NCCL/RCCL (`collective_libraries` lists every mapped copy
  with its version), `cpu` (per rank: torch intra-op and inter-op threads, `OMP_NUM_THREADS`, CPU
  affinity mask size) and `gpu_clocks`, each rank's SM clock after every
  burst, with `sm_clock_ratio_min` and `slow_gpu` (ratio below 0.95 or 5% of passes throttled).
- `provenance`: image tag, source SHA and `source_dirty` (dirty results are never published).
- `outcome`: `status` (`success` or `invalid`) and `reasons`.

## Identity

`case_id` is `{sku}-{backend}-{workload}-{mode}-{phase}-ep{ep}-{routing}-{precision}`, slug-normalized;
`attempt_ordinal` is `COLLX_ATTEMPT_ID` (default 1). Rows of one backend pool only within one
`implementation.kernel_generation`:

| Backend | Families |
|---|---|
| deepep-v2 | `v2-elastic-buffer-vllm-nosync-gids-asynccombine` (+`-relaxed-ordering`, `-aws-efa-fork`, `-sms<n>` where the registry rate sets the SM count); `legacy-buffer-ll-w4096-hook` (+`-ue8m0`) |
| deepep-v26 | `v26-ep-buffer-vllm-nosync-gids-asynccombine` (+`-sms<n>` where the registry rate sets the SM count) |
| uccl-ep | `uccl-legacy-buffer-vllm-ht-async-gids` (+`-rdmarecv<tokens>`, `-inflight<bytes>`); `uccl-legacy-buffer-ll-w4096-hook` (+`-ue8m0`, `-inflight<bytes>`) |
| mori | `intranode-vllm`, `inter-node-v1-vllm`, `inter-node-v1ll-vllm-cap512` (+`-sdma`) |
| nccl-ep | `nccl-ep-v02-ht-routed-zc-static`, `nccl-ep-v02-ll-rm`, `nccl-ep-v02-ll-em`, with suffixes in [nccl-ep.md](nccl-ep.md) |
| flashinfer-ep | `flashinfer-mnnvl-one-sided-staged-<wheel version>` |

An FP8 row whose dispatch times a caller-side quantizer then adds `-fp8q-vllm`, `-fp8q-vllm-torch`
or `-fp8q-aiter` ([Precision](#precision)); in-kernel quantizers add nothing. Every family also ends
in `-cudagraph-spin-ar` or `-eager-spin-ar`.

## Execution Isolation

Every non-MNNVL scale-out case needs the registry's `rdma_devices` for its fabric (HCAs are never
guessed). Sockets use the registry's `socket_ifname` or each node's default-route interface
when omitted. Before backend initialization, every node must have its socket interface up
and an active port on each listed device. Each shard, and each rank inside its container on every placement, clears
inherited NCCL, NVSHMEM, MoRI and UCCL selectors and overrides first. Ranks run vLLM's serving
thread policy: `OMP_NUM_THREADS=1` and one torch intra-op thread. Ranks are not bound to CPUs.

- **IB and RoCE pools** force `NCCL_NET=IB` on NVIDIA. AMD pools unset `NCCL_NET` so RCCL selects
  its own network plugin. MI355X MoRI EP16 sets `mori_socket_control` to force RCCL sockets.
  Both use exact-match device lists, apply `ib_gid_index` only to
  all-Ethernet ports, and pin `NCCL_IB_MERGE_NICS=0` (a fused device disables the GIN
  DeepEP's hybrid EP16 needs).
  `rdma_service_level`, `rdma_traffic_class` and, on rail-isolated fabrics, `NCCL_CROSS_NIC=0` come
  from the registry's `network` block.
- **EFA pools** (b300, h100-dgxc) bind the host's EFA and aws-ofi-nccl user space into the container,
  select the plugin (`NCCL_NET_PLUGIN=ofi`, `FI_PROVIDER=efa`) and run NCCL GIN on its CPU proxy
  (`NCCL_GIN_TYPE=2`, GDRCopy 2.5+). Shards build aws-ofi-nccl 1.23.1 where the host plugin is older
  or cannot load in the image. Only DeepEP V2 on the AWS fork can request the GPU-initiated backend
  (`NCCL_GIN_TYPE=5`, EFA GDA), and b300 does; nccl-ep and UCCL-EP need strong signals.
  Preparation cannot establish GDA; see [EFA GDA log signatures](#efa-gda-log-signatures).
- **Single-slurm pools** (H100, H200, B200, B300) reject an allocation with a GPU in thermal slowdown
  or above 90 °C and retry, up to three allocations.

The repository is staged into a mode-0700 child of the operator's `stage_dir`, visible to the login
and allocated nodes, and removed after teardown. Pinned sources are fetched on the submit host,
because compute nodes may have no network.

### EFA GDA log signatures

Run with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ENV` and `EP_BUFFER_DEBUG=1`, and read every
rank's log:

| Signature | Meaning |
|---|---|
| `devCommCreate: GIN backend type 5` | GDA is in use (the only positive evidence) |
| `Skipping plugin ... NCCL_GIN_TYPE=5 requested`, then `Failed to initialize any GIN plugin` | The plugin has no usable GDA backend |
| `No GIN-capable devices found`, `NCCL GIN is unavailable` | Provider, device or rail initialization failed |
| `GIN strong signals are required`, `GIN VA signals are required` | The kernels or the library need what GDA lacks |
| `DeepEP hybrid dispatch (forwarding) timeout` | Scale-out tokens did not arrive (the earlier h100-dgxc failure) |

EP8 never exercises GIN, so only EP16 validates the transport.

## Image Pinning And Build Isolation

Each image tag is imported once per cluster into a squash, refreshed when the registry digest moves
(`COLLX_IMAGE_REFRESH=1` forces it) and validated on each use. Backends the image does not ship are
built at their pins into a mode-0700 cache mounted as `/cx-cache`, keyed by CPU and GPU architecture,
image and pin. DeepEP V2 builds against the image's torch and NCCL, as vLLM does. The b300 EFA fork
carries NCCL 2.32.3 and torch 2.11.0. DeepEP V2.6 uses the image's torch and requires the exact
NCCL 2.32.3 wheel in its own venv; NCCL EP's wheel site leaves the core unpinned. `runtime.framework` and
`runtime.collective_library` record the pair. A cache that fails its runtime probes is rejected, never reset.

## Result Delivery

See [Running By Hand](../README.md#running-by-hand) for result paths and dashboard publication checks.
