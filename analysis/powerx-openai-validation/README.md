# PowerX validation against OpenAI's "Inference Water and Energy Use"

OpenAI's paper (9 December 2026) uses active tokens, with cached input tokens weighted zero, as the proxy for GPU energy, and assumes non-GPU IT energy scales linearly with GPU energy. This report checks those choices against PowerX, the measured-power view of the InferenceX benchmark, and traces a mismatch in two published token-total fields. It is analysis only: nothing here changes a product or a published number. The data is the public API of the InferenceX dashboard (`https://inferencex.semianalysis.com`), plus stored GitHub Actions run artifacts where a section says so. Each section lists its exact routes.

The numbers come from snapshots of live production data: A1 to A5 on 2026-12-09 between 22:57 and 23:51 UTC, A6 and A7 on 2026-12-10 at 03:22 to 03:23 UTC; see [Reproduce](#reproduce).

Every figure carries one of four labels:

- **Measured**: published by the API (power telemetry, client request records, engine counters) or read from a stored run artifact.
- **Modelled**: output of the open `power_model` package, or a coefficient of a regression fitted here.
- **Assumed**: an input nobody measured, such as the theoretical cache-hit rate applied as if achieved.
- **Inference**: our reasoning: a value that needs a step beyond the numbers shown, or a fit extrapolated beyond the data.

A1 and A3 label a regression statistic by its weakest input; A2 labels regression coefficients Modelled. Source paths are relative to the repository root (`../../` from this file). Line numbers are those of InferenceX `7ff0d93`; the cited files are identical at `bc097e9`, the commit this analysis was added on, and at `afe11c40f`, the base of A6 and A7.

## Summary

| Item | Question | Answer |
| --- | --- | --- |
| [A1](#a1-token-proxy) | Do token counts explain GPU energy as well as OpenAI reports (R² 0.86)? | Only partly. With OpenAI's controls (model and GPU-count fixed effects, one token slope) active tokens give R² 0.80 on PowerX against their 0.86, but the controls alone give 0.74, so tokens explain about 22% of what the controls leave. Within one deployment the fit is good (median R² 0.91 over 173 groups), and the load-independent intercept is about half of peak GPU power. |
| [A2](#a2-what-a-cached-input-token-costs) | What does a cached input token cost? | Not distinguishable from zero: 0.00004 J per token (pooled 95% interval ±0.00008) against 0.031 J (±0.0015) per uncached input token and 0.5 to 9 J per output token, from within-window regressions. OpenAI's zero weight is consistent with our data. Per-request cached counts exist in client records only for ATOM; engine counters give a Measured cached share on 204 of 262 rows. |
| [A3](#a3-linearity-of-non-gpu-power-grace-socket) | Is non-GPU power proportional to GPU power? | Fixed + proportional, not proportional. Grace socket W = 91.0 + 0.0170 × GPU W (per socket against per GPU, 244 points); 82% to 95% of socket power is fixed across the observed GPU loads. One non-GPU component only, AgentX rows only. |
| [A4](#a4-token-totals-that-do-not-equal-requests--mean-tokens-per-request) | Why do the token totals not equal requests × mean tokens? | Not an arithmetic bug. `total_prompt_tokens` and `total_generation_tokens` are engine Prometheus counters summed over every scraped metrics endpoint (duplicated, counted on both roles, or partly scraped), not sums over request records. 2,082 of 6,725 AgentX rows are outside ±2%. J per token, J per query, Wh per query and throughput use the client records and are not affected; the two API fields and the pinned-point token counts are. |
| [A5](#a5-idle-floor) | Is `idleFloor` an idle measurement? | Corrected, not confirmed as worded. `idleFloor` is the interpolated 5th percentile of the one-second per-GPU-mean samples before the recorded serving-window start; on bundle traces those are the 60 s the app keeps before the window at read time, the end of warm-up with the model loaded, not a defined idle period. 357 of 1,373 published points with an idle floor (26%) have it above the serving-window mean, all of them AgentX. |
| [A6](#a6-nvl72-module-power-against-the-models-board) | Does NVL72 module power check the model's compute tray? | It checks the board, not the tray. Measured module power exceeds 2 × GPU + Grace socket by 39.3 W per module (median of 12 points, range 37.1 to 46.2 W), flat from 314 to 1,065 W per GPU; `power_model` puts 0 W there. Adding it raises modelled all-in power per GPU by 1.6% to 3.3%. NICs, optics, drives, fans and the tray converter are outside the module. AMD `GPU_UBB_POWER` is not collected, so there is no AMD counterpart. |
| [A7](#a7-p90-to-mean-ratio-of-gpu-power-by-vendor) | Is P90 ÷ mean GPU power higher on MI355X than on B200/B300, and is the sensor why? | The lead reproduces (1.123 over 10 points against 1.075 over 12) and holds with precision and MTP matched, but MI355X runs those points at lower % TDP and the ratio falls with load. At matched load, fixed-sequence pairs still lean AMD below 80% of TDP (by 0.056, 10 pairs); AgentX pairs show no gap (−0.010, 138 pairs). These 1 Hz data cannot tell an instantaneous sensor from an averaged one; that test is deferred to the design doc. |

## What this means for the next steps

All eight points are **Inference**.

1. Tokens are a sound within-deployment proxy for GPU energy, but about half of peak power is load-independent. That is the case for measuring a real idle window and adding a utilisation term.
2. A J-per-active-token metric is justified. A Measured cached share from engine counters is available on most rows, so the theoretical rate (an upper bound from the trace, not an achieved rate) should be the fallback, not the default. The counter must pass the totals check from A4 before it is used.
3. Output tokens cost 15 to 90 times an uncached input token at the margin, so "active tokens" with equal weights is itself a coarse proxy.
4. The power model's Grace constant is right in level (within 3.5 W of the measured means) and lacks the small slope. OpenAI's proportional assumption fails for this component.
5. The token-total fields should be published from record sums, with the engine counters kept under diagnostic names and a totals-equal-records check.
6. A utilisation term needs an idle figure from a marked zero-request interval. `idleFloor` is not one: it is a pre-window 5th percentile that reads load on most AgentX points above concurrency 1. The field should be renamed to what it is.
7. On NVL72 the board model should carry a fixed module term of about 39 W per module (about 20 W per GPU), or use the module reading where it is published. The tray parts outside the module, about a tenth of the modelled tray, still need a tray- or rack-level meter to check.
8. A vendor comparison of P90 ÷ mean has to be made at matched load, because most of the published gap is a load difference. Whether sensor averaging adds to it needs the fast-sampling test in the design doc, not more 1 Hz data.

Side findings, outside the seven questions. App paths are in InferenceX-app at `01f19631ba30`.

- The stats route returns HTTP 500 on 13 published points, ids 440437 and 440853 to 440864 (Measured). On 440437 the stored bundle has an empty validations object, which makes `storedBundle` throw at `packages/db/src/power-series/stored-power-series.ts:77-78` (Measured for that point, Inference for the other twelve).
- 323 multi-node AgentX points get a null serving window from the stats route (Measured). Their `power_audit.source` is a nested path whose basename never equals the alias the validation is stored under (`packages/app/src/app/api/v1/gpu-metrics-point/stats/route.ts:106-125`, `packages/db/src/etl/power-audit-validations.ts:67-68`; Inference from the code).
- The API reference example for the stats route shows `preServingSampleCount: 212` and `idleFloor: 143.8` against a window mean of 871.5 (`packages/app/src/lib/api/api-documentation.ts:3333-3338`). No bundle trace returns more than 60 pre-window samples (Measured).
- 13 `trn3` vllm rows, none power-valid, have `input_tput_tps × duration_seconds` at 0.50 to 0.55 of requests × mean input tokens (Measured, A4 section 5). Not investigated.

## A1. Token proxy

**Answer: only partly.** With OpenAI's controls (model and GPU-count fixed effects, one token slope) active tokens give R² = 0.80 on PowerX against their 0.86, but the controls alone give 0.74, so tokens explain 22% of what the controls leave. Inside one deployment the fit is good (median R² 0.91 over 173 groups), and its intercept, the load-independent power, is about half of peak GPU power.

Data, read on 2026-12-09 at 23:10 to 23:11 UTC (20 GET requests):

- `GET /api/openapi.json` (the `model` enum of `/api/v1/benchmarks` lists the 19 display models)
- `GET /api/v1/benchmarks?model=<Model>&powerValid=strictV2` for each of the 19

This returned 1,863 rows: 1,550 AgentX (`agentic_traces`) and 313 fixed-sequence 8k/1k (`single_turn`, ISL 8192, OSL 1024, the only fixed-sequence shape with valid power). Every row has `power_valid = 1` and `power_metric_schema_version = 2`, checked on the response. The API serves the latest snapshot: an official run ingested between two of our reads replaced 16 rows of one curve and moved third decimals.

### Method

- **Unit.** One power-valid benchmark point: one concurrency level, one measurement window. Window GPU energy is `total_gpu_energy_j` (Measured: 1 Hz per-GPU power, trapezoid over the window, summed over the worker GPUs).
- **Token counts.** Input tokens = `total_gpu_energy_j ÷ joules_per_input_token`, output tokens = `total_gpu_energy_j ÷ joules_per_output_token` (Measured). These are the counts the producer divided by: client-side sums over the requests completed in the window (`inferencex-e2e/infx/results/power/multinode.py` lines 1279 to 1307; AgentX sums come from `inferencex-e2e/infx/results/agentic/power_adapter.py`, `build_power_window`). Fixed-sequence rows store no token totals, request count or duration, so this is the only definition available for them.
- **Stored totals are not used.** On AgentX rows `total_requests_completed × mean_input_tokens` matches the definition above on all 1,550 rows (largest gap 0.05%). `total_prompt_tokens` differs by more than 1% on 265 rows and `total_generation_tokens` on 190 (325 rows with either); see A4. The script writes both ratios per row to `data/rows/a1_points.csv` (not committed).
- **Window length** = `total_gpu_energy_j ÷ avg_total_gpu_power_w` (Measured; exact by construction). The stored `duration_seconds` is not used.
- **Variants.** (a) total = input + output. (b) active = input × (1 − `theoretical_cache_hit_rate`) + output; the rate is what an ideal prefix cache would reuse, so (b) is **Assumed**. (b2) active = input × (1 − `server_gpu_cache_hit_rate` − `server_external_cache_hit_rate`) + output, using the engine's own counters (**Inference**: a Measured server-side rate applied to the client-side token count; missing on 26 of the grouped points, all TokenSpeed). (c) input and output as two regressors. Fixed-sequence prompts are random tokens with no shared prefix (`--random-prefix-len` defaults to 0 and no recipe sets it), so nothing is cached there: active = total and (a), (b), (b2) coincide on those rows.
- **Cached share in (b2).** The dashboard defines the engine's cached share twice (InferenceX-app `01f19631ba30`). The cache-reuse view takes the GPU share plus the CPU share when present and otherwise the external share (`cacheShareOf`, `packages/app/src/components/calculator/cache-reuse.ts:31-68`); token pricing takes the GPU share plus the external share when present and otherwise the CPU share (`measuredCacheHitRate`, `packages/app/src/lib/calculator/cache-pricing.ts:9-19`). (b2) matches the second and A2 the first. The vLLM, SGLang, TokenSpeed and ATOM adapters write one value to both fields (`inferencex-e2e/infx/results/agentic/backends/vllm.py:90-91` and `109-110`, `sglang.py:67-68`, `tokenspeed.py:71-72`, `atom.py:72-73`), yet the two differ on 543 of the 954 rows of this snapshot that carry them (Measured): on 499 the external value is the CPU value rounded to five decimals, and on 44 the gap is larger, up to 0.18. The cause is not investigated. The answer above rests on (b) and does not depend on the choice. (b2) does: on the comparable pooled row it is 0.797 against 0.796 for (b), and 0.809 in a one-off rerun with the CPU field (Inference, as (b2); not produced by `a1_token_proxy.py`).
- **Groups.** The requested (model, chip, engine), with precision, scenario, topology (aggregated or disaggregated) and GPU count also held fixed: 173 groups with at least 5 points, 1,523 points (5 to 23 points per group, median 8). Speculative-decoding method and KV offload are not held fixed in the main grouping; the sensitivity table shows what fixing them, or using the literal three-field key, does. GPU count is `avg_total_gpu_power_w ÷ avg_power_w`.
- **Fits.** Ordinary least squares with an intercept, done twice: window joules on window tokens, and mean watts (whole deployment) on tokens per second. Pooled fits add fixed effects (dummy variables). "Partial R²" is the share of the variance the controls leave that tokens then explain, 1 − SSE(full) ÷ SSE(controls only).

**Which version is comparable to OpenAI's.** Their unit appears to be the engine-hour (the paper does not state it): a fixed length of time, so energy and tokens per engine-hour are mean watts and tokens per second times a constant. Watts against tokens per second is therefore the closer version. AgentX windows are all 3,600 to 4,184 s, so on AgentX the two versions agree. Fixed-sequence windows run from 25 to 3,730 s (median 168 s); there energy and tokens both grow with window length, and joules-per-window R² is inflated: pooled with no controls it is 0.767 against 0.105 for watts versus tokens per second.

### Per-group results

Median R² across groups, main grouping. Energy Measured; (b) Assumed hit rate; (b2) Inference.

| unit | sample | groups | points | (a) total | (b) active, theoretical | (b2) active, server | (c) input + output | adjusted, (b) | share of groups ≥ 0.86, (b) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W vs tokens/s | all | 173 | 1523 | 0.918 | 0.907 | 0.895 | 0.944 | 0.894 | 0.653 |
| W vs tokens/s | AgentX | 144 | 1242 | 0.922 | 0.907 | 0.889 | 0.948 | 0.891 | 0.646 |
| W vs tokens/s | fixed-sequence 8k/1k | 29 | 281 | 0.912 | 0.912 | 0.912 | 0.914 | 0.894 | 0.690 |
| J per window vs tokens | all | 173 | 1523 | 0.938 | 0.926 | 0.915 | 0.963 | 0.913 | 0.711 |
| J per window vs tokens | AgentX | 144 | 1242 | 0.922 | 0.909 | 0.890 | 0.948 | 0.895 | 0.653 |
| J per window vs tokens | fixed-sequence 8k/1k | 29 | 281 | 0.991 | 0.991 | 0.991 | 0.993 | 0.989 | 1.000 |

Grouping sensitivity, W vs tokens/s:

| grouping | groups | points | (a) total | (b) active, theoretical | (b2) active, server | (c) input + output |
| --- | --- | --- | --- | --- | --- | --- |
| model, chip, engine | 146 | 1858 | 0.851 | 0.840 | 0.807 | 0.893 |
| + precision, scenario, topology, GPU count (main) | 173 | 1523 | 0.918 | 0.907 | 0.895 | 0.944 |
| + speculative decoding, KV offload | 186 | 1332 | 0.934 | 0.931 | 0.918 | 0.961 |

- Input and output as separate regressors fit best; total tokens fit slightly better than either active-token variant inside a group.
- That is not evidence against zero-weighting cached tokens. Within an AgentX group the cache-hit rate barely moves between concurrency levels, so active and total tokens are almost the same variable up to a constant (median within-group correlation 0.993). PowerX per-group data cannot separate the two definitions.
- Theoretical and server-reported hit rates differ in level: median 0.974 against 0.967, 5th percentile 0.952 against 0.871 (AgentX rows).

![Per-group R² distribution](plots/a1_r2_by_group.png)

![One group: watts against token rate](plots/a1_scatter.png)

The scatter is the AgentX group with the median R² for (b) among groups of at least 8 points. The per-group fits (group = model · chip · engine · precision · scenario · topology · GPU count; R² of every variant, slope and intercept of (a) and (b)) are in [`data/a1_groups_power.csv`](data/a1_groups_power.csv). `a1_token_proxy.py` prints that table and the joules-per-window one, and writes the latter to `data/rows/a1_groups_energy.csv` (not committed).

### Pooled results

W vs tokens/s, all 1,523 grouped points:

| controls | R², controls only | (a) total | (b) active, theoretical | (b2) active, server | (c) input + output | partial R², (b) |
| --- | --- | --- | --- | --- | --- | --- |
| none | 0.000 | 0.035 | 0.056 | 0.064 | 0.055 | 0.056 |
| model + GPU count | 0.737 | 0.780 | 0.796 | 0.797 | 0.796 | 0.224 |
| model + GPU count + chip | 0.781 | 0.812 | 0.829 | 0.831 | 0.829 | 0.218 |
| model + GPU count, slope per model | 0.737 | 0.876 | 0.891 | 0.894 | 0.902 | 0.585 |
| group | 0.848 | 0.880 | 0.894 | 0.896 | 0.894 | 0.302 |
| group, slope per group | 0.848 | 0.974 | 0.974 | 0.980 | 0.978 | 0.829 |

J per window vs tokens, AgentX only (1,242 points, about one hour each):

| controls | R², controls only | (a) total | (b) active, theoretical | (b2) active, server | (c) input + output | partial R², (b) |
| --- | --- | --- | --- | --- | --- | --- |
| none | -0.000 | 0.046 | 0.048 | 0.059 | 0.047 | 0.048 |
| model + GPU count | 0.745 | 0.796 | 0.796 | 0.798 | 0.796 | 0.200 |
| model + GPU count + chip | 0.790 | 0.825 | 0.826 | 0.829 | 0.826 | 0.172 |
| model + GPU count, slope per model | 0.745 | 0.906 | 0.904 | 0.903 | 0.909 | 0.623 |
| group | 0.855 | 0.890 | 0.889 | 0.894 | 0.890 | 0.239 |
| group, slope per group | 0.855 | 0.974 | 0.974 | 0.982 | 0.979 | 0.824 |

- The comparable figure is the "model + GPU count" row: R² 0.796 for active tokens (0.80), of which the controls alone carry 0.737. The joules-per-window version over all points gives 0.733 (controls alone 0.675). On AgentX alone, 0.796 to 0.799 in both versions.
- Tokens add little under one common slope because joules per token differ several-fold between models, chips and engines. With one slope per model the R² is 0.891 (partial 0.585); with one intercept and one slope per group, which is what allocating an engine's energy by its own tokens assumes, it is 0.974 (partial 0.829).
- Pooling AgentX with fixed-sequence points is where active tokens do better than total tokens (0.796 against 0.780, partial 0.224 against 0.163): the two workloads differ in cached share, and only the active count puts them on one line. This is the one place the data supports the zero weight on cached tokens.
- How OpenAI entered the controls (one slope or several, which GPU-count coding) is not published. The single-slope fixed-effects form is our reading (**Assumed**).

All 36 pooled fits (two units, three samples, six sets of controls) are in [`data/a1_pooled.csv`](data/a1_pooled.csv).

### Intercepts

In watts against active tokens per second the intercept is positive in all 173 groups: median 427 W per GPU (quartiles 341 and 512), or 52% of the group's highest window-mean power (quartiles 46% and 59%). This is **Inference**: a straight line extrapolated to zero load through a curve that flattens near saturation (see the scatter), and PowerX has no idle window. The **Measured** counterpart is the lowest-load point of each group (usually concurrency 1), which draws a median 51% of the group's peak (quartiles 44% and 59%). Either way about half of peak GPU power does not scale with tokens, which is the part a token-proportional allocation spreads across whatever requests happen to be served.

### Caveats

- PowerX points are closed-loop runs at a fixed concurrency, swept from 1 to saturation, with no idle or mixed traffic. OpenAI's observations are production engine-hours. A sweep spreads load more evenly than production does, which changes how much variance tokens can explain.
- Groups are small (median 8 points); adjusted R² is in the table. Points of one group can come from different runs and dates.
- R² within a group measures how straight the power-versus-throughput curve is. It says nothing about whether joules per token are equal across requests inside a window, which is what the allocation needs; PowerX has no per-request energy.
- The server-reported rate (b2) lacks an external-tier counter on some engines even with KV offload on, so its cached share is a lower bound there.
- GPU energy only. CPU, memory, network and cooling are outside this item.

## A2. What a cached input token costs

**Answer.** On current data the marginal GPU energy of a cached input token is not distinguishable from zero: 0.00004 J per token (pooled 95% interval ±0.00008; the 23 individual estimates run from −0.0066 to +0.0019 and 18 of the 23 intervals include zero), against 0.031 J (±0.0015) per uncached input token and 0.5 to 9 J per output token (all Modelled, from regressing 1 Hz GPU energy on engine token counters inside 23 benchmark windows at concurrency 32 or below). OpenAI's zero weight for cached tokens is consistent with our data: a cached token costs at most a few percent of an uncached one. The cross-point regression requested as a fallback does not identify the split, because uncached and cached counts correlate at 0.99 across points.

Data, read on 2026-12-09 at 23:17 to 23:18 UTC (`date=2026-12-09` pins the benchmark snapshot):

- `GET /api/v1/benchmarks?model=DeepSeek-V4.1-Flash&powerValid=strictV2&date=2026-12-09` (262 rows, all AgentX)
- `GET /api/v1/benchmarks?model=DeepSeek-V4-Pro&powerValid=strictV2&date=2026-12-09` (155 rows)
- `GET /api/v1/gpu-metrics-point?id=<id>` and `GET /api/v1/trace-server-metrics?id=<id>` for the 27 ids in the within-window table
- Three stored run artifacts (step 1) and `agentx-harness` 1.0.14 from PyPI for the AIPerf source

In this section a cached share taken from engine counters is Measured (engine counter) and carries the caveat in "Which rows the engine share is used on".

### Step 1: do per-request cached-token counts exist?

Not for vLLM or SGLang. Yes for ATOM, in the run artifact only. For every engine there is a per-run and per-second (not per-request) split of prompt tokens into cached and computed, taken from the engine's own Prometheus counters, and it is in the public API. Paths in this section are under `inferencex-e2e/infx/results/agentic/` unless a longer path is given; app paths are in InferenceX-app at `01f1963`.

What a client record holds. PowerX reads token counts from AIPerf's `profile_export.jsonl`: `power_adapter.py:120-121` sums `input_sequence_length` and `output_sequence_length` per record and nothing else. The `agentic_*` artifact of three concurrency-1 runs was opened:

| Run (result id) | Records | Token fields per record |
|---|---|---|
| 48165371880, A100 vLLM, Dec 9 (449189) | 293 (282 profiling) | `input_sequence_length`, `output_sequence_length`, `usage_prompt_tokens`, `usage_completion_tokens`, `usage_total_tokens`, `usage_reasoning_tokens`. No cached count. |
| 46945304155, H200 SGLang, Dec 7 (449019) | 275 (264 profiling) | Same as vLLM. No cached count. |
| 47514319543, MI355X ATOM, Dec 7 (448968) | 539 (528 profiling) | Same, plus `usage_prompt_cache_read_tokens` on every record (AIPerf's name for `usage.prompt_tokens_details.cached_tokens`). |

Each record also carries `request_start_ns`, `request_ack_ns`, `request_end_ns`, `time_to_first_token`, conversation id and turn index. AIPerf (`agentx-harness==1.0.14`, pinned in `inferencex-e2e/infx/bench/agentic/requirements.txt:1`) emits `usage_prompt_cache_read_tokens` whenever the server reports cached tokens (`aiperf/metrics/types/usage_cache_metrics.py:33-61`); its own hint says vLLM needs `--enable-prompt-tokens-details` and SGLang `--enable-cache-report` (`aiperf/metrics/cache_reporting_hint.py:4-9`). No DeepSeek-V4.1-Flash recipe sets either flag; recipes for other models do (for example `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3flash/sglang/gb200-fp4-mtp/agentic.yaml:43`). Nothing in InferenceX or the app reads the per-request cached count, and `/api/v1/request-timeline` returns only `isl` and `osl` per request. On the ATOM artifact the per-request counts sum to 122,433,792 cached of 124,980,458 prompt tokens (0.9796, Measured); 14 of 528 requests had no hit at all and the median request was 99.1% cached.

What `theoretical_cache_hit_rate` is. It is not an achieved rate. `request_metrics.py:263-297` copies AIPerf's `theoretical_prefix_cache_hit`, hit blocks ÷ total blocks. AIPerf computes it from the trace alone: per turn, "the number of leading hash-id blocks that would be prefix-cache hits for this turn under an infinite per-session cache" (`aiperf/common/models/dataset_models.py:255-262`, accumulated in `aiperf/metrics/theoretical_prefix_cache.py:24-38`). It is a ceiling set by the replayed conversations, counted in blocks, and blind to eviction.

Engine cache metrics that are stored. AIPerf scrapes each engine's Prometheus endpoint during the run (`inferencex-e2e/infx/bench/agentic/replay.py:160-161`) and the result processor turns the counters into row fields: vLLM `vllm:prefix_cache_hits` ÷ `vllm:prefix_cache_queries`, or `vllm:prompt_tokens_by_source` (`local_cache_hit`, `external_kv_transfer`, `local_compute`) when present (`backends/vllm.py:51-112`); SGLang `sglang:cached_tokens` (`backends/sglang.py:58-69`); ATOM `prefix_cache_cached_tokens` ÷ `prefix_cache_full_tokens` (`backends/atom.py:52-62`). The stored result also keeps the split as `tokens.prompt_by_source` (`gpu_cache_hit`, `cpu_or_external_cache_hit`, `computed`; `backends/base.py:89-99`). The public API serves them per row as `server_gpu_cache_hit_rate`, `server_cpu_cache_hit_rate` and `server_external_cache_hit_rate`, and per second through `/api/v1/trace-server-metrics` (`prefillTps`, `prefixCacheHitsTps`, `decodeTps`, `promptTokensBySource`). In the A100 artifact the counters reconcile exactly with the client: `local_cache_hit` 78,538,752 + `local_compute` 1,494,095 = 80,032,847 = the sum of `input_sequence_length` over the 282 profiling records. vLLM also exports a per-request histogram, `vllm:request_prefill_kv_computed_tokens`, which cannot be tied back to individual client records.

Which rows the engine share is used on. The engine share here is `server_gpu_cache_hit_rate` + `server_cpu_cache_hit_rate`, the definition of the dashboard's cache-reuse view (`cacheShareOf`, `packages/app/src/components/calculator/cache-reuse.ts:31-68`). The dashboard's pricing function and A1's (b2) take the external field instead; the note in A1's method says how the two fields differ. The counters are summed over every scraped metrics endpoint, so their totals can be wrong while the per-request records are right (A4). This section therefore uses only the ratio, cached ÷ prompt tokens, checks it against the theoretical rate, and drops it where either check fails:

- 53 of the 262 power-valid DeepSeek-V4.1-Flash rows have an engine prompt total (`total_prompt_tokens`) more than 1% away from the client total: 35 vLLM (ratio 2.0), 9 Dynamo-SGLang, 5 ATOM, 4 SGLang. Not used.
- 5 more rows, all disaggregated Dynamo-vLLM (448169 to 448173), report a share up to 0.012 above the theoretical rate, which is a ceiling. Not used.
- On the remaining 204 rows the engine share is 0.297 to 0.984 and sits 0.003 below the theoretical rate at the median (largest excess 0.001, largest shortfall 0.65); 9 rows are below 0.95. The theoretical rate itself runs only 0.949 to 0.985 across all 262 rows. The two agree at low concurrency and separate once the KV pool starts evicting.

Rows where the engine share is not used fall back to the theoretical rate, labelled Assumed. The script writes every row's share, counter ratio and whether it is used to `data/rows/a2_points.csv` (not committed).

So the two branches of the question do not describe the data: there is a third source, better than the fallback where its totals check out. Step 2 uses the Measured engine counters as the main route and also runs the Assumed fallback as requested.

### Step 2: method

1. **Bounds, no regression.** Per row: J per total token = window GPU joules ÷ (input + output); J per active token = window GPU joules ÷ (uncached input + output), with uncached input = input × (1 − hit rate), with the Assumed theoretical rate on every row and with the Measured engine share on the 204 rows where it is used. Token counts are `total_gpu_energy_j` ÷ `joules_per_*_token`, which equals requests × mean tokens to within 0.05% on every row.
2. **Cross-point regression** (the requested fallback). Within each chip and engine with at least 8 aggregated single-node rows: window joules on GPU-seconds, uncached input, cached input and output tokens, ordinary least squares, Student-t intervals. Run with the Assumed split on all rows and again with the Measured split on the rows where the engine share is used, if at least 8 remain.
3. **Within-window regression** (what the data supports). For 27 points, the validated power window is cut into 60 s bins. Bin energy is the sum of the 1 Hz per-GPU power samples; bin token counts are the engine counters: prompt tokens, cached prompt tokens, generated tokens. Regression: bin joules on GPU-seconds (a constant floor in W per GPU), uncached, cached and output tokens, with Newey-West intervals (2 lags). Summed over the window the trace reproduces the row's `total_gpu_energy_j` within 0.03% on all 27 points, and the per-second counters reproduce the row's engine share. For 26 of the 27 points the engine prompt total matches the client total within 1%; the exception (448968, ATOM, 2% high) is shown but left out of the pooled figures. The script also prints the cached coefficient with 30 s and 120 s bins.
4. **Fixed-sequence comparison** (cruder). DeepSeek-V4-Pro has both workloads on three chip and engine pairs. Fixed-sequence prompts are random tokens with no shared prefix (`inferencex-e2e/infx/bench/fixed_seq.py:41`, `--random-prefix-len` left at its default 0 in `inferencex-e2e/infx/bench_serving/benchmark_serving.py:1233-1235`), so nothing is reused.

### Bounds per chip

DeepSeek-V4.1-Flash, each chip's lowest J-per-total-token row.

| Chip | Result id | Engine | Conc | Engine cached share (Measured) | Counter ÷ client prompt total | Theoretical rate (Assumed) | J per total token (Measured) | J per active token, engine share (Measured) | J per active token, theoretical rate (Assumed) | Active ÷ total (Assumed) |
|---|---|---|---|---|---|---|---|---|---|---|
| a100 | 449191 | vllm | 28 | 0.9740 | 1.00 | 0.9770 | 0.01605 | 0.4980 | 0.5488 | 34.2x |
| b200 | 447344 | vllm | 576 | 0.9623 | 2.00 | 0.9715 | 0.00204 | not used | 0.0574 | 28.2x |
| b300 | 448925 | dynamo-sglang | 3584 | 0.6663 | 2.00 | 0.9700 | 0.00103 | not used | 0.0277 | 26.9x |
| gb200 | 448980 | tokenspeed | 6720 | 0.9666 | 1.00 | 0.9709 | 0.00097 | 0.0241 | 0.0269 | 27.7x |
| gb300 | 448724 | dynamo-sglang | 6600 | 0.9669 | 1.25 | 0.9716 | 0.00097 | not used | 0.0273 | 28.2x |
| h100 | 449173 | vllm | 28 | 0.9391 | 1.00 | 0.9779 | 0.01881 | 0.2819 | 0.6676 | 35.5x |
| h200 | 447780 | vllm | 64 | 0.9629 | 1.01 | 0.9690 | 0.00980 | 0.2204 | 0.2547 | 26.0x |
| mi300x | 449031 | vllm | 32 | 0.9728 | 1.00 | 0.9759 | 0.01961 | 0.5869 | 0.6459 | 32.9x |
| mi325x | 449043 | vllm | 32 | 0.9702 | 1.00 | 0.9737 | 0.01690 | 0.4631 | 0.5127 | 30.3x |
| mi355x | 448799 | vllm | 1024 | 0.9589 | 2.00 | 0.9689 | 0.00188 | not used | 0.0492 | 26.1x |
| vr200 | 448146 | dynamo-vllm | 1 | 0.9795 | 1.00 | 0.9812 | 0.12009 | 4.4587 | 4.7584 | 39.6x |

"Not used" marks rows whose engine counters fail the checks above; 448925's share of 0.666 against a theoretical 0.970 is the clearest case. J per active token is 16.2x to 47.7x J per total token across all 262 rows with the Assumed rate (median 33.3x), and 1.4x to 45.8x across the 204 rows with the Measured share (median 30.9x; the low end is 447774, where the engine reused only 30% of the prompt). If cached tokens cost nothing the right-hand columns are the cost of a token; if they cost the same as any other input token the J-per-total column is.

![J per token under the two denominators, per chip](plots/a2_bounds.png)

### Cross-point regression: not identified

One fit per chip and engine (17 pairs with the Assumed split, 11 of them also with the Measured split; `a2_cached_tokens.py` prints all 28). With the Assumed split the uncached and cached counts correlate at 0.92 to 0.999, because the theoretical rate barely moves. The Measured split brings that below 0.9 in two groups only (H200 vLLM 0.34, H100 vLLM 0.87). Across the 28 fits the interval for a cached token is ±0.006 to ±0.32 J, signs differ between chips, and the uncached coefficient is negative in 17. Six intervals exclude zero (B300 and MI355X positive at 0.009 to 0.016 J, H100 vLLM negative at −0.011 J); the positive values are the size of those groups' J per total token, which is what a regression returns when 97% of all tokens sit in one column. Concurrency also moves these points from mostly idle to pinned at full power, which a linear model across points cannot represent. None of these coefficients should be quoted as the cost of a cached token.

![Cross-point regression: J per cached input token](plots/a2_cross_point.png)

### Within-window regression

All coefficients Modelled; cached shares Measured (engine counter).

| Result id | Chip | Engine | Conc | Engine cached share (Measured) | Floor W/GPU | J per uncached input token [95% CI] | J per cached input token [95% CI] | J per output token | R² | Cached share of window energy |
|---|---|---|---|---|---|---|---|---|---|---|
| 449189 | a100 | vllm | 1 | 0.9813 | 126 | 0.0560 [0.0499, 0.0620] | -0.00092 [-0.00192, 0.00008] | 2.82 | 0.99 | -1.4% |
| 449188 | a100 | vllm | 16 | 0.9738 | 197 | 0.0504 [0.0385, 0.0622] | 0.00043 [0.00003, 0.00082] | 1.04 | 0.92 | +1.8% |
| 449170 | h100 | vllm | 1 | 0.9831 | 128 | 0.0380 [0.0284, 0.0476] | -0.00051 [-0.00158, 0.00056] | 3.25 | 0.99 | -0.9% |
| 449176 | h100 | vllm | 8 | 0.9763 | 166 | 0.0207 [0.0018, 0.0396] | 0.00080 [-0.00042, 0.00203] | 1.90 | 0.94 | +2.2% |
| 449173 | h100 | vllm | 28 | 0.9391 | 311 | 0.0378 [0.0297, 0.0459] | 0.00004 [-0.00087, 0.00095] | 0.55 | 0.79 | +0.2% |
| 447784 | h200 | vllm | 1 | 0.9808 | 136 | 0.0129 [-0.0178, 0.0436] | -0.00081 [-0.00254, 0.00092] | 3.71 | 0.97 | -1.1% |
| 447783 | h200 | vllm | 16 | 0.9742 | 210 | 0.0245 [0.0124, 0.0366] | 0.00116 [0.00058, 0.00174] | 1.32 | 0.91 | +4.4% |
| 447337 | b200 | vllm | 4 | 0.9764 | 242 | 0.0296 [0.0205, 0.0388] | 0.00033 [-0.00002, 0.00067] | 1.60 | 0.99 | +0.9% |
| 447336 | b200 | vllm | 24 | 0.9754 | 371 | 0.0190 [0.0134, 0.0246] | 0.00016 [-0.00020, 0.00051] | 0.65 | 0.96 | +1.2% |
| 447884 | b300 | vllm | 1 | 0.9820 | 242 | 0.0422 [0.0382, 0.0462] | -0.00025 [-0.00050, -0.00001] | 1.32 | 0.99 | -0.6% |
| 447883 | b300 | vllm | 16 | 0.9746 | 285 | 0.0203 [0.0121, 0.0286] | 0.00015 [-0.00010, 0.00040] | 0.90 | 0.98 | +0.9% |
| 448414 | gb200 | vllm | 4 | 0.9760 | 222 | 0.0389 [0.0343, 0.0435] | -0.00002 [-0.00035, 0.00031] | 1.60 | 0.99 | -0.1% |
| 448411 | gb200 | vllm | 16 | 0.9738 | 280 | 0.0182 [0.0099, 0.0266] | 0.00019 [-0.00004, 0.00041] | 0.94 | 0.97 | +1.1% |
| 447901 | gb300 | vllm | 1 | 0.9818 | 228 | 0.0488 [0.0451, 0.0526] | -0.00020 [-0.00038, -0.00003] | 1.18 | 0.99 | -0.5% |
| 447899 | gb300 | vllm | 16 | 0.9746 | 269 | 0.0225 [0.0174, 0.0276] | 0.00004 [-0.00018, 0.00026] | 0.89 | 0.98 | +0.3% |
| 449035 | mi300x | vllm | 1 | 0.9788 | 232 | -0.0126 [-0.0395, 0.0143] | -0.00259 [-0.00577, 0.00059] | 9.03 | 0.98 | -1.6% |
| 449028 | mi300x | vllm | 16 | 0.9701 | 511 | -0.0039 [-0.0266, 0.0188] | 0.00051 [-0.00067, 0.00169] | 1.23 | 0.68 | +1.5% |
| 449047 | mi325x | vllm | 1 | 0.9832 | 227 | 0.0222 [0.0003, 0.0442] | -0.00146 [-0.00294, 0.00002] | 4.08 | 0.98 | -2.5% |
| 449051 | mi325x | vllm | 8 | 0.9763 | 301 | 0.0160 [-0.0089, 0.0408] | 0.00192 [0.00014, 0.00369] | 2.68 | 0.94 | +4.6% |
| 448800 | mi355x | vllm | 1 | 0.9820 | 278 | 0.0501 [0.0297, 0.0705] | 0.00014 [-0.00074, 0.00101] | 2.90 | 0.97 | +0.2% |
| 448788 | mi355x | vllm | 16 | 0.9739 | 418 | 0.0032 [-0.0005, 0.0068] | 0.00012 [-0.00012, 0.00037] | 0.84 | 0.95 | +0.9% |
| 447766 | b200 | sglang | 1 | 0.9833 | 248 | 0.0305 [0.0238, 0.0372] | -0.00042 [-0.00100, 0.00017] | 1.63 | 0.96 | -1.0% |
| 449024 | h200 | sglang | 1 | 0.9795 | 182 | 0.0944 [-0.0125, 0.2013] | -0.00655 [-0.01545, 0.00234] | 2.12 | 0.64 | -7.8% |
| 448968 | mi355x | atom | 1 | 0.9799 [^cnt] | 301 | -0.0198 [-0.0426, 0.0031] | -0.00319 [-0.00560, -0.00078] | 2.08 | 0.71 | -4.0% |
| 447774 | h200 | vllm | 128 | 0.2972 | 674 | 0.0000 [-0.0005, 0.0006] | -0.00092 [-0.00130, -0.00055] | 0.02 | 0.84 | -0.4% |
| 447768 | b200 | sglang | 256 | 0.9593 | 796 | 0.0017 [-0.0003, 0.0037] | 0.00002 [-0.00008, 0.00011] | 0.03 | 0.58 | +0.7% |
| 448973 | mi355x | atom | 512 | 0.9678 | 404 | -0.0008 [-0.0028, 0.0011] | -0.00013 [-0.00091, 0.00066] | 0.22 | 0.80 | -4.0% |

[^cnt]: Engine prompt total 2% above the client total; shown, not pooled. On ATOM the per-second cached series counts HBM hits only, so on 448973 the 19% of prompt tokens restored from CPU offload sit in the uncached column.

- **Cached tokens.** Over the 23 points at concurrency 32 or below with matching counter totals, 18 intervals include zero, 3 are above and 2 below; 21 estimates are within ±0.002 J and 18 within ±0.001 J. The precision-weighted mean is 0.00004 J (±0.00008). The points are not draws of one number, so the range (−0.0066 to +0.0019) is the honest uncertainty, not the pooled interval. Restricted to the 21 vLLM points the range is −0.0026 to +0.0019 and no interval reaches beyond −0.0058 or +0.0037.
- **Uncached tokens.** Precision-weighted mean 0.031 J (±0.0015); 16 of 21 vLLM intervals are above zero, with estimates from 0.018 to 0.056 J. A cached token is therefore 0.1% of an uncached one at the pooled estimate and no more than about 6% at the upper end of the range.
- **Where the energy goes.** The floor (power that does not move with tokens) is 47% to 87% of window energy at these points; output tokens 18% to 47%; uncached input −0.3% to 12%; cached input −7.8% to +4.6% (median 0.2%). Because cached tokens outnumber uncached ones about 40 to 1, a coefficient at the top of the range would give them as much energy as the uncached tokens or more. The data cannot rule that out point by point; pooled, it does.
- **Not identified at saturation.** The last three rows run near full power (floor 404 to 796 W per GPU). Energy is then time, and no token coefficient is identified. That includes 447774, the one point with a low cached share (0.297).
- **Bin width.** For the vLLM points the cached coefficient moves by at most 0.0009 J with 30 s bins and 0.0022 J with 120 s bins.

![Within-window regression: marginal J per token](plots/a2_within_window.png)

### Check with real per-request counts (ATOM, one-off)

This check needs a downloaded run artifact (a GitHub Actions artifact, which needs a login and expires), so no script is committed for it and `a2_cached_tokens.py` does not reproduce it.

The MI355X ATOM concurrency-1 artifact (448968) is the only inspected run with client-side cached counts. Its requests last 1.3 s on average, too short to read per-request energy from 1 Hz samples, so the check uses request duration (Measured) instead: ordinary least squares of duration on uncached, cached and output tokens over the 528 profiling records of `profile_export.jsonl` gives 11.9 µs per uncached token [6.3, 17.5], 0.148 µs per cached token [0.055, 0.240] and 705 µs per output token [694, 717] (Modelled, R² 0.93). A cached token takes 1.2% of the time of an uncached one. Priced at the power the 8 GPUs draw above the floor while a request runs (756 − 301 W per GPU), that is about 0.0005 J per cached token, 0.043 J per uncached token and 2.6 J per output token (Inference). This agrees with the vLLM windows above and is a better estimate for this point than its own within-window fit (R² 0.71). Here the client records, not the engine counters, are the source, so the counter caveat does not apply.

### Fixed-sequence comparison (DeepSeek-V4-Pro)

Lowest J-per-total-token row of each workload. J per token Measured unless the column says otherwise; the reading is Inference.

| Chip | Engine | Fixed-sequence 8k/1k row | AgentX row | J per input token: fixed-seq | J per input token: AgentX | Ratio | J per total token, fixed-seq (every token active) | J per active token, AgentX, theoretical rate (Assumed) | Ratio | J per active token, AgentX, engine share (fails the counter-total check) | Ratio | AgentX counter ÷ client prompt total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b200 | vllm | 440980 (conc 1024) | 446841 (conc 192) | 0.1609 | 0.0113 | 14.2x | 0.1430 | 0.2860 | 2.00x | 0.2188 | 1.53x | 2.01 |
| mi355x | sglang | 441326 (conc 2048) | 446922 (conc 384) | 0.1925 | 0.0108 | 17.7x | 0.1711 | 0.2426 | 1.42x | 0.2161 | 1.26x | 1.02 |
| mi355x | vllm | 441245 (conc 512) | 446926 (conc 192) | 0.4412 | 0.0242 | 18.2x | 0.3922 | 0.5183 | 1.32x | 0.3807 | 0.97x | 2.09 |

Per input token AgentX is 14x to 18x cheaper than the fixed-sequence run. Drop the cached tokens from the AgentX denominator and the gap closes to 1.3x to 2.0x with the theoretical rate (Assumed). All three AgentX rows fail the counter-total check, so the engine-share column (0.97x to 1.5x) is shown for reference only. With cached tokens weighted 1 the two workloads disagree by an order of magnitude; with OpenAI's weight of 0 they agree within a factor of two. This is crude: the rows differ in date (September against late October), speculative decoding, concurrency, and the active-token mix (about 4 to 7 uncached input tokens per output token on these AgentX rows against 8 on 8k/1k). The remaining excess on AgentX is the size of effect a long cached context could have on the tokens that are computed, and this comparison cannot separate it from those differences.

### Is OpenAI's zero weight consistent with our data?

Yes, for cached tokens. Three independent handles point the same way: the within-window coefficient is zero within ±0.002 J at most points, the ATOM per-request timing puts a cached token at 1.2% of an uncached one, and the fixed-sequence comparison comes within a factor of two only when cached tokens are left out. A weight between 0 and about 0.05 fits everything here.

The same regressions show one thing that bears on the "active token" denominator: an output token costs roughly 15 to 90 times an uncached input token at the margin (0.5 to 9 J against 0.02 to 0.06 J), whereas active tokens count them equally.

### Where the question as posed did not hold

- "Per-request cached-token counts from the client records if they exist; otherwise the theoretical rate." Neither branch fits. Client counts exist for ATOM only, and only in artifacts. Engine counters give a Measured cached share for every engine, per run and per second, in the public API, usable on 204 of 262 rows.
- "Theoretical cache-hit rate near 0.97." True of the field, but it is a property of the trace, not of the run. The Measured share falls to 0.30 on one row and is below 0.95 on 9 of the 204 rows where it is used.
- "On result ids 447344, 448925 and 448724 the `total_prompt_tokens` field does not equal requests × mean." It differs by more than 1% on 53 of 262 rows, and on 40 of them the ratio is 2.0. The field is the engine's prompt counter summed over scraped endpoints, not the client sum (`backends/vllm.py:42-44`); see A4.
- The 1 Hz trace used here is `/api/v1/gpu-metrics-point?id=` (JSON, per-GPU samples; InferenceX-app `packages/app/src/app/api/v1/gpu-metrics-point/route.ts`). The API reference documents only `/api/v1/gpu-metrics-point/stats`.

### Caveats

- One model (DeepSeek-V4.1-Flash, FP4) and aggregated single-node deployments for the regressions. Disaggregated and multi-node rows appear only in the bounds.
- GPU-board energy only. CPU, memory, networking and cooling are outside every figure.
- The marginal figures leave out the floor, which is most of the energy at low concurrency. How the floor is shared between token types is an allocation choice, not something these regressions measure; the bounds table is the fully allocated view.
- Engine counters credit a prompt when its prefill finishes, while the energy is spent just before. 60 s bins absorb most of that; the bin-width check shows what is left.
- The cached coefficient captures any cost that moves with cached tokens from bin to bin. A cost of long context that shows up as dearer output or uncached tokens is carried by those coefficients instead.
- Negative estimates are noise or omitted structure, not negative energy. The weakest fits are the SGLang and ATOM concurrency-1 points and MI300X (R² 0.64 to 0.71).
- CPU-offload hits count as cached in the row-level share. Among the 27 windows only the two saturated SGLang and ATOM points have a material offload share (17% and 19%), so the cost of restoring offloaded KV is not measured here.
- The within-window points are all aggregated single-node, where one engine endpoint is scraped and the counter totals match the client. The engine share on multi-node and disaggregated rows is used only in the bounds, and only where it passes the two checks.
- 10 of the 262 rows have no `power_audit` window and could not be used for the within-window fit.
- The Student-t quantile uses a series approximation (within 1% for the degrees of freedom used).

## A3. Linearity of non-GPU power (Grace socket)

**Answer: fixed + proportional.** Grace socket W = 91.0 W + 0.0170 × GPU W (per socket, per GPU; 244 points). Between 82% and 95% of socket power is fixed across the GPU loads observed; a proportional fit has a residual standard error of 31 W against 3.6 W and an R² below zero.

Data: the same rows as A1.

### Method

- **Points.** GB200 and GB300 rows with `cpu_power_valid = 1` and `power_audit.cpu.sensor_kind = "grace_socket"`: 273 rows, all with `source = "acpi"` (Measured). The sensor is ACPI "Grace Power Socket N", the whole socket: CPU core rail, SysIO rail, LPDDR5X and regulator loss (`inferencex-e2e/infx/results/power/cpu_side.py` lines 79 to 85). It is integrated over the same window as the GPUs.
- **Variables.** `avg_cpu_socket_power_w` (W per socket) against `avg_power_w` (W per GPU). A Bianca board is one Grace socket and two GPUs, so the board ratio is (2 × GPU W + socket W) ÷ (2 × GPU W). The CPU leg counts every socket of a worker host while the GPU leg counts only worker GPUs, so the main fit keeps the 244 rows with exactly two worker GPUs per socket; the first table row shows all 273.
- **Fits.** (i) socket W = k × GPU W. (ii) socket W = a + k × GPU W. R² is 1 − SSE ÷ SST about the mean for both, so the proportional R² can be negative (worse than a constant). The F statistic tests the intercept (1 and n − 2 degrees of freedom; the 0.1% critical value is about 11). ΔAIC = AIC(i) − AIC(ii). Confidence intervals are 95% percentile bootstrap intervals from 2,000 resamples of whole curves (chip, model, engine, KV offload, topology, GPU count), because points of one curve share hosts.
- **Workload split.** Every one of the 273 rows is AgentX. No fixed-sequence row on GB200 or GB300 carries a Grace reading, so the requested fixed-sequence versus AgentX split cannot be made from stored data. The split below is by chip and by KV offload (`offload_mode`).

### Results

Fixed + proportional fit (Measured data, fitted coefficients):

| split | n | curves | GPU W min | GPU W max | a (W) | a 95% CI | k (W per W) | k 95% CI | R² affine | RSE affine (W) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all rows, partial boards included | 273 | 104 | 254.6990 | 1210.1020 | 91.2994 | 89.8 to 92.8 | 0.0158 | 0.0131 to 0.0184 | 0.4493 | 4.0567 |
| full boards (main) | 244 | 93 | 254.6990 | 1210.1020 | 90.9612 | 89.5 to 92.4 | 0.0170 | 0.0144 to 0.0195 | 0.5409 | 3.6361 |
| gb200 | 94 | 28 | 276.1800 | 941.7790 | 89.8996 | 87.3 to 92.7 | 0.0191 | 0.0142 to 0.0240 | 0.4974 | 3.6536 |
| gb300 | 150 | 65 | 254.6990 | 1210.1020 | 91.2299 | 89.5 to 93.1 | 0.0164 | 0.0132 to 0.0194 | 0.5655 | 3.6263 |
| KV offload off | 100 | 23 | 254.6990 | 1123.3850 | 90.6135 | 89.2 to 93.6 | 0.0178 | 0.0111 to 0.0203 | 0.6893 | 2.4600 |
| KV offload on | 144 | 70 | 264.0200 | 1210.1020 | 91.2270 | 88.8 to 93.9 | 0.0166 | 0.0128 to 0.0203 | 0.3910 | 4.2816 |
| gb200, KV offload off | 39 | 7 | 276.1800 | 915.8350 | 90.0729 | 87.2 to 95.2 | 0.0196 | 0.0096 to 0.0241 | 0.5552 | 2.8970 |
| gb200, KV offload on | 55 | 21 | 309.7130 | 941.7790 | 88.4833 | 84.0 to 93.6 | 0.0208 | 0.0137 to 0.0277 | 0.4108 | 4.1286 |
| gb300, KV offload off | 61 | 16 | 254.6990 | 1123.3850 | 90.6007 | 88.8 to 94.9 | 0.0174 | 0.0083 to 0.0198 | 0.7756 | 2.1439 |
| gb300, KV offload on | 89 | 49 | 264.0200 | 1210.1020 | 92.1395 | 89.0 to 94.8 | 0.0153 | 0.0113 to 0.0200 | 0.3802 | 4.3755 |

Proportional fit and the comparison:

| split | k, proportional | R² prop | RSE prop (W) | F(1, n-2) | ΔAIC | fixed share at min GPU W | fixed share at max GPU W | mean socket W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all rows, partial boards included | 0.1401 | -31.0484 | 30.8918 | 15501.4459 | 1107.4450 | 0.9579 | 0.8272 | 101.5749 |
| full boards (main) | 0.1426 | -32.7742 | 31.1214 | 17559.0491 | 1046.7303 | 0.9545 | 0.8154 | 101.8642 |
| gb200 | 0.1563 | -27.5605 | 27.3927 | 5135.8442 | 377.7568 | 0.9444 | 0.8329 | 101.3164 |
| gb300 | 0.1361 | -33.6900 | 32.2932 | 11668.0685 | 655.0005 | 0.9562 | 0.8212 | 102.2076 |
| KV offload off | 0.1704 | -58.3104 | 33.8149 | 18608.7385 | 523.1672 | 0.9525 | 0.8196 | 99.7114 |
| KV offload on | 0.1325 | -20.1012 | 25.1148 | 4778.2443 | 508.5212 | 0.9541 | 0.8194 | 103.3593 |
| gb200, KV offload off | 0.1874 | -44.7475 | 28.9903 | 3768.3830 | 178.6969 | 0.9434 | 0.8339 | 99.5328 |
| gb200, KV offload on | 0.1445 | -14.8903 | 21.2409 | 1376.3539 | 179.2077 | 0.9320 | 0.8185 | 102.5810 |
| gb300, KV offload off | 0.1619 | -62.5969 | 35.7901 | 16662.4763 | 342.4616 | 0.9534 | 0.8228 | 99.8255 |
| gb300, KV offload on | 0.1267 | -21.3726 | 26.1385 | 3053.4483 | 317.1729 | 0.9579 | 0.8324 | 103.8403 |

- The intercept is 88 to 92 W in every split and the slope 0.015 to 0.021 W per GPU watt. With one intercept per curve the slope is 0.0150, so it is a within-deployment effect and not a difference between hosts.
- GPU load observed: 255 to 1,210 W per GPU, 18% to 86% of GPU TDP (1,200 W GB200, 1,400 W GB300; TDP values are the `power_model` constants). No point reaches 100% of TDP.
- Fixed share of socket power, a ÷ (a + k × GPU W): 95.5% at the lowest GPU load, 81.5% at the highest.
- A proportional model fitted to the same points (k = 0.143) puts the socket at 36 W at the lowest load and 173 W at the highest; the fixed + proportional fit gives 95 W and 112 W.

![Grace socket W vs GPU W, with both fits](plots/a3_grace_vs_gpu.png)

Board ratio (2 GPUs + 1 Grace socket) ÷ 2 GPUs:

| | value | label |
| --- | --- | --- |
| Points under 30% of GPU TDP (n = 45), median | 1.141 | Measured |
| Points over 70% of GPU TDP (n = 32), median | 1.054 | Measured |
| Proportional fit, any load | 1.071 | Inference (fit) |
| Fixed + proportional fit at 25 / 50 / 100% of GB200 TDP | 1.160 / 1.084 / 1.046 | Inference (fit; 100% is extrapolated) |
| Fixed + proportional fit at 25 / 50 / 100% of GB300 TDP | 1.138 / 1.073 / 1.041 | Inference (fit; 100% is extrapolated) |

Where the socket's watts sit (per socket, against GPU W, 244 points; Measured rails, `remainder_w` = socket − CPU rail − SysIO, which is LPDDR5X plus regulator loss):

| per socket, W | mean W | a (W) | k (W per GPU W) | R² |
| --- | --- | --- | --- | --- |
| cpu_rail_w | 51.3160 | 41.5116 | 0.0153 | 0.5470 |
| sysio_w | 6.5904 | 5.7218 | 0.0014 | 0.4391 |
| remainder_w | 43.9579 | 43.7279 | 0.0004 | 0.0051 |
| socket_w | 101.8642 | 90.9612 | 0.0170 | 0.5409 |

The CPU core rail carries nearly all of the slope. The 44 W of memory and regulator loss does not move with GPU load at all.

Measured socket power against the model's constants. The model holds the Grace socket constant per workload state: CPU 90 W + LPDDR5X at 50 GB/s for AgentX, CPU 85 W + LPDDR5X at 250 GB/s for AgentX with CPU offloading (`power_model/src/power_model/models/advanced/components/grace_cpu.py` and `lpddr5x.py`):

| KV offload | n | Measured mean W | Measured min W | Measured max W | Modelled W |
| --- | --- | --- | --- | --- | --- |
| off | 100 | 99.7 | 92.0 | 111.5 | 96.2 |
| on | 144 | 103.4 | 95.2 | 119.1 | 102.4 |

The model's constants are within 3.5 W of the measured means. What it lacks is the slope: about 1.7 W per 100 W of GPU power, a swing of 16 W across the observed range. The fixed-sequence constant (95 W CPU, 99.8 W with LPDDR5X; Modelled) has no stored measurement to compare with.

### What this says about the two claims

- **OpenAI's assumption** that non-GPU IT energy scales linearly with GPU energy does not hold for this component: the Grace socket is close to a constant. A single ratio is right at one load only. Here the two fitted lines cross near 720 W per GPU (Inference, from the two fits); below that a fixed ratio under-counts the socket and above it over-counts. How much that matters for OpenAI depends on how far their engines' load sits from the load at which their ratio was calibrated, which the paper does not give.
- **Our model's shape** (IT ÷ GPU falling as GPU load rises) is supported for this component: the measured board ratio falls from 1.14 to 1.05 between the low and high ends. For reference the full model gives IT ÷ GPU of 1.757 at 50% and 1.442 at 100% of TDP on the Hopper chassis, and 1.481 and 1.283 on the GB300 NVL72 rack (Modelled; `power_model` at InferenceX `7ff0d93`, `fixed-seq-len`, scale-out off, recomputed for this check by calling `create_power_model(...).estimate_breakdown(gpu_w)`; not produced by `a3_grace_linearity.py`).
- **Limit.** This tests one non-GPU component, the CPU socket with its memory, on one platform and one workload family. The socket is roughly 5% to 15% of board power (GPUs plus socket). NICs, DPUs, NVSwitch trays, fans, pumps, power-shelf and DC/DC conversion loss are not measured by PowerX anywhere, so most of the model's fixed share, and all of the Hopper chassis, remain Modelled. The result is partial evidence on both claims.

### Caveats

- AgentX only, 18% to 86% of GPU TDP. Nothing here measures an idle socket; the 91 W intercept is a fit extrapolated to zero GPU power (Inference).
- The proportional part is small and noisy (R² of the fixed + proportional fit 0.54): socket power also varies by engine and by KV offload at a given GPU load.
- 29 rows on partly used boards are excluded from the main fit; including them changes a to 91.3 W and k to 0.0158.
- 14 VR200 rows also report `sensor_kind = "grace_socket"`; they are outside the requested chips and are not used. AMD rows carry a RAPL package reading (no DRAM) and are not used.

## A4. Token totals that do not equal requests × mean tokens per request

**Answer.** Established cause: `total_prompt_tokens` and `total_generation_tokens` are not derived from the request records. They are engine Prometheus counters summed over every scraped metrics endpoint, so they double when one engine is scraped under two URLs (447344), count the prompt once on prefill and once on decode in a disaggregated deployment (448925), and miss most of the traffic when only one node of a multi-node worker is scraped (448724). J per query, Wh per query, J per input / output / total token and throughput per GPU are **not affected**: they divide by the client request records. Only the two total fields themselves, and the token breakdown in the dashboard's pinned point details that prints them, are wrong. Proposed fix: publish the request-record sums under these two fields (the numbers the energy metrics already use), keep the engine counters as separately named diagnostics, backfill stored rows, and add a producer check that the totals equal the sum over records.

In this section Measured = published by the public API or read from a stored run artifact, and Inference = computed here from measured values. No modelled or assumed figures are used.

Data, read on 2026-12-09 at 22:57 to 22:58 UTC (34 GET requests):

- `GET /api/v1/availability`
- `GET /api/v1/benchmarks?model=<key>` for each of the 20 model keys
- `GET /api/v1/benchmarks/history?model=<key>&benchmarkType=agentic_traces` for the 13 keys with AgentX rows
- Stored run artifacts for the check in section 4, fetched with `gh api repos/SemiAnalysisAI/InferenceX/actions/artifacts/<id>/zip`

Power validity is applied locally with the `strictV2` predicate (`power_valid === 1` and `power_metric_schema_version === 2`). App paths are in InferenceX-app at `01f19631ba30`.

### 1. Reproduction on the three reported ids

AgentX (`agentic_traces`) rows of DeepSeek-V4.1-Flash. Field values are Measured; client totals and ratios are Inference (`requests × mean`, ratio = total ÷ client total).

| id | chip, engine, topology | `total_requests_completed` | `mean_input_tokens` / `mean_output_tokens_actual` | `total_prompt_tokens` | ratio | `total_generation_tokens` | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 447344 | B200, vllm, aggregated, 8 GPUs, conc 576, 2026-11-05 | 79,429 | 141,004.334 / 1,023.523 | 22,416,022,710 | 2.0015 | 162,963,948 | 2.0045 |
| 448925 | B300, dynamo-sglang, 5×2 prefill + 1×8 decode GPUs, conc 3584, 2026-12-05 | 435,252 | 136,766.546 / 1,014.174 | 119,210,001,451 | 2.0026 | 442,005,241 | 1.0013 |
| 448724 | GB300, dynamo-sglang, 7×2 prefill + 1×16 decode GPUs, conc 6600, 2026-12-01 | 935,406 | 142,164.562 / 1,027.667 | 166,618,256,809 | 1.2529 | 244,595,931 | 0.2544 |

### 2. How widespread

- 13,410 distinct rows (Measured): 6,682 single-turn rows, none of which carries the total fields, and 6,728 AgentX rows, of which 6,725 have every field needed for the comparison.
- 2,082 of 6,725 AgentX rows (31%) have a prompt or generation ratio outside ±2% (Inference). 4,199 are outside ±0.1%; 1,541 are outside ±10%.
- It is independent of power validity: 1,029 of 4,713 power-valid rows (22%) and 1,053 of 2,012 other rows (52%) are outside ±2%.
- In the latest snapshot (what the dashboard plots): 494 of 1,925 rows, of which 277 of 1,550 power-valid rows.

Rows by pattern (Inference; prompt ratio / generation ratio, tolerance ±2%). The script writes all 2,082 rows to `data/rows/a4_mismatched_rows.csv` (not committed).

| pattern | all rows | power-valid | power-valid, latest | where |
|---|---:|---:|---:|---|
| match | 4,643 | 3,684 | 1,273 | |
| 2x / 2x (both at least 1.96) | 251 | 198 | 72 | aggregated only: all 210 aggregated vllm rows behind `vllm-router`, 27 other aggregated vllm, 12 dynamo-vllm, 2 sglang |
| 2x / 1x | 446 | 176 | 110 | 444 disaggregated: dynamo-sglang 305, mori-sglang 54, vllm 46, mooncake-atom 9, llmd-vllm 9, dynamo-vllm 8, vllm-disagg 6, atom 6, sglang 3 |
| generation below 0.98 | 99 | 21 | 15 | 77 disaggregated, 22 aggregated: dynamo-sglang 32, dynamo-vllm 28, tilert 13, vllm 13, llmd-vllm 5, dynamo-trt 4, atom 4 |
| other, server above client | 1,286 | 634 | 80 | 1,262 aggregated; by month Aug 515, Sep 452, Oct 265, Nov 47, Dec 4 |

![Server token totals over client record totals, per AgentX row](plots/a4_token_total_ratios.png)

By date: the 2x and partial patterns are present in every month from August to December 2026 and follow topology, not a date. The "other" pattern is concentrated before November (1,235 of 1,286 rows; see mechanism 4).

### 3. Cause

#### Where each quantity comes from

Paths are under `inferencex-e2e/infx/` unless stated.

| quantity | API field | source | file:line |
|---|---|---|---|
| requests | `total_requests_completed` | number of client records that are in the profiling phase and have no error | `results/agentic/artifacts.py:62-74`, `results/agentic/backends/base.py:112` |
| mean tokens | `mean_input_tokens`, `mean_output_tokens_actual` | mean of `input_sequence_length` / `output_sequence_length` over the same records | `results/agentic/request_metrics.py:200-220` |
| throughput | `input_tput_tps`, `output_tput_tps`, `tput_per_gpu`, ... | sum of the same record tokens ÷ (last request end − first request start), ÷ GPUs | `results/agentic/request_metrics.py:223-260`, `results/agentic/__init__.py:283-288` |
| token totals | `total_prompt_tokens`, `total_generation_tokens` | engine counters (`vllm:prompt_tokens`, `sglang:prompt_tokens`, ...) from the harness's `server_metrics_export.json`; the record sum is used only when no counter exists | `results/agentic/backends/vllm.py:42-44,199-214`, `results/agentic/backends/sglang.py:43-54`, `results/agentic/backends/base.py:105-112` |
| how counters are combined | | one value per (metric, endpoint URL, label set), added together; only series that differ by a tensor/expert rank label are merged | `results/agentic/common.py:136-165` |
| which endpoints are scraped | | `AIPERF_SERVER_METRICS_URLS`, else the worker endpoints; one endpoint per worker | `bench/agentic/replay.py:114-138,160-161` |
| energy denominators | `joules_per_successful_query`, `joules_per_input_token`, `joules_per_output_token`, `joules_per_total_token`, `prefill_joules_per_input_token`, `decode_joules_per_output_token` | count and token sums of the same client records, written to `agentic_power_concurrency_<N>.json`, then energy ÷ those | `results/agentic/power_adapter.py:116-139`, `results/power/common.py:207-223`, `results/power/multinode.py:1279,1301-1321` |
| ingest and API | | copied unchanged: `server_metrics.tokens.prompt_total` → `total_prompt_tokens`, `generation_total` → `total_generation_tokens`, `requests_completed` → `total_requests_completed` | InferenceX-app `packages/db/src/etl/agentic-v3-flatten.ts:45-47` |

So requests, mean tokens, throughput and every energy metric come from one set of client records, and the two totals come from a different measurement. Nothing is altered at ingest or in the API.

#### Why the factors are 2.00 / 2.00, 2.00 / 1.00 and 1.25 / 0.25

Four mechanisms, each confirmed against stored run artifacts (section 4). Assigning every row of a pattern in section 2 to its mechanism is Inference.

1. **One engine scraped under two URLs (447344, 2x / 2x).** The harness scrapes the endpoint it sends requests to as well as the listed metrics endpoints: the exports contain series from the request endpoint although the command lists other URLs. On 447344 the request endpoint is the router on port 8000 and the listed endpoint is the engine on port 6100; both return the same eight `engine=0..7` series, and `sum_stat` adds both because the endpoint URL is part of the series identity (`results/agentic/common.py:164`). The same happens without a router when a recipe lists `http://localhost:8000/metrics` and the harness also scrapes the same server by its address (448898).
2. **Prefill and decode both count the prompt (448925, 2x / 1x).** In a disaggregated deployment each request's prompt is counted by a prefill engine and again by the decode engine that receives it; the adapters add both roles. Generation is counted on decode only, plus one token per request on prefill. This is the behaviour already reported in InferenceX issue #5339.
3. **Only one node of a multi-node worker is scraped (448724, 1.25 / 0.25).** The decode worker spans four nodes but exposes one scraped endpoint, which counted 25.6% of the requests. Prompt = prefill (1.00) + a quarter of decode (0.25); generation = a quarter of decode (0.25). The two other rows of that run with a decode worker on eight nodes are at 1.13 / 0.13 (448723, 448718) and the second row with four nodes at 1.25 / 0.25 (448725).
4. **Counter window included warm-up (older rows, "other" pattern).** With harness 1.0.11 the exported counter total covers warm-up plus profiling, while the records keep profiling only (445848: exact match, section 4). With 1.0.13 and 1.0.14 the counter covers profiling only. The harness pin moved to 1.0.12 on 2026-10-19 (`caab79ad29`) and the pattern is rare from November on; that 1.0.12 is the version that changed the window is Inference.

A fifth, small difference remains on every row: the counters include requests the client does not keep (records with an error, requests still running at the end). On 447344 that is +0.07% prompt and +0.23% generation per endpoint.

Not established: the cause of the remaining "generation below 0.98" rows that are not multi-node dynamo-sglang (tilert at about 0.001, vllm on `trn3` at 0.50, dynamo-vllm at 0.2-0.6, dynamo-trt at 0.66-0.76) and of the 51 "other" rows dated after October. Reading one `server_metrics_export.csv` per group, as in section 4, would settle each.

### 4. Artifact check

Per-request records (`profile_export.jsonl`) and per-endpoint counters (`server_metrics_export.csv`) from the `agentic_*` artifact of each run, and the stored aggregate from the `bmk_agentic_*` artifact. All values Measured; sums and shares Inference.

| id | run, artifact ids | Σ record input tokens (profiling, no error) | Σ record output tokens | stored `prompt_total` decomposes as | stored `generation_total` decomposes as |
|---|---|---:|---:|---|---|
| 447344 | 41894132869; 13370271730, 13369543261 | 11,199,833,258 (79,429 records) | 81,297,411 | 11,208,011,355 at `:6100` + the identical 11,208,011,355 at `:8000` = 22,416,022,710 | 81,481,974 + 81,481,974 = 162,963,948 |
| 448925 | 47408053450; 15916650099, 15916256124 | 59,527,912,833 (435,252 records) | 441,421,393 | five prefill engines 59,635,479,558 + decode engine 59,574,521,893 = 119,210,001,451 | decode 441,569,616 + prefill 435,625 (one per request) = 442,005,241 |
| 448724 | 46147871534; 15276020930, 15275153556 | 132,981,584,230 (935,406 records) | 961,286,245 | seven prefill engines 133,119,758,630 + the one scraped decode endpoint 33,498,498,179 = 166,618,256,809 | decode endpoint 243,660,131 + prefill 935,800 = 244,595,931 |
| 445848 | 39070905314; 12118490526, 12117718608 | 120,592,601 (746 records) | 980,444 | profiling 120,592,601 + warm-up records 17,069,111 = 137,661,712 | 980,444 + 65 warm-up records = 980,509 |

- The record sums equal `requests × mean` and equal `total_input_tokens` / `total_output_tokens` in each run's `agentic_power_concurrency_<N>.json`, the file the energy metrics divide by. The record sums are therefore the right numbers; the stored totals are not token counts of the run.
- On all four runs each record's client token count equals the server's own `usage` for that request (identical sums of `input_sequence_length` and `usage_prompt_tokens`), so the difference is not a tokenizer difference.
- 448724: the scraped decode endpoint reports 239,280 requests of the 935,800 the prefill engines report (25.6%), and the frontend's own counter reports 963,768,301 output tokens for the window against 243,660,131 on that endpoint. No endpoint on the other three decode nodes is in the scrape list.
- 448898 (run 47018574853, artifact 15743013651): the stored aggregate lists `engine=0` twice, at the node address and at `localhost`, with the identical 87,527,989 prompt tokens; the sum 175,055,978 is the stored total. 448690 (run 46090524272, artifact 15249285449, trt): the same worker listed under two URLs with 864,176 generation tokens each, stored 1,728,352, ratio 1.00 / 2.00.
- The behaviour is in current code: applying today's `sum_stat` to the per-endpoint counters of the three reported runs returns the stored totals exactly. The change that merges rank-replicated series (`129ca31`, #5326, merged 2026-12-02 UTC) does not cover these cases, because the duplicated series differ by endpoint, not by rank label; the runs behind 448925 and 448898 (started 2026-12-04 and 2026-12-03) already include it.

### 5. Impact on displayed and returned metrics

| metric | denominator or source | affected | evidence |
|---|---|---|---|
| J per query, Wh per query | energy ÷ client record count (`results/power/multinode.py:1301`; app `lib/charts/chart-utils.ts:438-442`, Wh = J ÷ 3600) | no | stored value × requests ÷ `total_gpu_energy_j` = 1.0000 on all 4,713 power-valid rows |
| J per input / output / total token | energy ÷ client record token sums (`results/power/multinode.py:1305-1307`; app `chart-utils.ts:418-423`) | no | same product check: 0.9995-1.0004 (six-decimal rounding of the stored value) on 4,713 rows |
| prefill J per input token, decode J per output token | role energy ÷ the same sums (`results/power/multinode.py:1314-1321`) | no | same check against `prefill_gpu_energy_j` / `decode_gpu_energy_j`: 0.9991-1.0009 on the 369 rows that carry them |
| modelled and provisioned J per token | `tput_per_gpu`, `output_tput_per_gpu` (app `lib/power/power-basis.ts:243-252`) | no | throughput is client-based, next line |
| throughput (`*_tput_tps`, `*_tput_per_gpu`) | client record tokens ÷ window | no | `input_tput_tps × duration_seconds` equals requests × mean input within 0.1% on 6,712 of 6,725 rows; the 13 exceptions are `trn3` rows without valid power at about 0.5, not examined here |
| request count, mean / percentile tokens per request | client records | no | section 4 |
| `total_prompt_tokens`, `total_generation_tokens` in the API | engine counters | **yes** | sections 1-4 |
| "Tokens" bar and prompt / generated counts in the pinned point details | the two fields above (app `components/inference/utils/tooltipUtils.ts:686-733`) | **yes** | 447344 shows 22.4 B prompt tokens for a run that sent 11.2 B |
| input share for token revenue and the throughput calculator | the two fields only as a third fallback (app `components/inference/token-revenue.ts:42-58`, `components/calculator/throughput-data.ts:150-181`) | no in practice | the fallback is reached on 0 of 6,725 rows; it would be wrong on 2x / 1x rows if it were |
| server cache hit rates | ratios of the same per-endpoint counter sums | not assessed | they share mechanisms 1-3; issue #5339 measured at most 0.16 percentage points for mechanism 2 on four points |

What the energy metrics would be if they did use the totals (Inference): 447344 J per input token 0.001025 instead of 0.002052; 448724 J per output token 0.530 instead of 0.135. The published values are the second of each pair.

### 6. Proposed fix (not implemented)

1. **Producer, `results/agentic/backends/base.py:105-112` (`apply_profile_totals`).** Always set `total_prompt_tokens` / `total_generation_tokens` (and the nested `server_metrics.tokens.prompt_total` / `generation_total`) from the record sums, the same sums `results/agentic/power_adapter.py:120-138` already computes. Keep what the adapters read from the engines under separate names, for example `server_metrics.tokens.engine_prompt_total` / `engine_generation_total` with the per-endpoint list, so the counters stay available for cache accounting without being presented as run totals.
2. **Check.** In `results/agentic/__init__.py` (`build_result`, lines 272-294) assert `prompt_total == Σ input_sequence_length` and `generation_total == Σ output_sequence_length` over the records, and add a warning when the engine counter sum differs from the record sum by more than 2%, naming the ratio and the endpoints. A row that fails the equality should not be published. A ratio near 2 or below 1 then points at a scrape defect (mechanisms 1-3) at run time.
3. **Stored rows.** No energy, throughput or latency value needs recomputing. Backfill the two fields on the 6,725 AgentX rows from `total_requests_completed × mean_*_tokens` (exact to within a few tokens, since the stored mean has five decimals: 448724 gives 132,981,584,226 against 132,981,584,230), or exactly from each run's `agentic_power_concurrency_<N>.json` where the artifact still exists. 2,082 rows change by more than 2%.
4. **Scrape hygiene, separate from the totals.** De-duplicate metrics URLs that resolve to the request endpoint (`bench/agentic/replay.py:114-138`), list every node of a multi-node worker, and restrict prompt counters to prefill and generation counters to decode in the SGLang and vLLM adapters as `results/agentic/backends/trtllm.py:38-48` does. These matter for the cache hit rates; with item 1 they no longer affect the token totals.

### 7. Where the question as posed did not hold

- The mismatch is not limited to the three ids: 2,082 of 6,725 AgentX rows are outside ±2%.
- On 448925 only the prompt total is 2.00x; the generation total matches (1.0013).
- It is not an arithmetic or ingest error on `requests × mean`: the totals are a different measurement, stored as produced.

## A5. Idle floor

**Answer.** Corrected, not confirmed as worded: `idleFloor` is the linearly interpolated 5th percentile of the one-second per-GPU-mean samples that precede the recorded serving-window start. On `power_audit_*` bundle traces (1,307 of the 1,373 points with an idle floor) those are the 60 seconds the app keeps before the window at read time, which are the end of warm-up with the model loaded, not a defined idle period. 357 of the 1,373 (26%) have it above the serving-window mean, all of them AgentX points, and 485 (35%) are above 0.8 × the mean.

In this section Measured = returned by the production API or computed directly from a response, Inference = reasoned from code or from measured values, and Assumed = taken as given. Nothing is modelled.

Data, read on 2026-12-09 between 22:58 and 23:51 UTC:

- `GET /api/openapi.json` and `GET /api/v1/benchmarks?model=<Model>&powerValid=strictV2` for each of the 19 display models, as in A1: 1,863 points from 13 models, run dates 2026-08-26 to 2026-12-09
- `GET /api/v1/gpu-metrics-point/stats?id=<id>` for each of the 1,863 points (per-GPU means over all GPUs of the trace)
- `GET /api/v1/gpu-metrics-point?id=<id>` for the 54 points of the full-trace check; this is the point-detail route behind the PowerX page, not in the API reference

Every point is covered; only the full-trace check is a sample. A 404 is counted as a result. A 5xx is retried twice and then counted; the script stops if 25 points in a row fail or a 429 persists. A sweep bundle returns one series entry per concurrency window, and the script takes the entry whose `source` is the basename of the point's `power_audit.source`.

### Code findings

Commits read: InferenceX-app `01f19631ba30`, InferenceX `7ff0d93`, srt-slurm submodule `c5c8052d149e`. Paths starting with `packages/` or `docs/` are in InferenceX-app; paths starting with `inferencex-e2e/` or `.github/` are in InferenceX.

**Definition.**

- `packages/app/src/lib/power/load-swing-stats.ts:93` selects `before`: every sample with bucket time `< windowStartSeconds`, and only when a window exists (lines 83-88). Lines 138-141 return `quantile(before, 0.05)`. Line 15 is the doc comment ("Idle floor: P5 of the samples before the serving window starts").
- `quantile` (lines 64-71) interpolates linearly at index `(n − 1) × q`. With 60 samples the index is 2.95, so the value is 0.05 × the 3rd-lowest plus 0.95 × the 4th-lowest sample: four low seconds anywhere in the pad are enough to set it.
- A sample is the mean across the trace's GPUs of each GPU's one-second bucket (line 189; `meanPowerAt` in `packages/db/src/power-series/power-series.ts:129-140`).
- With no window, or no sample before it, `before` is empty, `idleFloor` is `null` and `preServingSampleCount` is 0.
- The API route and the Over Time view call the same function: `packages/app/src/app/api/v1/gpu-metrics-point/stats/route.ts:139` and `packages/app/src/components/inference/powerx/PowerLoadSwings.tsx:155`.

**Why 60 samples.** The number is not in `load-swing-stats.ts` and no producer sets it. It is `BUNDLE_WINDOW_PAD_SECONDS = 60` in `packages/db/src/power-series/power-audit-cut.ts:30`, applied at read time: `cutPowerAuditSamples` keeps samples from `window.start − 60` to `window.end + 60` (lines 257-259) for every artifact named `power_audit_*` (`packages/db/src/power-series/stored-power-series.ts:154`). The producer samples the whole job (`inferencex-e2e/infx/results/power/window.py:3-4`) and ingest stores all of it, so the pad is the same for single-node, multi-node and AgentX bundles. Older `gpu_metrics_*` CSV artifacts are bucketed whole with no cut (`stored-power-series.ts:155-159`); their pre-window count is whatever the file holds.

**What the pre-window period carries by construction.** In both scenarios the window opens when warm-up ends, so the pad is the end of warm-up. No step in either path reserves an idle interval.

- Fixed-sequence: the client sends `2 × concurrency` warm-up requests at the benchmark concurrency (`inferencex-e2e/infx/bench/fixed_seq.py:50`, `inferencex-e2e/infx/bench_serving/benchmark_serving.py:554-574`) and stamps `benchmark_start_time_unix` right after they finish (`benchmark_serving.py:625-626`). Before the warm-up the client loads the tokenizer and builds the prompts (`benchmark_serving.py:858-888`) while the server sits loaded and unused. A multi-node job runs every concurrency in turn against the same server (`fixed_seq.py:144-165`), so each pad also follows the previous point.
- AgentX: the window is the harness's profiling phase (`inferencex-e2e/infx/results/agentic/power_adapter.py:93-94`, `111-113`, `131-135`). It follows a warm-up of primer requests plus ten requests per lane on official runs (`inferencex-e2e/docs/agentx-standalone.md:40`, `.github/AGENT_OPERATIONS.md:55`), sent without inter-turn delay and with one-token outputs (`packages/app/content/blog/agentx-inferencexv3-does-cuda-moat.mdx:859-866`), then a drain bounded by a grace period (`inferencex-e2e/infx/bench/agentic/replay.py:150-151`).
- Power telemetry starts after the workers and the frontend are launched and before the health gate (`inferencex-e2e/utils/srt-slurm/src/srtctl/cli/do_sweep.py:896-923`), so a stored trace begins during model load. That is the lowest-power part of a trace, and the 60 s cut never reaches it.

**Why some windows are null.** `windowForSeries` (`stats/route.ts:106-125`) keeps a point's `power_audit` only when the basename of `power_audit.source` equals the series' `source`. Multi-node AgentX points carry `source = "LOGS/agentic/conc_<N>/power_validation.json"` (`inferencex-e2e/infx/launch/artifacts.py:228`), while ingest stores that validation under the alias `power_validation_<artifact stem>_conc<N>.json` (`packages/db/src/etl/power-audit-validations.ts:67-68`), which becomes the series `source` (`power-audit-cut.ts:287`). The names never match, so the window is `null` although the trace was cut around that same window. The cause is the nested source name, not the node count: multi-node points whose audit names a top-level `power_validation_<name>.json` do get a window. The Over Time view joins a point to its trace through the same name (`packages/app/src/components/inference/utils/powerTimeline.ts:13`, `19-23`), so by the code it draws no trace for the nested-source points (Inference; not checked in a browser).

**Where the value is called idle.** A rename or a fix has to touch all of these.

| Surface | Location |
|---|---|
| Field `idleFloor` in the stats type, the doc comments and the rack scaling list | `packages/app/src/lib/power/load-swing-stats.ts:15`, `42-43`, `138`, `156` |
| Unit tests (fixture comment "100 W idle for 5 s", test names, assertions) | `packages/app/src/lib/power/load-swing-stats.test.ts:12`, `37`, `43-45`, `96`, `173`, `189`, `200`, `224` |
| API response: `stats.idleFloor` and the `definitions.idle_floor` text | `packages/app/src/app/api/v1/gpu-metrics-point/stats/route.ts:56`; test `stats/route.test.ts:113` |
| Over Time table, English: column "Idle floor", footnote "idle floor is P5 before serving starts" | `packages/app/src/components/inference/powerx/PowerLoadSwings.tsx:37`, `53` |
| Over Time table, Chinese: column "空闲底线", footnote "空闲底线为服务开始前的 P5" | `PowerLoadSwings.tsx:70`, `86` |
| Over Time table cell and sort key `idle` | `PowerLoadSwings.tsx:190`, `296` |
| API reference and OpenAPI document: English and Chinese descriptions, schema field, example `definitions`, example value | `packages/app/src/lib/api/api-documentation.ts:3208`, `3209`, `3289`, `3312`, `3337` |
| View documentation | `docs/powerx-permanent-view.md:241` |
| Skills reference, English and Chinese | `packages/skills/skills/inferencex-api/references/dashboard-views.md:1003`, `1013` |

The API reference example (`api-documentation.ts:3333-3338`) shows `preServingSampleCount: 212` and `idleFloor: 143.8` against a window mean of 871.5, a shape no bundle trace returns. The "idle" of the PowerX tutorial (`packages/app/content/powerx/tutorial.mdx:43` and its `/zh` sibling) is the power-model slider, a different value.

### Measured on published points

Coverage and headline counts by scenario and node count (Measured):

| Scenario, nodes | Points | No trace (404) | Server error (5xx) | Trace | Window null | idleFloor non-null | idleFloor > mean | idleFloor > 0.8 × mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AgentX multi | 382 | 0 | 0 | 382 | 323 | 59 | 14 (24%) | 25 (42%) |
| AgentX single | 1168 | 35 | 0 | 1133 | 59 | 1074 | 343 (32%) | 446 (42%) |
| fixed-seq multi | 55 | 0 | 13 | 42 | 1 | 41 | 0 (0%) | 0 (0%) |
| fixed-seq single | 258 | 16 | 0 | 242 | 43 | 199 | 0 (0%) | 14 (7%) |
| All | 1863 | 51 | 13 | 1799 | 426 | 1373 | 357 (26%) | 485 (35%) |

Of 1,863 points, 1,799 return a trace, 51 return 404 (no linked telemetry) and 13 return HTTP 500 on every attempt. 1,373 have a non-null `idleFloor`; the other 426 traces have a null window.

Distribution of `idleFloor` ÷ serving-window mean (Measured):

| Ratio | AgentX (n=1133) | fixed-seq (n=240) | All (n=1373) |
|---|---:|---:|---:|
| 0 - 0.25 | 0 (0%) | 34 (14%) | 34 (2%) |
| 0.25 - 0.5 | 313 (28%) | 158 (66%) | 471 (34%) |
| 0.5 - 0.8 | 349 (31%) | 34 (14%) | 383 (28%) |
| 0.8 - 1 | 114 (10%) | 14 (6%) | 128 (9%) |
| 1 - 1.25 | 214 (19%) | 0 (0%) | 214 (16%) |
| 1.25 - 1.5 | 96 (8%) | 0 (0%) | 96 (7%) |
| 1.5 and above | 47 (4%) | 0 (0%) | 47 (3%) |

P10 / P50 / P90 of the ratio is 0.32 / 0.60 / 1.26 and the maximum is 2.04 (Measured).

![idleFloor divided by the serving-window mean, per chip](plots/a5_idle_floor_ratio.png)

The same counts per chip, scenario and node class are in [`data/a5_idle_floor_summary.csv`](data/a5_idle_floor_summary.csv) (28 classes, 25 of them with an idle floor); `a5_idle_floor.py` prints that table with the spreads. No fixed-sequence class has a point above the window mean. Among AgentX classes the share above the mean runs from 0% (GB300 multi-node, 9 points) to 57% (A100, 7 points), with 55% on MI325X (74 points) and 38% on single-node B200 (179 points) (Measured).

Where the pre-window P5 lands, by scenario and client concurrency (Measured):

| Scenario, concurrency | n | > window mean | > 0.8 × mean | > window P5 | within 5% of trace min | idleFloor ÷ mean P10 / P50 / P90 |
|---|---:|---:|---:|---:|---:|---:|
| AgentX c1 | 118 | 2 (2%) | 4 (3%) | 9 (8%) | 111 (94%) | 0.46 / 0.61 / 0.75 |
| AgentX c2-8 | 284 | 54 (19%) | 67 (24%) | 134 (47%) | 160 (56%) | 0.40 / 0.57 / 1.32 |
| AgentX c9-32 | 422 | 219 (52%) | 269 (64%) | 297 (70%) | 38 (9%) | 0.38 / 1.02 / 1.45 |
| AgentX c33-128 | 259 | 82 (32%) | 130 (50%) | 129 (50%) | 16 (6%) | 0.34 / 0.81 / 1.15 |
| AgentX c129+ | 50 | 0 (0%) | 1 (2%) | 4 (8%) | 0 (0%) | 0.42 / 0.57 / 0.73 |
| fixed-seq c1 | 7 | 0 (0%) | 0 (0%) | 0 (0%) | 6 (86%) | 0.53 / 0.63 / 0.74 |
| fixed-seq c2-8 | 79 | 0 (0%) | 0 (0%) | 0 (0%) | 72 (91%) | 0.26 / 0.38 / 0.57 |
| fixed-seq c9-32 | 70 | 0 (0%) | 6 (9%) | 2 (3%) | 54 (77%) | 0.21 / 0.31 / 0.64 |
| fixed-seq c33-128 | 54 | 0 (0%) | 6 (11%) | 3 (6%) | 37 (69%) | 0.22 / 0.29 / 0.79 |
| fixed-seq c129+ | 30 | 0 (0%) | 2 (7%) | 2 (7%) | 12 (40%) | 0.20 / 0.37 / 0.76 |
| AgentX | 1133 | 357 (32%) | 471 (42%) | 573 (51%) | 325 (29%) | 0.38 / 0.67 / 1.31 |
| fixed-seq | 240 | 0 (0%) | 14 (6%) | 7 (3%) | 181 (75%) | 0.23 / 0.34 / 0.67 |
| All | 1373 | 357 (26%) | 485 (35%) | 580 (42%) | 506 (37%) | 0.32 / 0.60 / 1.26 |

"Within 5% of trace min" means `idleFloor ≤ 1.05 × min`, where `min` is the lowest sample of the returned trace. On 506 points (37%) the P5 sits on the trace's own floor; on the rest it reads load. The split follows concurrency: at AgentX concurrency 1 the pad has enough unloaded seconds for the P5 to reach the floor (94%); at 9 to 32 the warm-up keeps the GPUs busier than the serving window does, and 52% of points read above the window mean; at 129 and above the pad is a partly loaded drain. Fixed-sequence points read the floor on 75% of points and never exceed the window mean, because the client's start-up leaves a few unloaded seconds at the start of the pad unless the warm-up alone lasts about 57 s or more (Inference from the request counts and the full-trace check).

Window and `preServingSampleCount` by trace kind and `power_audit.source` shape (Measured):

| Scenario, nodes, artifact, audit source | Traces | Window null | Pre-window samples: 0 | 60 | Other | Other range |
|---|---:|---:|---:|---:|---:|---:|
| AgentX multi, power_audit_* bundle, audit source: nested path | 323 | 323 | 323 | 0 | 0 | - |
| AgentX multi, power_audit_* bundle, audit source: top-level name | 59 | 0 | 0 | 59 | 0 | - |
| AgentX single, gpu_metrics_* CSV, audit source: none | 59 | 59 | 59 | 0 | 0 | - |
| AgentX single, power_audit_* bundle, audit source: top-level name | 1074 | 0 | 0 | 1067 | 7 | 51-59 |
| fixed-seq multi, power_audit_* bundle, audit source: none | 1 | 1 | 1 | 0 | 0 | - |
| fixed-seq multi, power_audit_* bundle, audit source: top-level name | 41 | 0 | 0 | 41 | 0 | - |
| fixed-seq single, gpu_metrics_* CSV, audit source: none | 43 | 43 | 43 | 0 | 0 | - |
| fixed-seq single, gpu_metrics_* CSV, audit source: top-level name | 66 | 0 | 0 | 1 | 65 | 19-1802 |
| fixed-seq single, power_audit_* bundle, audit source: top-level name | 133 | 0 | 0 | 132 | 1 | 59-59 |

Among the 1,373 points with an idle floor, `preServingSampleCount` is exactly 60 on 1,300, 51 to 59 on 8 bundle traces (all eight have telemetry gaps) and 19 to 1,802 on 65 of the 66 uncut `gpu_metrics_*` CSV traces that have a window. Every null window is one of three cases: 323 multi-node AgentX points with the nested audit source, 102 single-node `gpu_metrics_*` CSV points with no `power_audit`, and one multi-node bundle point with no `power_audit`. The 13 HTTP 500 points are multi-node fixed-sequence B200 points from 2026-08-26 and 2026-09-01 with no `power_audit`; the one inspected (id 440437) is a `power_audit_*` bundle that stores an empty validations object, which makes `storedBundle` throw at `stored-power-series.ts:77-78` (Measured for that point, Inference for the other twelve).

Whole-trace minimum, `idleFloor` and window mean as % of TDP, by chip (Measured; TDP is the registry value in `packages/constants/src/gpu-keys.ts`, Assumed):

| Chip | TDP W | Traces | trace min % TDP P10 / P50 / P90 | With idleFloor | idleFloor % TDP P10 / P50 / P90 | window mean % TDP P10 / P50 / P90 |
|---|---:|---:|---:|---:|---:|---:|
| a100 | 400 | 7 | 29 / 29 / 29 | 7 | 29 / 89 / 91 | 47 / 63 / 84 |
| b200 | 1000 | 314 | 19 / 25 / 25 | 238 | 23 / 32 / 88 | 38 / 68 / 87 |
| b300 | 1100 | 289 | 22 / 22 / 23 | 214 | 22 / 30 / 89 | 35 / 67 / 85 |
| gb200 | 1200 | 177 | 17 / 18 / 18 | 94 | 18 / 27 / 66 | 28 / 52 / 69 |
| gb300 | 1400 | 257 | 16 / 16 / 16 | 131 | 16 / 21 / 70 | 25 / 50 / 66 |
| h100 | 700 | 52 | 10 / 17 / 18 | 34 | 16 / 17 / 76 | 32 / 51 / 70 |
| h200 | 700 | 122 | 17 / 17 / 18 | 122 | 17 / 19 / 86 | 33 / 57 / 86 |
| mi300x | 750 | 42 | 24 / 24 / 26 | 42 | 24 / 80 / 96 | 54 / 84 / 97 |
| mi325x | 1000 | 89 | 18 / 19 / 20 | 89 | 18 / 82 / 91 | 44 / 71 / 92 |
| mi355x | 1400 | 410 | 17 / 18 / 19 | 398 | 18 / 23 / 68 | 32 / 52 / 66 |
| vr200 | 1800 | 40 | 27 / 27 / 28 | 4 | 28 / 64 / 108 | 54 / 65 / 89 |

Across all 1,373 points `idleFloor` is 18% / 27% / 86% of TDP (P10 / P50 / P90) against a window mean of 33% / 57% / 83%. The trace minimum is the lowest one-second per-GPU mean in the returned trace: for bundles the window plus 60 s on each side, for `gpu_metrics_*` CSV traces the whole file. It is a lowest reading, not a defined idle.

### Does any class of run contain a true idle period before load?

Not as a defined, recorded interval. But the stored telemetry of every sampled bundle trace starts long before the 60 s pad. The check reads the full stored samples of the lowest- and highest-concurrency bundle point of each chip, scenario and node class (54 points in 28 classes, traces of at most 16 GPUs) and rebuilds the same one-second per-GPU mean; `a5_idle_floor.py` prints the 54 rows.

- Measured: 168 to 4,132 s of telemetry are stored before the window start (median about 1,030 s).
- Measured: the recomputed P5 of the last 60 s equals the API's `idleFloor` to the printed percent of TDP on all 46 sampled points that have one, so the reconstruction matches the app's function.
- Measured: the first 60 s of the stored trace is within one percentage point of TDP of the pre-window minimum on all 54 points: from 10% of TDP on H100 to 23% on VR200.
- Measured: on the sampled points at concurrency 8 or below, the P5 of the last 60 s is 16% (GB300) to 29% (A100) of TDP, higher than the trace start on most chips. Across all 54 points it exceeds the trace-start level by three percentage points of TDP or more on 46.
- Inference: a trace therefore holds two different low levels. The trace start is the GPU during model load, before the server answers. The floor that low-concurrency points reach in the pad is the server up with the model loaded and no request in flight. Neither interval is marked in the data, and which one a utilisation model needs is a design choice; an under-used deployment keeps the model loaded.
- Measured, 8 sampled multi-node AgentX points whose API window is null: the P5 of the last 60 s would be 18% to 88% of TDP against window means of 23% to 91%, and above the window mean on one of the eight.

### What a real idle figure needs

Inference. The field should be renamed to what it is, a pre-window P5, in every location of the table above, and it should not feed a utilisation or energy-per-token model. A real idle figure needs a defined interval: either a server-ready idle window that the producer stamps between the health gate and the first warm-up request, or a figure the app derives from the whole-job trace it already stores, with the choice between trace-start and server-up idle stated in the name. The null windows of the 323 multi-node AgentX points are a separate source-name join defect and have to be fixed first for a per-point idle figure to cover rack-scale points.

### Where the question as posed did not hold

- "`load-swing-stats.ts:14-16`": line 15 is the doc comment. The computation is at lines 93 and 138-141.
- "The 60 pre-window samples": 60 is not part of the definition. It comes from the 60 s read-time pad on `power_audit_*` bundles (`power-audit-cut.ts:30`). 1,300 of 1,373 idle floors rest on exactly 60 samples; 73 rest on another count.
- "Therefore reads warm-up load": true of the period by construction, but not of the statistic. A P5 of 60 samples needs only about four low seconds, so it reads the loaded-but-unused floor on 37% of points, warm-up or drain load on the rest, and more than the serving-window mean on 26%.
- Multi-node points and null windows: the null comes from the nested `power_audit.source` of multi-node AgentX points, not from the node count. 59 multi-node AgentX points and 41 multi-node fixed-sequence points return a window and an idle floor.

### Caveats

- Latest snapshot only, and only points with `strictV2`-valid power. The stats route is marked beta and production data changes with every ingest; the counts are those of the pull time.
- TDP is the registry value per chip, not a measured limit. Two single-node VR200 AgentX points read an `idleFloor` above the registry's 1,800 W (1,805 W and 2,001 W).
- The full-trace check covers 54 of the 1,630 bundle points whose `power_audit` carries a window and leaves out traces above 16 GPUs (165 points), so its ranges describe those 54 points only. Most of the script's response cache, about 200 MB, comes from this check.
- The AgentX harness is an external package (`agentx-harness==1.0.14`, `inferencex-e2e/infx/bench/agentic/requirements.txt`). Its warm-up behaviour is taken from the repository's documents and the published methodology text, not from harness source.
- Reading the two low levels as "model load" and "server up, no request" is an inference from the stage order in the orchestrator and from the traces; no phase marker in the telemetry confirms it.
- The "within 5% of trace min" and "0.8 × mean" thresholds are descriptive cut-offs chosen for this report.

## A6. NVL72 module power against the model's board

**Answer: it checks the board, not the tray.** The stored module reading covers one Grace socket, both GPUs with their HBM, the memory and the module's regulators, and nothing else in the compute tray. On the 12 published points that have it on full modules, measured module power exceeds 2 × GPU + Grace socket by 39.3 W per module (median; range 37.1 to 46.2 W; 2.3% of module power), flat from 314 to 1,065 W per GPU (Measured). `power_model` puts 0 W there (Modelled). Adding the 39 W raises the modelled all-in power per GPU by 1.9% (median; 1.6% to 3.3%) (Inference). NICs, optics, drives, fans and the tray converter sit outside the module, so this check does not reach them.

The AMD half of issue 6 has no stored data: AMD `GPU_UBB_POWER` is not collected today, because `inferencex-e2e/runners/srt-slurm/exporters/amd-power.json:9` lists three fields (`GPU_POWER_USAGE`, `GPU_GFX_ACTIVITY`, `GPU_JUNCTION_TEMPERATURE`).

Data, read on 2026-12-10 at 03:22 to 03:23 UTC (20 GET requests, the routes of A1): 1,871 power-valid rows, 8 more than A1's snapshot. 14 carry `avg_total_module_power_w`, all GB200 or GB300 AgentX points with the Grace socket meter, run dates 2026-11-06 to 2026-12-09, from 6 workflow runs. A one-off read of the same routes without `powerValid=strictV2` at 03:30 UTC found no other row with module power (not repeated by the script).

### What the module reading covers

Sources: `inferencex-e2e/infx/results/power/cpu_side.py`, srt-slurm `docs/cpu-power-telemetry.md` at the submodule pin `c5c8052d149e` (lines 243 to 310), NVIDIA's [Grace Performance Tuning Guide, Power and Thermals](https://docs.nvidia.com/grace-perf-tuning-guide/power-thermals.html), and the NVML header (`nvml.h` as vendored in NVIDIA/go-nvml at `bf0799eb`).

- **Sensor.** NVML field 185, `NVML_FI_DEV_POWER_AVERAGE` (a 1 s average), read at `NVML_POWER_SCOPE_MODULE`, the value `nvidia-smi` prints as `module.power.draw.average` (srt-slurm doc lines 251 to 253).
- **Components.** NVIDIA describes Module Power as "Total power of the CG1 module, including DRAM power and regulator loss. This also includes GPU and GPU HBM Power." That text names the one-GPU Grace Hopper module. For the two-GPU GB200 module, srt-slurm measured on one node that each GPU's module reading is the whole module: loading GPU0 alone raised GPU1's module reading by 191 W while GPU1's own reading stayed flat (doc lines 280 to 299).
- **Granularity.** One module is one Bianca board: one Grace socket and two GPUs. The exporter publishes the mean of a socket's two GPU readings as one sample per socket and withholds a socket whose readings differ by more than 5% (doc lines 266 to 273). `cpu_side.py` integrates it per socket over the GPU window and publishes `avg_total_module_power_w`, summed over sockets, only when every socket reports it with no gap (lines 287 to 292 and 325 to 328). It is never added to the CPU or GPU totals (lines 10 to 11). This section divides that host total by the socket count, so the GPU-to-socket mapping, verified on GB200 and not on GB300, does not affect it.
- **Outside the module.** NICs, optics, NVMe drives, fans, BMC and DPU, the tray's 48 V-class converter, NVSwitch trays and power shelves (Inference from the component description: the module is one board).
- **The two legs subtracted.** GPU W is DCGM field 155, `DCGM_FI_DEV_POWER_USAGE`, which reads `nvmlDeviceGetPowerUsage`: "power usage for this GPU and its associated circuitry (e.g. memory)". Grace socket W is the ACPI "Grace Power Socket N" meter. `cpu_side.py:78-80` describes it as the whole socket (CPU rail, SysIO, LPDDR5X and regulator loss). NVIDIA's page says that of the Grace CPU Superchip but only "Power of Grace socket" for Grace Hopper and Grace Blackwell, so LPDDR5X inside the socket meter is Assumed on GB200 and GB300. The same page notes that "Sensor1 on GB200 (Bianca) now includes additional regulator power" and that rail power "initially reported only in Total Module Power" is "now included as part of Grace power reporting". Firmware therefore moves power between the socket meter and the remainder; the module total does not depend on it.

**What the model assigns.** `BiancaBoard` is 2 × the GPU input plus the measured Grace socket (`power_model/src/power_model/models/advanced/components/bianca/bianca.py:49-108`). Its assumptions say "GPU input includes local GPU module regulation but excludes tray DC/DC loss" and "No separate board-level regulation loss is added to this selected inventory" (lines 41 to 46). So the model's remainder is exactly 0 W. The compute tray adds two boards, four NICs with optics, eight NVMe drives, eight fan modules and one 48 V-class converter (`systems/rack_scale/compute_tray.py:39-105`). The converter loses 25 W at no load and runs at 94%, 96%, 96.7% and 96% efficiency at 10%, 20%, 50% and 100% of 8 kW (`components/dc_converter.py:84-109`, Assumed in the model).

### Method

- Remainder per module = module W − 2 × GPU W − Grace socket W, from each point's window means (Measured).
- Points: power-valid rows with module power, GB200 or GB300, `sensor_kind = grace_socket`: 14. Full modules, where the GPU count is twice the socket count: 12 (2 GB200, 10 GB300), from 5 workflow runs and 12 different hosts; 11 single-node and one multi-node.
- Two GB200 points (448670 and 448671) run 2 GPUs over 2 sockets, so each module holds one GPU of the job and one outside it. Their remainder reads 239.7 and 236.0 W per module: the other GPU's own draw (198 to 204 W when idle in the srt-slurm probe) plus about 40 W (Inference). They are excluded.
- Model: `power_model` at each point's measured GPU W and Grace socket W, with the workload state `agentic` or `agentic-cpu-offloading` from the point's KV offload mode. "All-in change" reruns the rack model with half the remainder added to each GPU's DC load, since the remainder sits inside the module next to the GPUs.

### Results

Per point, W per module unless stated (GPU W per GPU; Measured: GPU W, socket W, module W and remainder; Modelled: tray W; Inference: remainder share of tray and all-in change):

| Id | Chip | Model | Engine | Conc | GPU W | Socket W | Module W | Remainder W | % of module | Modelled tray W | % of tray | All-in change % |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 449210 | gb200 | glm5.3flash | sglang | 32 | 795.5 | 102.8 | 1,732.8 | 39.0 | 2.3 | 3,705.2 | 2.1 | 1.9 |
| 448412 | gb200 | dsv41flash | vllm | 170 | 871.6 | 102.8 | 1,892.3 | 46.2 | 2.4 | 4,015.5 | 2.3 | 2.1 |
| 447497 | gb300 | glm5.3flash | sglang | 1 | 314.3 | 97.4 | 764.6 | 38.6 | 5.1 | 1,806.8 | 4.3 | 3.3 |
| 447906 | gb300 | dsv41flash | vllm | 32 | 576.3 | 99.4 | 1,292.5 | 40.5 | 3.1 | 2,897.2 | 2.8 | 2.4 |
| 447503 | gb300 | glm5.3flash | sglang | 40 | 655.5 | 100.0 | 1,451.4 | 40.3 | 2.8 | 3,233.5 | 2.5 | 2.2 |
| 447507 | gb300 | glm5.3flash | sglang | 48 | 693.5 | 101.2 | 1,527.3 | 39.2 | 2.6 | 3,393.5 | 2.3 | 2.0 |
| 447898 | gb300 | dsv41flash | vllm | 136 | 818.0 | 104.2 | 1,780.7 | 40.5 | 2.3 | 3,909.8 | 2.1 | 1.9 |
| 447902 | gb300 | dsv41flash | vllm | 200 | 832.9 | 106.0 | 1,811.3 | 39.4 | 2.2 | 3,975.7 | 2.0 | 1.8 |
| 447900 | gb300 | dsv41flash | vllm | 170 | 852.6 | 105.2 | 1,848.5 | 38.0 | 2.1 | 4,055.9 | 1.9 | 1.7 |
| 447905 | gb300 | dsv41flash | vllm | 320 | 925.0 | 109.5 | 1,997.0 | 37.5 | 1.9 | 4,370.8 | 1.7 | 1.6 |
| 447904 | gb300 | dsv41flash | vllm | 256 | 929.2 | 109.3 | 2,004.9 | 37.1 | 1.9 | 4,388.5 | 1.7 | 1.6 |
| 449141 | gb300 | musespark | dynamo-sglang | 56 | 1,065.0 | 100.4 | 2,271.6 | 41.1 | 1.8 | 4,955.4 | 1.7 | 1.6 |

- Measured: the remainder is 39.3 W per module (median of 12; range 37.1 to 46.2 W), 2.3% of module power (median; 1.8% to 5.1%). GB300: 39.3 W (10 points, 37.1 to 41.1 W). GB200: 39.0 and 46.2 W (2 points).
- Modelled: on GB300 the remainder is 39.5 W − 0.0004 × GPU W (slope standard error 0.0023) over 314 to 1,065 W per GPU, a change of −0.3 W across the range. On all 12 it is 38.9 W + 0.0012 × GPU W (standard error 0.0038). The remainder does not grow with load.
- Measured: the srt-slurm probe found 38 to 42 W per socket on one GB200 node at idle, with one GPU loaded and with both loaded. Nine of the 12 points fall in that band; GB300 points 447905 and 447904 sit just below it at 37.5 and 37.1 W, and GB200 point 448412 above it at 46.2 W.
- Modelled: `power_model` assigns 0 W to the remainder at every point, and the two boards are 80% to 92% of the modelled tray (median 89%).
- Inference: the remainder is 1.7% to 4.3% of the modelled tray (median 2.1%), and adding it raises modelled all-in power per GPU by 1.6% to 3.3% (median 1.9%). The share is largest at low GPU load, because the remainder is fixed.
- Modelled: with the model's own Grace and LPDDR5X estimate in place of the measured socket, measured module power exceeds the modelled board by 37.9 to 52.8 W (median 45.4 W).

![Measured module power against the modelled board, and the remainder against GPU power](plots/a6_module_residual.png)

The per-point model outputs are in [`data/a6_module_model.csv`](data/a6_module_model.csv); all 14 points, the two partial ones included, are in [`data/a6_module_points.csv`](data/a6_module_points.csv).

### What it validates and what it does not

All Inference.

- It validates the board accounting and finds it short. "2 × GPU + Grace socket" leaves out about 39 W per module that the module meter sees, and the gap is the model's "no separate board-level regulation loss" assumption. The term is fixed, about 20 W per GPU, not a share of GPU power, so it matters most at low load.
- It is not the tray converter loss in another place. A conversion loss scales with the power it converts (the model's converter loses 3% to 4% at these loads), and the remainder stays flat from 765 to 2,272 W of module power.
- It checks the two meters against each other. A gain error e in the GPU reading against the module meter would give the remainder a slope of −2e per GPU W. The GB300 slope keeps e within about 0.25% (two standard errors), provided the true remainder does not change with load.
- It does not validate the tray parts outside the module: NICs, optics, drives, fans and converter loss, which are 8% to 20% of the modelled tray, or the NVSwitch trays, power shelves and PUE above it.
- It does not validate the absolute GPU reading. Both are NVML readings on the same board, and a calibration error common to both would barely move the remainder.
- It does not say what the 39 W is. Module regulator loss, LPDDR5X if the socket meter leaves it out, and other module rails are all candidates; the data cannot split them.
- It covers AgentX only, at 314 W per GPU and above, with two GB200 points.

### Where the question as posed did not hold

- "Already collected": the exporter collects module power on GB200 and GB300 jobs from srt-slurm v2.59.0 (schema v3, `cpu_side.py:9-11`), but only 14 power-valid points publish it, and 2 of those are on partial modules. That leaves 12 usable points, all AgentX.
- "The model uses only the Grace socket reading": true when the socket is measured. The board also assumes no board-level regulation loss (`bianca.py:44`), and that assumption, not the use of the socket reading, is where the 39 W goes missing.
- "Checks the model's estimate for the compute tray": the module is one board, not the tray. The check covers the two boards, 80% to 92% of the modelled tray, and nothing outside them.

### Caveats

- Latest snapshot only, power-valid points only. The 12 points come from 5 workflow runs; GB200 has 2.
- The NVIDIA note says firmware has moved rail power from the module remainder into the Grace socket meter. Another firmware would shift power between the socket term and the remainder, not change the module total or the model's total gap.
- The srt-slurm probe read `nvidia-smi power.draw.average`; PowerX reads DCGM field 155. We assume the two report the same NVML value; the published remainders falling in the probe's band supports this.
- The workload state affects only the model's NIC states and its own Grace estimate; the remainder uses measured values only.

## A7. P90 to mean ratio of GPU power by vendor

**Answer: the lead reproduces, but load explains most of it, and these data cannot show whether the sensors differ.** In the backfill file the median P90 ÷ mean is 1.123 on MI355X (10 points) against 1.075 on B200/B300 (12 points) (Measured). With precision and MTP matched on the current snapshot the gap remains: FP8 without speculative decoding, concurrency 4 to 64, gives MI355X 1.144 against B200 1.071 and B300 1.087 (5 points each, Measured). MI355X runs those points at 50% of TDP against 73% and 59%, though, and the ratio falls with load on every chip. In fixed-sequence pairs with matched configuration and load, the AMD side is still higher below 80% of TDP (by 0.056; NVIDIA higher in 1 of 10 pairs) and level above it (0.000; 5 of 10) (Measured). AgentX pairs at matched load show no vendor gap (−0.010; NVIDIA higher in 63 of 138, Measured). Neither result can tell an instantaneous sensor from an averaged one; the fast-sampling test that can is deferred to the design doc.

Data:

- Backfill: InferenceX-app `docs/data/power-p90-backfill.json` at `503d7ba52320`, the commit that last changed it (identical at app main `289e8009e31d`). It holds 79 records retrieved on 2026-09-10 from runs of 2026-08-31 to 2026-09-10, computed by the method `time_weighted_synchronized_total_piecewise_linear`. None of its 79 row ids is in the current power-valid snapshot (Measured); newer runs of the same configurations are (Inference from the matched table below).
- API: the A6 snapshot (2026-12-10, 03:22 to 03:23 UTC). Of 1,871 power-valid rows, 1,780 carry both `p90_power_w` and `avg_power_w`.

### What the two statistics are

- `p90_power_w` is the time-weighted 90th percentile of the summed GPU power of the whole fleet, linear between the 1 Hz samples, divided by the GPU count (`inferencex-e2e/infx/results/power/common.py:105-118`, `multinode.py:1287-1298`). `avg_power_w` is window energy ÷ duration ÷ GPU count. The ratio is therefore that of the fleet sum: GPUs out of phase with each other lower it.
- NVIDIA readings are DCGM field 155 at a 1,000 ms collect interval (`inferencex-e2e/configs/srt-recipes/telemetry-dcgm.yaml:12`, `configs/runners.yaml:372`). That field reads `nvmlDeviceGetPowerUsage`, which NVML documents as a 1 s average on Ampere and newer except GA100, and as an instantaneous value on GA100 (A100) and older.
- AMD readings are the device-metrics-exporter field `GPU_POWER_USAGE` at a 1 s fast period (`amd-power.json:6`, `9`). The exporter maps it to `current_socket_power` on MI300-series GPUs and `average_socket_power` on MI200-series (`internal/metricsmap.md` in ROCm/device-metrics-exporter at main `195346f9`, not checked at the pinned image). No source read here documents the firmware filtering behind `current_socket_power`.

### Reproduction of the lead

Backfill, Qwen3.5 8k/1k SGLang on 4 GPUs, concurrency 4 to 64 (Measured; values in concurrency order where a group has five):

| Side | Chip, precision, spec | Points | P90 ÷ mean | Median |
|---|---|---:|---|---:|
| B200/B300 | b200 FP8 none | 5 | 1.084, 1.123, 1.086, 1.075, 1.041 | 1.084 |
| B200/B300 | b300 FP4 MTP | 5 | 1.057, 1.089, 1.087, 1.071, 1.071 | 1.071 |
| B200/B300 | b200 FP4 none | 1 | 1.074 | 1.074 |
| B200/B300 | b200 FP4 MTP | 1 | 1.021 | 1.021 |
| B200/B300 | all | 12 | | 1.075 |
| MI355X | mi355x FP8 none | 5 | 1.194, 1.129, 1.129, 1.145, 1.094 | 1.129 |
| MI355X | mi355x FP8 MTP | 5 | 1.117, 1.134, 1.092, 1.095, 1.055 | 1.095 |
| MI355X | all | 10 | | 1.123 |

Both of the lead's medians reproduce (1.0746 and 1.1228). The backfill also holds one exactly matched set, B200 FP8 against MI355X FP8 without speculative decoding, and MI355X is higher at each of its five concurrencies.

### The lead's setup on the current snapshot

Qwen3.5 8k/1k SGLang FP8 on 4 GPUs (Measured; % TDP uses the registry TDP, Assumed):

| Spec | Conc | b200 P90 ÷ mean | b200 % TDP | b300 P90 ÷ mean | b300 % TDP | mi355x P90 ÷ mean | mi355x % TDP | mi355x window s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 4 | 1.071 | 54 | 1.083 | 46 | 1.157 | 38 | 86 |
| none | 8 | 1.124 | 63 | 1.120 | 55 | 1.144 | 44 | 99 |
| none | 16 | 1.094 | 73 | 1.129 | 59 | 1.175 | 50 | 134 |
| none | 32 | 1.070 | 84 | 1.087 | 72 | 1.132 | 57 | 184 |
| none | 64 | 1.040 | 91 | 1.063 | 81 | 1.082 | 62 | 276 |
| none | 128 | 1.020 | 95 | 1.038 | 84 | 1.059 | 64 | 449 |
| none | 256 | 1.009 | 95 | 1.022 | 86 | 1.023 | 66 | 724 |
| MTP | 4 | 1.057 | 65 | 1.060 | 56 | 1.116 | 44 | 51 |
| MTP | 8 | 1.051 | 72 | 1.067 | 65 | 1.107 | 50 | 67 |
| MTP | 16 | 1.051 | 83 | 1.057 | 73 | 1.104 | 57 | 95 |
| MTP | 32 | 1.040 | 90 | 1.053 | 76 | 1.081 | 61 | 141 |
| MTP | 64 | 1.032 | 90 | 1.029 | 85 | 1.059 | 63 | 222 |
| MTP | 128 | 1.009 | 97 | 1.018 | 85 | 1.018 | 67 | 369 |
| MTP | 256 | 1.010 | 97 | 1.012 | 91 | 1.029 | 69 | 639 |

Medians over concurrency 4 to 64, 5 points each: without speculative decoding B200 1.071, B300 1.087, MI355X 1.144; with MTP B200 1.051, B300 1.057, MI355X 1.104 (Measured; [`data/a7_lead_matched.csv`](data/a7_lead_matched.csv)). B200 also has concurrency 2 and 320 to 640 without speculative decoding, which the script prints. At concurrency 4 to 256, B200 and B300 windows are 34 to 532 s.

MI355X is higher at every concurrency up to 64, and it also runs at the lowest share of TDP at every concurrency. At similar load the gap narrows but stays: B300 at concurrency 4 (46% of TDP) reads 1.083 against MI355X at concurrency 8 (44%) 1.144, and with MTP B300 at concurrency 4 (56%) reads 1.060 against MI355X at concurrency 16 (57%) 1.104 (Measured; different concurrencies, so not a matched pair).

### Every published point, by chip

P90 ÷ mean and mean power as % of TDP, P10 / P50 / P90 over points (Measured; TDP Assumed):

| Scenario | Chip | Points | Configs | P90 ÷ mean | Mean % TDP |
|---|---|---:|---:|---|---|
| fixed-seq | h100 | 13 | 3 | 1.036 / 1.062 / 1.092 | 42 / 59 / 71 |
| fixed-seq | h200 | 22 | 6 | 1.021 / 1.060 / 1.109 | 64 / 82 / 93 |
| fixed-seq | b200 | 43 | 10 | 1.011 / 1.040 / 1.083 | 47 / 87 / 97 |
| fixed-seq | b300 | 26 | 4 | 1.020 / 1.059 / 1.091 | 56 / 76 / 88 |
| fixed-seq | gb200 | 21 | 9 | 1.054 / 1.084 / 1.202 | 28 / 53 / 64 |
| fixed-seq | gb300 | 19 | 6 | 1.053 / 1.115 / 1.237 | 23 / 37 / 59 |
| fixed-seq | mi300x | 5 | 1 | 1.009 / 1.046 / 1.145 | 78 / 95 / 99 |
| fixed-seq | mi325x | 15 | 3 | 1.029 / 1.124 / 1.290 | 54 / 75 / 96 |
| fixed-seq | mi355x | 85 | 16 | 1.035 / 1.099 / 1.179 | 41 / 55 / 66 |
| AgentX | a100 | 7 | 1 | 1.085 / 1.216 / 1.377 | 47 / 63 / 84 |
| AgentX | h100 | 47 | 10 | 1.053 / 1.278 / 1.546 | 29 / 43 / 71 |
| AgentX | h200 | 102 | 16 | 1.082 / 1.293 / 1.533 | 32 / 50 / 84 |
| AgentX | b200 | 247 | 53 | 1.085 / 1.186 / 1.362 | 38 / 63 / 80 |
| AgentX | b300 | 263 | 71 | 1.067 / 1.163 / 1.380 | 35 / 65 / 84 |
| AgentX | gb200 | 156 | 59 | 1.066 / 1.216 / 1.501 | 28 / 51 / 71 |
| AgentX | gb300 | 244 | 111 | 1.057 / 1.160 / 1.515 | 25 / 50 / 71 |
| AgentX | vr200 | 40 | 27 | 1.049 / 1.128 / 1.327 | 36 / 74 / 100 |
| AgentX | mi300x | 37 | 8 | 1.029 / 1.149 / 1.393 | 54 / 84 / 97 |
| AgentX | mi325x | 74 | 12 | 1.057 / 1.203 / 1.469 | 43 / 66 / 88 |
| AgentX | mi355x | 314 | 75 | 1.073 / 1.197 / 1.547 | 31 / 51 / 66 |

Median P90 ÷ mean by mean % TDP and vendor (Measured):

| Scenario | Mean % TDP | NVIDIA points | NVIDIA median | AMD points | AMD median |
|---|---|---:|---:|---:|---:|
| fixed-seq | 0-40 | 19 | 1.108 | 9 | 1.148 |
| fixed-seq | 40-60 | 35 | 1.084 | 53 | 1.116 |
| fixed-seq | 60-80 | 40 | 1.066 | 32 | 1.076 |
| fixed-seq | 80+ | 50 | 1.029 | 11 | 1.046 |
| AgentX | 0-40 | 272 | 1.396 | 90 | 1.429 |
| AgentX | 40-60 | 340 | 1.217 | 189 | 1.198 |
| AgentX | 60-80 | 377 | 1.128 | 100 | 1.119 |
| AgentX | 80+ | 117 | 1.080 | 46 | 1.082 |

![P90 ÷ mean against mean GPU power as a share of TDP, by vendor](plots/a7_p90_ratio_by_load.png)

### Matched configurations

A pair is two chips that ran the same configuration (model, scenario, ISL and OSL, engine, precision, speculative method, disaggregation, KV offload, and TP, EP, DP attention and worker count per role, hence the same GPU count) at the same concurrency. When a chip has several points in one cell, the pair uses their median. In "NVIDIA (a) vs AMD (b)" rows, a is the NVIDIA chip. Selected rows (Measured; % TDP Assumed); every comparison with at least 3 pairs is in [`data/a7_matched_pairs.csv`](data/a7_matched_pairs.csv):

| Comparison | Pairs | Configs | Median a | Median b | Median a − b | a higher | Median % TDP a | Median % TDP b |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| fixed-seq, NVIDIA vs AMD, all | 65 | 7 | 1.051 | 1.094 | −0.040 | 8 of 65 | 83 | 60 |
| fixed-seq, NVIDIA vs AMD, % TDP within 10 points | 20 | 5 | 1.063 | 1.087 | −0.026 | 6 of 20 | 77 | 80 |
| of which pair mean below 80% TDP | 10 | 5 | 1.093 | 1.154 | −0.056 | 1 of 10 | 55 | 51 |
| of which pair mean 80% TDP or above | 10 | 2 | 1.038 | 1.040 | 0.000 | 5 of 10 | 92 | 95 |
| fixed-seq, b200 vs mi355x | 20 | 4 | 1.036 | 1.081 | −0.042 | 0 of 20 | 85 | 58 |
| fixed-seq, b300 vs mi355x | 17 | 3 | 1.060 | 1.081 | −0.028 | 3 of 17 | 72 | 57 |
| fixed-seq, h200 vs mi325x | 10 | 2 | 1.051 | 1.074 | −0.016 | 2 of 10 | 87 | 91 |
| fixed-seq, h200 vs mi300x | 5 | 1 | 1.063 | 1.046 | 0.017 | 3 of 5 | 85 | 95 |
| fixed-seq, mi300x vs mi355x | 5 | 1 | 1.046 | 1.183 | −0.075 | 0 of 5 | 95 | 54 |
| fixed-seq, b200 vs b300 | 18 | 4 | 1.039 | 1.058 | −0.013 | 2 of 18 | 87 | 77 |
| AgentX, NVIDIA vs AMD, all | 275 | 33 | 1.292 | 1.265 | 0.019 | 156 of 275 | 45 | 51 |
| AgentX, NVIDIA vs AMD, % TDP within 10 points | 138 | 27 | 1.347 | 1.314 | −0.010 | 63 of 138 | 42 | 41 |
| AgentX, b200 vs mi355x | 53 | 18 | 1.273 | 1.238 | 0.015 | 34 of 53 | 59 | 46 |
| AgentX, b300 vs mi355x | 62 | 21 | 1.258 | 1.247 | −0.013 | 29 of 62 | 51 | 46 |
| AgentX, h200 vs mi300x | 17 | 3 | 1.380 | 1.217 | 0.165 | 17 of 17 | 42 | 77 |
| AgentX, a100 vs h100 | 7 | 1 | 1.216 | 1.311 | −0.096 | 0 of 7 | 63 | 40 |
| AgentX, a100 vs h200 | 5 | 1 | 1.334 | 1.533 | −0.199 | 0 of 5 | 52 | 32 |

What the pairs show (Inference):

- Load is the largest single factor. The ratio falls with mean % TDP for both vendors in both scenarios. In fixed-seq the lower-load side of a cross-vendor pair has the higher ratio in 51 of 65 pairs, whichever vendor it is: MI355X against B200 (B200 higher in 0 of 20) but H200 against MI300X (H200 higher in 3 of 5). In AgentX it does so in only 151 of 275 pairs, so other differences between the chips weigh as much there, yet H200 against MI300X, at 42% against 77% of TDP, is higher in 17 of 17 (Measured counts; the column "lower-load side higher" in the CSV).
- In fixed-seq, a gap toward AMD survives matched load below 80% of TDP (−0.056, 1 of 10, from 5 configurations); at 80% and above the two sides are level (0.000, 5 of 10). Concurrency levels of one configuration are not independent, and no fixed-sequence point has a repeat in the snapshot, so its run-to-run spread is unknown. On AgentX, the 24 cells that do repeat differ by 0.029 (median of max − min; P90 0.223). The gap is suggestive, not established.
- The same-size gap appears inside AMD, where the sensor path is the same: MI300X against MI355X in fixed-seq differs by −0.075 (0 of 5), at 95% against 54% of TDP.
- A100, the one chip whose NVIDIA reading is documented as instantaneous, has a lower ratio than H100 and H200 on its one AgentX configuration (DeepSeek-V4-Flash, vLLM, FP4, MTP, 8 GPUs), while running at higher load. An instantaneous reading does not show up as a higher ratio here, but load confounds this comparison too.
- AgentX shows no vendor gap at matched load (−0.010, 63 of 138).

### Confounds

- Sensor definition: NVIDIA reports a 1 s average (A100 an instantaneous value). AMD MI300-series reports `current_socket_power`, whose filtering no source read here documents. Neither was checked at the pinned driver, firmware or exporter image.
- Load: mean % TDP differs between the sides of most pairs, and the ratio falls with it. Power capping near TDP compresses the upper tail. TDP is the registry value, so the % TDP scale is Assumed.
- Workload and chip speed: a faster chip finishes the same work in a shorter window with a different mix of prefill and decode phases. MI355X windows are about 1.5 times as long as B200's in the lead's setup (86 s against 58 s at concurrency 4 without speculative decoding).
- Fleet sum: P90 is taken over the sum of all GPUs, so GPU count and how in-phase the GPUs run change it. Pairs keep the GPU count equal.
- Precision and speculative decoding change the power shape; the backfill's two sides mix them.
- Short windows: fixed-sequence windows run from 25 s (median 148 s), so a P90 can rest on as few as 25 one-second samples.
- Software and date: engine images, versions and run dates differ between chips even within a pair. The API row records the exporter image digest but not the sensor field, driver or firmware version.
- Vendor power management (clock and power-cap control loops) runs on different time constants, which changes sub-second swings independently of the sensor.

**What these data cannot do.** Every point is a 1 Hz series, and a P90 taken from it mixes the sensor's own averaging with load, phase structure and sampling. These data cannot tell an instantaneous sensor from an averaged one. The fast-sampling test that can is deferred to the design doc.

### Where the question as posed did not hold

- "Precision and MTP differ between the two sides": true of the backfill selection as a whole, but the backfill also holds an exactly matched B200 against MI355X FP8 set without speculative decoding (MI355X higher at all five concurrencies). The current snapshot has FP8 points with and without MTP on all three chips.
- The backfill points are no longer published: none of the 79 row ids is in the current snapshot. The current snapshot gives the same direction with precision and MTP matched.
- The 1.075 side pools two chips and two precisions: B300 FP4 with MTP (1.071) and B200 FP8 without speculative decoding (1.084) make up 10 of its 12 points.

### Caveats

- Latest snapshot only, power-valid points only. Fixed-sequence points have no repeats, so their run-to-run spread is unknown.
- A matched pair matches the recorded configuration fields and the concurrency, not the image, the engine version or the run date.
- The "within 10 points of TDP" and "80% of TDP" cut-offs are descriptive choices made for this report.
- Three AgentX H200 points have P90 below the mean (Measured). That happens when brief spikes in under a tenth of the window lift the mean above the 90th percentile.

## Reproduce

From this directory:

```bash
uv run a1_token_proxy.py
uv run a2_cached_tokens.py
uv run a3_grace_linearity.py
uv run a4_token_totals.py
uv run a5_idle_floor.py
uv run a6_module_power.py
uv run a7_p90_ratio.py
uv run --with pytest --with numpy pytest
```

Each script declares its dependencies inline (numpy and matplotlib; `a6_module_power.py` also pydantic, for the repository's `power_model` package, which it imports from `../../power_model/src`), prints the tables its section is built from and writes its plots to `plots/`. `a7_p90_ratio.py` also fetches the backfill file once from GitHub into the same cache. Summary tables go to `data/`; per-row listings go to `data/rows/`, which is not committed. `common.py` fetches each API URL once, at most one request per second, and keeps the response in `.cache/`; set `POWERX_ANALYSIS_CACHE` to use another directory. A cold run of `a5_idle_floor.py` makes about 1,900 requests and takes an estimated 35 to 45 minutes.

Production data is live; the numbers here come from snapshots taken between 22:57 and 23:51 UTC on 2026-12-09 and at 03:22 to 03:23 UTC on 2026-12-10 (each section states its own), and a re-run fetches current rows, so third decimals can move.
