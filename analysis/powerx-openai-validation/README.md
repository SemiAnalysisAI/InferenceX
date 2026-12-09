# PowerX validation against OpenAI's "Inference Water and Energy Use"

OpenAI's paper (9 December 2026) uses active tokens, with cached input tokens weighted zero, as the proxy for GPU energy, and assumes non-GPU IT energy scales linearly with GPU energy. This report checks those choices against PowerX, the measured-power view of the InferenceX benchmark, and traces a mismatch in two published token-total fields. It is analysis only: nothing here changes a product or a published number. The data is the public API of the InferenceX dashboard (`https://inferencex.semianalysis.com`), plus stored GitHub Actions run artifacts where a section says so. Each section lists its exact routes.

The numbers come from snapshots of live production data taken on 2026-12-09 between 22:57 and about 23:20 UTC; see [Reproduce](#reproduce).

Every figure carries one of four labels:

- **Measured**: published by the API (power telemetry, client request records, engine counters) or read from a stored run artifact.
- **Modelled**: output of the open `power_model` package, or a coefficient of a regression fitted here.
- **Assumed**: an input nobody measured, such as the theoretical cache-hit rate applied as if achieved.
- **Inference**: our reasoning: a value that needs a step beyond the numbers shown, or a fit extrapolated beyond the data.

A1 and A3 label a regression statistic by its weakest input; A2 labels regression coefficients Modelled. Source paths are relative to the repository root (`../../` from this file). Line numbers are those of InferenceX `7ff0d93`; the cited files are identical at `bc097e9`, the commit this analysis was added on.

## Summary

| Item | Question | Answer |
| --- | --- | --- |
| [A1](#a1-token-proxy) | Do token counts explain GPU energy as well as OpenAI reports (R² 0.86)? | Only partly. With OpenAI's controls (model and GPU-count fixed effects, one token slope) active tokens give R² 0.80 on PowerX against their 0.86, but the controls alone give 0.74, so tokens explain about 22% of what the controls leave. Within one deployment the fit is good (median R² 0.91 over 173 groups), and the load-independent intercept is about half of peak GPU power. |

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

The scatter is the AgentX group with the median R² for (b) among groups of at least 8 points. The per-group fits (group = model · chip · engine · precision · scenario · topology · GPU count; R² of every variant, slope and intercept of (a) and (b)) are in [`data/a1_groups_power.csv`](data/a1_groups_power.csv) and [`data/a1_groups_energy.csv`](data/a1_groups_energy.csv); `a1_token_proxy.py` prints both 173-row tables.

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

## Reproduce

From this directory:

```bash
uv run a1_token_proxy.py
uv run --with pytest --with numpy pytest
```

Each script declares its dependencies inline (numpy and matplotlib), prints the tables its section is built from and writes its plots to `plots/`. Summary tables go to `data/`; per-row listings go to `data/rows/`, which is not committed. `common.py` fetches each API URL once, at most one request per second, and keeps the response in `.cache/`; set `POWERX_ANALYSIS_CACHE` to use another directory.

Production data is live; the numbers here come from snapshots taken between 22:57 and about 23:20 UTC on 2026-12-09 (each section states its own), and a re-run fetches current rows, so third decimals can move.
