# Agent Operations Reference

Read only the section relevant to the current task.

## Translation terminology

Write natural technical Chinese used by ML infrastructure engineers. Preserve model names, hardware SKUs, framework names, flags, CLI identifiers, and environment variables. Clarify acronyms in English on first use where useful.

| English | Chinese |
|---|---|
| benchmark | 基准测试 |
| image (Docker) | 镜像 |
| config / configuration | 配置 |
| single-node / multi-node | 单节点 / 多节点 |
| speculative decoding | 投机解码 |
| inference | 推理 |
| throughput | 吞吐量 |
| latency | 延迟 |
| prefill / decode | 预填充 / 解码 |
| disaggregated (serving) | 分离式（推理） |
| expert parallelism | 专家并行 |
| sweep | 扫描 |
| launcher | 启动器 |
| artifact | 产物 |
| evaluation / eval | 评估 |

## Sweep labels and reuse

Primary labels, modifiers, canary, fail-fast, and the fork dispatch path are documented in [PR sweep labels](workflows/README.md#pr-sweep-labels). Apply exactly one primary label, normally `full-sweep-fail-fast`.

Sweeps do not trigger while a PR has merge conflicts. For `inferencex-e2e/perf-changelog.yaml` conflicts, run `python3 -m infx.workflows.prepare_perf_changelog_merge resolve-conflict --pr-number <PR>` from `inferencex-e2e/` while the conflict stages are present, as in [changelog conflict recovery](workflows/README.md#changelog-conflict-recovery). It keeps main's bytes and re-appends only the PR's entry. Never hand-merge, 3-way merge, or reformat the changelog.

Pushes to `main` never run a sweep: `.github/workflows/run-sweep.yml` is PR-only. A push that changes `inferencex-e2e/perf-changelog.yaml` runs `.github/workflows/merge-ingest.yml` (Merge Ingest), which ingests the PR sweep pinned in the squash commit and fails without a valid pin, benchmarking nothing. The full rule is in [CONTRIBUTING](../CONTRIBUTING.md#reusing-your-prs-green-sweep-at-merge-with-use). `[skip-sweep]` only skips PR benchmark setup; Merge Ingest ignores it.

Retirement-only pushes are a no-results exception: every newly appended entry must have `retired: true`, and the planner must verify its keys existed in the push's base revision and are absent from the head. Merge Ingest uploads the changelog metadata and skips reuse lookup and database dispatch. Merge these PRs directly after review and required checks, without `/use`; empty or mixed changelogs still use the normal reuse gate.

Reuse is rejected while the PR currently carries `evals-only` or `agentx-fast`; this is checked when `/use` is acknowledged and at merge (and by `merge_with_reuse`). On a push these labels skip the reuse gate, so a primary label starts a fresh sweep. Source-run label history is not inspected, so pin only runs produced without those labels. Staging (`/stage-results`, also triggered by `/use <run_id>`) requires a source run created while a primary label was applied, or, when the PR has no primary label, the run pinned by an accepted reuse request; removing a label after the sweep does not block staging, and a rejected request gets a PR comment naming the reason. See `.github/workflows/README.md` and `uv run --project inferencex-e2e --extra workflows python -m infx.workflows.merge_with_reuse` for eligibility and merge behavior.

## Workflow dispatch and monitoring

One-offs dispatch `.github/workflows/e2e-tests.yml`. `.github/workflows/run-sweep.yml` is PR-triggered and `.github/workflows/merge-ingest.yml` is push-triggered; neither is dispatchable.

```bash
gh api -X POST \
  /repos/SemiAnalysisAI/InferenceX/actions/workflows/e2e-tests.yml/dispatches \
  -f ref='main' \
  -f 'inputs[ref]=my-feature-branch' \
  -f 'inputs[test-name]=DSR1 fp8 H200 sglang smoke' \
  -f 'inputs[generate-cli-command]=full-sweep --config-files configs/nvidia-master.yaml --model-prefix dsr1 --framework sglang --runner-type h200 --min-conc 4 --max-conc 4 --seq-lens 8k1k' \
  -f 'inputs[duration-override]='
```

The top-level `ref` selects the workflow definition and is normally `main`. `inputs[ref]` selects the repository revision under test. Direct config dispatches set `inputs[generate-cli-command]` with paths relative to the selected checkout's `inferencex-e2e/` directory. Trusted changelog-driven dispatches instead set both `inputs[changelog-base-ref]` and `inputs[changelog-head-ref]`. `duration-override` replaces per-config seconds, and `require-power` makes invalid power telemetry fatal for multi-node jobs and native single-node throughput and AgentX jobs; single-node matrix rows cannot set it.

For AgentX preflight, add `-F 'inputs[agentx-fast]=true'`. Official runs use 10 warmup requests per lane and a one-hour profile. Add `-F 'inputs[background]=true'` for work that can wait: its jobs queue behind all other work, may be preempted and rerun, and fail fast.

```bash
RUN_ID=$(gh run list --repo SemiAnalysisAI/InferenceX --workflow e2e-tests.yml \
  --event workflow_dispatch --limit 1 --json databaseId --jq '.[0].databaseId')
gh run watch "$RUN_ID" --repo SemiAnalysisAI/InferenceX --exit-status
gh run view "$RUN_ID" --repo SemiAnalysisAI/InferenceX --log-failed
gh run cancel "$RUN_ID" --repo SemiAnalysisAI/InferenceX
```

The dispatch POST returns no body or run ID.

## Evaluation selection

Eval selection, the `--no-evals` / `--evals-only` / `--all-evals` flags, and changelog eval fields are owned by `inferencex-e2e/infx/evals/EVALS.md`.

## Power telemetry

### Which jobs collect power

- Multi-node: every point on a cluster with a GPU exporter measures GPU power, plus CPU power if the cluster declares a CPU exporter, whether or not its row sets `power: true`. A row with `power: true` enables official energy collection through the shared telemetry fragment.
  - GPU exporter: the shared DCGM telemetry block if the cluster sets `power-exporter-port`, otherwise the cluster's `default_gpu_exporter`.
- Native single-node (fixed-sequence and AgentX): the bound recipe turns telemetry on. Exporter image, labels and metrics come from the cluster's `default_gpu_exporter` in `inferencex-e2e/configs/runners.yaml`: DCGM on NVIDIA, the `kind: custom` AMD device-metrics-exporter on AMD. Single-node rows have no `power` field because their native points always measure GPU power.
- Eval-only jobs: no collection.

### When a power failure fails the job

`REQUIRE_POWER=1` comes from a row's `require-power` field or the workflow's `require-power` input. "Power is required" below means `REQUIRE_POWER=1`, or `power: true` on a multi-node AgentX point, whose AgentX power the launcher always collects.

| Case | Result |
| --- | --- |
| Default | Invalid GPU power records `power_valid: 0` without energy keys, an invalid CPU leg records `cpu_power_valid: 0`, and the result is kept. A job that measured power but left no power package uploads its rows, then fails at the `Fail on a missing power package` step. |
| `REQUIRE_POWER=1`, any lane | srt-slurm's `telemetry.required` is set, so telemetry that cannot produce publishable artifacts fails the job; invalid GPU power fails the job. A point that cannot measure power (`no_gpu_exporter`, `dedicated_discovery`) fails at launch. |
| `power: true`, multi-node | srt-slurm's `telemetry.required` is set; on an AgentX point the launcher collects, invalid AgentX power also fails the point. |
| `cpu-power: true` and power required | An invalid CPU leg fails the job, and missing CPU artifacts count as `cpu_artifacts_missing`. Without `cpu-power` the CPU leg never changes the exit code. |
| AgentX window mis-wired, for example a result directory outside srt-slurm's log directory | The point fails before the replay on every row, and the cause is logged. |
| AgentX window I/O error on open | With `REQUIRE_POWER=1` the client stops before the replay. Otherwise the replay runs and the missing window is judged as invalid AgentX power. |

- Fixed-sequence agg rows and AgentX rows without power name why in `power_missing`: the launcher's skip reason (`dedicated_discovery`, `no_gpu_exporter`), else `power_artifacts_missing` or `manifest_missing`. Fixed-sequence points also list it in the job summary. Only the Default row's no-package case fails the job.
- The same rows record `REQUIRE_POWER` as the boolean `require_power`. Rows written before these keys existed carry neither.

### GPU keys

- `power_valid`, `avg_power_w`, `avg_total_gpu_power_w`, `total_gpu_energy_j`, and joules per query, input token, output token and total token (`joules_per_*`). They appear on multi-node srt-slurm results and on single-node fixed-sequence and AgentX results that keep a native telemetry package.
- Disaggregated multi-node results add `prefill_gpu_energy_j`, `decode_gpu_energy_j`, `prefill_avg_power_w`, `decode_avg_power_w`, `prefill_joules_per_input_token` and `decode_joules_per_output_token`.
  - Role energy covers the whole formal benchmark window, not kernel-level phases.
  - Role watts = role energy ÷ window duration ÷ role GPU count.
- Points whose completed-request token lists reproduce the result's counts add `active_token_joules_per_query_p50`, `active_token_joules_per_query_p90`, `active_token_request_count` and `active_token_weight_source`: the median and P90 of each request's share of `total_gpu_energy_j`, split by uncached prompt plus output tokens, whose mean is the J per query.
  - `active_token_weight_source` is `per_request` (each request's cached count, aggregated runs only), `uniform_share` (the trusted engine cache share for every request) or `total_tokens` (cache ignored, as on fixed-sequence and disaggregated rows).
  - The four keys are omitted, never published as invalid, when the counts cannot be split; they do not change `power_valid`.
- Topology: the manifest's `expected_devices` placement is the deployment's topology.
  - GPU power publishes only when the result row's GPU counts match the placement role for role; a count mismatch withholds as `topology_row_mismatch`.
  - Power is also withheld as `het_group_invalid` when roles share or straddle het groups, as `package_recompute_invalid` when a planned GPU was never sampled or carries two roles, and as `zero_power_reading` when a planned GPU reads 0 W past the sample-gap limit.
  - A fixed-sequence multi-node row takes `num_prefill_gpu`, `num_decode_gpu`, `num_aggregate_gpu` and its per-GPU throughput denominators from the placement when `planned_role_gpus` finds the package is the row's own: pinned producer (`POWER_PRODUCER_SHA`), a parseable manifest, clean device and sample checks, and a result that binds to one of the package's completed windows by concurrency and content. The placement must also plan exactly the row's declared roles.
  - Otherwise the declared `PREFILL_GPUS`, `DECODE_GPUS` and `AGGREGATE_GPUS` stand; the multi-node `--all` path parses them from each result filename.
  - A point whose samples break inside its window still binds, so it keeps its deployment's counts.
  - A point without a completed window of its own keeps its declared counts: srt-slurm leaves a window `failed`, `interrupted` or `running` only when the benchmark produced no publishable result, and a malformed or duplicated window cannot bind.
  - When placement counts replace different declared counts, the sidecar and `power_audit` add `warnings: ["topology_env_mismatch_warning"]` and `warning_details`; that alone does not withhold power.
  - AgentX, video and single-node rows keep their own counts.
- A valid GPU leg also publishes `workers[]`: one entry per worker per host, with `role`, the manifest's `worker_idx`, `hosts` (that one host), `num_gpus` and `avg_power_w`.
  - A worker spanning trays repeats its index once per host, so it can be modeled per tray.
  - `workers[]` is omitted when a GPU belongs to two workers.

### Schema version

- Every power result, valid or invalid, carries `power_metric_schema_version`.
- Version 2: each unprefixed `joules_per_*` field is whole-deployment GPU-board energy over the named denominator. Role-scoped energy uses only the `prefill_*` / `decode_*` keys.
- Rows without the field predate version 2. Their unprefixed joules are not comparable across topologies.

### CPU power

Binding:

- Multi-node: every point on a cluster that declares a CPU exporter binds the CPU leg. `cpu-power: true`, which requires `power: true` on the entry, makes the leg expected.
- Native single-node: every point on a cluster that declares a CPU exporter binds the leg; eval-only and acceptance-gate jobs bind none. A fixed-sequence row sets `cpu-power: true` to make the leg expected; on a cluster without a CPU exporter that row fails before binding.
- The binder merges `telemetry.cpu_power_exporter` into the bound recipe from the cluster's `srt-slurm.cpu-power-exporter` record in `inferencex-e2e/configs/runners.yaml`, the same way it merges the GPU telemetry block. Recipe fragments and `additional-settings` never carry it.
- ACPI clusters: `gb200-nv`, `gb300-nv`. RAPL clusters: `mi300x-amd`, `mi325x-amd`, `mi355x-amds`.
- `make setup` pins the exporter release from `CPU_POWER_EXPORTER_RELEASE` in `infx/launch/drivers/srt/checkout.py` for jobs that bind it.
- The workflow exports `CPU_POWER=1` once, for both the launcher and the result processor.

NVIDIA Grace (ACPI):

- Samples: `power/cpu/samples.csv` in srt-slurm's wide format, one row per scrape, host and Grace socket (two sockets per worker host in the manifest topology).
- Headline keys `cpu_power_valid`, `avg_cpu_socket_power_w`, `avg_total_cpu_power_w` and `total_cpu_energy_j` come from `CPU<n>:cpuSidePowerUsageW`, which is the ACPI `Grace Power Socket N` meter.
- Rail keys, each pair published only when every socket reports that rail without gaps:
  - `avg_total_cpu_rail_power_w` / `total_cpu_rail_energy_j`: ACPI `CPU Power Socket N`, cores only.
  - `avg_total_cpu_sysio_power_w` / `total_cpu_sysio_energy_j`: ACPI `SysIO Power Socket N`.
- The meters nest ([NVIDIA Grace power guide](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/power-thermals.html)). `Grace Power Socket N`, and so the headline keys, is the whole socket: CPU rail, SysIO rail, LPDDR5X and regulator loss. The rails are a breakdown inside it, so never add them to or subtract them from the headline total. A GB300 socket reads about 97 W while its rails sum to about 55 W.
- The DRAM rail is blank on the CI NVL72 firmware.
- Module power: srt-slurm v2.59.0+ writes NVML superchip module power as `module_w` (CPU samples schema v3) when its exporter can load NVML (the aarch64 glibc build, srt-slurm #609). The aggregate then publishes `avg_total_module_power_w` / `total_module_energy_j` under the same every-socket, gap-free rule. The module includes both GPUs, so never add it to the CPU or GPU totals.
- Vera Rubin has no module meter ([NVIDIA/DCGM#340](https://github.com/NVIDIA/DCGM/issues/340)). On a `vr200` run whose every host has all 4 GPUs sampled, the aggregate publishes `avg_total_vera_plus_gpu_power_w` / `total_vera_plus_gpu_energy_j`: both Vera `Total Input Power` sockets plus those GPUs, NVIDIA's per-socket stand-in summed per host. A host the run only partly uses gets no value.

AMD EPYC (RAPL):

- Reads each package as `CPU<n>:packagePowerUsageW` and publishes the three headline CPU keys with `sensor_kind: rapl_package` and no rail keys.
- RAPL `energy_uj` counters are root-only, so a job that binds a RAPL exporter adds a host-setup command that gives the job user each top-level counter and a teardown that returns them to root.
- A failed grant only warns; the CPU verdict below then judges the leg.
- A cancelled job skips teardown, and a failed restore shows up only in the job's `logs/host_teardown_<node>.out`.

Integration and audit:

- Every CPU series is integrated over the bound formal GPU window with the GPU leg's trapezoid, boundary interpolation and sample-gap limit (`max_sample_gap_seconds` in `inferencex-e2e/infx/results/power/thresholds.json`).
- The sidecar's `cpu` block, mirrored as `power_audit.cpu`, records `sensor_kind` (`grace_socket` or `rapl_package`), `source`, socket and row counts, and reason codes.

CPU verdict:

- Independent of `power_valid`. A failed leg records `cpu_power_valid: 0`, drops every CPU key and leaves every GPU field unchanged. When it fails the job is in the table above.
- Reason codes: `cpu_artifacts_missing`, `cpu_samples_missing`, `cpu_samples_header_mismatch`, `cpu_samples_malformed`, `cpu_socket_count_mismatch` (also when a host reports only the DCGM CPU rail), `cpu_sample_gap_exceeded`, `cpu_zero_power_reading` (a socket meter reading 0 W past the sample-gap limit), `cpu_window_not_bracketed`, `cpu_window_unavailable`, and the shared `non_finite_power_metric`.

### Idle window

- Off by default. A recipe turns it on with `benchmark.env.IDLE_WINDOW_SECONDS` (0, or 30 to 600); `60` is the intended setting. It runs only on points that measure power.
- The benchmark command holds the ready server idle for that many seconds before its first request, then writes `idle_window.json` beside the result:
  - Once per server start: a multi-node fixed-sequence job's concurrencies share one, and each AgentX concurrency has its own.
  - Never in `power/windows/`, where srt-slurm treats an unexpected file as an artifact error.
  - A failed write only warns, and the benchmark goes on without idle data.
- The validator averages the same GPU samples, and the CPU sub-package when present, over the window after a 15 s settle (Assumed). It publishes `idle_power_valid`, `idle_avg_power_w` (per GPU) and the other `idle_*` metrics; `power_audit` and the sidecar's `idle` block keep the window bounds, the settled span's sample count and reason codes.
- Gate (thresholds Assumed), by reason code:
  - `idle_package_invalid`: the package is not pinned, or its GPUs, topology or het groups differ from the plan.
  - `idle_window_malformed`: `idle_window.json` has the wrong schema or clock, or its times are invalid.
  - `idle_window_too_short`: under 15 s of settle plus 15 s held.
  - `idle_window_overlaps_benchmark`: the window ends after the first measurement window starts.
  - `idle_window_not_bracketed`, `idle_sample_gap_exceeded`, `idle_sample_loss_exceeded`: a planned GPU is not bracketed, has a gap over `max_sample_gap_seconds`, or has under 90% of its expected samples in the settled span.
  - `idle_gpu_util_missing`: under 90% of a GPU's settled samples carry utilization.
  - `idle_gpu_busy`: over 5% of a GPU's settled samples are above 5% utilization.
  - `idle_zero_power_reading`: a GPU reads 0 W past `max_sample_gap_seconds`; a 0 W reading counts as a lost sample.
  - `idle_not_settled`: the two halves of the settled span differ by more than 3%.
- Independent of `power_valid` and `cpu_power_valid`, and never changes the exit code. A failed gate records `idle_power_valid: 0` and drops every idle number; an error inside the idle validator does the same as `idle_internal_error`. Results carry no idle keys unless `idle_window.json` starts after the package's `started_at_unix`, so a file left by an earlier run, or one that cannot be read, changes nothing.

### Provenance, tests and artifacts

- The `inferencex-e2e/utils/srt-slurm` submodule pointer is the source of truth for every srt-slurm job, including TileRT.
- CI derives `POWER_PRODUCER_SHA` from the launcher stamp.
- The aggregate-power and AgentX power tests check telemetry and provenance. They do not prove that real hardware collects power.
- Eligible `dynamo-sglang` dcgm-power lanes are validated.
- Power audit artifacts are named `power_audit_<result>` and contain the `power_validation*.json` sidecars plus, for native telemetry jobs, `LOGS/power/` (`samples.csv` v3 with `temperature_c`, `manifest.json`, `windows/`). They are uploaded even when validation fails, and a failed upload is retried after 10 s and 30 s like `bmk_` results, so only a third failed attempt fails the job.

## Result artifacts and metrics

```bash
gh api /repos/SemiAnalysisAI/InferenceX/actions/runs/<RUN_ID>/artifacts --jq '.artifacts[].name'
gh run download <RUN_ID> --repo SemiAnalysisAI/InferenceX -p 'bmk_*' -D ./results
find ./results -type f -name '*.json' -exec jq -r \
  '[.hw, .infmax_model_prefix, .conc, .run_attempt, .benchmark_outcome.status] | @tsv' \
  {} + | column -t
```

Never dump raw result JSON. Use the ingested run for per-GPU throughput, latency percentiles and interactivity. The job artifact records measurements and physical placement. It is not a dashboard row. Check the exact job attempt and its validation outcome before interpreting absent points.

Artifacts:

- `benchmark-points-v1`: download once for a completed run. It contains the individual benchmark and eval directories, including eval samples. Use the individual artifacts below for live and older runs.
- `bmk_*`: one artifact per benchmark job, with one JSON file per point.
- `eval_*`: one artifact per eval job with `meta_env.json`, `results*.json` and diagnostic reports. Exclude `eval_server_logs_*` when reading scores.
- `run-stats`: `run_stats.json` v2 contains job conclusions by hardware across all attempts. Ingest computes the success counts. Older runs contain the counts directly.
- `power_audit_<result>`: canonical power validity verdict and reason codes.
