# How a benchmark point runs

Each benchmark point runs as one GitHub Actions job on a runner that sits on a GPU
cluster. The workflow ([`benchmark-tmpl.yml`](../../.github/workflows/benchmark-tmpl.yml)
and its siblings) calls the launcher, [`infx/launch`](../infx/launch), which turns the
point's environment variables into one GPU job and leaves the results, logs and a
`job_event.json` record in the runner workspace. The launcher never uploads anything;
the workflow's later steps do.

## Overview

```mermaid
sequenceDiagram
    participant WF as GitHub workflow
    participant L as Launcher<br/>infx.launch
    participant C as GPU cluster<br/>Slurm today · k8s soon
    participant W as Runner workspace

    Note over WF,W: 1 · Before the run
    WF->>L: cleanup
    L->>C: cancel leftover jobs from this runner
    L-->>WF: done

    Note over WF,W: 2 · The run
    WF->>L: run (model, framework, concurrency as env vars)
    L->>L: read the request + cluster record,<br/>pick a launch path
    L->>L: prepare the job (recipe, image, config)
    L->>C: submit the job
    C-->>L: job id
    C->>W: job runs the server + benchmark,<br/>writes results + logs
    L->>C: wait for the job, read its final state
    C-->>L: succeeded or failed
    L->>W: copy results to the workspace root,<br/>write job_event.json
    L-->>WF: exit code

    Note over WF,W: 3 · After the run
    WF->>W: validate + process the result
    WF->>WF: upload artifacts
    WF->>L: cleanup
    L-->>WF: done
```

CI submits Slurm jobs as `inferencex-<runner>-<run ID>-<attempt>`. The physical
runner name still selects the cluster and appears in `job_event.json`. On failure
or cancellation, the launcher uses the returned Slurm job ID for cleanup. If a
signal interrupts a pending allocation before Slurm returns an ID, the launcher
uses the account and exact job name.

Before checkout, the workflow looks for interrupted attempts owned by this Unix
account on this runner. After the run, cleanup targets the current attempt. Both
also cover the account's bare and `inferencex-` prefixed runner names because the
measured checkout may use a different launcher revision. Each physical runner name
must identify one active worker per Unix account.

## Two ideas

- A **driver** decides what runs. The `srt` driver hands a recipe to srt-slurm's
  `srtctl`, which starts the inference server and runs the benchmark. The `script`
  driver runs one bash benchmark script in one container.
- A **backend** decides how jobs run on a cluster: it stages images, starts
  containers, follows logs and job state, and returns outputs. The cluster record's
  `scheduler:` field in [`configs/runners.yaml`](../configs/runners.yaml) selects it.
  Slurm is the only backend today.

## Choosing a launch path

`policy.launch_path()` checks these rules in order; the first match wins.
`drivers.ROUTES` maps each path to its driver.

| # | If the point… | Path | Driver |
|---|---|---|---|
| 1 | is a `video-generation` scenario | `srt-video` | srt |
| 2 | is multinode and on a `NATIVE_SRT_LANES` row | `srt-native` | srt |
| 2 | is any other multinode point | `srt-multi` | srt |
| 3 | is on a `BATCH_WRAPPED_LANES` row | `srt-batch` | srt |
| 4 | sets `BENCH_SCRIPT_OVERRIDE` | `script` | script |
| 5 | matches none of the above | `srt-single` | srt |

The srt paths require `scheduler: slurm` and fail before any work on another cluster.
The script path uses only the generic backend interface, so it runs on any scheduler.

## One point in detail

This follows the default path, `srt-single`. Solid arrows are calls and dashed arrows
are their returns.

```mermaid
sequenceDiagram
    participant WF as GitHub workflow<br/>benchmark-tmpl.yml
    participant L as Launcher<br/>python -m infx.launch
    participant D as srt driver<br/>drivers/srt
    participant B as SlurmBackend<br/>backends/slurm
    participant C as Slurm cluster<br/>GPU nodes
    participant W as Runner workspace<br/>shared storage

    Note over WF,W: 1 · Before the run
    WF->>WF: repair root-owned files, Slurm cleanup
    WF->>WF: check out result tooling, set up uv,<br/>prepare launcher + results Python
    WF->>L: infx.launch cleanup
    L->>B: SlurmBackend.cleanup(settings, runner)
    B->>C: scancel leftover jobs named after this runner
    B-->>L: done
    L-->>WF: exit 0

    Note over WF,W: 2 · The run (default path, srt-single)
    WF->>L: infx.launch run (MODEL, FRAMEWORK, CONC, … as env vars)
    L->>L: LaunchRequest.from_env(), resolve_cluster(RUNNER_NAME)
    L->>L: launch_path() returns srt-single,<br/>ROUTES checks the cluster's scheduler is slurm
    Note over B: k8s (soon): a K8sBackend plugs in here,<br/>for the script path first
    L->>D: run_single_node(Launch)

    D->>D: clone srt-slurm, install srtctl, bind SRT_RECIPE
    D->>B: stage_image(IMAGE)
    B-->>D: squash file or registry reference
    D->>D: write srtslurm.yaml, make setup
    D->>L: life.callback(finish_single_node)
    D->>C: srtctl apply submits the Slurm job
    C-->>D: job id + output dir (srtctl's JSON manifest)
    D->>B: attach(job id)
    B-->>D: SlurmJob
    C->>W: job starts the server, runs benchmark + evals,<br/>writes results + logs to the output dir
    D->>B: stream_logs(job)
    B->>W: follow the sweep log until the job finishes
    B-->>D: returns
    D->>B: state(job)
    B->>C: squeue, then accounting
    C-->>B: state, exit code, nodes, times
    B-->>D: JobStatus
    D->>W: check result JSON, eval exit code,<br/>AgentX power metrics
    D-->>L: exit code

    L->>D: Lifecycle exit runs finish_single_node
    D->>B: cancel(job)
    B->>C: scancel, only if still queued or running
    D->>W: copy result JSON, server logs,<br/>power + AgentX files to the workspace root
    D-->>L: done
    L->>W: write job_event.json
    L-->>WF: exit code

    Note over WF,W: 3 · After the run
    WF->>W: check RESULT_FILENAME.json exists
    WF->>W: validate agentic result, or<br/>fixed_sequence writes agg_*.json
    WF->>WF: upload artifacts: bmk_*, job_event_*,<br/>eval_*, server logs, power audit
    WF->>WF: verify eval scores
    WF->>L: infx.launch check-power
    L-->>WF: exit 1 if job_event.json names power_missing
    WF->>L: infx.launch cleanup (post-run)
    L-->>WF: exit 0
    Note over WF: collect-job-events.yml collects job events.<br/>Benchmark results stay in per-job bmk_* artifacts.
```

Results reach the workspace root in `finish_single_node`, the cleanup the driver
registers before it submits. `Lifecycle` runs registered cleanups in reverse order on
every exit path, including a signal, so a cancelled job still returns its logs.

The other paths keep phases 1 and 3 and change the middle of phase 2:

| Path | What differs |
|---|---|
| `script` | No srtctl. The driver calls `prepare_image` and `run_container`; the backend allocates a node, starts the container and registers the cancel itself. The script writes results straight into the mounted workspace. |
| `srt-multi`, `srt-native` | The job follows the cluster's lane in `lanes.SRT_LANES`. The exit cleanup is `submitted.cancel`, and `collect.collect()` follows the job and stages its logs. |
| `srt-batch` | The launcher submits a wrapper that reruns the same command inside the allocation with `INFX_BATCH_REENTRY=1`. The inner run follows the diagram and the outer one merges its `job_event.json`. |
| `srt-video` | Same shape as `srt-single` with a services-only recipe. The exit cleanup is `finish_video`. |

## Per-job benchmark artifacts

Each job uploads its own `bmk_*` or `eval_*` artifact for live previews.
The `bundle-points` job copies these files into `benchmark-points-v1` for
bulk download. Each directory retains the job artifact name, so two jobs
can use the same filenames. The bundle carries the raw measurements and
evaluation samples, not a second set of calculated scores. Retry packaging
if the bundle is missing or older than a point. Sweeps no longer create
`results_bmk/agg_bmk.json` or query the production database for a comparison.
Use the app to compare runs. A fixed-sequence `agg_<point>.json` is still a
single point, not a cross-job aggregate. With `fixed_throughput_version: 1`,
it records total and output token rates, physical GPU allocation and raw
`fixed_latency_ms` values. Ingestion derives per-GPU rates and interactivity.

AgentX `request_signals.version: 1` holds numeric latency columns, paired
output lengths, completion offsets and duration. Its `tokens` columns contain
input, actual output and trace-expected output lengths, including requests
without usable latency. The app computes their distributions and derives the
prefix hit rate from `theoretical_prefix_cache_hit` counters or a reported
average and its unit. It also builds latency, interactivity, QPS and throughput
summaries. Job events omit derived values
that were not measured by the client. Request checks, power validation and
artifact redaction still run before publication.

The `run-stats` upload keeps the original `run_stats.json` name. Version 2
records job conclusions by hardware for all attempts. The app excludes skipped
jobs and counts successes. An empty hardware bucket stays empty.

## AgentX artifacts

Deploy the InferenceX-app ingest reader before enabling the producer contract below.
The app derives server token counts, cache statistics and KV capacity from the raw
artifacts. Match all three uploads by `RESULT_FILENAME` within the same run attempt:

| Artifact | Contents |
|---|---|
| `bmk_agentic_<RESULT_FILENAME>` | One JSON row per concurrency with client measurements, request accounting, topology, power audit and `server_metrics_metadata`. |
| `agentic_<RESULT_FILENAME>` | AIPerf exports under `aiperf_artifacts/`, prefixed by `conc_<N>/` on multinode runs. Includes `profile_export.jsonl`, `profile_export_aiperf.json` and any `server_metrics_export.*` files (JSON, CSV or JSONL). |
| `server_logs_<RESULT_FILENAME>` or `multinode_server_logs_<RESULT_FILENAME>` | Worker logs in `srt-single-node-logs.tar.gz` or `multinode_server_logs.tar.gz`. |

Version 1 rows carry `server_metrics_metadata.version = 1` and a possibly empty
`server_metrics_metadata.endpoint_roles` map from `host:port` to `prefill`, `decode`
or `router`. Use it for series without role labels. Before upload redaction, the
producer gives each non-loopback worker IP or hostname the same opaque alias in
the role map and all server metric exports for that point. Ports are preserved
so workers sharing a host or port remain distinct.
The producer omits `server_metrics`, `kv_cache_pool_tokens`
and server parser warnings. For client counts use `num_requests_successful`,
`request_metrics.tokens.input.total` and `request_metrics.tokens.output_actual.total`.
These counts exclude warmup requests, failed or cancelled requests, and requests
skipped because of context overflow. An error in either the request metadata or
the top-level record also excludes the request.

Disaggregated prefill/decode (P/D) runs always weight each request by input plus
output tokens (`active_token_weight_source = total_tokens`). Decode workers can
report KV received from prefill as cached, so the power audit ignores their cached
counts. Aggregated runs use per-request cached counts when available. Without them,
version 1 rows use `total_tokens` and older aggregates can supply a trusted server
cache share (`uniform_share`). The weighting affects the median and P90 joules per
query. Measured GPU energy and request count stay the same.

## Where things live

Paths are relative to [`infx/launch`](../infx/launch).

| File | What it holds |
|---|---|
| `__main__.py` | Entry point: the `run`, `check-power` and `cleanup` commands |
| `request.py` | `LaunchRequest`, the typed view of the workflow environment; each path adds its own fields |
| `policy.py` | `launch_path()` and the per-cluster rule tables |
| `drivers/__init__.py` | `ROUTES`, the path-to-driver map, and the scheduler check |
| `drivers/script.py` | The script driver |
| `drivers/srt/` | The srt driver: checkout, `srtslurm.yaml`, submit, collect, multinode lanes |
| `backends/base.py` | The `Backend` interface every scheduler implements |
| `backends/slurm/` | The Slurm backend |
| `lifecycle.py`, `event.py` | Cleanups, signals, the exit code, and `job_event.json` |
