# Video-generation harness [experimental]

**English** | [中文](README_zh.md)

This package is the client and server side of the `video-generation` benchmark
scenario: MiniMax-H3 served by one diffusion engine on one node, the selected
frozen YAML workload sent at every configured concurrency, each generated clip
decoded and validated, and every cell's
measured window published to srt-slurm's native GPU power telemetry.

InferenceX owns scheduling and results. `inferencex-e2e/configs/nvidia-master.yaml`
and `amd-master.yaml` declare the deployments (`h3-bf16-<sku>-<engine>-video`), `infx.matrix` plans
them from `perf-changelog.yaml`, `run-sweep.yml` runs the `video` bucket through
`benchmark-tmpl.yml`, and `python -m infx.launch run` takes the `srt-video` path:
the SKU recipe under `benchmarks/single_node/srt-slurm-recipes/h3/` starts the
engine through `python3 -m infx.bench video serve` as a generic service and runs
`python3 -m infx.bench video client` as `benchmark.type: custom`. This directory
is mounted into the job as `/video-package`. H100, H200, B200 and MI355X select
`h3-v2.yaml/release-v1`: 20 distinct measured prompts at C1. See
[native video delivery](../inferencex-e2e/docs/video-generation.md) for
artifact identity, reuse validation and post-merge publication.

## Entry points

The native entry `python3 -m infx.bench video` calls `evaluator.srt_selected`
directly. Both actions first load the selected spec and set from `specs/` and
check its `plan_sha256` against the bound value.

- `serve` records the sealed server spec and launch, then execs the engine
  (`sglang` or `vllm-omni`) on the job's GPUs.
- `client` runs the same plan against the service endpoint at concurrency 1,
  the only `CONC_LIST` a validated row carries, writes the cell under
  `gpu/c1/` and publishes its measured window.

After the job, the launcher runs `python -m evaluator.cli srt-finalize`. It joins
the cells, their power validation sidecars and the server record into the
`h3-results-<run>-<attempt>-<recipe-fingerprint>` bundle the dashboard ingests.

`specs/video_spec.py` loads the YAML workload, validates it and hashes the
selected plan; `infx.srt_slurm.video` imports it when binding a point.

For offline Diffusers reference media, use the [pinned environment and generation
command](reference/README.md). Reference generation is separate from serving
latency and leaves cross-engine quality unjudged.

[`specs/h3-v2.yaml`](specs/h3-v2.yaml) supplies a separate 20-prompt,
5-second H3 contract under the `release-v1` selector. It requests 49 denoising
updates, expects 124 delivered frames, and uses a disjoint warmup. The runner
sends each engine's explicit H.264 options and records the encoding policy in
the plan hash. Media decoding verifies observable stream properties, plus CRF
and the preset's fixed options from x264's SEI header. A plan may request only
a preset whose options the check can verify. Exact encoder implementation and
cross-engine quality still require separate evidence. Comparisons leave cross-engine quality unjudged, while
same-implementation numerical checks require matching sealed image, launch,
environment, GPU and algorithm identity.

## Reference PSNR

[Video Quality](../.github/workflows/video-quality.yml) scores every measured clip
of a finished Run Sweep against the Diffusers references. It runs main's code on a
GitHub-hosted runner and reads the sweep's `h3-results-*` artifacts only as data.
One descriptor per workload names the reference release, the generation settings
and implementation identity, and each case's prompt, seed, MP4 SHA256 and size:
[`reference/h3-v2.json`](reference/h3-v2.json) for MiniMax-H3 and
[`reference/wan22-hopper.json`](reference/wan22-hopper.json) for Wan2.2-T2V-A14B on
H100 and H200. The Wan2.2 engines draw their initial noise on the GPU, and that noise
differs between GPU generations, so a Wan2.2 descriptor lists the runner SKUs it
covers in `hardware`. For each descriptor the job downloads the release assets,
rejects any asset whose hash differs from the descriptor, and runs:

```bash
python -m evaluator.cli score-quality <artifact-id>=<bundle.zip|dir> ... \
  --descriptor reference/h3-v2.json --references <release-mp4-dir> \
  --run-id <run> --source-revision <git-sha> --output <new-dir>
```

A descriptor scores only bundles of its own model and, when it lists `hardware`,
only bundles whose sealed `ci.json` runner name starts with one of those SKUs. A clip is scored only when its
recorded prompt, seed, model and generation settings equal the descriptor; `compare_media` then compares every decoded frame.
Other clips are listed under `unscored` with a reason: `invalid_candidate`,
`checksum_mismatch`, `no_reference`, or `settings_mismatch` with the differing
fields. The model and runner SKU are read from the sealed manifest and `ci.json` first, so a
bundle another descriptor covers stays out even when it is broken. A covered bundle that
cannot be read is listed under `unreadable` and the others are still scored. Each
deployment contributes its newest bundle up to the scored attempt. The
`h3-quality-<run>-<attempt>` and `wan22-hopper-quality-<run>-<attempt>` artifacts each hold
`quality.json`, a copy of the descriptor and `SHA256SUMS`, and are uploaded only when
the run has a bundle that descriptor covers. PSNR measures technical fidelity to one reference
implementation, so `quality_status` stays `unjudged`. To score an earlier run,
dispatch the workflow with its `run_id` and `run_attempt`.

The dashboard's [quality guide](https://inferencex.semianalysis.com/vgx/quality)
explains how these scores judge a lossy speedup and plots one published run's
per-clip PSNR for each GPU.

## Local checks

```bash
cd video-generation
PYTHONPATH=../inferencex-e2e uv run --no-project --python 3.12 \
  --with 'av==16.1.0' --with 'numpy==2.3.5' \
  --with 'pyyaml>=6,<7' --with 'pytest==9.2.0' python -m pytest -q
```

[Test Video Harness](../.github/workflows/test-video-harness.yml) runs these
CPU checks on relevant changes. They make no model, scheduler or GPU calls;
sweep artifacts are the acceptance evidence.
