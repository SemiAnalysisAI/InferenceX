# Video-generation harness [experimental]

**English** | [中文](README_zh.md)

This package is the client and server side of the `video-generation` benchmark
scenario. In each job:

- one diffusion engine serves the model (MiniMax-H3 or Wan2.2) on one or two nodes.
- the selected frozen YAML workload is sent at each concurrency in the deployment's
  `conc-list` (C1 in every current deployment);
- each generated clip is decoded and validated;
- every cell's measured window is published to srt-slurm's native GPU power telemetry.

This directory is mounted into the job as `/video-package`. See
[native video delivery](../inferencex-e2e/docs/video-generation.md) for artifact
identity, reuse validation and post-merge publication.

## Scheduling

InferenceX owns scheduling and results:

1. `inferencex-e2e/configs/nvidia-master.yaml` and `amd-master.yaml` declare the
   deployments (`<model>-<precision>-<sku>-<engine>-video`).
2. `infx.matrix` plans them from `perf-changelog.yaml`.
3. `run-sweep.yml` runs the `video` bucket through `benchmark-tmpl.yml`.
4. `python -m infx.launch run` takes the `srt-video` path.
5. The SKU recipe under `benchmarks/single_node/srt-slurm-recipes/h3/` or `wan22/`
   starts the engine through `python3 -m infx.bench video serve` as a generic service.
6. The recipe runs `python3 -m infx.bench video client` as `benchmark.type: custom`.

## Entry points

The native entry `python3 -m infx.bench video` calls `evaluator.srt_selected`.
Both actions first load the selected spec and set from `specs/` and check its
`plan_sha256` against the bound value.

- `serve` records the sealed server spec and launch, then execs the engine
  (`sglang` or `vllm-omni`) on the job's GPUs.
- `client` runs the same plan against the service endpoint at concurrency 1,
  the only `CONC_LIST` a validated row carries, writes the cell under
  `gpu/c1/` and publishes its measured window.

After the job, the launcher runs `python -m evaluator.cli srt-finalize`. It joins
the cells, their power validation sidecars and the server record into the
`h3-results-<run>-<attempt>-<recipe-fingerprint>` bundle the dashboard ingests.

## Workloads

`specs/video_spec.py` loads the YAML workload, validates it and hashes the
selected plan; `infx.srt_slurm.video` imports it when binding a point.

- A100, H100, H200, B200 and MI355X select `h3-v2.yaml/release-v2`: 20 distinct
  measured prompts at C1.
- Wan2.2 deployments select `wan22-v2.yaml/release-v1`: the same prompts and
  seeds at 1280×720.

[`specs/h3-v2.yaml`](specs/h3-v2.yaml) supplies a separate 20-prompt, 5-second
H3 contract under the `release-v1` and `release-v2` selectors:

- `release-v2` holds the long prompts that `wan22-v2.yaml` shares.
- Both request 49 denoising updates, expect 124 delivered frames, and use a
  disjoint warmup.
- The runner sends each engine's explicit H.264 options and records the encoding
  policy in the plan hash.
- Media decoding verifies observable stream properties, plus CRF and the preset's
  fixed options from x264's SEI header.
- A plan may request only a preset whose options the check can verify. Exact
  encoder implementation needs separate evidence.

## Reference PSNR

[Video Quality](../.github/workflows/video-quality.yml) compares measured clips from
Run Sweep in this repository and [trusted external PR sweeps](SUBMITTING.md#reference-quality-psnr)
with Diffusers references.

References are generated offline, outside the latency measurement, with the
[pinned environment and generation command](reference/README.md).
The job runs main's code on a GitHub-hosted runner
and reads the sweep's `h3-results-*` artifacts only as data.

Each [descriptor](reference/README.md#descriptors) covers one workload, a spec and
a set, and names:

- the reference release, the generation settings and implementation identity;
- each case's prompt, seed, MP4 SHA256 and size;
- for Wan2.2, in `hardware`, the runner SKUs of the one GPU family whose initial
  noise its references share.

For each descriptor the job downloads the release assets, rejects any asset whose
hash differs from the descriptor, and runs:

```bash
python -m evaluator.cli score-quality <artifact-id>=<bundle.zip|dir> ... \
  --descriptor reference/<descriptor>.json --references <release-mp4-dir> \
  --run-id <run> --source-revision <git-sha> --output <new-dir>
```

A descriptor scores a bundle only when both hold:

- the plan in the bundle's sealed manifest has the plan hash of the descriptor's
  spec and set;
- if the descriptor lists `hardware`, the manifest's runner name starts with one
  of those SKUs.

Every other bundle is left to its own descriptor. A bundle whose manifest cannot be
verified or read has no known workload, so every descriptor lists it in
`unreadable`. Inside a scored bundle:

- A clip is scored only when its recorded prompt, seed, model and generation
  settings equal the descriptor; `compare_media` then compares every decoded frame.
- Other clips are listed under `unscored` with a reason: `invalid_candidate`,
  `checksum_mismatch`, `no_reference`, or `settings_mismatch` with the differing fields.
- A bundle that cannot be read is listed under `unreadable`; the others are still scored.
- Each deployment contributes its newest bundle up to the scored attempt.

Each descriptor's `<artifact>-<run>-<attempt>` artifact holds `quality.json`, a
copy of the descriptor and `SHA256SUMS`, and is uploaded only when it lists a
bundle. PSNR measures technical fidelity to one reference implementation, not
cross-engine quality, so `quality_status` stays `unjudged`. To score an earlier
run, dispatch the workflow with its `run_id` and `run_attempt`.

`score-pairs` applies the same rule between two bundles instead of against a
reference:

```bash
python -m evaluator.cli score-pairs <artifact-id>=<bundle> <artifact-id>=<bundle> \
  --run-ids <run> <run> --pairing repeat|precision-twin \
  --source-revision <git-sha> --output <new-dir>
```

- `repeat` pairs two runs of one cell and `precision-twin` the same cell at two
  precisions.
- Cluster, engine, engine revision, image, GPU count and server layout must
  otherwise be equal, or every clip is listed as `pairing_mismatch` with the facts
  that differ.
- The first bundle fills each pair's `reference`; a clip whose cell it lacks is listed
  as `no_reference`.
- A repeat gives the PSNR that one configuration reaches against itself; read a
  precision twin's score against that.

The dashboard's [quality guide](https://inferencex.semianalysis.com/vgx/quality)
explains how these scores judge a lossy speedup and plots one published run's
per-clip PSNR for each GPU.

## Local checks

To check what an automated judge can see or hear, run the offline
[VideoGenX event benchmark](JUDGE_BENCHMARK.md).

```bash
cd video-generation
PYTHONPATH=../inferencex-e2e uv run --no-project --python 3.12 \
  --with 'av==16.1.0' --with 'numpy==2.3.5' \
  --with 'pyyaml>=6,<7' --with 'pytest==9.2.0' python -m pytest -q
```

[Test Video Harness](../.github/workflows/test-video-harness.yml) runs these
CPU checks on relevant changes. They make no model, scheduler or GPU calls;
sweep artifacts are the acceptance evidence.

## Submit a deployment

- [`STANDARD.md`](STANDARD.md) holds the rules a result must meet to count toward
  VideoGenX v0.1, its BF16 precision rule, and what the code on `main` checks.
- [`SUBMITTING.md`](SUBMITTING.md) walks through adding or changing a deployment.
