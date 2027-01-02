# Diffusers references

These commands produce reference media for a selected frozen workload:
MiniMax-H3 below, and [Wan2.2-T2V-A14B](#wan22-t2v-a14b) with the same environment.

- They do not benchmark serving latency, publish results, or establish cross-engine
  quality.
- A selected subset is recorded as a subset.
- The original float32 video and audio are retained alongside the MP4, before lossy
  encoding.

## Pinned environment

For H3 and x86_64 Wan, use Linux x86_64, glibc >= 2.28 and CPython 3.12.14. `requirements-linux.txt`
locks every runtime dependency and one compatible wheel hash per package.
PyPI's torch 2.10.0 wheel supplies CUDA 12.8; torchvision is paired at 0.25.0.
The environment also pins Transformers 5.22.1, Accelerate 1.12.0, Hugging Face
Hub 1.32.0, safetensors 0.8.0, PyAV 16.1.0 and NumPy 2.3.5.

Diffusers is the archive of commit
[`d8c1b13`](https://github.com/huggingface/diffusers/tree/d8c1b13c756df0059bcdb6e477a1eafcd502098d),
version 0.42.0.dev0. This is newer than the integration commit linked by the
[MiniMax recipe](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/requirements.txt).
It is a selected source version, not a claim that MiniMax tested this dependency
combination. Real imports and CPU scheduler checks can pass without validating
model loading, GPU kernels or generated quality.

From `video-generation/`, prepare the environment on persistent
storage before allocating GPUs. Reuse an existing environment only if these
versions and the archive identity match. The first install supplies the pinned
build tools; the second installs the hash-locked runtime without isolated,
unversioned build dependencies.

```sh
REFERENCE_ENV=/path/to/persistent/h3-diffusers-reference
uv venv --python 3.12.14 "$REFERENCE_ENV"
uv pip install --python "$REFERENCE_ENV/bin/python" setuptools==80.9.0 wheel==0.45.1
uv pip sync --python "$REFERENCE_ENV/bin/python" --require-hashes --no-build-isolation \
  reference/requirements-linux.txt
uv pip check --python "$REFERENCE_ENV/bin/python"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$REFERENCE_ENV/bin/python" \
  -m evaluator.reference --spec specs/h3-v2.yaml --set release-v1 --case all --check
```

The check imports the actual ModularPipeline and Qwen3-VL classes, validates the
installed direct pins/archive, selects 20 measured cases plus the separate warmup,
and evaluates both pinned schedulers on CPU. It loads no model weights. Diffusers'
50 sigma points produce 49 updates; both sigma arrays and their hashes are printed.
The serving engines use 49 in their request field under this same workload.

## Generate on an authorized H100 allocation

Use the complete, verified snapshot at
`models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe`.
It must contain `modular_model_index.json`, the text encoder, tokenizer, processor,
base transformer, both VAEs and both schedulers. An SGLang FL2VA view is not this
snapshot. Retain the existing model staging/checksum receipt: this helper records
local metadata hashes and the requested revision but does **not** attest weight
contents. Offline mode and the explicit local loading override prevent downloading
missing weights. Missing components fail the attempt.

The supported reference route uses one 80 GB H100, BF16, native PyTorch SDPA,
and component CPU offload with a 12 GB GPU reserve. Plan for at least 256 GiB host
RAM and sufficient local output storage. Reference speed is not an engine baseline.
It uses no quantization, LoRA, external attention-kernel download or prompt rewrite.

```sh
H3_SNAPSHOT=/path/to/hf-hub-cache/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe
REFERENCE_OUTPUT=/path/to/persistent/campaign/reference-pilot

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$REFERENCE_ENV/bin/python" \
  -m evaluator.reference --spec specs/h3-v2.yaml --set release-v1 \
  --case ceramic-wheel --snapshot "$H3_SNAPSHOT" --output "$REFERENCE_OUTPUT" \
  --device cuda:0 --offload-reserve 12GB \
  --encoder-threads 1 --audio-bitrate 128000
```

The first case is a bounded loading/generation pilot. After its acceptance and
within a separately approved population budget, use `--case all` and a new output
directory for the complete 20+1 reference set. Multiple `--case` arguments select
explicit cases; existing output directories are never overwritten.

Generation, prompt/seed, schedule and MP4 codec/preset/CRF settings come from the
selected YAML. The command explicitly supplies execution and encoder thread/AAC
bitrate settings. Each case resets one CPU generator; the pinned T2VA source draws
float32 video noise and then audio noise from it. The receipt records generator
states before/after; it does not claim to capture initial noise or an iteration
trace. Equal integer seeds across engines do not establish equal noise.

Each case retains `video.npy` (frames, channels, height, width), `audio.npy`
(channels, samples), and `reference.mp4`. Encoding truncates float32 RGB×255 to
uint8, then uses the selected libx264/preset/CRF/yuv420p and AAC settings. A 124-frame
float32 video occupies about 1.43 GiB; reserve at least 35 GiB for the complete set.
`reference.json` retains exact selected cases, environment, schedules, metadata,
encoder options and file hashes. `SHA256SUMS` seals completed and failed attempts.
`selection_complete` means only that the selected files were written. Complete
decode, model/runtime evidence and independent quality evaluation are still
required; `quality_status` remains `unjudged` and `release_qualified` remains false.

To deliberately refresh dependencies, edit `requirements.in`, resolve for the same
Python/platform with `uv pip compile --generate-hashes`, and inspect the chosen
wheels and hashes before replacing the lock. Revalidate imports and schedules;
do not silently substitute an upstream branch or latest package at execution time.

## Wan2.2-T2V-A14B

[`specs/wan22.yaml`](../specs/wan22.yaml) is a frozen schema-1 spec without a
`fairness` block, so `evaluator/reference.py` pins its reference contract:

- the model card's `WanPipeline` with a float32 VAE and bfloat16 text encoder and
  experts, at the Diffusers archive above;
- a generator seeded on the reference's CUDA device instead of the CPU, because
  vLLM-Omni and SGLang draw the initial latents on the GPU and the drawn values
  differ between GPU generations;
- the snapshot's UniPC scheduler at the spec's `flow_shift` 12.0 (40 updates over
  41 sigma points);
- each request sends the spec's negative prompt, both guidance scales and size, and
  the pipeline must report the spec's `boundary_ratio`;
- a silent clip: each case retains `video.npy` and `reference.mp4`, encoded with
  libx264 ultrafast, CRF 18 and yuv420p, the encoding of the engines' measured
  Wan2.2 clips.

`release-v1` has 20 measured cases and no separate warmup case.

The check reads the scheduler config from the snapshot and loads no weights:

```sh
WAN22_SNAPSHOT=/path/to/hf-hub-cache/models--Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/5be7df9619b54f4e2667b2755bc6a756675b5cd7

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$REFERENCE_ENV/bin/python" \
  -m evaluator.reference --spec specs/wan22.yaml --set release-v1 --case all \
  --check --snapshot "$WAN22_SNAPSHOT"
```

Generation uses one 80 GB H100 per process with whole-model CPU offload, so plan
for about 80 GB of host RAM per process:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$REFERENCE_ENV/bin/python" \
  -m evaluator.reference --spec specs/wan22.yaml --set release-v1 \
  --case drum-taps-s11 --snapshot "$WAN22_SNAPSHOT" --output "$REFERENCE_OUTPUT" \
  --device cuda:0 --encoder-threads 1
```

[`specs/wan22-v2.yaml`](../specs/wan22-v2.yaml) is the schema-2, 1280x720 Wan2.2
workload. Its `fairness` block names no `reference_identity`, so the same pinned
contract applies, and the command rejects the spec if its declared encoding differs
from the pinned one. To use the commands above, pass `--spec specs/wan22-v2.yaml`
and one of its case IDs, such as `pottery-wheel`. Its `--case all` also renders
the warmup case `bike-repair`, which no descriptor scores.

### Generate a candidate set in GitHub Actions

For normal **Video Quality** scoring, leave `render` empty and keep the
original run and attempt. For generation, leave both source fields empty
and start with `selection=pilot` on the PR branch.

#### GB200, GB300 and RTX PRO 6000

Use `render=wan22-v2-gb200` or `render=wan22-v2-gb300` with the
[Arm CUDA 12.8 lock](requirements-gb.txt). For RTX PRO 6000 Server Edition,
`render=wan22-v2-rtx6000pro` selects the [x86 CUDA 12.8 lock](requirements-linux.txt)
and the dedicated CoreWeave runner. Slurm must grant an idle compute node.

1. Check the `rainy-crosswalk` pilot at seed 47. The receipt hashes every
   measured case's float32 noise from `WanPipeline.prepare_latents` with SHA-256.
   The actual pilot input must match its recorded draw.
2. Compare the hashes, checkpoint, settings and decoded pilot frames with any
   existing reference set. Reuse a set only after verifying compatibility.
3. If a set is missing, keep the branch and target. Set `selection=full`
   and `pilot_run` to that GPU's successful pilot run ID. The job checks the
   artifact, plan, GPU and dependency lock before requesting a node.

One Slurm task on an idle node assigns each of four workers a distinct GPU
by UUID and 16 dedicated CPUs. Each worker verifies its assignment before
loading the model and its noise before denoising. The packager rechecks
isolation and restores case order.

Use one GPU model per preview. For a sweep with both Wan and H3, the preview
selects Wan bundles. Normal scoring still checks both models.

- Leave `render` empty. Supply the sweep's `run_id` and `run_attempt`, the
  full `reference_run` and the target GPU's `pilot_run`.
- GitHub-hosted CPU jobs verify the noise, compare the pilot and score all
  retained clips. Inspect framing and motion before sharing across GPUs.
- A `reference-preview` artifact stays separate from releases and dashboard
  attachments.

#### Rubin

Set `render=wan22-v2-rubin` to render the 1280×720 `pottery-wheel` pilot on VR200.
Rubin uses the [ARM64 lock](requirements-rubin.txt) with PyTorch 2.15.0 and
torchvision 0.29.2 for CUDA 13.4. The job uses the pinned Diffusers archive
and loads the frozen snapshot from the cluster cache in offline mode.

#### Verify a generated set

The background job requests one scheduler lease. Slurm must grant an exclusive
node within 15 seconds. Rubin uses one GPU for its cases. If admission fails,
leave queued benchmarks alone and try again when capacity is available.
The launcher stops its own step if it sees no startup receipt in five minutes.

Check the pilot video and receipt before selecting `full`. Only a complete
measured set produces a descriptor. The artifact contains the MP4s, public
receipt and checksums. Raw arrays stay in the runner's temporary directory
until cleanup. The workflow has read-only repository access.

Full runs record each safetensors file's SHA-256 on the compute node. Compare
`model_snapshot.weight_sha256` with the complete list of safetensors paths
and LFS digests at the pinned Hub revision. Pilot runs skip this extra read.

Before enabling scoring, verify the assets and model staging receipt, publish
the MP4s under the descriptor's release tag and commit the descriptor with its
Video Quality matrix entry. Each family applies only to the hardware it lists.

### One reference set per GPU family

A Wan2.2 reference set scores only the GPUs that draw the same initial noise as the
GPU that generated it:

- CUDA generator draws of the reference's latent shape, for five seeds with torch
  2.10.0+cu128, are equal on H100 and H200 and differ on B200, so `wan22-v2.yaml`
  has a Hopper set generated on H100 and a Blackwell set generated on B200.
- B300 was not probed. It uses the B200 set because B200's references score B300
  vLLM-Omni clips at a median 16.7 dB, against 16.6 dB for B200's own clips.
- GB200 and GB300 matched on all 20 input noise hashes. Their five distinct
  draws differed from B200's. The [GB300 pilot](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/53074127157)
  rendered only `rainy-crosswalk` at seed 47. Its [81-frame comparison](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/53110648676)
  with the GB200 reference measured 21.89 dB PSNR.
- Each descriptor lists the runner SKUs it covers in `hardware`. A Wan2.2 run on any
  other GPU has no reference.

At 720p:

- a reference scores clips of the right GPU family at 11-28 dB per case, with a
  median near 16.6 dB on H100, H200, B200 and B300;
- clips of the wrong family score about 10 dB, so a single per-case score does not
  show which family a clip came from; the gap between the two families and a frame
  check do.

Two reference clips differ from every engine's clip of the same case, and neither
difference is explained:

- The H3 `release-v2` reference of `night-market-wok` scores about 10 dB against
  both H100 engines, whose clips score 16.9 dB against each other; the reference
  shows a different framing.
- The Wan2.2 v2 Hopper reference of `glass-blowing` scores 11.4 dB against H100 and
  H200 SGLang and also shows a different framing.

Both cases score within the usual range in the other sets.

## Descriptors

The scorer reads one descriptor per workload. Each lists its release, generation
settings, implementation identity, covered GPUs and every case's asset, size and
SHA256:

- [`h3-v2.json`](h3-v2.json): `h3-v2.yaml` `release-v1`, all GPUs, release
  `h3-v2-release-v1-references`, quality artifact `h3-quality`.
- [`h3-v2-release-v2.json`](h3-v2-release-v2.json): `h3-v2.yaml` `release-v2`, all
  GPUs, release `h3-v2-release-v2-references`, quality artifact
  `h3-v2-release-v2-quality`.
- [`wan22-hopper.json`](wan22-hopper.json): `wan22.yaml` `release-v1` (832x480), H100
  and H200, release `wan22-release-v1-hopper-references`, quality artifact
  `wan22-hopper-quality`.
- [`wan22-v2-hopper.json`](wan22-v2-hopper.json): `wan22-v2.yaml` `release-v1`, H100
  and H200, release `wan22-v2-release-v1-hopper-references`, quality artifact
  `wan22-v2-hopper-quality`.
- [`wan22-v2-blackwell.json`](wan22-v2-blackwell.json): `wan22-v2.yaml` `release-v1`,
  B200 and B300, release `wan22-v2-release-v1-blackwell-references`, quality artifact
  `wan22-v2-blackwell-quality`.
- [`wan22-v2-rubin.json`](wan22-v2-rubin.json): `wan22-v2.yaml` `release-v1`, VR200,
  release `wan22-v2-release-v1-rubin-references`, quality artifact `wan22-v2-rubin-quality`.
  The [public render](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/52979286062)
  records the 20 references and weight hashes.
- [`wan22-v2-gb.json`](wan22-v2-gb.json) covers GB200 and GB300 for
  `wan22-v2.yaml` `release-v1`. The scorer downloads the [20 GB200 clips](https://github.com/SemiAnalysisAI/InferenceX/releases/tag/wan22-v2-release-v1-gb-references)
  and uploads `wan22-v2-gb-quality`.

H3 draws its noise from a CPU generator, so one H3 set covers every GPU.
