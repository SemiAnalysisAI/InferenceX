# Self-hosted runner setup

Scripts for bulk-provisioning the self-hosted GitHub Actions runners that execute
InferenceX benchmark jobs on the GPU clusters.

- [`setup.sh`](setup.sh) downloads the actions-runner tarball once and configures N runner
  instances in parallel under a base directory.
- [`start_runners.sh`](start_runners.sh) starts the configured runners inside a tmux session
  with one tiled pane per runner.

> **This is the standard way the SemiAnalysis team sets up runners, but it is not the only
> way.** This guide is written primarily for **Slurm clusters**, where the GHA runner
> listener processes all run on the **login/controller node** and each benchmark job is
> dispatched onto the **compute nodes** via `srun`. The same runners can also be brought
> up on a **bare-metal single node** (with Docker) or on **Kubernetes**. Those setups
> differ enough that they aren't covered here yet (more docs to be added in future).

> **Runner setup is node-specific and varies a lot from cluster to cluster.**
> Storage mounts, the runner user, weight-staging paths, container runtime, and Slurm
> defaults all differ. If you're an agent (or new team member) following this doc,
> **ask the user for clarification** whenever a step's specifics aren't obvious for the
> target cluster rather than guessing. The per-cluster choices are ultimately encoded in
> that cluster's `clusters.<id>` record in [`configs/runners.yaml`](../../configs/runners.yaml).

## Viewing the current runners

The live list of registered runners (name, status, labels) is at:

> https://github.com/SemiAnalysisAI/InferenceX/settings/actions/runners

Or via the `gh` CLI / REST API:

```bash
gh api repos/SemiAnalysisAI/InferenceX/actions/runners \
  --jq '.runners[] | "\(.name)\t\(.status)\t\([.labels[].name] | join(","))"'
```

## GitHub access (token / permissions)

Provisioning runners hits authenticated GitHub endpoints (listing runners, minting the
registration token, removing runners), so you need a GitHub credential with sufficient
permissions. Provide it one of two ways:

- **`gh` CLI logged in** as a user with **admin access to the repo** (`gh auth login`),
  which `gh api` uses automatically.
- Alternatively, export a **personal access token (PAT)** as `GH_TOKEN` / `GITHUB_TOKEN`
  or paste it into the CLI when prompted.

Required permissions (all of these endpoints require **admin access to the repository**):

| Token type | What it needs |
|------------|---------------|
| **Classic PAT** | `repo` scope (covers list runners, create registration/remove tokens, and delete runners, which all require repo admin) |
| **Fine-grained PAT** | Repository **Administration** permission. Use **Read** to list runners and **Read & write** to create the registration/remove token and to add/delete runners |

> If you're an agent, you will need the user to supply this credential by pasting it in the CLI
> or providing it through an env var. You cannot create the runner registration token without it.
> Ask for it explicitly. The registration token produced from it expires after about 1 hour.

## Prerequisites

1. **Decide which user the GitHub Actions processes will run under.** This user's home
   directory must be on shared storage that is mounted on **all compute nodes** of the
   cluster. The runner work directories (`_work`) hold checkouts, logs, and artifacts
   that Slurm jobs on compute nodes read and write.
2. The host needs `curl`, `tar`, and `tmux`. Run the setup from a normal login shell so
   that the runner captures a sane `PATH`, including Slurm binaries such as `sinfo`,
   `srun`, and `sbatch`. The runner snapshots `PATH` into `.path` at configuration time.
   Hosts that launch srt-slurm jobs also need `make`, `wget`, `dpkg-deb`, and `file` on
   that `PATH`: srt-slurm's `make setup` downloads NATS, etcd, and process-exporter with
   them. Without root, the `wget` and `file` binaries from the distribution packages can
   go in the runner user's `~/.local/bin`.

## Setup

1. Under the chosen user's home directory, create the runner base directory:

   ```bash
   mkdir -p ~/gharunners && cd ~/gharunners
   ```

2. Clone InferenceX (or just copy the two scripts in this directory onto the host):

   ```bash
   git clone https://github.com/SemiAnalysisAI/InferenceX.git
   ```

3. Navigate to
   [github.com/SemiAnalysisAI/InferenceX/settings/actions/runners/new?arch=x64&os=linux](https://github.com/SemiAnalysisAI/InferenceX/settings/actions/runners/new?arch=x64&os=linux)
   to fetch the **registration token** and **runner tarball URL**, which are inputs to
   `setup.sh`:

   > Note: the registration token expires after ~1 hour. If `config.sh` starts failing with
   > authentication errors partway through, refresh the page and re-run with a new token.

4. Configure the runners:

   ```bash
   ./InferenceX/inferencex-e2e/utils/runner_setup/setup.sh \
     <TOKEN> \
     <RUNNER_URL> \
     <START_INDEX> <END_INDEX> \
     ~/gharunners \
     <BASE_RUNNER_NAME> \
     <ADDITIONAL_RUNNER_TAGS>
   ```

   For example, configure 18 runners (`b300-dsxe_00` … `b300-dsxe_17`) on the B300 DSXE cluster:

   ```bash
   ./InferenceX/inferencex-e2e/utils/runner_setup/setup.sh \
     AOPHAHI... \
     https://github.com/actions/runner/releases/download/v2.335.1/actions-runner-linux-x64-2.335.1.tar.gz \
     0 17 \
     ~/gharunners \
     b300-dsxe \
     slurm,b300
   ```

   This creates `gharunner00/actions-runner` … `gharunner17/actions-runner` under the
   base directory, all sharing one downloaded tarball.

5. Start the runners:

   ```bash
   ./InferenceX/inferencex-e2e/utils/runner_setup/start_runners.sh 0 17 ~/gharunners
   ```

   This (re)creates a tmux session (default name: `github-actions`) with one tiled pane
   per runner running `./run.sh`. Reattach later with `tmux attach -t github-actions`.

6. Verify the runners show up as **Idle** on the
   [runners settings page](https://github.com/SemiAnalysisAI/InferenceX/settings/actions/runners),
   then register them in the repo config (see below).

## Naming convention — read this before picking `BASE_RUNNER_NAME`

Runner names are **load-bearing**. Each runner is named `<BASE_RUNNER_NAME>_<NN>`
(zero-padded two-digit index), e.g. `b300-dsxe_07`, and two pieces of CI infrastructure
key off that name:

1. **The cluster is resolved from the runner's `cluster:<id>` label.** The benchmark workflows run

   ```bash
   python -m infx.launch run
   ```

   which finds the single `cluster:<id>` label in [`configs/runners.yaml`](../../configs/runners.yaml)
   that lists the runner and reads that cluster's record under `clusters:`. For example, runner
   `b300-dsxe_07` resolves to `clusters.b300-dsxe`. For a brand-new cluster, add a `cluster:<id>` label
   and a `clusters.<id>` record first. Keep `BASE_RUNNER_NAME` free of `_` (use hyphens): `_`
   separates it from the runner index.

2. **Sweep scheduling looks runner nodes up by label.** Jobs are distributed across the
   runner names listed under each `labels` entry in
   [`configs/runners.yaml`](../../configs/runners.yaml). New runners do
   **not** receive sweep jobs until they are added there, and the entries must match the
   registered names exactly, including zero-padding. `setup.sh` always zero-pads.

## Labels / `ADDITIONAL_RUNNER_TAGS`

`setup.sh` registers each runner with labels `<ADDITIONAL_RUNNER_TAGS>,<RUNNER_NAME>`
(on top of the implicit `self-hosted`, `Linux`, `X64`). Conventions in use:

- `slurm` indicates that the runner submits work through Slurm.
- The SKU name (`b200`, `b300`, `h200`, `gb300`, …) provides coarse hardware targeting.
- Exactly one `cluster:<name>` label, such as `cluster:b200-nscale`, provides the required exact
  hardware/fleet identity for success-rate reporting and hardware-specific config.
  Every runner in the same physical cluster with identical hardware should use the same
  cluster label.
- Optional capacity tags, such as `b300-p1`, carve out dedicated
  benchmark subsets.

The per-runner name label (`b300-dsxe_07`) is what `runs-on` resolves for sweep jobs, so
always keep it (the script appends it automatically). A typical registered runner ends
up with labels like:

```
self-hosted, Linux, X64, slurm, b200-nscale, cluster:b200-nscale, b200-nscale-slurm_00
```

Labels can be edited later on the runners settings page without re-registering.

### Dynamic Slurm node leases

When `PRIORITY_SCHEDULER_ENABLED=true`, the priority controller performs
weighted admission across every job size in one physical Slurm cluster. Every
priority-scheduled job carries `nodes:N`, so a job that needs three nodes adds
`nodes:3` to its queued `runs-on` labels. `nodes:N` is request metadata for the
trusted priority controller, not a permanent runner capability label.

The controller groups runners by their permanent `cluster:<name>` label. To
admit a three-node job, it selects three online, unleased runners from one
compatible cluster and temporarily adds the same `ci-lease-*` label to all
three. After every lease write succeeds, it adds the job's unique `ci-job-*`,
`ci-attempt-*`, and `nodes:3` labels to one of those runners as the anchor.
GitHub can then dispatch only that job, while the other two runners remain idle
as capacity tokens for the Slurm allocation.

For example, after admitting ten- and eight-node jobs on an 18-node cluster,
the controller has leased all 18 runners and will not publish the unique label
for a queued nine-node job. This enforces the aggregate invariant
`sum(admitted node counts) <= online cluster capacity` across mixed job sizes.

Lease allocation is serialized and two-phase: reserve every capacity token,
verify the reservation, then publish the anchor's dispatch label. Completion
and periodic reconciliation remove orphaned leases. Every managed GPU workflow
must require its unique `ci-job-*` label; a workflow that targets only a generic
hardware label bypasses admission accounting.

If `PRIORITY_SCHEDULER_ENABLED` is disabled, workflows omit `nodes:N`, `ci-job-*`,
and `ci-attempt-*` and target the plain runner label. When it is enabled, each
workflow's setup job uploads a `scheduling-facts.json` artifact keyed by the
token in every `ci-job-<token>` label. The priority scheduler scores jobs from
those facts, node count included, with weights kept outside this repository.

Aggregated multi-node search-space entries declare one aggregate `worker`
role. The worker may set `num-worker` when the aggregate engine uses multiple
process replicas, otherwise it defaults to one. The generator expands this role
into the internal prefill/decode matrix shape expected by the launcher.
Aggregate master entries cannot declare separate `prefill` or `decode` roles.

Disaggregated entries declare `prefill` and `decode`, and reject `worker`.
For both topologies, the generated `node-count` reads the SRT recipe’s declared worker
node reservations, accounting for colocated roles and auxiliary nodes.

Runner leases account for GitHub-managed work only. Slurm remains the final
capacity authority for external users, reservations, offline compute nodes,
and allocations submitted outside this admission path.

## Storage layout

### GB200: two separate clusters

`cluster:gb200-nv-new` is its own Slurm cluster (`dsxe-sa-gb200-prd0`, 17 nodes of four
GB200 GPUs), not a partition of `cluster:gb200-nv`. Nothing is shared between the two: the
new cluster keeps caches and squash images on Lustre under
`/data/home/sa-gha-runner/gharunners` and stages checkpoints on each node's NVMe at
`/scratch/models`, with a shared copy in `/data/models`.

Runners `gb200-nv-new_00` through `gb200-nv-new_16` run as `sa-gha-runner` on the login node,
in the `gha-gb200-nv-new` tmux session, with tags `slurm,cluster:gb200-nv-new`. They do not
carry the `gb200` label, so a job reaches this cluster only when its master config names
`cluster:gb200-nv-new`. Add `gb200` to the runners and to the `gb200` inventory label once
the workloads that label routes have been run here.

### GB300: one cluster, two allocation partitions

All 36 GB300 runners belong to `cluster:gb300-nv` and use the same runtime
profile and launcher policies. `gb300-nv_00` through `gb300-nv_17` carry
`partition:batch_1`; the additional `gb300-nv_18` through `gb300-nv_35`
carry `partition:batch_3`. Both ranges also carry `gb300` and `slurm`.

The partitions are separate 18-node NVLink domains. The partition-aware
dashboard controller keeps each complete lease inside one partition and
checks its own Slurm availability, while grouping fleet/queue data under
`gb300-nv`. A four-node job cannot use two idle nodes from each partition.
Normal jobs still request `gb300` or `cluster:gb300-nv`; no master-config
duplication is needed. The launcher reads the anchor's `partition:` label
from this inventory and submits exclusively to that partition.

New listeners run as `sa-shared@im-gb300-login-02`, using persistent NFS at
`/data/home/sa-shared/gharunners-batch3`. Shared caches and staged models stay
at the existing GB300 paths. Provision with `setup.sh` and tags
`slurm,gb300,cluster:gb300-nv,partition:batch_3`. Keep new listeners stopped
until both the dashboard's partition-aware admission and this inventory
routing are deployed, all runner labels agree, and the existing `gb300-nv`
collector reports `batch_1` and `batch_3` (never their overlapping `batch_All`).
Relabel existing runners only outside active leases.

The launcher sets both `SBATCH_PARTITION` and `SLURM_PARTITION` to the selected
runner partition in its child environment. This is required even when the
generated batch script names that partition: Slurm's `SBATCH_PARTITION`
environment option takes precedence over the script's `#SBATCH` directive.
Do not rely on the login shell's defaults when verifying routing.

After those checks, start the new range with isolated nine-pane tmux sessions:

```sh
bash start_runners.sh 18 26 /data/home/sa-shared/gharunners-batch3 gb300-runners-batch3-a
bash start_runners.sh 27 35 /data/home/sa-shared/gharunners-batch3 gb300-runners-batch3-b
```

Do not replace the existing `github-actions` tmux session. No custom runner
service or second collector identity is needed. Existing historical telemetry
for `gb300-nv` is preserved.

### Vera Rubin NVL72: one rack with node-local checkpoints

`cluster:vr200-nv` is one NVIDIA Vera Rubin NVL72 rack: 18 nodes (`vr-r42-cn01` through
`vr-r42-cn18`), each with four Rubin GPUs and 352 CPUs. Slurm runs in Kubernetes pods and
has one partition, `batch`, which is `Exclusive=NODE` (every job gets its whole node) with a
16-minute default and a 24-hour maximum time limit.

Runners `vr200-nv_00` through `vr200-nv_17` run as `sa-shared-1` on the login node
`slurm-login-sa`, which is reachable only over the cluster VPN. Log in with a personal
account, then `sudo -iu sa-shared-1`. The runner base directory is
`/home/sa-shared-1/gharunners`, the tmux session is `gha-vr200-00-17`, and the tags are
`slurm,vr200,cluster:vr200-nv`. The hosts are aarch64, so register with the
`actions-runner-linux-arm64` tarball; the runners carry `ARM64` in place of `X64`. The
dashboard collector runs as the same user on the same node, in the
`inferencex-collector-vr200-nv` tmux session.

The login node is a pod without systemd. Both tmux sessions end when the pod restarts and
have to be started again by hand.

`/home` is the only shared filesystem, an NFS export that is nearly full. It holds the runner
work directories and, under `/home/sa-shared-1/gharunners`, `hf-hub-cache`, `aiperf-cache` and
`squash`. Checkpoints are on each compute node's NVMe at `/raid/common-models`, which the
operator stages and the login node does not have. A model without a `models.entries` record
downloads into `hf-hub-cache` on the NFS home, so have a large checkpoint staged on `/raid`
and recorded before a job needs it. Squash images are imported on a compute node, where
enroot's scratch is on the NVMe.

Every job's prolog drops the node's page cache, so each job loads its checkpoint cold.

### Barite MI325X on the shared MI300X login host

`mi325x-amd` is the nine-node `MI325X-UBUNTU` partition on Barite, not the
existing `mi325x-amds` pool. Both Barite pools use `ext-cjquilici@ccs1salogin01`
via the same jump host. The shared login does not make their capacity shared:
each pool has a distinct `cluster:` label and an explicit Slurm partition.

The new runners are `mi325x-amd_00` through `mi325x-amd_08`, under
`/home/ext-cjquilici/gharunners-mi325x-amd/gharunnerNN/actions-runner`.
Their cache root is `/home/ext-cjquilici/inferencex-mi325x-amd`, on persistent
NFS available to the compute nodes. Image imports run on compute nodes, not
the shared login. No benchmark configurations are migrated by this setup.

Use the existing `setup.sh` registration and `start_runners.sh` tmux workflow.
Keep listeners stopped until the new runner inventory/profile is merged.
After merge, start them with:

```sh
bash start_runners.sh 0 8 /home/ext-cjquilici/gharunners-mi325x-amd mi325x-amd-runners
```

The explicit session name isolates these runners from MI300X. Do not use the
default `github-actions` tmux session on this shared host: the existing pool
may already own it. No custom runner service is required.

Run one dashboard collector per pool with distinct environment files and
service names. The MI325X collector must select only `MI325X-UBUNTU` for both
nodes and jobs; the MI300X collector must retain only `MI300X-UBUNTU`.
`quanta-ccs-aus-k11-45` is included in the nine-node pool. The provider validated
it for single-node use but had not yet qualified its multi-node fabric at
handoff; GPU enumeration alone does not validate cross-node collectives.

### CoreWeave A100 outside the priority controller

`a100-cw` is a two-node CoreWeave SUNK cluster with eight A100 80 GB GPUs per node (Slurm
partition `a100`, account `cw-sup`). Runners `a100-cw_00` and `a100-cw_01` run as `oren` on
the login pod, under `/mnt/home/oren/gharunners/gharunnerNN/actions-runner`, in the default
`github-actions` tmux session. Provision with `setup.sh` and tags
`slurm,a100,a100-cw,cluster:a100-cw`. The login node is a Kubernetes pod without systemd, so
start the listeners again after a pod restart:

```sh
bash ~/gharunners/start_runners.sh 0 1 ~/gharunners
```

Caches live on the shared `/mnt/data` volume: `hf-hub-cache`, `aiperf-cache` and `squash`.
A video job downloads a missing model snapshot into `hf-hub-cache` from the login pod before it
submits; H3 takes about 355 GB.
Image imports run on a compute node; the login pod cannot write enroot's default paths.

The cluster runs no Slurm collector, so the priority controller has no telemetry for it and
fences both runners with `ci-slurm-unavailable`. Its benchmark jobs skip admission instead:
`benchmark-tmpl.yml` requests the job's runner label alone (`a100`, `cluster:a100-cw` or a
node name) and GitHub dispatches each job to an idle runner. Every single-node job takes a
whole node, so two runners match the two nodes and Slurm queues anything beyond that. The
other workflows (profiling, SpeedBench, multi-node) keep their admission labels and cannot
run here. Deploy a collector and remove that exception before the cluster shares capacity
with multi-node or externally submitted work.

### CoreWeave RTX PRO 6000 outside the priority controller

`rtx6000pro-cw` is a one-node CoreWeave SUNK cluster with eight RTX PRO 6000 Blackwell Server
Edition 96 GB GPUs (Slurm partition `rtx6000-bw`, account `cw-sup`). Runner `rtx6000pro-cw_00`
runs as `wenyao` on the login pod, under `/mnt/home/wenyao/gharunners/gharunner00/actions-runner`,
in the default `github-actions` tmux session. Provision with `setup.sh` and tags
`slurm,rtx6000pro,cluster:rtx6000pro-cw`.

The cluster is set up like `a100-cw` above: caches on `/mnt/data`, image imports on the compute
node, and a listener to start again after a pod restart:

```sh
bash ~/gharunners/start_runners.sh 0 0 ~/gharunners
```

It runs no Slurm collector either, so `benchmark-tmpl.yml` requests a `cluster:rtx6000pro-cw` or
node-name label alone. Target `cluster:rtx6000pro-cw` in a config, not the `rtx6000pro` SKU:
`rtx6000pro-exo` shares that SKU with four GPUs per node and goes through admission.

### Exo Labs RTX workstations

`rtx5090-exo` (two RTX 5090 32 GB GPUs, Slurm partition `rtx5090`) and `rtx6000pro-exo`
(four RTX PRO 6000 Blackwell Max-Q 96 GB GPUs, partition `rtxpro6000`) are single-node Slurm
workstations lent by Exo Labs. Each host is both the login and the compute node, so the runner
home and every cache sit on its local disk under `/home/inferencex`. One runner per host,
`rtx5090-exo_00` or `rtx6000pro-exo_00`, runs as `inferencex` in the default `github-actions`
tmux session. Provision with tags `slurm,rtx5090,cluster:rtx5090-exo` or
`slurm,rtx6000pro,cluster:rtx6000pro-exo`.

The hosts reach the internet only through an HTTP proxy set in `/etc/environment`. An SSH login
shell loads it, so runners started from one with `start_runners.sh` inherit it, and their Slurm
jobs inherit it from the runner. A systemd unit does not read that file: the dashboard collector
units load it with `EnvironmentFile=-/etc/environment`, and without it name resolution fails.

Both hosts run the dashboard collector, so the priority controller admits their jobs like any
other cluster. The RTX 5090 host holds neither H3 nor Wan2.2 in bf16 across its 64 GB, so no
video config targets that two-card host.

### Exo eight-GPU RTX 5090

Use `cluster:rtx5090-exo8` for the eight-card VideoGenX rows. Its only runner
is `rtx5090-exo8_00`. Leave the generic `rtx5090` label on the two-card host.
Keep priority admission enabled. Before a sweep, verify the controller sees
current Slurm telemetry and can assign an exclusive job to the new runner.

The video service and DCGM exporter bind to the Docker bridge address, `172.17.0.1`, so neither
port is open on the host's other interfaces. `network-interface: docker0` gives the client and the
power collector the same address. Confirm that `docker0` has it. The cluster record turns off the image's
driver check, so also confirm that the driver is 580 or newer, which CUDA 13 images need.
The launcher downloads both pinned snapshots into the hub cache when they are missing.
The [private launch template](rtx5090-exo8/run.sh.in)
uses campaign-local inputs, including a host mapping and a launcher wrapper.
The [Slurm job 15 template](rtx5090-exo8/job-15.sbatch.in) shows the generated
allocation and orchestrator command for Wan2.2 on vLLM-Omni. Both templates
omit site paths and addresses. They document the pilot only. Generate a fresh
job through the [VideoGenX workflow](../../../video-generation/SUBMITTING.md)
so its bound settings, checksums and run identity belong to the new sweep.

The login node (where the runners live) and the Slurm compute nodes (where benchmarks
run) exchange everything through the filesystem, so every path the CI touches must be
visible from the compute node that the job lands on. Each path must either live on
**shared storage** or **exist identically on every compute node**, such as local
NVMe at the same mount point. There are four classes of paths to set up per cluster.
The host side of each is defined in that cluster's `clusters.<id>` record in `configs/runners.yaml`:

1. **Runner home / `_work` directories** must be on shared storage (see Prerequisites).
   The job checkout, scripts, and result artifacts live here and are bind-mounted into
   the benchmark container (`$GITHUB_WORKSPACE`).
2. **HF hub cache.** The workflows set the *container-side* path globally
   (`HF_HUB_CACHE=/mnt/hf_hub_cache/` in `benchmark-tmpl.yml`). The launcher mounts the
   cluster's *host* `slurm.volumes.hf-hub-cache` over it. Examples in use:
   `/data/home/sa-gha-runner/gharunners/hf-hub-cache` (h100-dsxe, shared),
   `/mnt/vast/gharunner/hf-hub-cache` (CoreWeave, shared VAST),
   `/raid/inferencex/models/hub` (mi300x-amd, node-local at the same path on every node, but
   each node downloads its own copy, so prefer shared storage where available).
3. **Pre-staged model weights.** Large models are not downloaded from HF in CI. The
   cluster's `slurm.volumes` and `models.entries` name the per-cluster staging directories
   (e.g. `/scratch/models/...` on b200-nscale, `/data/models/...` on b300,
   read-only `/scratch/models/` on b300 multinode). Bringing up a new model on a
   cluster means staging the weights there first.
4. **Squash images.** The launcher `enroot import`s each Docker image once into a
   `.sqsh` file under the cluster's `slurm.squash.dir` (e.g. `/data/home/sa-shared/containers` on
   b200-nscale, `/mnt/lustre01/users-public/sa-shared`
   on gb200), then launches with `--container-image=<file>.sqsh`. This must be on shared
   storage because pyxis reads the file on the **compute** node, and it lets concurrent
   jobs reuse one import instead of each pulling the registry image. Note
   `ENROOT_CACHE_PATH` (import scratch space) defaults under `$HOME/.cache/enroot`.

Size accordingly: weights run hundreds of GB to TB per model, `.sqsh` files are
~20–40 GB each and accumulate one per image tag (clean old tags periodically), and the
HF cache grows with datasets/tokenizers.

When provisioning a **new cluster**, decide these locations up front and encode them in
the new `clusters.<id>` record.

## Gotchas

- **Runners do not survive reboots.** They run via `./run.sh` in tmux, not as a systemd
  service. After node maintenance, re-run `start_runners.sh` (it kills and recreates
  the session, which is safe for idle runners).
- **Large fleets vs. tmux panes:** `start_runners.sh` puts every runner in one tiled
  window. With ~15+ runners, panes can get too small and `split-window` may fail with
  `no space for new pane`. Split into ranges across multiple sessions via the optional
  `SESSION_NAME` argument.
- **Removing runners:** from the runner directory, stop the process and run
  `./config.sh remove --token <removal-token>` (token from the runners settings page).
  Remember to also delete the name from the matching `labels` entry in `configs/runners.yaml`.

## Record the cluster in the team canvas (SemiAnalysis only)

There is an internal **InferenceX Clusters** Slack canvas that tracks every cluster's
hardware, node count, login address, runner user, runner directory, and per-node host RAM.
The link is intentionally not stored in this repo. **If you are a SemiAnalysis employee,
ask the user for the Slack link to the InferenceX Clusters canvas.**

**If you have authenticated access to that canvas, add the corresponding cluster
information to it** after provisioning. Add a new row to the Clusters table and the
Host-RAM table, along with any access notes (jumpbox, non-Slurm/bare-metal, Tailscale,
etc.). Keep the canvas consistent with
[`configs/runners.yaml`](../../configs/runners.yaml) and the live
[runners settings page](https://github.com/SemiAnalysisAI/InferenceX/settings/actions/runners),
which remain the sources of truth.

- If you **do not** have access to that canvas, ignore this step.
- If you **don't have a Slack integration available**, or you're otherwise **unsure
  whether you have access**, **confirm with the user** before attempting it. Don't guess.

> Note for agents: editing this canvas via the Slack `update_canvas` tool has a data-loss
> footgun. Replacing a table section leaves a stray empty table, and replacing a
> non-header section can swallow trailing content. Prefer a full-document replace
> (reconstructed from a fresh read, omitting the leading `# InferenceX Clusters` H1) and
> re-read the canvas afterward to verify.
