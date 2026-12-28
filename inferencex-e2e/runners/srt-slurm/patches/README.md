# srt-slurm patches

As shown in the [CODEOWNERS](../../../../.github/CODEOWNERS) file, InferenceX core maintainers control the patches here, so there is ZERO dependency on upstream srt-slurm NVIDIA maintainers for any srt-slurm patch, ensuring that InferenceX is vendor neutral. srt-slurm allows for declarative YAML launching instead of the previous unmaintainable, low-quality pile of 1000+ bash scripts.

The srt driver ([`infx/launch/drivers/srt/checkout.py`](../../../infx/launch/drivers/srt/checkout.py)) applies every `*.patch` here to the job's srt-slurm clone after checking out the pinned submodule.

Each patch backports an upstream fix that the shared submodule pin does not include. Once the pin includes the fix, delete the patch and its row.

| Patch | Upstream PR | Fix |
|-------|-------------|-----|
| `573-participating-gpus.patch` | [NVIDIA/srt-slurm#573](https://github.com/NVIDIA/srt-slurm/pull/573) | Record only the GPUs workers occupy on a worker node; an exclusive node's exporter (DCGM or AMD) reports every GPU, which the collector otherwise flags as `unexpected_device`. The pin includes #573, but upstream merged a different design: it keeps every row and excuses idle worker-node GPUs only after a DCGM worker GPU UUID probe. [`infx/results/power/multinode.py`](../../../infx/results/power/multinode.py) does not apply that excusal yet, so keep this filter until it does. The filter also drops an exclusive service-pool node's unplanned exporter rows, so a recipe whose `gpus_per_node` is below the node's physical GPU count still validates. |
| `910-tokenspeed-shared-l2-owner.patch` | pending | Resolve `{head_ip}` in TokenSpeed shared-L2 owner addresses from the allocated job head; literal addresses are unchanged. |
| `920-hf-prefetch-revision.patch` | pending | Pre-download the commit a Hub recipe pins in `identity.model.revision` (a full 40-character SHA) instead of the Hub default branch, so the prefetch caches the snapshot the workers load. Recipes without a pinned SHA are unchanged. |
| `930-atom-side-channel-ports.patch` | pending | Give each ATOM worker a block of side-channel ports, one per rank: two PP4 prefill workers on one node got 5400 and 5401, and each binds four consecutive ports from its own, so they collided. |
