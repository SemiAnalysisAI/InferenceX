# srt-slurm patches

As shown in the [CODEOWNERS](../../../../.github/CODEOWNERS) file, InferenceX core maintainers control the patches here, so there is ZERO dependency on upstream srt-slurm NVIDIA maintainers for any srt-slurm patch, ensuring that InferenceX is vendor neutral. srt-slurm allows for declarative YAML launching instead of the previous unmaintainable, low-quality pile of 1000+ bash scripts.

The srt driver ([`infx/launch/drivers/srt/checkout.py`](../../../infx/launch/drivers/srt/checkout.py)) applies every `*.patch` here to the job's srt-slurm clone after checking out the pinned submodule.

Each patch backports an upstream fix that the shared submodule pin does not include. Once the pin includes the fix, delete the patch and its row.

| Patch | Upstream PR | Fix |
|-------|-------------|-----|
| `573-participating-gpus.patch` | [NVIDIA/srt-slurm#573](https://github.com/NVIDIA/srt-slurm/pull/573) | Record only the GPUs workers occupy on a worker node; an exclusive node's exporter (DCGM or AMD) reports every GPU, which the collector otherwise flags as `unexpected_device`. The pin includes #573, but upstream merged a different design: it keeps every row and excuses idle worker-node GPUs only after a DCGM worker GPU UUID probe. [`infx/results/power/multinode.py`](../../../infx/results/power/multinode.py) does not apply that excusal yet, so keep this filter until it does. The filter also drops an exclusive service-pool node's unplanned exporter rows, so a recipe whose `gpus_per_node` is below the node's physical GPU count still validates. |
| `725-nvswitch-power.patch` | [NVIDIA/srt-slurm#725](https://github.com/NVIDIA/srt-slurm/pull/725) | Record DCGM NVSwitch rail power (fields 705-707) in `power/nvswitch_samples.csv` from a separate switch exporter (`default_nvswitch_exporter`), so a host hostengine restart never stops GPU power. [`infx/results/power/nvswitch_side.py`](../../../infx/results/power/nvswitch_side.py) integrates it per node. |
| `910-tokenspeed-shared-l2-owner.patch` | pending | Resolve `{head_ip}` in TokenSpeed shared-L2 owner addresses from the allocated job head; literal addresses are unchanged. |
| `920-hf-prefetch-revision.patch` | pending | Pre-download the commit a Hub recipe pins in `identity.model.revision` (a full 40-character SHA) instead of the Hub default branch, so the prefetch caches the snapshot the workers load. Recipes without a pinned SHA are unchanged. |
