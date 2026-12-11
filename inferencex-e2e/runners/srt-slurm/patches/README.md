# srt-slurm patches

As shown in the [CODEOWNERS](../../../../.github/CODEOWNERS) file, InferenceX core maintainers control the patches here, so there is ZERO dependency on upstream srt-slurm NVIDIA maintainers for any srt-slurm patch, ensuring that InferenceX is vendor neutral. srt-slurm allows for declarative YAML launching instead of the previous unmaintainable, low-quality pile of 1000+ bash scripts.

The srt driver ([`infx/launch/drivers/srt/checkout.py`](../../../infx/launch/drivers/srt/checkout.py)) applies every `*.patch` here to the job's srt-slurm clone after checking out the pinned submodule.

Each patch backports an upstream fix that the shared submodule pin does not include. Once the pin includes the fix, delete the patch and its row.

| Patch | Upstream PR | Fix |
|-------|-------------|-----|
| `573-participating-gpus.patch` | [NVIDIA/srt-slurm#573](https://github.com/NVIDIA/srt-slurm/pull/573) | Record only the GPUs workers occupy on a worker node; an exclusive node's exporter (DCGM or AMD) reports every GPU, which the collector otherwise flags as `unexpected_device`. The pin includes #573, but upstream merged a different design: it keeps every row and excuses idle worker-node GPUs only after a DCGM worker GPU UUID probe. [`infx/results/power/multinode.py`](../../../infx/results/power/multinode.py) does not apply that excusal yet, so keep this filter until it does. The filter also drops an exclusive service-pool node's unplanned exporter rows, so a recipe whose `gpus_per_node` is below the node's physical GPU count still validates. |
| `901-extra-gpu-metrics.patch` | pending | Keep further per-GPU exporter series and labels, such as the device's energy counter, power limits, throttle counters and driver and VBIOS versions, in a new `power/extra-metrics.csv`, one row per `samples.csv` row; the pinned collector keeps only power, temperature and utilization. A `kind: dcgm` exporter block keeps DCGM's names for those unless it sets `gpu_extra_metrics` or `gpu_extra_labels`; a `kind: custom` block keeps only what it names. A series the exporter does not serve, serves twice for a GPU or serves non-finite leaves an empty cell. The file is written after the samples are flushed, so a failure there ends only the extra file and changes no `samples.csv`, `manifest.json`, readiness, reason code or exit code. |
