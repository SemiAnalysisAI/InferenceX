# InferenceX Power Model (Beta Experimental)

On most publicly accessible clusters, only GPU-level power telemetry is available. This model takes a pragmatic approach to estimating total power draw by combining that telemetry with estimates for the remaining components and overheads.

## Install

Requires Python 3.12 or newer. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m power_model --help
```

## Run

```bash
python -m power_model --gpu-level-power-per-gpu=400 --system=h100 \
  --workload=agentic-cpu-offloading --scale-out-enabled --power-breakdown-per-chassis
```

## CLI

| Option | Meaning |
| --- | --- |
| `--gpu-level-power-per-gpu` | Required actual GPU electrical watts per GPU; underscore spelling also accepted |
| `--cpu-and-dram-measured-power-per-socket` | Measured CPU and DRAM watts per socket; currently available from ACPI `Grace Power Socket` on rack-scale GB200/GB300 NVL72 |
| `--cpu-measured-power-per-socket` | Measured CPU-only watts per socket, excluding DRAM; currently available from RAPL package power on HGX |
| `--system` | Required system from the table below |
| `--model` | `oss` (default) or `example` |
| `--workload` | `fixed-seq-len` (default), `agentic`, or `agentic-cpu-offloading` |
| `--scale-out-enabled` | Activate NICs and external switches; alias `--using-scale-out`; default off |
| `--pue-preset` | Facility PUE from the [presets](#facility-pue-presets), applied whatever the system's cooling; by default the system's cooling decides |
| `--systems` | OSS model quantity of the selected chassis or rack; default 1 |
| `--power-breakdown-per-chassis` | OSS model nested BoM for one chassis or rack, followed by cluster totals |
| `--help` | List options, systems, models, and PUE presets |

### Measured Grace socket

`--cpu-and-dram-measured-power-per-socket` takes measured CPU-plus-DRAM watts per socket. The currently available rack-scale source is the per-socket average of the ACPI `Grace Power Socket` sensor. A PowerX `avg_cpu_socket_power_w` qualifies for that use only when `power_audit.cpu.sensor_kind` is `grace_socket`. Never pass DCGM field 1130 (`CPU<n>:cpuPowerUsageW`) as a CPU-plus-DRAM measurement: it is the CPU rail alone and misses SysIO, LPDDR5X and regulator loss, about 50 W per socket on GB300.

For Grace Hopper/Blackwell superchips, the [NVIDIA Grace power guide](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/power-thermals.html) defines this sensor only as "Power of Grace socket." The model treats it as CPU and SysIO rails, LPDDR5X and socket regulator loss. This follows from the guide's statement that the socket total includes DRAM power and regulator loss, and from a measured GB300 remainder of about 42 W above CPU plus SysIO. GB200 firmware that reported the extra regulator rail only in module power under-reports the socket. The model also assumes that the sensor sits downstream of the compute-tray DC/DC converter.

On every Grace socket (36 per rack), the value replaces the modeled `GraceCPU` and `LPDDR5XMemory` lines with one `Grace socket (measured)` line; no Grace-side loss is added. Tray DC/DC loss, fans, power shelves and facility power through PUE respond to the new load. NICs, optics, NVMe drives and NVSwitch trays do not depend on it. Tray fans take only the workload's modeled LPDDR5X share as air heat and treat the rest of the socket, including regulator loss, as cold-plate heat; routing all ~42 W to air would add up to about 0.5 kW of rack IT power.

The input is also supported on HGX: it replaces both modeled `X86CPU` and `DDR5DIMM` power for the two CPU sockets, with the DIMMs apportioned across them. Fan draw and PSU loss respond, while fan sizing stays modeled. No qualified CPU-and-DRAM socket measurement is currently available for HGX. `--model=example` rejects this input because it has no CPU or DRAM inventory; negative and non-finite values are invalid.

```bash
python -m power_model --system=gb200 --gpu-level-power-per-gpu=594.191 \
  --cpu-and-dram-measured-power-per-socket=98.066 --power-breakdown-per-chassis
```

### Measured x86 CPU

`--cpu-measured-power-per-socket` takes measured CPU-only watts per socket. The currently available HGX source is RAPL package power: compute each socket's `package-N` energy delta over the measurement window, divide it by the window length, and average across sockets. Pass package power only. Do not add a RAPL DRAM domain on Intel hosts, because the model keeps DIMMs modeled. AMD EPYC exposes no RAPL DRAM domain.

On each HGX chassis, the value replaces the modeled `X86CPU` line for both sockets with a `CPU` line of measured provenance. The `DDR5DIMM` line stays modeled, as do NICs, optics, NVMe drives and PCIe switches. The measured CPU is part of the chassis DC load, so fan draw, PSU loss and facility power through PUE respond to it. Fan sizing still uses the modeled design-state CPU.

The input is also supported on rack-scale Grace systems: it replaces modeled `GraceCPU` power for all 36 sockets while LPDDR5X stays modeled. The input must exclude DRAM. No qualified CPU-only socket measurement is currently available for these racks. When both inputs are provided, HGX uses the CPU-only input and rack-scale systems use the CPU-and-DRAM input. `--model=example` rejects the input; negative and non-finite values are invalid.

AMD Zen RAPL has not been validated against wall power, and Schöne et al. (TU Dresden, 2021) found Zen 2 RAPL inaccurate. The model labels the value as measured with that caveat.

```bash
python -m power_model --system=mi355 --gpu-level-power-per-gpu=612.5 \
  --cpu-measured-power-per-socket=180 --power-breakdown-per-chassis
```

### Facility PUE presets

Facility power is IT power times PUE. With no preset, the PUE follows the system's cooling: 1.3 for air-cooled HGX chassis and 1.1 for liquid-cooled NVL72 racks. `--pue-preset` applies one named PUE instead, so the same preset on every system compares them under one site assumption. `cooling_mode` in the output still reports the system's cooling.

| Preset | PUE | Evidence |
| --- | --- | --- |
| `liquid-default` | 1.10 | Assumed |
| `air-default` | 1.30 | Assumed |
| `openai-2026-implied` | 1.16 | Inference |
| `uptime-2025-average` | 1.54 | Measured |

- `liquid-default` and `air-default` are the model's defaults for liquid-cooled and air-cooled systems. Neither value has a public source.
- `openai-2026-implied` comes from [Inference Water and Energy Use](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf) (OpenAI, December 2026). Its mean ChatGPT or Codex query in July 2026 used 2.9 Wh, of which 2.5 Wh was IT energy, and 2.9 ÷ 2.5 = 1.16. The paper states no PUE, and both figures are rounded, so the ratio lies between 1.118 and 1.204.
- `uptime-2025-average` is the weighted average annual PUE that 681 respondents reported in the [Uptime Institute Global Data Center Survey 2025](https://datacenter.uptimeinstitute.com/rs/711-RIA-145/images/2025.Annual.Survey.Report.pdf). It is an industry-wide figure, not one for AI sites.

Each evidence label says how the value was obtained:

- Measured: reported by data center operators.
- Modelled: computed by a model.
- Assumed: chosen without a public source.
- Inference: derived from published figures that do not state the value.

A chosen preset appears as `pue_preset` in the JSON output, and the per-chassis breakdown prints the preset, its evidence label and its source under the PUE. Without a preset, both outputs omit them.

In Python, pass `pue_preset` to `create_power_model`. `power_model.cooling.PUE_PRESETS` holds each preset's value, label, evidence and source, and `DEFAULT_PUE_PRESET` names the preset behind each cooling mode's default.

```bash
python -m power_model --system=gb300 --gpu-level-power-per-gpu=594.191 \
  --pue-preset=uptime-2025-average --power-breakdown-per-chassis
```

## License

`power_model` is licensed under GPL-3.0-only (see [LICENSE](LICENSE)), unlike the repository's Apache-2.0 root license.
