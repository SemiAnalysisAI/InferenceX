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
| `--cpu-and-dram-measured-power-per-socket` | Measured CPU and DRAM watts per socket; from ACPI `Grace Power Socket` on GB200/GB300 NVL72, or the ACPI Vera socket total on VR200 NVL72 |
| `--cpu-measured-power-per-socket` | Measured CPU-only watts per socket, excluding DRAM; currently available from RAPL package power on HGX |
| `--system` | Required system from the table below |
| `--model` | `oss` (default) or `example` |
| `--workload` | `fixed-seq-len` (default), `agentic`, or `agentic-cpu-offloading` |
| `--scale-out-enabled` | Activate NICs and external switches; alias `--using-scale-out`; default off |
| `--systems` | OSS model quantity of the selected chassis or rack; default 1 |
| `--power-breakdown-per-chassis` | OSS model nested BoM for one chassis or rack, followed by cluster totals |
| `--help` | List options, systems, and models |

### Measured Grace socket

`--cpu-and-dram-measured-power-per-socket` takes measured CPU-plus-DRAM watts per socket. The currently available rack-scale source is the per-socket average of the ACPI `Grace Power Socket` sensor. A PowerX `avg_cpu_socket_power_w` qualifies for that use only when `power_audit.cpu.sensor_kind` is `grace_socket`. Never pass DCGM field 1130 (`CPU<n>:cpuPowerUsageW`) as a CPU-plus-DRAM measurement: it is the CPU rail alone and misses SysIO, LPDDR5X and regulator loss, about 50 W per socket on GB300.

For Grace Hopper/Blackwell superchips, the [NVIDIA Grace power guide](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/power-thermals.html) defines this sensor only as "Power of Grace socket." The model treats it as CPU and SysIO rails, LPDDR5X and socket regulator loss. This follows from the guide's statement that the socket total includes DRAM power and regulator loss, and from a measured GB300 remainder of about 42 W above CPU plus SysIO. GB200 firmware that reported the extra regulator rail only in module power under-reports the socket. The model also assumes that the sensor sits downstream of the compute-tray DC/DC converter.

On every Grace socket (36 per rack), the value replaces the modeled `GraceCPU` and `LPDDR5XMemory` lines with one `Grace socket (measured)` line; no Grace-side loss is added. It is also the only way to model the library's idle workload state on these racks: Grace has no calibrated idle profile, so idle without a measured socket raises, and idle tray fans take LPDDR5X at 0 GB/s as air heat. Tray DC/DC loss, fans, power shelves and facility power through PUE respond to the new load. NICs, optics, NVMe drives and NVSwitch trays do not depend on it. Tray fans take only the workload's modeled LPDDR5X share as air heat and treat the rest of the socket, including regulator loss, as cold-plate heat; routing all ~42 W to air would add up to about 0.5 kW of rack IT power.

The input is also supported on HGX: it replaces both modeled `X86CPU` and `DDR5DIMM` power for the two CPU sockets, with the DIMMs apportioned across them. Fan draw and PSU loss respond, while fan sizing stays modeled. No qualified CPU-and-DRAM socket measurement is currently available for HGX. `--model=example` rejects this input because it has no CPU or DRAM inventory; negative and non-finite values are invalid.

```bash
python -m power_model --system=gb200 --gpu-level-power-per-gpu=594.191 \
  --cpu-and-dram-measured-power-per-socket=98.066 --power-breakdown-per-chassis
```

### VR200 NVL72

`--system=vr200` models one Vera Rubin NVL72 rack. Sources: the [NVIDIA reference architecture](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware), the [DGX VR NVL72 user guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html), the [NVIDIA Vera Rubin POD blog](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer) for fanless trays, SemiAnalysis [Vera Rubin Extreme Co-Design](https://newsletter.semianalysis.com/p/vera-rubin-extreme-co-design-an-evolution) for the tray modules, and readings on vr200-nv on 2026-12-17.

- **Compute tray, 18 per rack.** Two boards of one Vera CPU and two Rubin GPUs, four Orchid modules, one E1.S boot drive and one BlueField-4 DPU. The tray has no fans. The GPU rating is 2,300 W, the measured power limit.
- **Orchid module, 4 per tray.** Two ConnectX-9 SuperNICs with one 800G optic each and one E1.S data drive, so 8 SuperNICs and 1.6 Tb/s per GPU. The NVIDIA reference architecture counts the same 4 modules of 2 SuperNICs with one data drive each. No source places the boot drive, so it sits at tray level.
- **NVLink switch tray, 9 per rack.** Four NVLink 6 switch ASICs per tray and no fans. Each ASIC is 290 W, the midpoint of a SemiAnalysis first-principles estimate of 280-300 W for 28.8 Tb/s per direction; NVIDIA publishes no figure.
- **Power shelves.** Four 110 kW shelves, each with six 18.3 kW PSUs, feed a 54 V bus. Three surviving shelves (N+1, 329.4 kW) must carry the load. NVIDIA states no redundancy, but N+N (219.6 kW) is below the [227 kW rack TDP](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware).
- **Assumed equal to GB300 until measured.** The ConnectX-9 (30 W idle, 50 W active; its [hardware manual](https://networking-docs.nvidia.com/connectx9hw/hardware-installation) lists 75 W slot power as an upper bound), both converter curves and the Titanium shelf curve.
- **E1.S drives.** 5 W each in every state, 0.45 kW per rack. Each tray has four Gen6 E1.S data drives and one Gen5 E1.S boot drive ([tuning guide](https://docs.nvidia.com/dccpu/vera-mn-perf-tuning-guide/system.html)); NVIDIA names no model. 5 W is the idle figure of a Gen5 E1.S datasheet ([Solidigm D7-PS1010](https://www.solidigm.com/products/data-center/d7/ps1010.html): 5 W idle, 23 W active); the Gen6 [Micron 9650](https://www.micron.com/9650) publishes 18 W sequential read and 25 W maximum but no idle. The drives hold a dataset cache and the OS, so serving loaded weights leaves them idle. At the 25 W E1.S maximum they would draw 2.25 kW per rack.
- **Switch-tray management CPU.** 45 W, the GB300 EPYC Embedded 3151 budget. The [user guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html) lists a BMC and a CPU ERoT per switch tray, so a CPU runs NVOS there, but no public NVIDIA source names it. The BMC, its DRAM and NVOS storage are not modeled.
- **Scale-out switches.** 6.75 generic 51.2T Ethernet switches per rack. The rule that gives GB300 its 3.375 for 72 800G endpoints (three switch ports per endpoint in a non-blocking two-tier fabric, 64 ports per switch) gives 6.75 for VR200's 144 SuperNICs.
- **BlueField-4 DPU.** 150 W in every state, the [BlueField-3 controller maximum](https://docs.nvidia.com/networking/display/bf3dpucontroller/specifications); BlueField-4 has no public figure. The GB200 and GB300 models omit their trays' BlueField-3, so a cross-generation comparison carries 2.7 kW per rack on VR200 for the DPU alone.
- **Assumed sizing.** The 12 kW tray converter sits above four 2,300 W GPUs plus the other tray loads.
- **Rack totals.** Rack AC before networking and PUE is 65.5 kW at 430 W per GPU and 209.3 kW at 2,300 W per GPU (fixed-seq-len, scale-out off), under the 227 kW TDP. Scale-out networking adds 10.1 kW idle or 12.6 kW active.
- **Not modeled.** The two management top-of-rack switches, as on GB200 and GB300. VR200 has no `Other module power` line, because NVML module power is unavailable there and the remainder cannot be measured.

### Measured Vera socket

On `--system=vr200` (Vera Rubin NVL72), `--cpu-and-dram-measured-power-per-socket` takes the per-socket average of the ACPI `Total Input Power in uW socket N` meter. A PowerX `avg_cpu_socket_power_w` qualifies only when `power_audit.cpu.sensor_kind` is `vera_socket`; never pass a `grace_socket` value to VR200 or a `vera_socket` value to GB200/GB300.

- **What it covers.** The total includes at least the `CPU Rail Input`, `SOC Rail Input` and `DRAM Input` meters. Measured idle on vr200-nv on 2026-12-17, the total read 165-196 W per socket, 68-110 W above those three inputs. That remainder is unattributed, and the model does not split it.
- **What it replaces.** On all 36 sockets, the value replaces the modeled `Vera socket` line with one `Vera socket (measured)` line. Tray DC/DC loss, power shelves and facility power through PUE respond to it.
- **CPU-only input.** VR200 rejects `--cpu-measured-power-per-socket` on its own, because no Vera DRAM model exists to add back.
- **Without a measurement.** The modeled `Vera socket` is 184 W in the idle workload state, the mean of the idle samples, and 194 W in every serving state. Serving is not yet measured, so 194 W is the idle mean plus 10 W, the midpoint of the 8-12 W that load moves the measured Grace socket. The 350 W [Vera CPU power](https://docs.nvidia.com/dccpu/vera-perf-tuning-guide/vera-cpu-and-superchip.html) NVIDIA lists (OEM configurable 250-450 W) is the upper bound; it would add 5.6 kW of socket load per rack.

### NVL72 other module power

Each GB200 and GB300 Bianca board carries an `Other module power` line of 39.3 W: the board's NVML module power less both GPUs' power and the Grace socket meter, the median of 12 published AgentX points (40.2 W on 13 held-out points). It sits downstream of the tray converter, so converter loss, power shelves and PUE respond to it, and it counts as cold-plate heat. The line is the same in every workload state. HGX and AMD systems have no such line.

### Measured x86 CPU

`--cpu-measured-power-per-socket` takes measured CPU-only watts per socket. The currently available HGX source is RAPL package power: compute each socket's `package-N` energy delta over the measurement window, divide it by the window length, and average across sockets. Pass package power only. Do not add a RAPL DRAM domain on Intel hosts, because the model keeps DIMMs modeled. AMD EPYC exposes no RAPL DRAM domain.

On each HGX chassis, the value replaces the modeled `X86CPU` line for both sockets with a `CPU` line of measured provenance. The `DDR5DIMM` line stays modeled, as do NICs, optics, NVMe drives and PCIe switches. The measured CPU is part of the chassis DC load, so fan draw, PSU loss and facility power through PUE respond to it. Fan sizing still uses the modeled design-state CPU.

The input is also supported on rack-scale Grace systems: it replaces modeled `GraceCPU` power for all 36 sockets while LPDDR5X stays modeled. The input must exclude DRAM. No qualified CPU-only socket measurement is currently available for these racks. When both inputs are provided, HGX uses the CPU-only input and rack-scale systems use the CPU-and-DRAM input. `--model=example` rejects the input; negative and non-finite values are invalid.

AMD Zen RAPL has not been validated against wall power, and Schöne et al. (TU Dresden, 2021) found Zen 2 RAPL inaccurate. The model labels the value as measured with that caveat.

```bash
python -m power_model --system=mi355 --gpu-level-power-per-gpu=612.5 \
  --cpu-measured-power-per-socket=180 --power-breakdown-per-chassis
```

## License

`power_model` is licensed under GPL-3.0-only (see [LICENSE](LICENSE)), unlike the repository's Apache-2.0 root license.
