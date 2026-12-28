"""AMD srt-slurm host hooks, run in bash on a fake host: stub tools and a remapped /proc and /sys."""

import os
import subprocess
import tempfile
from pathlib import Path

import pytest
from hypothesis import Phase, given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.repo_data

ROOT = Path(__file__).resolve().parents[3]
HOOKS = ROOT / "runners/srt-slurm/hooks"
POLLS_PER_HOUR = 360

# Sourced through BASH_ENV: the hook's /proc and /sys paths resolve under $STUB/root, its host
# tools are functions that read and record files in $STUB, and check-rdma.sh is skipped.
HOST = r"""
_host() {
    local x y
    _mapped=()
    for x; do
        case $x in
            /proc/*|/sys/*) for y in $STUB/root$x; do [[ -e $y ]] && _mapped+=("$y"); done ;;
            *) _mapped+=("$x") ;;
        esac
    done
}
awk() { _host "$@"; command awk "${_mapped[@]}"; }
grep() { _host "$@"; command grep "${_mapped[@]}"; }
sleep() { echo "$1" >> "$STUB/sleeps"; }
sync() { :; }
bash() {
    if [[ $1 == */check-rdma.sh ]]; then return 0; fi
    command bash "$@"
}
rocm-smi() {
    local poll lines g=0 v
    read -r poll < "$STUB/polls"
    echo $((poll + 1)) > "$STUB/polls"
    mapfile -t lines < "$STUB/$1"
    (( poll < ${#lines[@]} )) || poll=$((${#lines[@]} - 1))
    for v in ${lines[poll]}; do
        [[ $v == - ]] && v=
        printf 'GPU[%d]\t\t: GPU Memory Read/Write Activity (%%): 97\n' "$g"
        printf 'GPU[%d]\t\t: %s %s\n' "$g" "$STUB_LABEL" "$v"
        g=$((g + 1))
    done
}
sudo() {
    [[ $1 == -n && $2 == tee ]] || return 1
    local value
    IFS= read -r value
    printf '%s %s\n' "$3" "$value" >> "$STUB/writes"
}
"""
MEMINFO = """MemTotal: 3170000000 kB
MemFree: 3000000000 kB
MemAvailable: 3100000000 kB
HugePages_Total: 0
HugePages_Free: 0
HugePages_Rsvd: 0
HugePages_Surp: 0
Hugetlb: 0 kB
"""


def run_hook(script: str, stub: Path, readings: list[list], label: str, **env: str):
    """Run ``script`` with rocm-smi answering one ``readings`` row per call, the last row repeating."""
    for name in ("proc/sys/vm", "sys/devices/system/node/node0"):
        (stub / "root" / name).mkdir(parents=True)
    (stub / "root/proc/meminfo").write_text(MEMINFO)
    (stub / "root/sys/devices/system/node/node0/meminfo").write_text("Node 0 MemFree: 1 kB\n")
    (stub / "host.sh").write_text(HOST)
    (stub / "polls").write_text("0\n")
    (stub / "--showmemuse").write_text("".join(" ".join(map(str, row)) + "\n" for row in readings))
    (stub / "--showfw").write_text((stub / "--showmemuse").read_text())
    result = subprocess.run(
        ["bash", str(HOOKS / script)],
        env={
            "PATH": os.environ["PATH"], "BASH_ENV": str(stub / "host.sh"), "STUB": str(stub),
            "STUB_LABEL": label, "IBDEVICES": "rdma0", **env,
        },
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    record = {}
    for name in ("polls", "sleeps", "writes"):
        path = stub / name
        record[name] = path.read_text().splitlines() if path.exists() else []
    return result, record


VRAM = "GPU Memory Allocated (VRAM%):"
vram = st.one_of(st.integers(0, 12), st.integers(0, 100))


@st.composite
def vram_row(draw, gpus):
    """One poll's VRAM% per GPU, its maximum drawn from bands around the gate's thresholds."""
    top = draw(st.one_of(st.integers(0, 2), st.integers(3, 5), st.integers(6, 10), st.integers(11, 100)))
    row = draw(st.lists(st.integers(0, top), min_size=gpus, max_size=gpus))
    row[draw(st.integers(0, gpus - 1))] = top
    return row


@st.composite
def dirty_polls(draw):
    """VRAM% rows for a node that never drains: each poll has a GPU above 2%."""
    gpus = draw(st.integers(1, 8))
    dirty = []
    for _ in range(draw(st.integers(1, 4))):
        row = draw(st.lists(vram, min_size=gpus, max_size=gpus))
        row[draw(st.integers(0, gpus - 1))] = draw(st.integers(3, 100))
        dirty.append(row)
    return [dirty[poll % len(dirty)] for poll in range(POLLS_PER_HOUR + 1)]


@settings(max_examples=20)
@given(gpus=st.integers(1, 8), data=st.data())
def test_mi355x_setup_waits_while_any_gpu_holds_vram_and_starts_once_every_gpu_reads_clean(gpus, data):
    readings = data.draw(st.lists(vram_row(gpus), min_size=1, max_size=8))
    readings.append([0] * gpus)
    first_clean = next(poll for poll, values in enumerate(readings) if max(values) <= 2)
    with tempfile.TemporaryDirectory() as tmp:
        result, record = run_hook("mi355x-amds/setup.sh", Path(tmp), readings, VRAM)

    assert result.returncode == 0, result.stdout + result.stderr
    assert record["polls"] == [str(first_clean + 1)]
    assert len(record["sleeps"]) == first_clean


@settings(max_examples=1, phases=[Phase.generate])
@given(readings=dirty_polls())
def test_mi355x_setup_fails_a_node_that_never_drains_after_an_hour_of_polls(readings):
    with tempfile.TemporaryDirectory() as tmp:
        result, record = run_hook("mi355x-amds/setup.sh", Path(tmp), readings, VRAM)

    assert result.returncode != 0
    assert record["polls"] == [str(POLLS_PER_HOUR)]
    assert len(record["sleeps"]) == POLLS_PER_HOUR
    assert record["writes"] == []


@settings(max_examples=10)
@given(kv=st.sampled_from([None, "none", "dram", "nvme", "dram-nvme"]))
def test_mi355x_setup_drops_the_page_cache_exactly_when_a_dram_kv_tier_is_in_use(kv):
    with tempfile.TemporaryDirectory() as tmp:
        result, record = run_hook(
            "mi355x-amds/setup.sh", Path(tmp), [["0"]], VRAM, **({} if kv is None else {"KV_OFFLOADING": kv}),
        )  # fmt: skip

    assert result.returncode == 0, result.stdout + result.stderr
    dropped = any(write.startswith("/proc/sys/vm/drop_caches ") for write in record["writes"])
    assert dropped == ("dram" in (kv or "").split("-"))


current_firmware = st.integers(177, 260).map(str)
firmware_reading = st.one_of(
    st.integers(100, 260).map(str), st.sampled_from(["N/A", "", "unknown", "0x1c", "177.1"]),
)


@settings(max_examples=30)
@given(
    readings=st.one_of(
        st.lists(current_firmware, min_size=1, max_size=8),
        st.lists(firmware_reading, min_size=1, max_size=8),
    )
)
def test_mi300x_setup_admits_a_node_only_when_every_gpu_reports_mec_firmware_177_or_newer(readings):
    with tempfile.TemporaryDirectory() as tmp:
        result, _ = run_hook(
            "mi300x-amd/setup.sh", Path(tmp), [[reading or "-" for reading in readings]],
            "MEC firmware version:",
        )  # fmt: skip

    admitted = all(reading.isdigit() and int(reading) >= 177 for reading in readings)
    assert (result.returncode == 0) == admitted, result.stdout + result.stderr
