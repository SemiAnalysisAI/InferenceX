#!/usr/bin/env bash
set -eo pipefail

source /infmax-workspace/benchmarks/check_env.sh
# TILERT_VERSION names the tilert wheel this recipe pins (the master's router version is the
# Dynamo version, which srt-slurm installs from the recipe's dynamo.source.wheel).
check_env_vars TILERT_VERSION TILERT_ROLE
case "$TILERT_ROLE" in
    prefill|decode|frontend) ;;
    *) echo "Unknown TileRT role: $TILERT_ROLE" >&2; exit 1 ;;
esac

# Every node pulls several GB of Torch / CUDA wheels at once; a download that arrives corrupted
# fails pip's hash check (seen on the six-node decode), so retry before failing the role.
pip_retry() {
    local attempt
    for attempt in 1 2 3 4; do
        python3 -m pip "$@" && return 0
        echo "pip $1 failed (attempt $attempt of 4); retrying" >&2
        sleep $((attempt * 15))
    done
    return 1
}

# srtctl pip-installs ai-dynamo in every role right after this script (worker preamble:
# bash <this script> && the install, flock-wrapped on the Python prefix with a completion
# sentinel). One corrupted pypi.nvidia.com wheel download has killed eval jobs (pip hash
# mismatch, a different wrong hash each time), so run the same install here first, with
# retries, and leave the sentinel for srtctl's wrapper to skip. PIP_BREAK_SYSTEM_PACKAGES
# (decode's apt Python is externally managed) reaches the install from the recipe's worker
# env; this script is a bash child, so an export here would not reach srtctl's own
# install either.
dynamo_preinstall() {
    if [ ! -f /srtctl-runtime/dynamo_wheels.py ] || [ -z "${DYNAMO_VERSION:-}" ]; then
        return 0  # a launch path without srtctl's dynamo wheel install
    fi
    local attempt
    DYN_LOCK_DIR="$(python3 -c 'import sys; print(sys.prefix)' 2>/dev/null || echo "${HOME:-/root}")"
    (
        flock -x 200
        if [ -f "$DYN_LOCK_DIR/.srtctl_dynamo_install.complete" ]; then
            echo 'dynamo install already completed in this environment, skipping'
            exit 0
        fi
        for attempt in 1 2 3; do
            # PIP_NO_CACHE_DIR: a retry must not reuse a corrupted download.
            if PIP_NO_CACHE_DIR=1 python3 /srtctl-runtime/dynamo_wheels.py install; then
                touch "$DYN_LOCK_DIR/.srtctl_dynamo_install.complete"
                exit 0
            fi
            echo "dynamo install failed (attempt $attempt of 3); retrying" >&2
            if [ "$attempt" -lt 3 ]; then sleep $((attempt * 10)); fi
        done
        echo "ERROR: dynamo install failed 3 times in the setup script pre-install" >&2
        exit 1
    ) 200>"$DYN_LOCK_DIR/.srtctl_dynamo_install.lock"
}

# BOOTSTRAP_TORCH=<torch spec>: the decode container is the plain CUDA runtime image (no Python
# stack); install Python, pip and the pinned official Torch wheel before tilert.
if [[ "$TILERT_ROLE" == decode && -n "${BOOTSTRAP_TORCH:-}" ]]; then
    check_env_vars TORCH_INDEX_URL
    if ! command -v python3 >/dev/null 2>&1 || ! python3 -m pip --version >/dev/null 2>&1; then
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -qq
        apt-get install -y -qq --no-install-recommends python3 python3-pip python3-dev >/dev/null
    fi
    export PIP_BREAK_SYSTEM_PACKAGES=1  # the container's own Python is the serving Python
    pip_retry install --quiet --no-cache-dir --index-url "$TORCH_INDEX_URL" "$BOOTSTRAP_TORCH"
fi

# Every role but the frontend runs the exact wheel that was tested and signed off for this
# recipe: download it, check its sha256, then use that file. A version without a pinned sha256
# here does not start.
declare -A TILERT_WHEEL_SHA256=(
    [0.2.3]=cafcdbbd22b82b56ea1318aaf7a9bc5c0b383966824b63508f0636560616d172
    [0.2.3.post1]=1f980616d2596b018e3c27ed1d0e2a9d627d7c65fcf0f12fdf2db9f5ba566b45
    [0.2.3.post2]=4eda2ec9b48d5b06343e57d2e2c230fae30dcf079ba6eed5ef073ab450378843
)
if [[ "$TILERT_ROLE" != frontend ]]; then
    want_sha=${TILERT_WHEEL_SHA256[$TILERT_VERSION]:-}
    if [[ -z "$want_sha" ]]; then
        echo "No pinned sha256 for tilert $TILERT_VERSION" >&2
        exit 1
    fi
    wheel_dir=/tmp/tilert-wheel
    pip_retry download --quiet --no-cache-dir --no-deps -d "$wheel_dir" "tilert==$TILERT_VERSION"
    tilert_wheel=$(python3 - "$wheel_dir" "$want_sha" <<'PY'
import hashlib, pathlib, sys
(wheel,) = pathlib.Path(sys.argv[1]).glob("tilert-*.whl")
got = hashlib.sha256(wheel.read_bytes()).hexdigest()
if got != sys.argv[2]:
    raise SystemExit(f"{wheel.name}: sha256 {got}, want {sys.argv[2]}")
print(wheel)
PY
    )
fi

if [[ "$TILERT_ROLE" == prefill ]]; then
    # The prefill (KV connector) runs in the prefill image and loads only tilert/pd_vllm, as a
    # namespace package, without tilert/__init__.py, which would load the decode library built
    # for another Torch. The prefill image's vLLM / Torch / serving stack stays as it is.
    pd_root=/tmp/tilert-pd-vllm
    python3 - "$tilert_wheel" "$pd_root" <<'PY'
import pathlib, sys, zipfile
wheel, root = sys.argv[1], pathlib.Path(sys.argv[2])
with zipfile.ZipFile(wheel) as z:
    z.extractall(root / "pkg", [n for n in z.namelist() if n.startswith("tilert/pd_vllm/")])
PY
    site_dir=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    echo "$pd_root/pkg" > "$site_dir/tilert-pd-vllm.pth"
    python3 -c 'import importlib.util as u; assert u.find_spec("tilert.pd_vllm.prefill_connector"), "no tilert.pd_vllm.prefill_connector"'
elif [[ "$TILERT_ROLE" == decode ]]; then
    # The tilert release carries the serving layer (PD code, its engine API and the Dynamo
    # worker registration of the decode fronts).
    pip_retry install --quiet --no-cache-dir "$tilert_wheel"
fi

# DYN_DISCOVERY_BACKEND=file (the recipe's one-line switch from etcd): every Dynamo process
# shares the DYN_FILE_KV directory, so make sure it exists before any of them starts.
if [[ "${DYN_DISCOVERY_BACKEND:-}" == file && -n "${DYN_FILE_KV:-}" ]]; then
    mkdir -p "$DYN_FILE_KV"
fi

# srt-slurm starts the decode server as `python -m ...`; the CUDA runtime decode image has
# only python3.
if ! command -v python >/dev/null 2>&1; then
    ln -sf "$(command -v python3)" /usr/local/bin/python
fi

# The prompt KV moves over the NVLink fabric inside one NVL72; no Mooncake is needed.
if [[ "$TILERT_ROLE" == decode ]]; then
    if [[ -n "${SERVE_DEPS:-}" ]]; then
        # The recipe pins the serving stack the release was gated with.
        # shellcheck disable=SC2086
        pip_retry install --quiet --no-cache-dir $SERVE_DEPS
    elif ! python3 -c 'import uvicorn' >/dev/null 2>&1; then
        pip_retry install --quiet --no-cache-dir fastapi uvicorn httpx
    fi
    if ! python3 -c 'import transformers' >/dev/null 2>&1; then
        pip_retry install --quiet --no-cache-dir 'transformers>=4.56'
    fi
fi

# TILERT_CKPT_DIR=<HF snapshot>: the wide-EP decode reads the model shape from the checkpoint's
# inference/config.json (the top-level config.json is the multimodal wrapper it rejects). The
# cluster's cache was filled without that file, so place the release's packaged copy (identical
# to the Hub file at the pinned revision) when it is missing. Write-then-rename, since every
# decode node runs this against the shared cache at once.
if [[ "$TILERT_ROLE" == decode && -n "${TILERT_CKPT_DIR:-}" ]]; then
    python3 - "$TILERT_CKPT_DIR" <<'PY'
import importlib.util, os, pathlib, shutil, sys
ckpt = pathlib.Path(sys.argv[1])
if (ckpt / "inference_config.json").exists() or (ckpt / "inference" / "config.json").exists():
    raise SystemExit(0)
spec = importlib.util.find_spec("tilert.models.dsv41_ep")
src = pathlib.Path(spec.submodule_search_locations[0]) / "configs" / "inference_config.json"
dst = ckpt / "inference" / "config.json"
dst.parent.mkdir(exist_ok=True)
tmp = dst.with_name(f".config.json.{os.uname().nodename}.{os.getpid()}")
shutil.copyfile(src, tmp)
os.replace(tmp, dst)
print(f"placed {src} at {dst}")
PY
fi

# The decode library is built against one Torch / CUDA pair; fail early on a mismatch instead of
# at the first kernel launch.
if [[ "$TILERT_ROLE" == decode ]]; then
    python3 - <<'PY'
import torch
want = "2.13.0+cu132"  # the official Torch wheel the release libtilert.so is built against
if torch.__version__ != want:
    raise SystemExit(f"decode image has torch {torch.__version__}; the tilert decode needs {want}")
PY
    # The release MoE kernels are built for one SM count (152 on GB300); a different part would
    # silently size its persistent grids wrong.
    if [[ -n "${DECODE_EXPECTED_SMS:-}" ]]; then
        python3 - <<'PY'
import os, torch
want = int(os.environ["DECODE_EXPECTED_SMS"])
got = torch.cuda.get_device_properties(0).multi_processor_count
if got != want:
    raise SystemExit(f"decode GPU has {got} SMs; this tilert build is for {want}")
PY
    fi
fi

# The retrying ai-dynamo pre-install (dynamo_preinstall above); with the sentinel in place,
# srtctl's own install right after this script skips.
dynamo_preinstall
