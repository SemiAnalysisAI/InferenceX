#!/usr/bin/env bash
set -eo pipefail

# RCCL cannot reclaim scratch memory on MEC firmware older than 177 and crashes.
# See https://rocm.docs.amd.com/en/docs-6.4.3/about/release-notes.html#amdgpu-driver-updates
minimum=177
firmware=$(rocm-smi --showfw | awk '/MEC firmware version/ {print $NF}' | sort -n | head -n 1)
if [[ ! "$firmware" =~ ^[0-9]+$ || "$firmware" -lt "$minimum" ]]; then
    echo "[$(hostname -s)] MEC firmware ${firmware:-unknown} is older than $minimum" >&2
    exit 1
fi
echo "[$(hostname -s)] MEC firmware $firmware"

# A first Ergo run downloads 583 GiB to this node. Stop before that unless the disk keeps 300 GiB free.
hub=/raid/inferencex/models/hub
repo=$hub/models--Amazon-FMR--Ergo
have=$(du -s --block-size=1G "$repo" 2>/dev/null | cut -f1 || true)
free=$(df --output=avail --block-size=1G /raid/inferencex | tail -n 1 | tr -d ' ')
need=$(( 583 - ${have:-0} ))
(( need > 0 )) || need=0
echo "[$(hostname -s)] Ergo cache ${have:-0} GiB, still to download about $need GiB, free $free GiB"
if (( need > 0 && free < need + 300 )); then
    echo "[$(hostname -s)] not enough free disk for the Ergo checkpoint" >&2
    exit 1
fi
