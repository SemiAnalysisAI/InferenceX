#!/usr/bin/env bash
# Lend each decode node's spare host DRAM to the Mooncake Store pool after the frontend is healthy.
# Runs as a TRT-LLM recipe service on decode nodes: waits for the workers to settle, sizes one
# segment per NUMA node that has ACTIVE InfiniBand NICs, clamps the total to the job cgroup room
# and MC_LATE_DONOR_MAX_GIB, then starts one `trtllm-serve mooncake_donor` per NUMA node.
set -o pipefail
source /infmax-workspace/benchmarks/check_env.sh || exit 1
check_env_vars MC_LATE_DONOR_MASTER MC_LATE_DONOR_SETTLE_S MC_LATE_DONOR_MAX_GIB MC_LATE_DONOR_MIN_GIB \
    MC_LATE_DONOR_NUMA_FLOOR_GIB MC_LATE_DONOR_CG_MARGIN_GIB MC_LATE_DONOR_OVERHEAD_GIB \
    MC_LATE_DONOR_NICS_PER_NUMA MOONCAKE_PROTOCOL MC_LATE_DONOR_MODE

ts() { echo "[$(date +%H:%M:%S)] [m31-late-donor $(hostname -s)] $*"; }
master=${MC_LATE_DONOR_MASTER}
settle=${MC_LATE_DONOR_SETTLE_S}
cap=${MC_LATE_DONOR_MAX_GIB}
minlend=${MC_LATE_DONOR_MIN_GIB}
nfloor=${MC_LATE_DONOR_NUMA_FLOOR_GIB}
cgmargin=${MC_LATE_DONOR_CG_MARGIN_GIB}
overhead=${MC_LATE_DONOR_OVERHEAD_GIB}
nicmax=${MC_LATE_DONOR_NICS_PER_NUMA}
proto=${MOONCAKE_PROTOCOL}
srv=trtllm-serve
if [[ "${MC_LATE_DONOR_MODE}" != numa || "$proto" != rdma ]]; then
    ts "only MC_LATE_DONOR_MODE=numa over rdma is wired here; not lending"
    exit 1
fi
mkdir -p /logs/mooncake
ts "frontend healthy; settling ${settle}s before sizing"
sleep "$settle"
hn=$(hostname -s)

# Free memory per NUMA node: MemFree plus half the reclaimable (non-shmem) file cache.
declare -A nfree=() nnics=() nlend=()
for f in /sys/devices/system/node/node*/meminfo; do
    k=${f%/meminfo}; k=${k##*node}
    read -r t fr fp sh an <<< "$(awk '/MemTotal:/{t=$4} /MemFree:/{f=$4} /FilePages:/{fp=$4} /Shmem:/{s=$4} /AnonPages:/{a=$4} END{print t, f, fp, s, a}' "$f")"
    [[ -n "${t:-}" ]] && (( t > 0 )) || continue
    ts "before: NUMA $k free $(( fr / 1048576 )) GiB, file $(( fp / 1048576 )) (shmem $(( sh / 1048576 ))), anon $(( an / 1048576 )) of $(( t / 1048576 )) GiB"
    rec=$(( fp - sh )); (( rec < 0 )) && rec=0
    nfree[$k]=$(( (fr + rec / 2) / 1048576 ))
done

# Up to MC_LATE_DONOR_NICS_PER_NUMA ACTIVE InfiniBand NICs per NUMA node.
for d in /sys/class/infiniband/*; do
    [[ "$(cat "$d/ports/1/link_layer" 2>/dev/null)" == InfiniBand && "$(cat "$d/ports/1/state" 2>/dev/null)" == *ACTIVE* ]] || continue
    k=$(cat "$d/device/numa_node" 2>/dev/null); dev=${d##*/}
    [[ -n "$k" ]] || continue
    c0=${nnics[$k]:-}
    if [[ -z "$c0" ]]; then nnics[$k]=$dev; elif (( $(tr ',' '\n' <<< "$c0" | wc -l) < nicmax )); then nnics[$k]="$c0,$dev"; fi
done

# Slurm job cgroup limit and current usage.
cgmax=0; cgcur=0
j=$(awk -F: '{print $3}' /proc/self/cgroup | sed -E 's|(job_[0-9]+)/.*|\1|')
a=$(cat "/sys/fs/cgroup$j/memory.max" 2>/dev/null); b=$(cat "/sys/fs/cgroup$j/memory.current" 2>/dev/null)
[[ "$a" =~ ^[0-9]+$ ]] && cgmax=$(( a / 1073741824 ))
[[ "$b" =~ ^[0-9]+$ ]] && cgcur=$(( b / 1073741824 ))

numas=()
for k in "${!nnics[@]}"; do [[ -n "${nfree[$k]:-}" ]] && numas+=("$k"); done
if (( ${#numas[@]} == 0 )); then ts "no NUMA node with ACTIVE IB NICs; not lending"; exit 0; fi

# Plan: free - floor - overhead per NUMA node, clamped to the cgroup room and the cap.
sum=0
for k in "${numas[@]}"; do
    l=$(( nfree[$k] - nfloor - overhead )); (( l < 0 )) && l=0
    nlend[$k]=$l; sum=$(( sum + l ))
    ts "NUMA $k free ${nfree[$k]} GiB (incl. half the reclaimable file cache), floor $nfloor, plan $l GiB on ${nnics[$k]}"
done
limit=$sum
if (( cgmax > 0 )); then
    room=$(( cgmax - cgcur - cgmargin - overhead * ${#numas[@]} ))
    ts "job cgroup max $cgmax GiB, current $cgcur GiB, room for lending $room GiB (margin $cgmargin)"
    (( room < limit )) && limit=$room
fi
(( cap > 0 && cap < limit )) && limit=$cap
(( limit < 0 )) && limit=0
if (( limit < sum && sum > 0 )); then
    ts "clamping plan $sum -> $limit GiB"
    for k in "${numas[@]}"; do nlend[$k]=$(( nlend[$k] * limit / sum )); done
fi

n=0
for k in "${numas[@]}"; do
    l=${nlend[$k]}
    if (( l < minlend )); then ts "NUMA $k would lend $l GiB < min $minlend; skip"; continue; fi
    ts "NUMA $k lending $l GiB (MPOL_BIND $k, NICs ${nnics[$k]})"
    numactl --membind="$k" --cpunodebind="$k" "$srv" mooncake_donor --master_server_address "$master" \
        --segment_size "${l}GiB" --protocol "$proto" --device_name "${nnics[$k]}" \
        --run_dir /logs/mooncake --ready_file "/logs/mooncake/late_donor_${hn}_numa$k.ready" \
        --stats_interval 60 > "/logs/mooncake/late_donor_${hn}_numa$k.log" 2>&1 &
    n=$(( n + 1 ))
done
ts "started $n donor(s); master $master"
wait
