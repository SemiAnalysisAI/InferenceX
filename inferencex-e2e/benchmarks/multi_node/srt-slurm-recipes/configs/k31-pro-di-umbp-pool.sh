#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars MORI_RDMA_TC MORI_IO_TC MORI_IO_TC_DISABLE HEAD_NODE_IP NCCL_SOCKET_IFNAME NCCL_IB_HCA UMBP_ENDPOINT UMBP_DRAM_CAPACITY UMBP_DISTRIBUTED_DRAM_PAGE_SIZE UMBP_DRAM_USE_HUGEPAGES UMBP_DRAM_NUMA_NODE UMBP_DRAM_MAX_MR_BYTES UMBP_POOL_MAX_RD_ATOMIC UMBP_HOST_USE_THP UMBP_DRAM_PREFAULT MORI_UMBP_LOG_LEVEL
check_env_vars UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES UMBP_ALLOW_4K_FALLBACK
check_env_vars UMBP_DISTRIBUTED_RANGED_SCRATCH_NUMA UMBP_POOL_NIC_IDX UMBP_POOL_NICS_PER_TRANSFER
check_env_vars UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE
[[ $UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES == 0 && $UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH == 0 && $UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE == 0 ]]
[[ $UMBP_HOST_USE_THP == 1 && $UMBP_DRAM_PREFAULT == 1 ]]
[[ $UMBP_DRAM_USE_HUGEPAGES == 0 && $UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES == 0 ]]
[[ $UMBP_DISTRIBUTED_RANGED_SCRATCH_NUMA == 1 ]]
[[ $UMBP_POOL_MAX_RD_ATOMIC == 1 ]]
printf 'RDMA traffic class: MORI_RDMA_TC=%s MORI_IO_TC=%s MORI_IO_TC_DISABLE=%s\n' "$MORI_RDMA_TC" "$MORI_IO_TC" "$MORI_IO_TC_DISABLE"
[[ $MORI_RDMA_TC == 104 && $MORI_IO_TC == 104 && $MORI_IO_TC_DISABLE == 0 ]]
export UMBP_MASTER_ADDRESS="${HEAD_NODE_IP}:25190"
export UMBP_NODE_ID="$(hostname -s)"
export UMBP_NODE_ADDRESS
UMBP_NODE_ADDRESS=$(/opt/runtime-venv/bin/python - "$NCCL_SOCKET_IFNAME" <<'PY'
import fcntl
import socket
import struct
import sys

interface = sys.argv[1].encode()
if not 0 < len(interface) < 16:
    raise ValueError('Expected one Linux interface name')
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    address = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack('256s', interface))
print(socket.inet_ntoa(address[20:24]))
PY
)
export UMBP_IO_ENGINE_HOST="$UMBP_NODE_ADDRESS"
export UMBP_IO_ENGINE_PORT=25300
export UMBP_PEER_SERVICE_PORT=25200
export UMBP_STANDALONE_ADDRESS="unix://$UMBP_ENDPOINT"
export IBDEVICES="$NCCL_IB_HCA"
(( UMBP_DRAM_MAX_MR_BYTES > 0 && UMBP_DRAM_MAX_MR_BYTES <= 549755813888 ))
[[ ! -e $UMBP_ENDPOINT ]]
mkdir -p "$(dirname "$UMBP_ENDPOINT")"
log_dir=$(mktemp -d /private-state/umbp-pool-XXXXXX)
(
    # Slurm can lower soft memlock even when the container hard limit is unlimited.
    ulimit -Sl "$(ulimit -Hl)"
    printf 'Pool memlock KiB: soft=%s hard=%s\n' "$(ulimit -Sl)" "$(ulimit -Hl)"
    exec env MORI_IO_RDMA_NIC_IDX="$UMBP_POOL_NIC_IDX" MORI_IO_NUM_NICS_PER_TRANSFER="$UMBP_POOL_NICS_PER_TRANSFER" MORI_IO_QP_MAX_RD_ATOMIC="$UMBP_POOL_MAX_RD_ATOMIC" MORI_APP_LOG_LEVEL=info /usr/local/bin/umbp_standalone_server "$UMBP_STANDALONE_ADDRESS"
) > "$log_dir/server.log" 2>&1 &
# Setup and exec vLLM share one Slurm step; its lifetime owns this background pool.
server_pid=$!
tail --pid="$server_pid" -n +1 -F "$log_dir/server.log" &
printf '%s\n' "$server_pid" > "$log_dir/server.pid"
deadline=$((SECONDS + 900))
while (( SECONDS < deadline )); do
    kill -0 "$server_pid"
    if [[ -S $UMBP_ENDPOINT ]] && timeout 30 /opt/runtime-venv/bin/python - <<'PY'
import os
from mori.cpp import UMBPClient, UMBPConfig, UMBPStandaloneProcessConfig

config = UMBPConfig()
standalone = UMBPStandaloneProcessConfig()
standalone.address = os.environ["UMBP_STANDALONE_ADDRESS"]
standalone.auto_start = False
standalone.startup_timeout_ms = 2000
config.standalone_process = standalone
client = UMBPClient(config)
PY
    then
        cat "/proc/$server_pid/limits" > "$log_dir/server.limits"
        cat "/proc/$server_pid/smaps_rollup" > "$log_dir/server.smaps_rollup"
        grep -E '^(Rss|AnonHugePages|Swap):' "$log_dir/server.smaps_rollup"
        echo "UMBP pool ready at $UMBP_ENDPOINT; log: $log_dir/server.log"
        exit 0
    fi
    sleep 1
done
echo "UMBP server readiness timed out; inspect $log_dir/server.log" >&2
kill -TERM "$server_pid"
exit 1
