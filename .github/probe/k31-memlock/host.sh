#!/usr/bin/env bash
set -eo pipefail
printf 'host memlock soft=%s hard=%s\n' "$(ulimit -Sl)" "$(ulimit -Hl)"
cat /sys/kernel/mm/transparent_hugepage/enabled
step_args=(--overlap --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=none --container-remap-root --container-writable)
step_args+=(--container-image=registry-1.docker.io#vllm/vllm-openai-rocm:sha256:b600bb42f82e3ce0102eb10a8deb80d83b7f4f300da19e65271b828e1925b6d2)
step_args+=(--container-mounts="$PROBE_ROOT:/probe:ro")
srun "${step_args[@]}" /opt/runtime-venv/bin/python /probe/probe.py
