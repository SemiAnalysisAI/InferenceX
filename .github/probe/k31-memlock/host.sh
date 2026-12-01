#!/usr/bin/env bash
set -eo pipefail
page_kb=$(awk '/^Hugepagesize:/ {print $2}' /proc/meminfo)
[[ $page_kb == 2048 ]]
original=$(cat /proc/sys/vm/nr_hugepages)
[[ $original =~ ^[0-9]+$ ]]
trap 'sudo -n sysctl -w vm.nr_hugepages="$original"' EXIT
sudo -n sysctl -w vm.nr_hugepages="$((original + 64))"
printf 'host memlock soft=%s hard=%s\n' "$(ulimit -Sl)" "$(ulimit -Hl)"
step_args=(--overlap --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=none --container-remap-root --container-writable)
step_args+=(--container-image=registry-1.docker.io#vllm/vllm-openai-rocm:sha256:722f6795dc2734ba5d9a95b60df55337611032bae320c302adc7eea8c1eccebb)
step_args+=(--container-mounts="$PROBE_ROOT:/probe:ro")
srun "${step_args[@]}" /opt/runtime-venv/bin/python /probe/probe.py
