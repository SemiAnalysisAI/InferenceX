#!/usr/bin/env bash
set -eo pipefail
thp=/sys/kernel/mm/transparent_hugepage/enabled
mode=$(cat "$thp")
case "$mode" in
    *'[madvise]'*|*'[always]'*) ;;
    *'[never]'*) printf 'madvise\n' | sudo -n tee "$thp" >/dev/null ;;
    *) echo "Unsupported THP mode: $mode" >&2; exit 1 ;;
esac
sync
printf '3\n' | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
printf '1\n' | sudo -n tee /proc/sys/vm/compact_memory >/dev/null
cat "$thp"
echo 'K31 host memory ready'
trap 'exit 0' TERM INT
while true; do
    sleep 3600 &
    wait "$!"
done
