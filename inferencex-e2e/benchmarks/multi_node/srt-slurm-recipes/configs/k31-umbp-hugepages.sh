#!/usr/bin/env bash
set -eo pipefail
source "${GITHUB_WORKSPACE}/benchmarks/check_env.sh"
check_env_vars UMBP_POOL_BYTES UMBP_HUGEPAGE_MARGIN_PCT UMBP_HUGEPAGE_TOLERANCE_PCT
for value in "$UMBP_POOL_BYTES" "$UMBP_HUGEPAGE_MARGIN_PCT" "$UMBP_HUGEPAGE_TOLERANCE_PCT"; do
    [[ $value =~ ^[0-9]+$ ]]
done
(( UMBP_POOL_BYTES > 0 && UMBP_HUGEPAGE_TOLERANCE_PCT < 100 ))

meminfo_value() {
    local value
    value=$(awk -v key="$1:" '$1 == key {print $2}' /proc/meminfo)
    [[ $value =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$value"
}

page_kb=$(meminfo_value Hugepagesize)
[[ $page_kb == 2048 ]]
original=$(meminfo_value HugePages_Total)
target=$(( (UMBP_POOL_BYTES / (page_kb * 1024) + 1) * (100 + UMBP_HUGEPAGE_MARGIN_PCT) / 100 ))
(( target >= original )) || target=$original

cleanup() {
    # The kernel keeps mapped pages alive as surplus until their owners release them.
    if ! sudo -n sysctl -w "vm.nr_hugepages=$original"; then
        echo 'UMBP hugepage reservation restore failed' >&2
        return 1
    fi
}
trap cleanup EXIT
trap 'exit 0' TERM INT
sudo -n sysctl -w "vm.nr_hugepages=$target"
actual=$(meminfo_value HugePages_Total)
if (( actual * 100 < target * (100 - UMBP_HUGEPAGE_TOLERANCE_PCT) )); then
    echo "UMBP hugepage reservation too small: $actual, target $target" >&2
    exit 1
fi
echo "UMBP hugepages ready: $actual pages"
while true; do
    sleep 3600 &
    wait "$!"
done
