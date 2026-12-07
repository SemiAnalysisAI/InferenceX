#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars ROUTER_VERSION

# vllm-router calls listen() with a backlog of 128; a recipe that sets LISTEN_BACKLOG_MIN preloads
# this shim, built at its LD_PRELOAD path, to raise it.
if [[ -n "${LISTEN_BACKLOG_MIN}" ]]; then
    check_env_vars LD_PRELOAD
    shim="${LD_PRELOAD}"
    unset LD_PRELOAD
    gcc -O2 -shared -fPIC -x c -o "${shim}" - -ldl <<'C'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <sys/socket.h>

int listen(int fd, int backlog) {
    static int (*real_listen)(int, int);
    if (!real_listen) real_listen = (int (*)(int, int))dlsym(RTLD_NEXT, "listen");
    const char *min = getenv("LISTEN_BACKLOG_MIN");
    int want = min ? atoi(min) : 0;
    return real_listen(fd, backlog < want ? want : backlog);
}
C
fi

pip_install=(python3 -m pip install)
if python3 -m pip install --help 2>/dev/null | grep -q -- --break-system-packages; then
    pip_install+=(--break-system-packages)
fi
"${pip_install[@]}" --quiet "vllm-router==${ROUTER_VERSION}"

# srtctl execs the worker from the parent shell after this setup child exits.
python3 - "$PPID" <<'PY'
import resource
import sys

pid = int(sys.argv[1])
soft, hard = resource.prlimit(pid, resource.RLIMIT_MEMLOCK)
if soft != hard:
    resource.prlimit(pid, resource.RLIMIT_MEMLOCK, (hard, hard))
PY
