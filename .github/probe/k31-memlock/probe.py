import ctypes as C
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

def emit(**data):
    print(json.dumps(data), flush=True)

def api(lib, name, result, args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f

if len(sys.argv) == 1:
    failed = False
    for mode in ("inherited", "8MiB", "hard"):
        for pages in ("anonymous", "thp"):
            result = subprocess.run([sys.executable, __file__, mode, pages], check=False)
            if result.returncode:
                failed = True
                emit(event="child_error", mode=mode, pages=pages, returncode=result.returncode)
    sys.exit(int(failed))

mode, pages = sys.argv[1:]
soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
if mode == "8MiB":
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (8388608, hard))
elif mode == "hard":
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
status = Path("/proc/self/status").read_text()
emit(event="environment", mode=mode, pages=pages, before=[soft, hard], current=resource.getrlimit(resource.RLIMIT_MEMLOCK), uid=os.geteuid(), capabilities=[x for x in status.splitlines() if x.startswith(("CapEff:", "CapPrm:"))], uid_map=Path("/proc/self/uid_map").read_text().strip())
libc = C.CDLL(None, use_errno=True)
verbs = C.CDLL("libibverbs.so.1", use_errno=True)
mmap = api(libc, "mmap", C.c_void_p, [C.c_void_p,C.c_size_t,C.c_int,C.c_int,C.c_int,C.c_long])
munmap = api(libc, "munmap", C.c_int, [C.c_void_p,C.c_size_t])
getlist = api(verbs, "ibv_get_device_list", C.POINTER(C.c_void_p), [C.POINTER(C.c_int)])
freelist = api(verbs, "ibv_free_device_list", None, [C.POINTER(C.c_void_p)])
getname = api(verbs, "ibv_get_device_name", C.c_char_p, [C.c_void_p])
opendev = api(verbs, "ibv_open_device", C.c_void_p, [C.c_void_p])
closedev = api(verbs, "ibv_close_device", C.c_int, [C.c_void_p])
allocpd = api(verbs, "ibv_alloc_pd", C.c_void_p, [C.c_void_p])
deallocpd = api(verbs, "ibv_dealloc_pd", C.c_int, [C.c_void_p])
regmr = api(verbs, "ibv_reg_mr", C.c_void_p, [C.c_void_p,C.c_void_p,C.c_size_t,C.c_int])
deregmr = api(verbs, "ibv_dereg_mr", C.c_int, [C.c_void_p])
size = 64 * 1024 * 1024
flags = 2 | 32
ptr = mmap(None, size, 3, flags, -1, 0)
if ptr == C.c_void_p(-1).value:
    emit(event="mmap_error", mode=mode, pages=pages, errno=C.get_errno())
    sys.exit(2)
madvise = api(libc, "madvise", C.c_int, [C.c_void_p, C.c_size_t, C.c_int])
if pages == "thp":
    emit(event="madvise", advice="HUGEPAGE", result=madvise(ptr, size, 14), errno=C.get_errno())
count = C.c_int()
devices = getlist(C.byref(count))
try:
    for offset in range(0, size, 4096):
        C.c_ubyte.from_address(ptr + offset).value = 0
    if pages == "thp":
        C.set_errno(0)
        rc = madvise(ptr, size, 25)
        emit(event="madvise", advice="COLLAPSE", result=rc, errno=C.get_errno())
    emit(event="smaps", mode=mode, pages=pages, values=[x for x in Path("/proc/self/smaps_rollup").read_text().splitlines() if x.startswith(("AnonHugePages:", "Locked:"))])
    if not devices or not count.value:
        raise RuntimeError("No RDMA devices available")
    for i in range(count.value):
        name = getname(devices[i]).decode()
        context = opendev(devices[i])
        if not context:
            emit(event="open_error", nic=name, errno=C.get_errno());continue
        pd = allocpd(context)
        try:
            if not pd:
                emit(event="pd_error", nic=name, errno=C.get_errno());continue
            C.set_errno(0)
            mr = regmr(pd, ptr, size, 15)
            error = C.get_errno() if not mr else 0
            emit(event="registration", mode=mode, pages=pages, nic=name, bytes=size, flags=15, ok=bool(mr), errno=error, error=os.strerror(error))
            if mr and deregmr(mr):
                raise RuntimeError("MR cleanup failed")
        finally:
            if pd: deallocpd(pd)
            closedev(context)
finally:
    if devices: freelist(devices)
    munmap(ptr, size)
