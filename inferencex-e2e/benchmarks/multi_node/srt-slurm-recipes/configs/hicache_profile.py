#!/usr/bin/env python3
"""Waits for the server, then traces one steady-state decode window through the HTTP
profiler API and writes per-rank summaries. Runs inside the container, before the server."""
import glob, json, os, sys, time, urllib.error, urllib.request

sys.path.insert(0, "/configs")
from trace_summary import summarize

OUT = os.environ.get("PROFILE_DIR", "/logs/torch_profile")
STEPS = int(os.environ.get("PROFILE_STEPS", "20"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


KEY = os.environ.get("SGLANG_ADMIN_API_KEY", "")


def api(port, path, body=None, timeout=120, admin=False):
    h = {"Content-Type": "application/json"}
    if admin:
        # /start_profile and /stop_profile are admin_force routes: 403 without the admin key.
        h["Authorization"] = f"Bearer {KEY}"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} -> {e.code}: {e.read()[:400]!r}") from None


def find_port(deadline):
    while time.time() < deadline:
        for p in (30000, 8000, int(os.environ.get("PORT", "0") or 0), 30001):
            if not p:
                continue
            try:
                api(p, "/health_generate", timeout=5)
                return p
            except Exception:
                pass
        time.sleep(10)
    return None


def wait_load(port, deadline):
    """AgentX marks its measurement window in the export it writes while running."""
    while time.time() < deadline:
        for f in glob.glob("/logs/agentic/**/profile_export.jsonl", recursive=True):
            try:
                with open(f) as fh:
                    if '"profiling"' in fh.read()[-200000:]:
                        log("load seen in", f)
                        return True
            except OSError:
                pass
        time.sleep(5)
    return False


def main():
    d = find_port(time.time() + 3600)
    if d is None:
        log("no server"); return
    log("server on", d)
    wait_load(d, time.time() + 1800)
    time.sleep(10)
    os.makedirs(OUT, exist_ok=True)
    try:
        log(api(d, "/start_profile", {"output_dir": OUT, "num_steps": STEPS, "activities": ["CPU", "GPU"],
                                      "with_stack": False, "record_shapes": False, "profile_id": "c24"}, admin=True))
    except Exception as e:
        log("start_profile failed", repr(e)); return
    files, stable = [], 0
    for _ in range(120):
        time.sleep(5)
        now = sorted(glob.glob(OUT + "/**/*.json*", recursive=True))
        stable = stable + 1 if now and now == files else 0
        files = now
        if stable >= 2:
            break
    log("traces", len(files))
    try:
        log(api(d, "/stop_profile", {}, admin=True))
    except Exception as e:
        log("stop_profile failed", repr(e))
    time.sleep(10)
    files = sorted(glob.glob(OUT + "/**/*.json*", recursive=True))
    time.sleep(10)
    files = sorted(glob.glob(OUT + "/**/*.json*", recursive=True))
    rows = []
    for f in files:
        try:
            rows.append(summarize(f))
        except Exception as e:
            rows.append(dict(file=f, error=repr(e)))
    # Keep one rank's trace for a recheck; the summary carries the rest.
    for f in files:
        if "TP-0" not in os.path.basename(f):
            try: os.remove(f)
            except OSError: pass
    json.dump(dict(steps=STEPS, traces=len(files), ranks=rows), open("/logs/hicache_profile_summary.json", "w"), indent=1)
    log("wrote summary", len(rows))


if __name__ == "__main__":
    try:
        main()
    finally:
        os._exit(0)
