#!/usr/bin/env python3
"""Kernel timing of single decode and prefill steps on a live SGLang server. Stdlib only.
Cases: decode at 1, 4, 8 requests near 100k context and 8 near 200k; prefill of 8,192 new
tokens with nothing cached and with about 100k cached. Each case is timed without the
profiler, then traced with GPU activity only, then with CPU and GPU. All ranks."""
import glob, gzip, json, os, random, shutil, subprocess, sys, threading, time, traceback, urllib.request
from collections import defaultdict

URL = f"http://{os.environ.get('SRT_FRONTEND_HOST', '127.0.0.1')}:{os.environ.get('SRT_FRONTEND_PORT') or os.environ.get('PORT', '8000')}"
OUT = "/logs/kernel_timing"
STEPS, RANKS = 24, 8
R = random.Random(7)
ids = lambda n: [R.randrange(1000, 100000) for _ in range(n)]


ADMIN_KEY = os.environ.get("SGLANG_ADMIN_API_KEY", "buttertrace")


def post(path, body, timeout=900):
    # /start_profile and /stop_profile are admin_force routes on this image: 403 without the key.
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {ADMIN_KEY}"}
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), headers)
    return urllib.request.urlopen(req, timeout=timeout)


def say(tag, **kw):
    print(f"PROBE {tag} " + json.dumps(kw), flush=True)


class Stream(threading.Thread):
    def __init__(self, tokens, n):
        super().__init__(daemon=True)
        self.tokens, self.n, self.marks, self.stop, self.err = tokens, n, [], False, None
        self.start()

    def run(self):
        try:
            with post("/generate", {"input_ids": self.tokens, "stream": True, "sampling_params": {
                    "max_new_tokens": self.n, "temperature": 0, "ignore_eos": True}}) as r:
                for line in r:
                    if line.startswith(b"data: {"):
                        m = json.loads(line[6:])["meta_info"]
                        self.marks.append((time.time(), m["completion_tokens"], m.get("cached_tokens")))
                    if self.stop:
                        return
        except Exception as e:
            self.err = repr(e)


class Smi:
    def __enter__(self):
        self.p = None
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
        except OSError:
            pass
        return self

    def __exit__(self, *a):
        self.rows = []
        if self.p:
            self.p.terminate()
            for l in self.p.communicate()[0].splitlines():
                try:
                    self.rows.append([float(x) for x in l.split(",")])
                except ValueError:
                    pass
        self.summary = {f: sorted(r[i] for r in self.rows)[len(self.rows) // 2] if self.rows else None for i, f in ((1, "sm_mhz_median"), (2, "power_w_median"))}


def summarize(path):
    d = json.load(gzip.open(path) if path.endswith(".gz") else open(path))
    ev = [e for e in d["traceEvents"] if e.get("ph") == "X"]
    gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    k = defaultdict(lambda: [0, 0.0, set()])
    for e in gpu:
        x = k[e["name"][:260]]; x[0] += 1; x[1] += e["dur"]; x[2].add(e.get("args", {}).get("stream"))
    iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in gpu)
    busy, gaps, cur = 0.0, [], None
    for a, b in iv:
        if cur is None: cur = [a, b]
        elif a <= cur[1]: cur[1] = max(cur[1], b)
        else:
            busy += cur[1] - cur[0]; gaps.append(a - cur[1]); cur = [a, b]
    if cur: busy += cur[1] - cur[0]
    ann = defaultdict(lambda: [0, 0.0])
    for e in ev:
        if e.get("cat") in ("gpu_user_annotation", "user_annotation"):
            x = ann[e["cat"] + ":" + e["name"][:120]]; x[0] += 1; x[1] += e["dur"]
    span = max(b for _, b in iv) - iv[0][0] if iv else 0
    return dict(span_us=span, busy_us=busy, idle_us=sum(gaps), gaps_over_50us=[len([g for g in gaps if g > 50]), sum(g for g in gaps if g > 50)],
                largest_gaps_us=sorted(gaps)[-30:],
                kernels=sorted(([n, c, round(t, 1), sorted(map(str, s))] for n, (c, t, s) in k.items()), key=lambda x: -x[2]),
                annotations=sorted(([n, c, round(t, 1)] for n, (c, t) in ann.items()), key=lambda x: -x[2])[:80])


def trace(case, mode, keep):
    d = f"{OUT}/raw/{case}_{mode}"
    os.makedirs(d, exist_ok=True)
    acts = ["GPU"] if mode == "gpu" else ["CPU", "GPU"]
    body = {"output_dir": d, "num_steps": STEPS, "activities": acts, "with_stack": False, "record_shapes": False, "profile_id": f"{case}_{mode}"}
    post("/start_profile", body).read()
    return d


def collect(case, mode, d, smi, keep):
    end = time.time() + 240; last = None
    while time.time() < end:
        f = sorted(glob.glob(d + "/**/*.json*", recursive=True)); s = [os.path.getsize(x) for x in f]
        if len(f) >= RANKS and s == last: break
        last = s; time.sleep(3)
    for x in f:
        try:
            r = summarize(x)
        except Exception as e:
            say("trace_error", file=x, error=repr(e)); continue
        name = os.path.basename(x)
        json.dump(dict(case=case, mode=mode, steps=STEPS, file=name, **r), open(f"{OUT}/{case}_{mode}_{name.split('.')[0]}.json", "w"))
        say("trace", case=case, mode=mode, file=name, busy_ms=round(r["busy_us"] / 1e3, 2), idle_ms=round(r["idle_us"] / 1e3, 2), span_ms=round(r["span_us"] / 1e3, 2), top=[[n[:70], c, t] for n, c, t, _ in r["kernels"][:4]])
    say("clock", case=case, mode=mode, traces=len(f), **smi.summary)
    for x in f:
        if not (keep and "TP-0" in os.path.basename(x)): os.remove(x)


def reset():
    try: post("/abort_request", {"abort_all": True}).read()
    except Exception as e: say("abort", error=repr(e))
    time.sleep(5)
    for _ in range(20):
        try:
            post("/flush_cache", {}).read(); return
        except Exception: time.sleep(3)


def decode(n, ctx, shared):
    case = f"decode_{n}req_{ctx // 1000}k"
    reset()
    common = ids(ctx - 2048) if shared else []
    if shared:
        s = Stream(common + ids(64), 1); s.join()
    S = [Stream(common + ids(ctx - len(common)), 30000) for _ in range(n)]
    end = time.time() + 600
    while time.time() < end and not all(len(s.marks) > 3 for s in S):
        if any(s.err for s in S): raise RuntimeError([s.err for s in S])
        time.sleep(.2)
    time.sleep(2)
    t0 = time.time(); time.sleep(6); t1 = time.time()
    tok = [[c for t, c, _ in s.marks if t0 <= t <= t1] for s in S]
    say("untraced", case=case, seconds=t1 - t0, tokens_per_req=[t[-1] - t[0] if len(t) > 1 else 0 for t in tok], chunks_per_req=[len(t) for t in tok], context=[len(s.tokens) + s.marks[-1][1] for s in S])
    for mode in ("gpu", "cpu"):
        with Smi() as smi:
            d = trace(case, mode, True); time.sleep(3)
        collect(case, mode, d, smi, n == 8 or n == 1)
        time.sleep(3)
    say("still_running", case=case, alive=[s.is_alive() for s in S], errors=[s.err for s in S])
    for s in S: s.stop = True


def prefill(cached):
    case = f"prefill_8192_cached{cached // 1000}k"
    for mode in ("plain", "gpu", "cpu"):
        reset()
        base = ids(cached)
        if cached:
            s = Stream(base + ids(64), 1); s.join()
        with Smi() as smi:
            if mode != "plain": d = trace(case, mode, True)
            t0 = time.time(); S = [Stream(base + ids(8192), 1) for _ in range(STEPS + 4)]
            for s in S: s.join(300)
            t1 = time.time()
        done = sorted(s.marks[-1][0] - t0 for s in S if s.marks)
        say("prefill_" + mode, case=case, finish_s=[round(x, 4) for x in done], cached=[s.marks[-1][2] for s in S if s.marks][:6], errors=[s.err for s in S if s.err][:2], seconds=t1 - t0)
        if mode != "plain": collect(case, mode, d, smi, True)


def main():
    os.makedirs(OUT, exist_ok=True)
    say("start", url=URL)
    try: say("info", **{k: v for k, v in json.load(urllib.request.urlopen(URL + "/server_info", timeout=60)).items() if k in ("kv_cache_dtype", "dsa_prefill_backend", "dsa_decode_backend", "moe_runner_backend", "tp_size", "version", "max_running_requests", "chunked_prefill_size")})
    except Exception as e: say("info", error=repr(e))
    bad = 0
    # the two cases Research needs most go first
    for f, a in ((decode, (8, 100000, False)), (prefill, (100000,)), (prefill, (0,)), (decode, (4, 100000, False)), (decode, (1, 100000, False)), (decode, (8, 200000, True))):
        try: f(*a)
        except Exception: bad += 1; traceback.print_exc(); say("case_failed", case=[f.__name__, *a])
    reset(); say("done", failed_cases=bad)


if __name__ == "__main__":
    try: main()
    finally: os._exit(99)
