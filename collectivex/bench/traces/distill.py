"""Distil a K3.1 Pro SPEED-Bench coding capture into the routing trace CollectiveX replays.
usage: distill.py <capture dir> <out.npz> [<agentic capture dir>]"""
import json, sys, hashlib, numpy as np
O, OUT = sys.argv[1], sys.argv[2]; E, K, NL = 896, 16, 92
rng = np.random.default_rng(67)


def split_request(m: dict, rows: np.ndarray, *, chat: bool) -> tuple[np.ndarray, np.ndarray]:
    # SGLang chat reports three fewer prompt tokens than the prompt pass. Raw completions count all.
    prompt_rows = m["prompt"] + (3 if chat else 0)
    # The prompt pass produces the first completion token.
    decode_rows = m["completion"] - 1
    expected = prompt_rows + decode_rows
    if len(rows) != expected:
        raise ValueError(f"request {m['i']} has {len(rows)} routing rows, expected {expected}")
    if prompt_rows <= 0 or decode_rows < 0:
        raise ValueError(f"request {m['i']} has invalid token counts")
    return rows[:prompt_rows], rows[prompt_rows:]


meta = sorted((json.loads(l) for l in open(f"{O}/meta.jsonl")), key=lambda m: m["i"])
if any("error" in m for m in meta):
    raise ValueError("capture has errors")
PRE, DEC = [], []
for m in meta:
    a = np.load(f"{O}/r{m['i']:05d}.npy")[:, 1:]  # Layer 0 is dense.
    prefill, decode = split_request(m, a, chat=True)
    if a.shape[1:] != (NL, K) or not len(decode):
        raise ValueError(f"request {m['i']} has invalid shape {a.shape} or no decode steps")
    PRE.append(prefill)
    DEC.append(decode)
print("requests", len(meta), "prefill rows", sum(map(len, PRE)), "decode rows", sum(map(len, DEC)))
def cv(b, ep):                                               # b [G,L,K] -> per-layer per-GPU payload cv and hottest/mean
    r = b.astype(np.int64) // (E // ep); oh = np.zeros((b.shape[0], b.shape[1], ep), bool); np.put_along_axis(oh, r, True, 2)
    pay = oh.sum(0).astype(float); return pay.std(1) / pay.mean(1), pay.max(1) / pay.mean(1)
def dec_batch(D, G):
    js = rng.integers(len(D), size=G); return np.stack([D[j][rng.integers(len(D[j]))] for j in js])
def pre_batch(P, G):
    out, need = [], G
    while need > 0:
        p = P[rng.integers(len(P))]; n = min(need, len(p)); s = rng.integers(0, len(p) - n + 1); out.append(p[s:s + n]); need -= n
    return np.concatenate(out)
def table(P, D, nb=16):
    r = {}
    for phase, mk, src, G in (("decode", dec_batch, D, 512), ("prefill", pre_batch, P, 4096)):
        for ep in (8, 16):
            c = np.array([cv(mk(src, G), ep) for _ in range(nb)])   # [nb, 2, L]
            r[f"{phase} G={G} EP{ep}"] = (np.median(c[:, 0], 0), np.median(c[:, 1], 0))
    return r
tab = table(PRE, DEC)
for k, (c, h) in tab.items(): print(f"{k}: cv median over layers {np.median(c):.3f} (min {c.min():.3f} max {c.max():.3f}) hottest/mean {np.median(h):.2f}")
# Minimize summed absolute rank distance from the median across four conditions (16 batches each).
score = sum(np.abs(np.argsort(np.argsort(c)) - (NL - 1) / 2) for c, _ in tab.values()); layer = int(np.argmin(score))
print("chosen layer (0-based among the 92 MoE layers)", layer, "model layer index", layer + 1, {k: round(float(c[layer]), 3) for k, (c, _) in tab.items()})
pre = np.concatenate([p[:, layer] for p in PRE])            # whole prompts, dataset order
ND = 16384; js = rng.integers(len(DEC), size=ND); dec = np.stack([DEC[j][rng.integers(len(DEC[j])), layer] for j in js])
for nm, a in (("prefill", pre), ("decode", dec)):
    assert a.min() >= 0 and a.max() < E and all(len(set(r)) == K for r in a.tolist()), nm
np.savez_compressed(OUT, prefill=pre.astype(np.uint16), decode=dec.astype(np.uint16), experts=np.int64(E), topk=np.int64(K), model_layer=np.int64(layer + 1))
print("wrote", OUT, "prefill", pre.shape, "decode", dec.shape, "sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
# What the harness will publish: payload cv of the exact windows it replays (first T*ep rows).
for ph, a, Ts in (("decode", dec, (1, 8, 64, 512)), ("prefill", pre, (1024, 8192))):
    for ep in (8, 16):
        out = []
        for T in Ts:
            w = a[np.arange(T * ep) % len(a)][:, None, :]; c, h = cv(w, ep); out.append(f"T={T}: cv {c[0]:.3f} hot {h[0]:.2f}")
        print(f"replayed {ph} EP{ep}: " + " | ".join(out))
def hist(rows): h = np.bincount(np.asarray(rows).ravel(), minlength=E).astype(float); return h / h.sum()
def tv(p, q): return float(0.5 * np.abs(p - q).sum())
half = len(PRE) // 2
print("expert-usage TV at the chosen layer, split-half noise: prefill %.3f decode %.3f" % (
    tv(hist(np.concatenate([p[:, layer] for p in PRE[:half]])), hist(np.concatenate([p[:, layer] for p in PRE[half:]]))),
    tv(hist(np.concatenate([d[:, layer] for d in DEC[:half]])), hist(np.concatenate([d[:, layer] for d in DEC[half:]])))))
print("top 10%% of experts carry: prefill %.2f decode %.2f" % (np.sort(hist(pre))[::-1][:90].sum(), np.sort(hist(np.concatenate([d[:, layer] for d in DEC])))[::-1][:90].sum()))
if len(sys.argv) > 3:                                        # compare with the earlier 2,665-request capture, same layer
    A = sys.argv[3]; am = [m for m in (json.loads(l) for l in open(f"{A}/meta.jsonl")) if "error" not in m]
    groups = {}
    for m in am:
        a = np.load(f"{A}/r{m['i']:05d}.npy")[:, layer + 1]
        prefill, decode = split_request(m, a, chat=m["api"] != "completions")
        for g in {m["cat"], "CODE" if m["cat"].startswith("code") else "NONCODE"}:
            prompts, steps = groups.setdefault(g, ([], []))
            prompts.append(prefill)
            steps.append(decode)
    sp, sd = hist(pre), hist(np.concatenate([d[:, layer] for d in DEC]))
    print("\nSPEED-Bench coding vs the earlier capture, chosen layer: expert-usage TV (prefill / decode) ; that area's own per-GPU cv EP8/EP16 decode G=512")
    for g in sorted(groups):
        P, D = groups[g]; P3 = [p[:, None, :] for p in P if len(p)]; D3 = [d[:, None, :] for d in D if len(d)]
        c8 = np.median([cv(dec_batch(D3, 512), 8)[0][0] for _ in range(16)]); c16 = np.median([cv(dec_batch(D3, 512), 16)[0][0] for _ in range(16)])
        p8 = np.median([cv(pre_batch(P3, 4096), 8)[0][0] for _ in range(16)]); p16 = np.median([cv(pre_batch(P3, 4096), 16)[0][0] for _ in range(16)])
        print(f"{g:14s} TV prefill {tv(sp, hist(np.concatenate(P))):.2f} decode {tv(sd, hist(np.concatenate(D))):.2f} ; decode cv {c8:.3f}/{c16:.3f} ; prefill G=4096 cv {p8:.3f}/{p16:.3f}")
print("DISTILLDONE")
