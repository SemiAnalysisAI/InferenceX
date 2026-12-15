"""Distil a K3.1 Pro SPEED-Bench coding capture into the routing trace CollectiveX replays.
usage: distill.py <capture dir> <out.npz> [<agentic capture dir>]"""
import json, sys, hashlib, numpy as np
O, OUT = sys.argv[1], sys.argv[2]; E, K, NL = 896, 16, 92
rng = np.random.default_rng(67)
meta = sorted((json.loads(l) for l in open(f"{O}/meta.jsonl")), key=lambda m: m["i"])
assert all("error" not in m for m in meta), "capture has errors"
PRE, DEC = [], []
for m in meta:
    a = np.load(f"{O}/r{m['i']:05d}.npy")[:, 1:]            # layer 0 is dense: no routing
    nd = m["completion"] - 1                                 # rows from decode steps; the rest is the prompt pass
    assert a.shape[1:] == (NL, K) and 0 < nd < len(a)
    PRE.append(a[: len(a) - nd]); DEC.append(a[len(a) - nd:])
print("requests", len(meta), "prefill rows", sum(map(len, PRE)), "decode rows", sum(map(len, DEC)))
def cv(b, ep):                                               # b [T,L,K] -> per-layer per-GPU payload cv and hottest/mean
    r = b.astype(np.int64) // (E // ep); oh = np.zeros((b.shape[0], b.shape[1], ep), bool); np.put_along_axis(oh, r, True, 2)
    pay = oh.sum(0).astype(float); return pay.std(1) / pay.mean(1), pay.max(1) / pay.mean(1)
def dec_batch(D, T):
    js = rng.integers(len(D), size=T); return np.stack([D[j][rng.integers(len(D[j]))] for j in js])
def pre_batch(P, T):
    out, need = [], T
    while need > 0:
        p = P[rng.integers(len(P))]; n = min(need, len(p)); s = rng.integers(0, len(p) - n + 1); out.append(p[s:s + n]); need -= n
    return np.concatenate(out)
def table(P, D, nb=16):
    r = {}
    for tag, mk, src, T in (("decode T=512", dec_batch, D, 512), ("prefill T=4096", pre_batch, P, 4096)):
        for ep in (8, 16):
            c = np.array([cv(mk(src, T), ep) for _ in range(nb)])   # [nb, 2, L]
            r[f"{tag} EP{ep}"] = (np.median(c[:, 0], 0), np.median(c[:, 1], 0))
    return r
tab = table(PRE, DEC)
for k, (c, h) in tab.items(): print(f"{k}: cv median over layers {np.median(c):.3f} (min {c.min():.3f} max {c.max():.3f}) hottest/mean {np.median(h):.2f}")
# The replayed layer: the one closest to the median layer on all four cells (rank distance).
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
    G = {}
    for m in am:
        a = np.load(f"{A}/r{m['i']:05d}.npy")[:, layer + 1]; nd = max(1, min(m["completion"] - 1, len(a) - 1))
        for g in {m["cat"], "CODE" if m["cat"].startswith("code") else "NONCODE"}:
            G.setdefault(g, ([], [])); G[g][0].append(a[: len(a) - nd]); G[g][1].append(a[len(a) - nd:])
    sp, sd = hist(pre), hist(np.concatenate([d[:, layer] for d in DEC]))
    print("\nSPEED-Bench coding vs the earlier capture, chosen layer: expert-usage TV (prefill / decode) ; that area's own per-GPU cv EP8/EP16 decode T=512")
    for g in sorted(G):
        P, D = G[g]; P3 = [p[:, None, :] for p in P if len(p)]; D3 = [d[:, None, :] for d in D if len(d)]
        c8 = np.median([cv(dec_batch(D3, 512), 8)[0][0] for _ in range(16)]); c16 = np.median([cv(dec_batch(D3, 512), 16)[0][0] for _ in range(16)])
        p8 = np.median([cv(pre_batch(P3, 4096), 8)[0][0] for _ in range(16)]); p16 = np.median([cv(pre_batch(P3, 4096), 16)[0][0] for _ in range(16)])
        print(f"{g:14s} TV prefill {tv(sp, hist(np.concatenate(P))):.2f} decode {tv(sd, hist(np.concatenate(D))):.2f} ; decode cv {c8:.3f}/{c16:.3f} ; prefill T=4096 cv {p8:.3f}/{p16:.3f}")
print("DISTILLDONE")
