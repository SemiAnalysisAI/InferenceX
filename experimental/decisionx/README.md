# DecisionX (Experimental Track for InferenceX)

> **Experimental:** Thin runner and schema integration for **DecisionX v0.1** — an open systems and Pareto benchmark for native System-One decision models (`jaredpalmer/kev-27b`, `OmniJev/OneJev1.6-4B`) across GPUs, TPUs, and serving engines (`Flide`, `vLLM`, `SGLang`, `TorchTPU`).

Full RFC specification and standalone CLI source: [jawadaminGOOG/DecisionX](https://github.com/jawadaminGOOG/DecisionX) (`docs/RFC-001-decisionx.md`).

## Scope (v0.1)

- **Workloads (stateless, 0% cross-request reuse):**
  - `W1-inline-triage`: `1,024`-token context, `5` bundled questions
  - `W2-policy-audit`: `4,096`-token context, `15` bundled questions
  - `W3-long-doc-eval`: `16,384`-token context, `20` bundled questions
- **Primary Pareto Axes:** `Decisions / sec / Physical Chip` vs. `p95 Time to Decision (ms)`, separated by precision (`BF16`, `FP8`).
- **Verification Gates:** `0` failed requests, same-precision bundled-versus-isolated branch isolation (`max TVD < 0.02`, `mean TVD < 0.005`, `0` confident top-1 flips), and companion labeled calibration (`S1MB` / triage smoke).

## Running Locally

```bash
pip install "decisionx @ git+https://github.com/jawadaminGOOG/DecisionX.git@v0.1.0"
bash run_decisionx.sh \
  --base-urls http://127.0.0.1:8000 \
  --adapter systemone \
  --accelerator nvidia-b200 \
  --physical-chips 1 \
  --engine flide \
  --model jaredpalmer/kev-27b \
  --precision bf16 \
  --tp 1 --dp 1 \
  --out-dir ./results/b200_flide_tp1
```
