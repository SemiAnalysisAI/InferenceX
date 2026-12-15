# Routing traces

A routing trace is a table of real expert choices that `routing.py` replays instead of drawing
experts uniformly. Each is pinned by sha256 in `routing.TRACES`.

## `kimi-k3.1-pro-speedbench-coding.npz` (routing `speedbench-coding`)

- **Model:** Kimi K3.1 Pro (896 routed experts, top-16), BF16 weights, served by SGLang with
  `--enable-return-routed-experts` at TP16 on two 8x B200 nodes.
- **Prompts:** the 80 SPEED-Bench coding prompts that InferenceX's golden acceptance-length
  collection sends (`inferencex-e2e/infx/bench/speedbench.py`, prompt digest `6f184545…`), one
  chat turn each, thinking on, temperature 1, top_p 0.95, up to 4,096 output tokens.
- **Capture:** 24,530 prompt-pass tokens and 112,865 decode-step tokens, each with its 16 experts
  in every one of the 92 MoE layers (layer 0 is dense).
- **Layer:** model layer 40, the layer closest to the median of all 92 on per-GPU load imbalance
  (EP8 and EP16, decode and prefill). Imbalance is the standard deviation of per-GPU token
  copies over their mean, under packed placement. Across layers it runs 0.02 to 0.10 at EP8 and
  0.05 to 0.26 at EP16; this layer is 0.04 to 0.05 and 0.12 to 0.13.
- **`prefill`:** 24,530 rows, the 80 whole prompts in dataset order.
- **`decode`:** 16,384 rows, each one token drawn from a random request at a random decode step,
  as a decode batch holds one token per live sequence.
- **Replay:** a case with G global tokens uses the first G rows of its phase, wrapping to the
  start when G exceeds the table (prefill above 24,530 tokens). Gate weights are not captured;
  they stay counter-generated as under `uniform`.

`distill.py` is the script that produced the file from the raw capture. The raw capture (about
1.5 GB) is not in the repository.
