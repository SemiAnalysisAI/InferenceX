# Routing traces

A routing trace is a table of real expert choices that `routing.py` replays instead of drawing
experts uniformly. Each is pinned by SHA-256 in `routing_trace.TRACES`.

## `kimi-k3.1-pro-speedbench-coding.npz` (routing `speedbench-coding`)

- **Model:** Kimi K3.1 Pro (896 routed experts, top-16), BF16 weights, served by SGLang with
  `--enable-return-routed-experts` at TP16 on two 8x B200 nodes.
- **Prompts:** the 80 SPEED-Bench coding prompts that InferenceX's golden acceptance-length
  collection sends (`inferencex-e2e/infx/bench/speedbench.py`, prompt digest `6f184545…`), one
  chat turn each, thinking on, temperature 1, top_p 0.95, up to 4,096 output tokens.
- **Capture:** 24,530 prompt-pass tokens and 112,865 decode-step tokens, each with its 16 experts
  in every one of the 92 MoE layers (layer 0 is dense).
- **Phase split** — For this SGLang chat capture, `usage.prompt_tokens` is three tokens short
  of the prompt pass. The prompt pass produces the first completion token, leaving
  `usage.completion_tokens - 1` decode rows. Before splitting each request, `distill.py` checks
  `rows == usage.prompt_tokens + usage.completion_tokens + 2`. For raw completions the prompt
  count is exact, so `rows == usage.prompt_tokens + usage.completion_tokens - 1`.
- **`prefill`:** 24,530 rows, the 80 whole prompts in dataset order.
- **`decode`:** 16,384 rows, each one token drawn from a random request at a random decode step,
  as a decode batch holds one token per live sequence.
- **Replay** — A case with T tokens per rank uses the first G = T × EP rows of its phase,
  wrapping to the start when G exceeds the table. The keyed BLAKE2b counter supplies only
  the gate weights. Their 4:3 range keeps the lightest top-16 weight above the oracle's
  relative tolerance.

### Layer selection and replay imbalance

`routing.payload_rank_cv` is the standard deviation of per-rank token copies divided by their
mean under packed expert placement. A token counts once per destination rank. For each of four
conditions (decode G=512 and prefill G=4096, each at EP8 and EP16), `distill.py` ranks the 92
MoE layers by their median imbalance across 16 sampled batches. Model layer 40 minimizes the
sum of absolute distances from the median rank across those conditions.

The large batches used for selection gave 0.04–0.05 at EP8 and 0.12–0.13 at EP16 for this layer.
The actual replay windows have the following approximate values.

| Phase | T per rank | EP8 | EP16 |
|---|---:|---:|---:|
| Decode | 1 | 0.17 | 0.27 (0.265 to three decimals) |
| Decode | 8 | 0.07 | 0.13 |
| Decode | 64 | 0.04 | 0.11 |
| Decode | 512 | 0.04 | 0.12 |
| Prefill | 1024–8192 | 0.05 | 0.135 |

`distill.py` is the script that produced the file from the raw capture. The raw capture (about
1.5 GB) is not in the repository.
