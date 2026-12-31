#!/usr/bin/env python3
"""Run fmha_bench.py end to end on CPU with a stub kernel.

The real kernel needs SM100, but every line around it runs here: argument
parsing, pool and query build, block tables, the seq-len modes, validation
against the fp32 reference, the record dict, the JSON write.

The stub kernel computes the true reference for the 16 validated rows and
zeroes the rest, so validation passes and the plumbing is exercised. Timings
are meaningless by construction.

usage: python3 fmha_bench_stub.py -- <fmha_bench args...>

Example, the two runs we launch:
  python3 fmha_bench_stub.py -- --arms a1,c1 --device cpu --index-units token \
    --pool-rows 131072 --skip-refs --reps 2 --warmup 1 --out /tmp/stub_token.json
  python3 fmha_bench_stub.py -- --arms a1,c1 --device cpu --index-units token \
    --pool-rows 131072 --seq-len-mode ladder --skip-refs --reps 2 --warmup 1 \
    --out /tmp/stub_ladder.json
"""
import importlib.util
import sys
import types
from pathlib import Path

import torch

BENCH = str(Path(__file__).with_name("fmha_bench.py"))


def fake_flashinfer():
    fi = types.ModuleType("flashinfer")
    fi.__version__ = "stub-0"
    dec = types.ModuleType("flashinfer.decode")

    def trtllm_batch_decode_with_kv_cache_mla(
        query=None, block_tables=None, seq_lens=None, out=None, kv_cache=None,
        workspace_buffer=None, qk_nope_head_dim=None, kv_lora_rank=None,
        qk_rope_head_dim=None, max_seq_len=None, sparse_mla_top_k=None,
        bmm1_scale=None, backend=None, skip_softmax_threshold_scale_factor=None,
        sparse_mla_top_k_lens=None, multi_ctas_kv_counter_buffer=None,
    ):
        core = sys.modules["fmha_bench"]
        n = 16
        ref = core.torch_reference(
            query, kv_cache, block_tables, n,
            scale=bmm1_scale if bmm1_scale else core.QK_SCALE, lens=seq_lens)
        out.zero_()
        out[:ref.shape[0], 0] = ref.to(out.dtype)
        return out

    dec.trtllm_batch_decode_with_kv_cache_mla = trtllm_batch_decode_with_kv_cache_mla
    fi.decode = dec
    sys.modules["flashinfer"] = fi
    sys.modules["flashinfer.decode"] = dec


def fake_cuda():
    class Props:
        name = "stub sm100"
        multi_processor_count = 148
        total_memory = 192 * 10 ** 9

    class Event:
        def __init__(self, *a, **k):
            self.t = 0.0

        def record(self):
            self.t = 1.0

        def elapsed_time(self, other):
            return 1.0

    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_capability = lambda device=None: (10, 0)
    torch.cuda.get_device_properties = lambda device=None: Props()
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.Event = Event


def load_bench():
    spec = importlib.util.spec_from_file_location("fmha_bench", BENCH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fmha_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    fake_flashinfer()
    fake_cuda()
    mod = load_bench()
    sys.argv = ["fmha_bench.py"] + argv
    rc = mod.main()
    print(f"[stub] fmha_bench.main() returned {rc}", file=sys.stderr)
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    sys.exit(main())
