"""CPU test for the routed-expert dump validator's expert-id scope check.

The dump is built through the same writer the hook uses, so the file the
validator reads has the real key set. Two cases:

1. global expert ids (0..255, as the router emits them) pass;
2. ids confined to one rank's 32-id slice, which is what a hidden
   expert-parallel local layout would look like, fail with the per-rank message.

Run: python3 utils/test_validate_ergo_router_dump.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ergo_router_dump import ErgoRouterDump  # noqa: E402
from validate_ergo_router_dump import check  # noqa: E402

LAYERS = 63
TOP_K = 8
BLOCK = 9
CONC = 8


def build(directory: str, high: int) -> str:
    """Write a four-step dump whose ids are drawn from 0..high, and return its path."""
    dump = ErgoRouterDump(
        directory,
        case="scope-test",
        target_steps=4,
        warmup_steps=0,
        conc=CONC,
        block=BLOCK,
        write_every=1,
        metadata={"image": "test", "backend": "stock"},
    )
    rng = np.random.default_rng(7)
    outputs = {f"sess-{i}": list(range(5)) for i in range(CONC)}
    for step in range(4):
        for req in outputs:
            rows = np.zeros((BLOCK, LAYERS, TOP_K), dtype=np.uint8)
            # Distinct ids inside a row, as the router's top-k guarantees.
            for row in range(BLOCK):
                rows[row, :, :] = np.stack(
                    [rng.choice(high + 1, size=TOP_K, replace=False) for _ in range(LAYERS)]
                ).astype(np.uint8)
            # token_start advances by the rows accepted in the previous step.
            dump.observe(req, rows, len(outputs[req]), step * 5)
        dump.flush_step()
    written = dump.write()
    assert written is not None
    return written


def validate(path: str) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        status = check(
            path,
            None,
            1.0,
            log_mean_al=None,
            first_moe_layer=1,
            expect_layers=LAYERS,
            top_k_expected=TOP_K,
            max_expert_id=255,
            pad_id=None,
            layer_note="",
            rank_count=8,
        )
    return status, buffer.getvalue()


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        global_path = build(tmp, 255)
        status, output = validate(global_path)
        assert status == 0, output
        assert "global ids, not per-rank" in output, output

        local_path = build(os.path.join(tmp, "local"), 31)
        status, output = validate(local_path)
        assert status == 1, output
        assert "per-rank ids" in output, output
    print("validate_ergo_router_dump: global-id check ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
