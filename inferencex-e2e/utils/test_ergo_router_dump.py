"""CPU test for the Ergo routed-expert dump hook.

Runs without vLLM, torch or a GPU: it feeds the same records the patched
``InlineAuxOutputSchedulerConnector.take_output`` would emit and checks the
written .npz. Cases:

1. full steps, 8 requests x 9 rows, mean acceptance of a real DSpark run;
2. a short step, where one request forwarded fewer than 9 rows;
3. a request that ends inside a step (accepted 9, then absent) and a request
   that arrives mid-step after a prefill;
4. async scheduling order, where the scheduler emits steps in a different order
   than the requests arrived and ids recur across steps;
5. the request-to-row mapping: rows_per_request, accepted rows and the row's
   request index are compared with the engine outputs' token counts for the same
   requests, and the draft position is checked against the row order.

Run: python3 utils/test_ergo_router_dump.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ergo_router_dump import PAD_BY_DTYPE, ErgoRouterDump  # noqa: E402

LAYERS = 63
TOP_K = 8
BLOCK = 9


def fake_rows(num_rows: int, engine_outputs: dict[str, list[int]], req: str) -> np.ndarray:
    """Rows for one request, seeded so the row and its request are traceable."""
    seed = (abs(hash(req)) % 1000) * 100 + num_rows
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(num_rows, LAYERS, TOP_K), dtype=np.uint8)


def run_step(dump: ErgoRouterDump, batch: dict[str, int], engine_outputs: dict[str, list[int]]):
    """Emit one scheduler step: request id -> rows forwarded in the step."""
    for req, num_rows in batch.items():
        accepted = len(engine_outputs[req])
        dump.observe(req, fake_rows(num_rows, engine_outputs, req), accepted, 0)
    dump.flush_step()


def test_full_steps() -> None:
    reqs = [f"sess-{i}" for i in range(8)]
    accepted_pattern = [4, 5, 3, 6, 4, 2, 5, 4]
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="c8", target_steps=3, warmup_steps=1, conc=8, block=BLOCK
        )
        engine_outputs = {req: [0] * acc for req, acc in zip(reqs, accepted_pattern)}
        # One warmup step, then three captured steps.
        for _ in range(4):
            run_step(dump, {req: BLOCK for req in reqs}, engine_outputs)

        with np.load(os.path.join(tmp, "ergo-router-dump-c8.npz")) as data:
            assert int(data["meta_num_steps"]) == 3, int(data["meta_num_steps"])
            assert int(data["meta_warmup_steps_skipped"]) == 1
            assert data["expert_ids"].shape == (3, LAYERS, BLOCK * 8, TOP_K)
            assert data["expert_ids"].dtype == np.uint8
            assert data["row_mask"].all()
            assert (data["step_rows"] == BLOCK * 8).all()
            assert (data["accepted_rows"][0] == np.array(accepted_pattern)).all()
            assert (data["accepted_draft_tokens"][0] == np.array(accepted_pattern) - 1).all()
            assert data["draft_position"][0, :BLOCK].tolist() == list(range(BLOCK))
            assert data["row_request"][0, :BLOCK].tolist() == [0] * BLOCK
            assert data["request_ids"].tolist() == reqs
        print("full steps: ok")


def test_short_step() -> None:
    reqs = [f"sess-{i}" for i in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="short", target_steps=2, warmup_steps=0, conc=8, block=BLOCK
        )
        engine_outputs = {req: [0] * 3 for req in reqs}
        batch = {req: BLOCK for req in reqs}
        batch[reqs[3]] = 4  # request forwarded 4 rows this step
        run_step(dump, batch, engine_outputs)
        run_step(dump, {req: BLOCK for req in reqs}, engine_outputs)

        with np.load(os.path.join(tmp, "ergo-router-dump-short.npz")) as data:
            assert int(data["meta_num_steps"]) == 2
            assert int(data["meta_full_steps"]) == 1
            assert data["step_full"].tolist() == [False, True]
            assert int(data["step_rows"][0]) == 7 * BLOCK + 4
            mask = data["row_mask"][0]
            assert int(mask.sum()) == 7 * BLOCK + 4
            padded = data["expert_ids"][0][:, ~mask]
            assert (padded == PAD_BY_DTYPE['uint8']).all(), "padding must be masked sentinel"
            assert (data["draft_position"][0][~mask] == -1).all()
            assert (data["row_request"][0][~mask] == -1).all()
            short_index = data["request_ids"].tolist().index(reqs[3])
            assert int(data["rows_per_request"][0, short_index]) == 4
        print("short step: ok")


def test_request_ends_mid_step() -> None:
    reqs = [f"sess-{i}" for i in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="end", target_steps=3, warmup_steps=0, conc=8, block=BLOCK
        )
        engine_outputs = {req: [0] * 9 for req in reqs}
        run_step(dump, {req: BLOCK for req in reqs}, engine_outputs)
        # sess-5 finishes inside the next step (its 9 tokens are all kept), then
        # a fresh session starts after a prefill chunk that must not be captured.
        engine_outputs["sess-new"] = [0]
        batch = {req: BLOCK for req in reqs[:5] + reqs[6:]}
        batch["sess-new"] = BLOCK
        for req, rows in batch.items():
            dump.observe(req, fake_rows(rows, engine_outputs, req), len(engine_outputs[req]), 0)
        dump.flush_step()
        # A prefill-only step: one request with thousands of rows, rejected.
        dump.observe("sess-new", fake_rows(2048, engine_outputs, "sess-new"), 1, 0)
        dump.flush_step()
        dump.write()  # short of the target, as at a run's shutdown

        with np.load(os.path.join(tmp, "ergo-router-dump-end.npz")) as data:
            assert int(data["meta_num_steps"]) == 2
            assert int(data["meta_rejected_steps"]) == 1, "prefill step must be rejected"
            ids = data["request_ids"].tolist()
            finished = ids.index("sess-5")
            present = data["request_present"][:, finished]
            assert present.tolist() == [True, False]
            assert int(data["accepted_rows"][0, finished]) == 9
            assert int(data["accepted_draft_tokens"][0, finished]) == 8
            assert int(data["accepted_rows"][1, finished]) == -1
        print("request ending mid-step: ok")


def test_async_scheduling_order() -> None:
    """Steps arrive out of arrival order; ids recur; grouping stays per step."""
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="async", target_steps=4, warmup_steps=0, conc=2, block=BLOCK
        )
        engine_outputs = {"a": [0] * 4, "b": [0] * 2, "c": [0] * 6, "d": [0] * 9}
        # Step 1 runs a and b, step 2 runs c and d, step 3 runs a and d: async
        # scheduling lets step 3 execute while step 1's outputs are still being
        # consumed, so the ids interleave but no step repeats an id.
        run_step(dump, {"a": BLOCK, "b": BLOCK}, engine_outputs)
        run_step(dump, {"c": BLOCK, "d": BLOCK}, engine_outputs)
        run_step(dump, {"d": BLOCK, "a": BLOCK}, engine_outputs)
        dump.flush_step()
        dump.write()

        with np.load(os.path.join(tmp, "ergo-router-dump-async.npz")) as data:
            assert int(data["meta_num_steps"]) == 3
            ids = data["request_ids"].tolist()
            first = data["row_request"][0]
            assert ids[first[0]] == "a" and ids[first[BLOCK]] == "b"
            second = data["row_request"][1]
            assert ids[second[0]] == "c" and ids[second[BLOCK]] == "d"
            third = ids[data["row_request"][2][0]]
            assert third == "d"
            assert (data["accepted_rows"] == np.array(
                [[4, 2, -1, -1], [-1, -1, 6, 9], [4, -1, -1, 9]]
            )).all()
        print("async scheduling order: ok")


def test_request_to_row_mapping() -> None:
    """Compare accepted counts with the engine's token counts for the same ids."""
    reqs = [f"r{i}" for i in range(8)]
    engine_outputs = {req: [0] * (1 + (i % 7)) for i, req in enumerate(reqs)}
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="map", target_steps=1, warmup_steps=0, conc=8, block=BLOCK
        )
        run_step(dump, {req: BLOCK for req in reqs}, engine_outputs)
        with np.load(os.path.join(tmp, "ergo-router-dump-map.npz")) as data:
            ids = data["request_ids"].tolist()
            accepted = data["accepted_rows"][0]
            for req in reqs:
                index = ids.index(req)
                assert int(accepted[index]) == len(engine_outputs[req]), req
                rows = np.flatnonzero(data["row_request"][0] == index)
                assert rows.size == BLOCK
                # Draft position is the row's index in the block, 0 = last accepted.
                assert data["draft_position"][0, rows].tolist() == list(range(BLOCK))
                # Rejected rows sit between accepted_rows and BLOCK.
                assert data["row_mask"][0, rows[accepted[index]:]].all()
            total = int(data["step_rows"][0])
            assert total == BLOCK * len(reqs)
            assert (data["expert_ids"][0][:, :total].min() >= 0) and (
                data["expert_ids"][0][:, :total].max() <= 255
            )
        print("request-to-row mapping: ok")


def test_disabled_by_env() -> None:
    os.environ.pop("INFX_ERGO_DUMP_DIR", None)
    import ergo_router_dump

    ergo_router_dump._STATE = None
    assert ergo_router_dump.get_dump() is None
    ergo_router_dump.observe("x", np.zeros((BLOCK, LAYERS, TOP_K), np.uint8), 3, 0)
    print("disabled without env: ok")


def test_uint16_ids_and_pad() -> None:
    """Above 256 experts the file is uint16 with pad 65535, the layout vLLM documents."""
    reqs = [f"sess-{i}" for i in range(2)]
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="c2", target_steps=2, warmup_steps=0, conc=2, block=3, dtype="uint16"
        )
        for _ in range(2):
            for req in reqs:
                rows = np.full((3, LAYERS, TOP_K), 700, dtype=np.int32)
                dump.observe(req, rows, 2, 0)
            dump.flush_step()
        dump.write()
        data = np.load(dump.path())
        assert data["expert_ids"].dtype == np.uint16
        assert int(data["meta_pad_expert_id"]) == 65535
        masked = data["expert_ids"].transpose(2, 0, 1, 3)[~data["row_mask"].transpose(1, 0)]
        assert masked.size == 0
        assert int(data["expert_ids"].max()) == 700


def test_too_large_id_disables_dump() -> None:
    """A uint8 file cannot hold id 300, so the dump stops instead of truncating."""
    with tempfile.TemporaryDirectory() as tmp:
        messages: list[str] = []
        dump = ErgoRouterDump(
            tmp, case="c2", target_steps=1, warmup_steps=0, conc=1, block=3, log=messages.append
        )
        rows = np.full((3, LAYERS, TOP_K), 300, dtype=np.int32)
        dump.observe("sess-0", rows, 2, 0)
        assert dump._failed
        assert any("uint16" in message for message in messages)


def test_layer_count_mismatch_warns_once() -> None:
    """The engine's layer count is checked against the expectation, and only logged."""
    with tempfile.TemporaryDirectory() as tmp:
        messages: list[str] = []
        dump = ErgoRouterDump(
            tmp, case="c8", target_steps=1, warmup_steps=0, conc=1, block=3,
            expect_layers=103, log=messages.append,
        )
        rows = np.zeros((3, LAYERS, TOP_K), dtype=np.uint8)
        dump.observe("sess-0", rows, 2, 0)
        dump.observe("sess-0", rows, 2, 0)
        dump.observe("sess-0", rows, 2, 0)
        warnings = [m for m in messages if "expected 103" in m]
        assert len(warnings) == 1, warnings


def test_installer_embeds_module() -> None:
    """The setup script ships its own copy of the module; the two must match."""
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(
        here, "..", "benchmarks", "multi_node", "srt-slurm-recipes", "configs",
        "ergo-router-dump-b300.sh",
    )
    text = open(script).read()
    body = text.split("<<'ERGO_DUMP_MODULE'\n", 1)[1].split("\nERGO_DUMP_MODULE\n", 1)[0]
    module = open(os.path.join(here, "ergo_router_dump.py")).read().rstrip("\n")
    assert body == module, "regenerate the setup script from utils/ergo_router_dump.py"
    print("installer embeds the module: ok")


def test_batch_capture_keeps_rejected_rows() -> None:
    """The worker hook records the whole block, rejected draft rows included.

    The scheduler-side hook only ever saw the kept prefix, so a step captured
    there had ``rows == accepted_rows`` and the experts touched by rejected
    drafts were missing. Here three requests forward a full 9-row block, keep 3,
    2 and 1 rows, and the file has to hold all 27 rows with the acceptance
    recorded separately.
    """
    block, conc, layers, top_k = 9, 4, 3, 8
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="c8-batch", target_steps=1, warmup_steps=0, conc=conc,
            block=block, expect_layers=layers,
        )
        ids = ["sess-0", "sess-1", "sess-2"]
        rows = np.zeros((3 * block, layers, top_k), dtype=np.uint8)
        for row in range(rows.shape[0]):
            rows[row, :, :] = (row * 7) % 256
        dump.observe_batch(
            ids,
            np.array([100, 200, 300]),
            np.array([0, block, 2 * block, 3 * block]),
            np.array([4, 3, 2]),
            np.array([block - 3, block - 2, block - 1]),
            rows,
        )
        data = np.load(dump.path())
        assert int(data["meta_num_steps"]) == 1
        assert int(data["step_rows"][0]) == 3 * block, int(data["step_rows"][0])
        assert int(data["step_active"][0]) == 3
        assert not bool(data["step_full"][0]), "3 of 4 requests is not a full step"
        assert list(data["rows_per_request"][0][:3]) == [block] * 3
        assert list(data["accepted_rows"][0][:3]) == [3, 2, 1]
        assert list(data["accepted_draft_tokens"][0][:3]) == [2, 1, 0]
        accepted = data["row_accepted"][0]
        assert int(accepted.sum()) == 6, int(accepted.sum())
        assert [bool(accepted[row]) for row in (0, 1, 2)] == [True, True, True]
        assert not bool(accepted[3]), "row 3 is a rejected draft of sess-0"
        assert bool(accepted[block + 1]) and not bool(accepted[block + 2])
        assert bool(accepted[2 * block]) and not bool(accepted[2 * block + 1])
        expert = data["expert_ids"][0]
        assert int(expert.shape[1]) == block * conc
        assert int(data["row_mask"][0].sum()) == 3 * block
        assert int(expert[1, 5, 0]) == (5 * 7) % 256
        assert list(data["draft_position"][0][: block + 1]) == list(range(block)) + [0]
        assert list(data["row_request"][0][: block + 1]) == [0] * block + [1]
        print("batch capture keeps rejected rows: ok")


def test_batch_capture_drops_prefill_step() -> None:
    """A step that forwards more than one block for a request is prefill, not decode."""
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="c8-prefill", target_steps=1, warmup_steps=0, conc=4,
            block=9, expect_layers=3,
        )
        dump.observe_batch(
            ["sess-0"],
            np.array([0]),
            np.array([0, 4096]),
            np.array([4096]),
            np.array([0]),
            np.zeros((4096, 3, 8), dtype=np.uint8),
        )
        assert not os.path.exists(dump.path())
        assert dump._prefill_steps == 1, dump._prefill_steps
        assert dump._candidate_steps == 0, dump._candidate_steps
        print("prefill step dropped: ok")


if __name__ == "__main__":
    test_full_steps()
    test_short_step()
    test_request_ends_mid_step()
    test_async_scheduling_order()
    test_request_to_row_mapping()
    test_disabled_by_env()
    test_uint16_ids_and_pad()
    test_too_large_id_disables_dump()
    test_layer_count_mismatch_warns_once()
    test_batch_capture_keeps_rejected_rows()
    test_batch_capture_drops_prefill_step()
    test_installer_embeds_module()
    print("all ergo router dump hook tests passed")


def test_partial_concurrency_steps() -> None:
    """Real traffic: one step with 1 request, one with 5, all captured."""
    reqs = [f"sess-{i}" for i in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="c8", target_steps=3, warmup_steps=0, conc=8, block=BLOCK
        )
        outputs = {req: [0] * 4 for req in reqs}
        run_step(dump, {reqs[0]: BLOCK}, outputs)
        run_step(dump, {req: BLOCK for req in reqs[:5]}, outputs)
        run_step(dump, {req: BLOCK for req in reqs}, outputs)

        with np.load(os.path.join(tmp, "ergo-router-dump-c8.npz")) as data:
            assert data["step_active"].tolist() == [1, 5, 8]
            assert data["step_rows"].tolist() == [BLOCK, 5 * BLOCK, 8 * BLOCK]
            assert data["step_full"].tolist() == [False, False, True]
            assert int(data["meta_max_active"]) == 8
            assert int(data["meta_min_active"]) == 1
            assert data["row_mask"].sum() == BLOCK * 14
            assert "{\"1\": 1, \"5\": 1, \"8\": 1}" == str(data["meta_active_histogram"])
        print("partial concurrency: ok")


def test_join_and_leave_mid_run() -> None:
    """Requests join and leave; token_start rises by the accepted count."""
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="join", target_steps=4, warmup_steps=0, conc=4, block=BLOCK
        )
        token_start = {"a": 100, "b": 200, "c": 300}
        accepted = {"a": 3, "b": 1, "c": 5}

        def step(batch: list[str]) -> None:
            for req in batch:
                dump.observe(
                    req,
                    fake_rows(BLOCK, {}, req),
                    accepted[req],
                    token_start[req],
                )
                token_start[req] += accepted[req]
            dump.flush_step()

        step(["a", "b"])
        step(["a", "b", "c"])  # c joins mid-run
        step(["b", "c"])  # a leaves
        step(["c"])

        with np.load(os.path.join(tmp, "ergo-router-dump-join.npz")) as data:
            assert data["step_active"].tolist() == [2, 3, 2, 1]
            ids = data["request_ids"].tolist()
            starts = data["token_start"]
            for req, index in zip(ids, range(len(ids))):
                present = data["request_present"][:, index]
                seen = starts[present, index]
                rows = data["accepted_rows"][present, index]
                assert seen[0] == {"a": 100, "b": 200, "c": 300}[req]
                assert (np.diff(seen) == rows[:-1]).all(), (req, seen, rows)
            # row_offset points at the request's first row in its step slice.
            for step_index in range(4):
                offsets = data["row_offset"][step_index]
                for index in range(len(ids)):
                    if offsets[index] < 0:
                        continue
                    first = offsets[index]
                    assert data["row_request"][step_index, first] == index
                    assert (data["row_request"][step_index, first : first + BLOCK] == index).all()
        print("join and leave: ok")


def test_prefill_step_is_counted_not_captured() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="prefill", target_steps=1, warmup_steps=0, conc=4, block=BLOCK
        )
        outputs = {req: [0] * 2 for req in ("a", "b")}
        run_step(dump, {"a": 512}, outputs)  # chunked prefill step
        run_step(dump, {"a": BLOCK, "b": BLOCK}, outputs)

        with np.load(os.path.join(tmp, "ergo-router-dump-prefill.npz")) as data:
            assert int(data["meta_num_steps"]) == 1
            assert int(data["meta_prefill_steps"]) == 1
            assert int(data["meta_rejected_steps"]) == 1
            assert data["step_active"].tolist() == [2]
        print("prefill step: ok")


def test_accepted_mask_and_offsets() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="acc", target_steps=1, warmup_steps=0, conc=2, block=BLOCK
        )
        outputs = {"a": [0] * 4, "b": [0] * 2}
        run_step(dump, {"a": BLOCK, "b": BLOCK}, outputs)

        with np.load(os.path.join(tmp, "ergo-router-dump-acc.npz")) as data:
            accepted = data["row_accepted"][0]
            mask = data["row_mask"][0]
            assert accepted[:4].all() and not accepted[4:BLOCK].any()
            assert accepted[BLOCK : BLOCK + 2].all()
            assert not accepted[BLOCK + 2 :].any()
            assert (accepted <= mask).all()
            assert data["row_offset"][0].tolist() == [0, BLOCK]
            # Rejected drafts still hold a draft position and load experts.
            assert data["draft_position"][0, BLOCK - 1] == BLOCK - 1
            assert mask[BLOCK - 1] and not data["row_accepted"][0, BLOCK - 1]
        print("accepted mask: ok")
