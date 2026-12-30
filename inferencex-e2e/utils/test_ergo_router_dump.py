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


def test_glm54_loop_visits_kept_separate_and_in_order() -> None:
    """A loop model's visits stay the engine's axis: 103 MoE visits, two per looped layer."""
    visits, top_k, block, conc = 103, 8, 4, 8
    # Every visit carries its own ids, so a merge or reordering of visits cannot pass.
    pattern = (np.arange(visits)[:, None] * top_k + np.arange(top_k)) % 256

    def rows_for(num_rows: int) -> np.ndarray:
        return np.broadcast_to(pattern[None], (num_rows, visits, top_k)).astype(np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        dump = ErgoRouterDump(
            tmp, case="c8", target_steps=2, warmup_steps=0, conc=conc, block=block,
            expect_layers=visits,
        )
        for _ in range(2):
            for i in range(conc):
                dump.observe(f"sess-{i}", rows_for(block), block, 0)
            dump.flush_step()
        dump.write()
        data = np.load(dump.path())
        ids = data["expert_ids"]
        assert ids.shape == (2, visits, block * conc, top_k), ids.shape
        for step in range(2):
            for row in range(block * conc):
                assert np.array_equal(ids[step, :, row, :], pattern), "visit axis changed"


def test_glm54_installer_patches_an_unknown_connector() -> None:
    """The GLM installer finds the trim line by shape, not by the Ergo image's anchor."""
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    script = os.path.join(root, "benchmarks/multi_node/srt-slurm-recipes/configs",
                          "glm54-router-dump-b300.sh")
    with tempfile.TemporaryDirectory() as tmp:
        package = os.path.join(tmp, "vllm")
        connector_dir = os.path.join(package, "distributed/aux_output_connector")
        os.makedirs(connector_dir)
        open(os.path.join(package, "__init__.py"), "w").write('__version__ = "0"\n')
        open(os.path.join(package, "distributed/__init__.py"), "w").write("")
        open(os.path.join(connector_dir, "__init__.py"), "w").write("")
        connector = os.path.join(connector_dir, "connector.py")
        open(connector, "w").write(
            "class C:\n"
            "    def take_output(self, request, request_output):\n"
            "        local_end = request.num_tokens - 1 - request_output.token_start\n"
            "        return request_output.rows[:local_end]\n"
        )
        env = {**os.environ, "PYTHONPATH": tmp}
        first = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
        assert first.returncode == 0, first.stderr
        patched = open(connector).read()
        assert patched.index("_ergo_router_observe(") < patched.index("rows[:local_end]")
        second = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
        assert second.returncode == 0, second.stderr
        assert open(connector).read() == patched, "installer is not idempotent"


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
    test_glm54_loop_visits_kept_separate_and_in_order()
    test_glm54_installer_patches_an_unknown_connector()
    test_installer_embeds_module()
    print("all ergo router dump hook tests passed")
