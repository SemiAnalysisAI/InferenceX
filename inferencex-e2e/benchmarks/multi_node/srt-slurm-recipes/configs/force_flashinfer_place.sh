#!/usr/bin/env bash
# force_flashinfer.sh plus load-aware session placement in SGLang's DP controller.
# A session's first request goes to the DP rank with the fewest total tokens
# (--load-balance-method total_tokens); later requests stay on that rank. The session
# is X-Correlation-ID, which AIPerf already sends and sgl-router already forwards.
# Run sgl-router without --dp-aware, or its own rank wins.
set -euo pipefail
bash "$(dirname "${BASH_SOURCE[0]}")/force_flashinfer.sh"
python3 - "${SGLANG_SRT:-/sgl-workspace/sglang/python/sglang/srt}" <<'PY'
import fcntl, os, sys
from pathlib import Path
root = Path(sys.argv[1])
edits = {
    "entrypoints/openai/serving_base.py": [(
        "        return raw_request.headers.get(ROUTING_KEY_HEADER)\n",
        '        return raw_request.headers.get("x-correlation-id")  # session placement\n',
    )],
    "managers/data_parallel_controller.py": [(
        """        target_worker = self.dp_budget.dispatch(
            LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=estimated_tokens
        )
""",
        """        # session placement: least-loaded rank on first use, then sticky.
        ranks = self.__dict__.setdefault("_session_ranks", {})
        key = getattr(req, "routing_key", None)
        target_worker = ranks.get(key) if key else None
        if target_worker is None:
            before = list(self.dp_budget.total_tokens)
            target_worker = self.dp_budget.dispatch(
                LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=estimated_tokens
            )
            if key:
                ranks[key] = target_worker
            logger.info(
                f"[session placement] key={key} rank={target_worker} "
                f"tokens={estimated_tokens} sessions={len(ranks)} load={before}"
            )
        else:
            self.dp_budget.total_requests[target_worker] += 1
            self.dp_budget.total_tokens[target_worker] += estimated_tokens
""",
    )],
}
with open("/tmp/session_placement.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for name, pairs in edits.items():
        path = root / name
        text = path.read_text()
        for old, new in pairs:
            if text.count(new) == 1 and text.count(old) == 0:
                state = "already patched"
                continue
            if text.count(old) != 1 or text.count(new):
                raise SystemExit(f"session placement: FAILED, {path} has {text.count(old)} matches, expected 1")
            text = text.replace(old, new)
            state = "patched"
        compile(text, str(path), "exec")
        if state == "patched":
            staged = path.with_name(f".{path.name}.{os.getpid()}")
            staged.write_text(text)
            os.chmod(staged, path.stat().st_mode)
            staged.replace(path)
        print(f"session placement: {state} {path}", flush=True)
PY
