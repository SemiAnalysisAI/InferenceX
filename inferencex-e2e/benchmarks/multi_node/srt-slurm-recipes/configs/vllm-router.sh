#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars ROUTER_VERSION
pip_install=(python3 -m pip install)
if python3 -m pip install --help 2>/dev/null | grep -q -- --break-system-packages; then
    pip_install+=(--break-system-packages)
fi
"${pip_install[@]}" --quiet "vllm-router==${ROUTER_VERSION}"

# srtctl execs the worker from the parent shell after this setup child exits.
python3 - "$PPID" <<'PY'
import resource
import sys

pid = int(sys.argv[1])
soft, hard = resource.prlimit(pid, resource.RLIMIT_MEMLOCK)
if soft != hard:
    resource.prlimit(pid, resource.RLIMIT_MEMLOCK, (hard, hard))
PY

# Diagnostic branch only: log which path each GLM MoE layer's shared expert takes after weights load.
python3 - <<'PY'
import importlib.util
from pathlib import Path
root = Path(importlib.util.find_spec("vllm").origin).parent
f = root / "models/glm_loop/nvidia/ep_mega_moe.py"
f.write_text(f.read_text() + '''

_diag_build = _MegaExperts.build


def _diag(self, layer):
    _diag_build(self, layer)
    m = self.mega
    s = self.moe.shared_experts
    logger.info(
        "DIAG %s fused=%s num_shared=%s spec=%s hidden_quant=%s old_linear_numel=%s+%s",
        self.prefix, self.fuse_shared, m.num_shared_experts, m.shared_spec, m.weight_format.hidden_quant,
        s.gate_up_proj.weight.numel(), s.down_proj.weight.numel(),
    )


_MegaExperts.build = _diag
''')
print("DIAG installed in", f)
PY
