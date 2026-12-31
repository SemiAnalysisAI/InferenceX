#!/usr/bin/env bash
# Ergo MoE microbenchmark: today's DeepGEMM MegaMoE expert call at a chosen number of distinct
# experts on the busiest rank, timed on one B300 node through OperatorX with the recipe's own
# MoE flags. Measurement only; the AgentX benchmark below is a short formality and contributes
# no number.
#
# The setup script is the deliverable. It brings OperatorX in at a branch ref (only this
# recipe tree is staged into the container), stages it the way the sweep runner does, runs one
# EP8 rank group, and writes the timings to /logs/profile/moe_bench.json.
set -uo pipefail
LOGDIR=/logs/profile
mkdir -p "$LOGDIR" 2>/dev/null || LOGDIR=/tmp/logs   # the image's log mount, else local
mkdir -p "$LOGDIR"
LOG="$LOGDIR/moe_bench.log"
cp "${BASH_SOURCE[0]}" "$LOGDIR/setup_script.sh" 2>/dev/null || true
export PYTHONUNBUFFERED=1
log() { echo "[moe-bench] $*" | tee -a "$LOG"; }

REF="${MOE_BENCH_REF:-dnm/b300-ergo-moe-bench}"
TASKS=8                       # one EP8 process group on this node's eight GPUs
DEADLINE_S="${MOE_BENCH_DEADLINE_S:-1500}"

log "date=$(date -u +%FT%TZ) host=$(hostname) pwd=$PWD"
log "env: $(env | grep -iE '^(SLURM_[A-Z_]+|GITHUB_[A-Z_]+|HF_HOME|HF_HUB_CACHE|OPERATORX_[A-Z_]+|NCCL_[A-Z_]+)=' | sort | tr '\n' ' ' | head -c 1200)"
log "gpus: $(nvidia-smi -L 2>/dev/null | wc -l) visible; python: $(python3 -V 2>&1)"
log "vllm: $(python3 -c 'import vllm;print(vllm.__version__)' 2>&1 | tail -1); srun: $(command -v srun || echo none)"

# ---- OperatorX source: this container carries only the recipe tree, so fetch the branch ----
SRC=/tmp/infx-src
if [ ! -f "$SRC/operatorx/ci.py" ]; then
  rm -rf "$SRC"
  log "cloning InferenceX@$REF"
  git clone --quiet --depth 1 --branch "$REF" https://github.com/SemiAnalysisAI/InferenceX.git "$SRC" \
    >> "$LOG" 2>&1 || log "clone failed"
fi
if [ ! -f "$SRC/operatorx/ci.py" ]; then
  log "no OperatorX source; nothing to measure"
  exit 0
fi
log "source: $(git -C "$SRC" rev-parse HEAD) $(git -C "$SRC" log -1 --format=%s)"

# ---- stage it the way the runner does: /opx/source, /opx/testlists/p0-l0, /opx/results ----
STAGE=/tmp/opx_stage
rm -rf "$STAGE" /opx
mkdir -p "$STAGE/source" "$STAGE/testlists/p0-l0" "$STAGE/results" "$STAGE/cache"
cp -r "$SRC/operatorx" "$STAGE/source/operatorx"
rm -rf "$STAGE/source/operatorx/results" "$STAGE/source/operatorx/__pycache__"
for part in runtime bench; do
  [ -d "$SRC/collectivex/$part" ] && mkdir -p "$STAGE/source/collectivex" && cp -r "$SRC/collectivex/$part" "$STAGE/source/collectivex/$part"
done
cp "$SRC/operatorx/testlists/dev/moe_ergo_distinct.json" "$STAGE/testlists/p0-l0/" || { log "testlist missing"; exit 0; }
ln -s "$STAGE" /opx || { log "cannot link /opx (needs root in the container)"; exit 0; }

# ---- the experts class must resolve before any GPU time is spent ----
log "import check: $(PYTHONPATH=/opx/source python3 - <<'PY' 2>&1 | tail -6
import importlib, pkgutil
try:
    import vllm
    print("vllm", vllm.__version__)
    for root in ("vllm.models", "vllm.model_executor.models", "vllm.model_executor.layers.fused_moe"):
        try:
            pkg = importlib.import_module(root)
        except Exception as e:
            print(root, "no:", type(e).__name__); continue
        names = [m.name for m in pkgutil.iter_modules(pkg.__path__, pkg.__name__ + ".")]
        print(root, "->", [n for n in names if "ergo" in n.lower() or "mega" in n.lower()][:6])
    from operatorx.runners.common.vllm import mega_moe
    print("resolved:", mega_moe._experts_cls("probe").__module__)
except Exception as e:
    print("IMPORT CHECK FAILED:", type(e).__name__, str(e)[:300])
PY
)"

# The recipe serves these; the case itself carries Ergo's expert shapes and its EP8 parallel.
ENGINE_ARGS='{"served-model-name":"Amazon-FMR/Ergo","moe-backend":"deep_gemm_mega_moe","enable-expert-parallel":true}'
export OPERATORX_PARALLEL='{"tp":8,"dp":1,"ep":8}'
export OPERATORX_PART=0 OPERATORX_LANES=1 WORLD_SIZE=$TASKS
export OPERATORX_MODE=timing OPERATORX_TESTLISTS=moe_ergo_distinct
export OPERATORX_BACKENDS=vllm OPERATORX_ENGINE_ARGS="$ENGINE_ARGS"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + RANDOM % 2000))
export PYTHONDONTWRITEBYTECODE=1
export OPERATORX_SOURCE_SHA="$(git -C "$SRC" rev-parse HEAD)"
export OPERATORX_GITHUB_RUN_ID="${GITHUB_RUN_ID:-0}" OPERATORX_GITHUB_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-1}"

start=$(date +%s)
pids=()
for i in $(seq 0 $((TASKS - 1))); do
  SLURM_PROCID=$i SLURM_LOCALID=$i SLURM_NTASKS=$TASKS SLURM_JOB_ID="${SLURM_JOB_ID:-0}" \
    timeout -k 20 "$DEADLINE_S" python3 /opx/source/operatorx/ci.py rank \
    > "$LOGDIR/moe_bench_rank$i.log" 2>&1 &
  pids+=($!)
done
rcs=""
for p in "${pids[@]}"; do wait "$p"; rcs="$rcs $?"; done
log "rank exits:${rcs} wall=$(( $(date +%s) - start ))s"

python3 - <<'PY' >> $LOG 2>&1
import json, os, pathlib
files = sorted(pathlib.Path("/opx/results").rglob("*.json"))
rows = []
for p in files:
    try:
        rows.append({"file": str(p), "data": json.loads(p.read_text())})
    except Exception as e:
        rows.append({"file": str(p), "error": str(e)})
out = pathlib.Path(os.environ.get("LOGDIR", "/logs/profile")) / "moe_bench.json"
out.write_text(json.dumps(rows, indent=1)[:400000])
print(f"result files: {len(rows)} -> {out}")
PY
grep -l . $LOGDIR/moe_bench_rank*.log 2>/dev/null | head -3 | while read -r f; do echo "[$f]"; tail -15 "$f"; done | tee -a $LOG
log "done"
exit 0
