#!/usr/bin/env bash
# Dispatch-only CPU socket probe on one exclusive node, run on the host (no Pyxis).
# Subcommands, in workflow order: fetch | import | allocate | run | finalize.
# Harness contract: scripts/ci_fullpass.sh from the bundle. Images are imported (--import-only)
# into the private stage on the runner host before any node is held, or on the allocated node
# when the runner host has no enroot.
# Stage layout: bundle/ (harness), img/ (images), pyenv/ (aarch64 Python stage), age/, and out/
# (login/, compute/, ci-logs/, squash.tsv), which is the only part that leaves, encrypted.
#
# Log hygiene: this script prints only fixed phase words, integers and validated progress
# counters. Every external command writes to files under $LOGS (runner-local) or the private
# stage. Never add `set -x`, never cat a log to stdout, never echo a path, node name, job id
# or URL.
set -euo pipefail
umask 077

: "${RUNNER_TEMP:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"
LOGS="$RUNNER_TEMP/cpuprobe-logs"            # runner-local, copied only into the encrypted bundle
STATE="$RUNNER_TEMP/cpuprobe-state"          # runner-local: stage path, job id, phase codes
JOB_NAME="cpuprobe-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
SESSION_DIR="/dev/shm/cpuprobe-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"   # the harness creates and removes it
JOB_LIMIT_MIN=900      # timeout-minutes of the probe job
ALLOC_LIMIT_MIN=600    # salloc --time asked first; 375 if the partition refuses it
IMPORT_LIMIT_MIN=240   # upper bound for one image import pass; the cache carries over to the next run
IMPORT_STALL_MIN=45    # stop the import when no image finished for this long, so its logs come back early
SCALE_MIN=21           # parallel copies: levels that no longer fit are left out
KILL_GRACE_S=300       # SIGTERM to SIGKILL; the harness needs up to 180 s to stop a point
# age v1.4.0 linux-arm64 (the gb200-nv runner hosts are ARM64); digest matches the GitHub
# release asset digest.
AGE_URL="https://github.com/FiloSottile/age/releases/download/v1.4.0/age-v1.4.0-linux-arm64.tar.gz"
AGE_SHA256="2d6f8a8c3eb30f365103993601a71fce71e57eeccf6a4c43c42192f899eab436"
mkdir -p "$LOGS" "$STATE"

say() { printf '[cpu-probe] %s\n' "$*"; }
phase_rc() { printf '%s\t%s\n' "$1" "$2" >> "$STATE/phases.tsv"; }

rc_word() {
  # Fixed words for ci_fullpass.sh exit codes; everything else is "other".
  case "$1" in
    0) echo ok ;; 2) echo bad-arguments ;; 10) echo enroot-missing ;; 11) echo no-userns ;;
    12) echo no-mem-limit ;; 13) echo import-failed ;; 14) echo sbx-ns-failed ;;
    15) echo images-invalid ;; 16) echo topology-or-step ;; 17) echo python-env ;;
    18) echo no-slurm ;; 19) echo session-dir ;; 20) echo point-failed ;; 21) echo interrupted ;;
    22) echo venv-stage-failed ;; 23) echo venv-stage-mismatch ;;
    124|137|143) echo timeout ;; *) echo other ;;
  esac
}

shared_root() {
  # The compute-visible shared squash dir of this cluster, read from runners.yaml, never printed.
  python3 - "${CPUPROBE_CLUSTER:?}" <<'PY'
import os, re, sys
name = sys.argv[1].removeprefix("cluster:")
if name not in ("gb200-nv", "gb200-nv-new"):
    sys.exit("unsupported cluster")
text = open("inferencex-e2e/configs/runners.yaml").read()
block = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  \S)", text, re.S | re.M)
squash = block and re.search(r"^      squash:\n        dir: (\S+)\n        visibility: shared", block.group(1), re.M)
if not squash:
    sys.exit("no shared squash dir")
root = squash.group(1)
if os.path.isdir(root) and os.access(root, os.W_OK | os.X_OK):
    print(root)
    sys.exit(0)
sys.exit("no writable shared root")
PY
}

partition() {
  case "${CPUPROBE_CLUSTER:?}" in
    cluster:gb200-nv) echo batch ;; cluster:gb200-nv-new) echo batch_1 ;; *) return 1 ;;
  esac
}

private_dir() {
  # Creates or validates a 0700 directory owned by us, refusing symlinks.
  local dir="$1"
  [[ -d "$dir" ]] || mkdir -m 700 "$dir"
  if [[ -L "$dir" || "$(stat -c %u "$dir")" != "$(id -u)" || "$(stat -c %a "$dir")" != 700 ]]; then
    say "unsafe private directory"; exit 1
  fi
}

job_id() { cat "$STATE/job" 2>/dev/null || true; }
img_dir() { cat "$STATE/imgdir"; }
stage() { cat "$STATE/stage"; }

fetch_bundle() {
  # $1 stage. Anonymous ghcr pull of a one-layer OCI artifact, verified by digest end to end:
  # manifest bytes must hash to the pinned digest, the single layer blob to its manifest digest.
  local stage_dir="$1"
  python3 - "${CPUPROBE_BUNDLE_REPO:?}" "${CPUPROBE_BUNDLE_DIGEST:?}" "$stage_dir" <<'PY'
import hashlib, json, subprocess, sys
repo, digest, stage = sys.argv[1:]
def curl(args, out=None):
    cmd = ["curl", "-sS", "--fail", "--retry", "3", "--max-time", "900", "--proto", "=https"]
    return subprocess.run(cmd + args + (["-o", out] if out else []),
                          check=True, capture_output=out is None).stdout
token = json.loads(curl([f"https://ghcr.io/token?scope=repository:{repo}:pull"]))["token"]
auth = ["-H", f"Authorization: Bearer {token}"]
accept = ["-H", "Accept: application/vnd.oci.image.manifest.v1+json"]
manifest = curl(auth + accept + [f"https://ghcr.io/v2/{repo}/manifests/{digest}"])
if "sha256:" + hashlib.sha256(manifest).hexdigest() != digest:
    sys.exit("manifest digest mismatch")
layers = json.loads(manifest).get("layers", [])
if len(layers) != 1 or not layers[0]["mediaType"].endswith("tar+gzip"):
    sys.exit("bundle must have exactly one tar+gzip layer")
blob = layers[0]["digest"]
# -L follows the CDN redirect; curl drops Authorization on a cross-host redirect.
curl(auth + ["-L", f"https://ghcr.io/v2/{repo}/blobs/{blob}"], out=f"{stage}/bundle.tar.gz")
h = hashlib.sha256()
with open(f"{stage}/bundle.tar.gz", "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
if "sha256:" + h.hexdigest() != blob:
    sys.exit("layer digest mismatch")
PY
  mkdir -m 700 "$stage_dir/bundle"
  tar -C "$stage_dir/bundle" --no-same-owner --no-same-permissions -xzf "$stage_dir/bundle.tar.gz"
  rm -f "$stage_dir/bundle.tar.gz"
  # images.json sits at the bundle root, where ci_fullpass.sh looks by default.
  [[ -x "$stage_dir/bundle/scripts/ci_fullpass.sh" && -f "$stage_dir/bundle/images.json" ]]
}

fetch_age() {
  # $1 stage. Pinned age release for the ARM64 runner host, sha256-checked.
  local stage_dir="$1"
  curl -sS --fail --retry 3 --proto '=https' -L -o "$stage_dir/age.tgz" "$AGE_URL"
  echo "$AGE_SHA256  $stage_dir/age.tgz" | sha256sum --check --quiet
  mkdir -m 700 "$stage_dir/age"
  tar -C "$stage_dir/age" --strip-components=1 -xzf "$stage_dir/age.tgz" age/age
  rm -f "$stage_dir/age.tgz"
}

fetch() {
  local base stage_dir rc=0
  date +%s > "$STATE/t0"
  base="$(shared_root)/.cpuprobe-$(id -u)"
  private_dir "$base"
  stage_dir="$(mktemp -d "$base/${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}-XXXXXX")"
  chmod 700 "$stage_dir"
  mkdir -m 700 "$stage_dir/out"
  printf '%s' "$stage_dir" > "$STATE/stage"

  say "phase=fetch"
  fetch_bundle "$stage_dir" > "$LOGS/fetch.log" 2>&1 || rc=$?
  phase_rc fetch "$rc"; (( rc == 0 )) || { say "phase=fetch rc=$rc"; exit "$rc"; }
  fetch_age "$stage_dir" > "$LOGS/age-fetch.log" 2>&1 || rc=$?
  phase_rc age-fetch "$rc"; (( rc == 0 )) || { say "phase=age-fetch rc=$rc"; exit "$rc"; }
  # Image cache outside the per-run stage, keyed by the bundle's images.json, so an import cut
  # by its time limit carries over to the next run (ci_images.py skips images whose digest
  # matches). finalize removes it after a run that reached the harness's end, unless the run
  # asked to keep it.
  local key; key="$(sha256sum "$stage_dir/bundle/images.json" | cut -c1-16)"
  private_dir "$base/img-$key"
  printf '%s' "$base/img-$key" > "$STATE/imgdir"
  say "image cache: $(find "$base/img-$key" -maxdepth 1 -name '*.digest' | wc -l) images"
  say "phase=fetched"
}

enroot_env() {
  # Private enroot config and runtime, cache, data and temp dirs in the stage, for the login pass
  # and the harness's `enroot version` check. A runner service user may have no /run/user dir.
  local stage_dir d squash; stage_dir="$(stage)"; squash="$(cat "$STATE/squash")"
  for d in config run cache data tmp; do
    [[ -d "$stage_dir/enroot-$d" ]] || mkdir -m 700 "$stage_dir/enroot-$d"
  done
  export ENROOT_CONFIG_PATH="$stage_dir/enroot-config" ENROOT_RUNTIME_PATH="$stage_dir/enroot-run" \
    ENROOT_CACHE_PATH="$stage_dir/enroot-cache" ENROOT_DATA_PATH="$stage_dir/enroot-data" \
    ENROOT_TEMP_PATH="$stage_dir/enroot-tmp" ENROOT_SQUASH_OPTIONS="$squash"
}

import_cmd() {
  # The login pass: images into <stage>/img and the aarch64 Python stage into <stage>/pyenv.
  # "$@" is a wrapper (timeout ...). Runs from the bundle root on whichever host has enroot.
  local stage_dir; stage_dir="$(stage)"
  local wr jobs=16; wr="$(cat "$STATE/workroot" 2>/dev/null || true)"; jobs="$(cat "$STATE/importjobs" 2>/dev/null || echo 16)"
  ( cd "$stage_dir/bundle" && enroot_env && export CPUPROBE_IMPORT_WORK_ROOT="$wr" && \
      "$@" ./scripts/ci_fullpass.sh --import-only --out "$stage_dir/out/login" --images ./images.json \
        --image-dir "$(img_dir)" --import-jobs "$jobs" \
        --setup-venv --venv-dir "$stage_dir/pyenv" --venv-arch aarch64 --venv-glibc 2.34 )
}

free_gib() { python3 -c 'import os, sys; st = os.statvfs(sys.argv[1]); print(st.f_bavail * st.f_frsize >> 30)' "$1" 2>/dev/null || echo -1; }

n_images() { { find "$(img_dir)" -maxdepth 1 -name '*.digest' 2>/dev/null || true; } | wc -l; }

kill_tree() {
  # TERM a process and all its descendants, then KILL whatever is left after the grace period.
  local pids=("$1") i=0 c
  while (( i < ${#pids[@]} )); do
    for c in $(ps -o pid= --ppid "${pids[i]}" 2>/dev/null); do pids+=("$c"); done
    i=$((i + 1))
  done
  kill -TERM "${pids[@]}" 2>/dev/null || true
  for _ in $(seq "$KILL_GRACE_S"); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "${pids[@]}" 2>/dev/null || true
}

import_progress() {
  # Numbers only: finished images, partial squash files, sizes and free space in GiB. Never fatal:
  # files come and go under the running import.
  ( set +e +o pipefail
    img="$(img_dir)"; stage_dir="$(stage)"; venv=pending; total='?'; work=shared; wfree=-1
    [[ -f "$stage_dir/out/login/logs/images.tsv" ]] && total=$(grep -c . "$stage_dir/out/login/logs/images.tsv")
    [[ -f "$stage_dir/pyenv/stage.json" ]] && venv=built
    [[ -s "$STATE/workroot" ]] && { work=local; wfree=$(free_gib "$(cat "$STATE/workroot")"); }
    kib=$(du -sk "$img" 2>/dev/null | awk '{print $1 + 0}'); kib=${kib:-0}
    say "import progress: images=$(find "$img" -maxdepth 1 -name '*.digest' 2>/dev/null | wc -l)/$total venv=$venv" \
      "partial=$(find "$img" -maxdepth 1 -name '*.tmp' 2>/dev/null | wc -l) cache_gib=$(( kib >> 20 )) free_gib=$(free_gib "$img")" \
      "work=$work work_free_gib=$wfree" ) || true
}

pick_work_root() {
  # enroot unpacks every layer into its temp dir before squashing; on the shared network
  # filesystem that is slow enough that no image finished in 4 h. Prefer a local disk on the
  # runner host for that scratch; the finished squash files still go to the shared cache.
  local d t f
  for d in /tmp /var/tmp; do
    [[ -d "$d" && -w "$d" ]] || continue
    t=$(stat -f -c %T "$d" 2>/dev/null || echo unknown)
    case "$t" in lustre|nfs*|gpfs|fuse*|tmpfs|ramfs|unknown) say "work root candidate: fs=$t skipped"; continue;; esac
    f=$(free_gib "$d")
    say "work root candidate: fs=$t free_gib=$f"
    if (( f >= 150 )); then
      local w; w=$(mktemp -d "$d/cpuprobe-work-$(id -u)-XXXXXX") || continue
      chmod 700 "$w"; printf '%s' "$w" > "$STATE/workroot"
      if (( f >= 300 )); then echo 16 > "$STATE/importjobs"; else echo 8 > "$STATE/importjobs"; fi
      return 0
    fi
  done
  : > "$STATE/workroot"; echo 16 > "$STATE/importjobs"
}

patch_work_root() {
  # Point the bundle's import scratch at the picked root (a copy in this run's stage only).
  local f; f="$(stage)/bundle/scripts/ci_fullpass.sh"
  [[ -s "$STATE/workroot" ]] || return 0
  # shellcheck disable=SC2016  # literal $ in the bundle line
  if grep -q '^  IW="\$IMAGE_DIR/.import-work-\$RUN_TOKEN"$' "$f"; then
    # shellcheck disable=SC2016
    sed -i 's|^  IW="\$IMAGE_DIR/.import-work-\$RUN_TOKEN"$|  IW="${CPUPROBE_IMPORT_WORK_ROOT:-$IMAGE_DIR}/.import-work-$RUN_TOKEN"|' "$f"
    say "import scratch: local disk, $(cat "$STATE/importjobs") jobs"
  else
    say "import scratch: shared (bundle layout changed)"; : > "$STATE/workroot"; echo 16 > "$STATE/importjobs"
  fi
}

encrypt_out() {
  # Encrypts <stage>/out plus the runner-local logs and phase codes into the upload file.
  # CI logs and phase codes can name nodes, so they travel only inside the encrypted bundle.
  local stage_dir erc=0; stage_dir="$(stage)"
  mkdir -p "$stage_dir/out/ci-logs" "$RUNNER_TEMP/cpuprobe-upload"
  cp "$LOGS"/*.log "$stage_dir/out/ci-logs/" 2>/dev/null || true
  cp "$STATE/phases.tsv" "$stage_dir/out/ci-logs/phases.tsv" 2>/dev/null || true
  say "phase=encrypt"
  # tar exits 1 when a file changed while read (a killed import can leave writers behind); that
  # still yields a usable archive, so only tar >= 2, gzip or age failures count.
  local st
  set +e +o pipefail
  tar -C "$stage_dir/out" --ignore-failed-read -cf - . 2> "$LOGS/encrypt-tar.log" | gzip -9 \
    | "$stage_dir/age/age" -r "${CPUPROBE_AGE_RECIPIENT:?}" -o "$RUNNER_TEMP/cpuprobe-upload/results.tar.gz.age" \
    2> "$LOGS/encrypt.log"
  st=("${PIPESTATUS[@]}")
  set -e -o pipefail
  if (( st[0] > 1 )); then erc=${st[0]}; elif (( st[1] != 0 )); then erc=${st[1]}; else erc=${st[2]}; fi
  say "phase=encrypt rc=$erc tar=${st[0]} gzip=${st[1]} age=${st[2]} upload_free_gib=$(free_gib "$RUNNER_TEMP")"
  if (( erc == 0 )) && [[ -s "$RUNNER_TEMP/cpuprobe-upload/results.tar.gz.age" ]]; then
    say "encrypted bytes=$(stat -c %s "$RUNNER_TEMP/cpuprobe-upload/results.tar.gz.age")"
  else
    rm -f "$RUNNER_TEMP/cpuprobe-upload/results.tar.gz.age"
  fi
  return "$erc"
}

import_images() {
  # Login-host pass: images into <stage>/img, never the shared squash cache, and the pinned
  # aarch64 Python stage into <stage>/pyenv. ci_images.py keeps enroot's layer cache, data and
  # temp dirs in a work dir under the image dir and removes it when the import ends; leftovers
  # are removed right after. An empty private ENROOT_CONFIG_PATH keeps the pull anonymous.
  # Needs enroot and user namespaces on the login host (rc 10, 11).
  local stage_dir rc=0 opts free_gib need_gib
  stage_dir="$(stage)"
  # Squash options. auto passes through: the harness picks '-comp lz4 -noD' with >= 400 GiB free
  # on the image-dir filesystem, else '-comp lz4', and records the choice per image. Explicit
  # choices pass as-is. Here only a floor: 200 GiB free (400 GiB for an explicit -noD). statvfs
  # sees filesystem free space; a per-user quota can still be lower.
  case "${CPUPROBE_SQUASH_OPTS:?}" in
    auto|"-comp lz4"|"-comp lz4 -noD"|"-comp zstd") opts="$CPUPROBE_SQUASH_OPTS" ;;
    *) say "squash options not allowed"; exit 2 ;;
  esac
  free_gib=$(python3 -c 'import os, sys; st = os.statvfs(sys.argv[1]); print(st.f_bavail * st.f_frsize >> 30)' "$stage_dir")
  need_gib=200; [[ "$opts" == *-noD* ]] && need_gib=400
  if (( free_gib < need_gib )); then
    phase_rc import space; say "phase=import stage filesystem has under ${need_gib} GiB free"; exit 1
  fi
  printf '%s' "$opts" > "$STATE/squash"
  printf 'requested\t%s\nfree_gib\t%s\n' "$opts" "$free_gib" > "$stage_dir/out/squash.tsv"
  case "$opts" in
    auto) if (( free_gib >= 400 )); then say "squash: nod"; else say "squash: lz4"; fi ;;
    *-noD*) say "squash: nod" ;; *zstd*) say "squash: zstd" ;; *) say "squash: lz4" ;;
  esac
  # The harness's own first check, in the same env. Where enroot is missing or does not run on
  # the runner host, the import runs on the allocated node at the start of the run step, from the
  # same command, into the same stage. rc 10 or 11 from the login pass defers the same way.
  if ! ( enroot_env && command -v enroot && enroot version ) > "$LOGS/enroot-check.log" 2>&1; then
    : > "$STATE/import-on-node"; phase_rc import deferred
    say "phase=import deferred-to-node"
    return 0
  fi
  pick_work_root; patch_work_root
  say "phase=import"
  import_progress
  local ipid n n_last t_last stalled=0
  import_cmd timeout --preserve-status -k "$KILL_GRACE_S" "${IMPORT_LIMIT_MIN}m" \
    > "$LOGS/import.log" 2>&1 &
  ipid=$!
  n_last=$(n_images); t_last=$SECONDS
  while kill -0 "$ipid" 2>/dev/null; do
    for _ in $(seq 300); do kill -0 "$ipid" 2>/dev/null || break; sleep 1; done
    import_progress
    n=$(n_images)
    if (( n > n_last )); then n_last=$n; t_last=$SECONDS
    elif (( SECONDS - t_last >= IMPORT_STALL_MIN * 60 )) && kill -0 "$ipid" 2>/dev/null; then
      say "import stalled: no image finished in ${IMPORT_STALL_MIN} min, stopping it"
      stalled=1; kill_tree "$ipid"; break
    fi
  done
  wait "$ipid" || rc=$?
  (( stalled )) && rc=21
  if (( rc == 10 || rc == 11 )); then
    phase_rc import "$rc"; : > "$STATE/import-on-node"
    say "phase=import rc=$rc $(rc_word "$rc"), deferred-to-node"
    return 0
  fi
  find "$(img_dir)" -maxdepth 1 -name '.import-work-*' -exec rm -rf {} + 2>/dev/null || true
  phase_rc import "$rc"
  say "phase=import rc=$rc $(rc_word "$rc")"
  (( rc == 0 )) || { encrypt_out || true; exit "$rc"; }
}

allocate() {
  local rc=0
  say "phase=allocate"
  # salloc reports the job id and node names on stderr: file only.
  local t
  for t in "$ALLOC_LIMIT_MIN" 375; do
    rc=0
    salloc --no-shell --partition="$(partition)" --account=benchmark --nodes=1 --gres=gpu:4 \
      --exclusive --mem=0 --time="$t" --job-name="$JOB_NAME" \
      > "$LOGS/allocation.log" 2>&1 || rc=$?
    # A time limit above the partition's maximum is refused at submit time.
    if (( rc != 0 )) && (( t != 375 )) && grep -qiE "time limit|TimeLimit|PartitionTimeLimit" "$LOGS/allocation.log"; then
      cp "$LOGS/allocation.log" "$LOGS/allocation-$t.log"; say "allocate time=$t refused, retrying with 375"; continue
    fi
    break
  done
  printf '%s' "$t" > "$STATE/alloc_min"
  if (( rc == 0 )); then
    python3 - "$LOGS/allocation.log" "$STATE/job" <<'PY' || rc=1
import re, sys
ids = sorted(set(re.findall(r"(?:Granted|Pending) job allocation ([0-9]+)", open(sys.argv[1]).read())))
if len(ids) != 1:
    sys.exit(1)
open(sys.argv[2], "w").write(ids[0])
PY
  fi
  phase_rc allocate "$rc"; (( rc == 0 )) || { say "phase=allocate rc=$rc"; exit "$rc"; }
  date +%s > "$STATE/t_grant"
  say "phase=allocated"
}

progress_line() {
  # Prints one sanitized line from the harness progress file, or nothing.
  python3 - "$1" <<'PY'
import json, re, sys
try:
    p = json.load(open(sys.argv[1]))
    point, done, total = str(p["point"]), int(p["done"]), int(p["total"])
except Exception:
    sys.exit(0)
if not (re.fullmatch(r"c[0-9]{1,4}(_sn)?(_r[0-9]{1,2})?", point) and 0 <= done <= total < 10**9):
    sys.exit(0)
line = f"[cpu-probe] point {point}: {done}/{total} actions"
state = p.get("state")
if isinstance(state, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,23}", state):
    line += f" state={state}"
for key in ("A2", "W"):  # numbers only; anything else is dropped
    v = p.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e9 and v == v:
        line += f" {key}={v:.4g}"
print(line)
PY
}

jobs_waiting() {
  # How many jobs in this partition wait for nodes (held or dependent jobs do not). 0 on any error.
  { timeout 30 squeue -h -t PD -p "$(partition)" -o '%r' 2>> "$LOGS/queue.log" || true; } \
    | awk '$1 ~ /^(Resources|Priority)/ {n++} END {print n + 0}' || echo 0
}

node_step() {
  # A host step sharing the allocation (--overlap) with every allocated CPU (--whole), pinned to
  # the harness socket's NUMA CPUs so orchestration and sampling stay off the socket under test
  # (GB200: socket N = NUMA node N, CPUs 0-71 / 72-143). $1 = working directory. Callers
  # redirect all output to files.
  local dir="$1"; shift
  srun --quiet --jobid="$(job_id)" --overlap --whole --nodes=1 --ntasks=1 --cpu-bind=none \
    --chdir="$dir" \
    bash -c 'exec taskset -c "$(cat "/sys/devices/system/node/node$1/cpulist")" "${@:2}"' \
    _ "${HARNESS_SOCKET:?}" "$@"
}

run() {
  local stage_dir rc=0 pid spid
  stage_dir="$(stage)"
  [[ -n "$(job_id)" ]] || { say "no allocation"; exit 1; }
  HARNESS_SOCKET=$(( 1 - ${CPUPROBE_SOCKET:?} ))

  if [[ -e "$STATE/import-on-node" ]]; then
    # Deferred login pass on the allocated node (the stage is on shared storage). The env
    # carries ENROOT_CONFIG_PATH and the squash options through srun.
    local irc=0
    say "phase=import-on-node"
    ( enroot_env && node_step "$stage_dir/bundle" timeout --preserve-status -k "$KILL_GRACE_S" "${IMPORT_LIMIT_MIN}m" \
      ./scripts/ci_fullpass.sh --import-only --out "$stage_dir/out/login" --images ./images.json \
        --image-dir "$(img_dir)" --import-jobs 16 \
        --setup-venv --venv-dir "$stage_dir/pyenv" --venv-arch aarch64 --venv-glibc 2.34 ) \
      >> "$LOGS/import.log" 2>&1 || irc=$?
    find "$(img_dir)" -maxdepth 1 -name '.import-work-*' -exec rm -rf {} + 2>/dev/null || true
    phase_rc import-on-node "$irc"
    say "phase=import-on-node rc=$irc $(rc_word "$irc")"
    (( irc == 0 )) || rc=$irc
  fi

  # Harness time budget: end (SIGTERM plus the kill grace) inside both the allocation and the job,
  # leaving 20 min of the job for encryption, upload and finalize. The harness runs c1 last, so a
  # cut costs c1 (rc 21) and keeps the points already saved.
  local now budget_s job_left alloc_left
  now=$(date +%s)
  job_left=$(( JOB_LIMIT_MIN * 60 - (now - $(cat "$STATE/t0")) - 20 * 60 ))
  alloc_left=$(( $(cat "$STATE/alloc_min") * 60 - (now - $(cat "$STATE/t_grant")) - KILL_GRACE_S - 5 * 60 ))
  budget_s=$(( job_left < alloc_left ? job_left : alloc_left ))
  say "harness budget min=$(( budget_s / 60 ))"
  (( budget_s >= 30 * 60 )) || { phase_rc run budget; say "phase=run skipped (budget)"; budget_s=0; }
  (( rc == 0 )) || { say "phase=run skipped (import)"; budget_s=0; }

  # Host-side power sampler: every hwmon power_meter channel at 1 Hz, outside any container.
  mkdir -p "$stage_dir/out/compute/power"   # umask 077
  node_step /tmp bash -c '
    out="$1"; printf "t\tlabel\tuw\n" > "$out"
    while :; do
      now=$(date +%s.%N)
      for d in /sys/class/hwmon/hwmon*; do
        [ "$(cat "$d/name" 2>/dev/null || cat "$d/device/name" 2>/dev/null)" = power_meter ] || continue
        for f in "$d"/power*_average "$d"/device/power*_average; do
          [ -r "$f" ] || continue
          label=$(cat "${f%_average}_oem_info" 2>/dev/null || echo "${f##*/}")
          printf "%s\t%s\t%s\n" "$now" "$label" "$(cat "$f" 2>/dev/null)"
        done
      done >> "$out"
      sleep 1
    done' _ "$stage_dir/out/compute/power/hwmon.tsv" > "$LOGS/sampler.log" 2>&1 &
  spid=$!

  # Node memory every 15 s (per NUMA node, /dev/shm and the rootfs dir), encrypted with the results:
  # on 64 KiB-page kernels an unpacked rootfs takes several times its 4 KiB-page size in tmpfs.
  local rootfs_args=() rootfs_dir="" images_dir="" extra_args=()
  if [[ "${CPUPROBE_ROOTFS:-shm}" == disk ]]; then
    local pick
    pick=$(node_step /tmp bash -c '
      for d in /raid /local /scratch /localscratch /mnt/local /mnt/nvme /mnt/localdisk /tmp /var/tmp; do
        [[ -d "$d" && -w "$d" ]] || continue
        t=$(stat -f -c %T "$d" 2>/dev/null) || continue
        case "$t" in tmpfs|ramfs|lustre|nfs*|gpfs|fuse*|overlayfs) continue;; esac
        f=$(( $(stat -f -c "%a * %S" "$d") >> 30 ))
        (( f >= 1024 )) && { printf "%s\t%s\t%s\n" "$d" "$t" "$f"; exit 0; }
      done; exit 1' 2>> "$LOGS/allocation.log") || pick=""
    if [[ -n "$pick" ]]; then
      rootfs_dir="${pick%%$'\t'*}/cpuprobe-rootfs-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
      printf '%s' "$rootfs_dir" > "$STATE/rootfsdir"
      rootfs_args=(--rootfs-dir "$rootfs_dir")
      say "rootfs: local disk fs=$(cut -f2 <<< "$pick") free_gib=$(cut -f3 <<< "$pick")"
      if [[ "${CPUPROBE_LOCAL_DISK:-false}" == true ]]; then
        # Images and session folder on the same disk; finalize reads both paths from $STATE.
        SESSION_DIR="${pick%%$'\t'*}/cpuprobe-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
        images_dir="${pick%%$'\t'*}/cpuprobe-images-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
        printf '%s' "$SESSION_DIR" > "$STATE/sessiondir"
        printf '%s' "$images_dir" > "$STATE/imagesdir"
        extra_args+=(--image-copy-dir "$images_dir")
        say "images and session folder: local disk"
      fi
    else
      say "rootfs: no local disk with 1 TiB free, using shm"
    fi
  else
    say "rootfs: shm"
  fi
  if [[ "${CPUPROBE_LOCAL_DISK:-false}" == true && -z "$images_dir" ]]; then
    say "local disk requested, none usable"
    phase_rc run no-local-disk; budget_s=0; (( rc != 0 )) || rc=19
  fi
  case "${CPUPROBE_ROOTFS_NODE:-default}" in
    default) ;;
    harness|session) extra_args+=(--rootfs-node "$CPUPROBE_ROOTFS_NODE") ;;
    *) say "rootfs node not allowed"; budget_s=0; (( rc != 0 )) || rc=2 ;;
  esac
  [[ "${CPUPROBE_CALL_WRAPPER:-false}" != true ]] || extra_args+=(--call-wrapper)
  [[ "${CPUPROBE_EXTRAS:-false}" != true ]] || extra_args+=(--extras)
  # With the kernel counts, a job waiting for a node ends the run after the first point.
  local stop_file="" waited=0
  if [[ "${CPUPROBE_KERNEL_COUNTS:-false}" == true ]]; then
    stop_file="$stage_dir/out/compute/stop"
    extra_args+=(--kernel-counts --stop-file "$stop_file")
  fi
  local harness_cmd=(bash "$stage_dir/bundle/scripts/ci_fullpass.sh"
    --socket "$CPUPROBE_SOCKET" --harness-socket "$HARNESS_SOCKET" --points "${CPUPROBE_POINTS:?}"
    --seed 20261220 --sessions 112 --mem 8G --timeout 30
    --session-dir "$SESSION_DIR" --out "$stage_dir/out/compute"
    --images "$stage_dir/bundle/images.json" --image-dir "$(img_dir)"
    --venv-dir "$stage_dir/pyenv" --import-jobs 16 "${rootfs_args[@]}" "${extra_args[@]}")
  if [[ "${CPUPROBE_SCALE:-false}" == true ]]; then
    # Fixed commands as parallel copies on socket 0 instead of the points, with the same early end.
    stop_file="$stage_dir/out/compute/stop"
    harness_cmd=(bash "$stage_dir/bundle/scripts/ci_scale.sh" --out "$stage_dir/out/compute"
      --work "$SESSION_DIR" --images "$(img_dir)" --minutes "$SCALE_MIN" --stop-file "$stop_file")
    if (( budget_s > (SCALE_MIN + 2) * 60 )); then budget_s=$(( (SCALE_MIN + 2) * 60 )); fi
    if [[ "$CPUPROBE_SOCKET" != 0 ]]; then say "parallel copies need socket 0"; budget_s=0; (( rc != 0 )) || rc=2; fi
  fi
  node_step /tmp bash -c '
    out="$1" rd="$2"; { echo "# pagesize $(getconf PAGESIZE)"; printf "t\tkey\tkib\n"; } > "$out"
    while :; do
      now=$(date +%s)
      { for n in /sys/devices/system/node/node[0-9]*; do
        awk -v t="$now" -v n="${n##*node}" '\''$3 ~ /^(MemTotal|MemFree|FilePages|Shmem|AnonPages|Dirty|Writeback):$/ {sub(":","",$3); printf "%s\tnode%s.%s\t%s\n", t, n, $3, $4}'\'' "$n/meminfo"
      done
      for d in /dev/shm "$rd"; do
        [[ -n "$d" && -d "$d" ]] || continue
        printf "%s\t%s.used\t%s\n" "$now" "$([[ $d == /dev/shm ]] && echo shm || echo rootfs)" "$(df -k --output=used "$d" | tail -1 | tr -d " ")"
      done; } >> "$out"
      sleep 15
    done' _ "$stage_dir/out/compute/power/mem.tsv" "$rootfs_dir" > "$LOGS/memsampler.log" 2>&1 &
  local mpid=$!

  local t_run cut=0
  t_run=$(date +%s)
  if (( budget_s > 0 )); then
    say "phase=run"
    # The script spawns its own per-slot `srun --overlap --mem=8G` steps and detects --whole.
    # --preserve-status keeps the harness's own rc (21 after SIGTERM). A cancelled job kills the
    # srun client, which ends the step. srun exports this environment, ENROOT_SQUASH_OPTIONS
    # included, for any image the compute pass still has to import.
    # The enroot paths only serve the harness's `enroot version` check; the driver and the image
    # import set their own.
    ENROOT_SQUASH_OPTIONS="$(cat "$STATE/squash")" ENROOT_RUNTIME_PATH="$stage_dir/enroot-run" \
    ENROOT_CACHE_PATH="$stage_dir/enroot-cache" ENROOT_DATA_PATH="$stage_dir/enroot-data" \
    ENROOT_TEMP_PATH="$stage_dir/enroot-tmp" \
    node_step "$stage_dir/bundle" timeout --preserve-status -k "$KILL_GRACE_S" "${budget_s}s" \
      "${harness_cmd[@]}" > "$LOGS/harness.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      progress_line "$stage_dir/out/compute/progress.json"
      if [[ -n "$stop_file" && ! -e "$stop_file" ]]; then
        # Two looks in a row, so a job that is just about to start does not count.
        if (( $(jobs_waiting) > 0 )); then waited=$((waited + 1)); else waited=0; fi
        if (( waited >= 2 )); then : > "$stop_file"; say "another job is waiting for a node: the rest is dropped"; fi
      fi
    done
    wait "$pid" || rc=$?
    # rc 21 at the end of the budget is the planned cut, not a failure.
    if (( rc == 21 && $(date +%s) - t_run >= budget_s - 5 )); then cut=1; fi
    phase_rc run "$rc"
    say "phase=run rc=$rc $(rc_word "$rc")"
    if (( rc == 0 || cut == 1 )); then : > "$STATE/run-done"; fi
    (( cut == 0 )) || echo "::warning::CPU probe hit its time budget; the last point was cut (rc 21)"
  else
    (( rc != 0 )) || rc=1
  fi

  kill "$spid" "$mpid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true; wait "$mpid" 2>/dev/null || true
  local src=0
  node_step /tmp rm -rf "$SESSION_DIR" ${rootfs_dir:+"$rootfs_dir"} ${images_dir:+"$images_dir"} > "$LOGS/session-cleanup.log" 2>&1 || src=$?
  phase_rc session-cleanup "$src"
  # The node is no longer needed: release it before encrypting on the runner host.
  scancel --quiet "$(job_id)" >> "$LOGS/finalize.log" 2>&1 || true

  local erc=0
  encrypt_out || erc=$?
  (( cut == 1 )) && rc=0
  (( rc == 0 && erc == 0 )) || exit $(( rc ? rc : erc ))
}

finalize() {
  # Runs on success, failure and cancellation. Prints only phase words.
  say "phase=finalize"
  local job wr; job="$(job_id)"
  wr="$(cat "$STATE/workroot" 2>/dev/null || true)"
  if [[ -n "$wr" && "$wr" == /*/cpuprobe-work-"$(id -u)"-* ]]; then
    chmod -R u+rwX "$wr" 2>/dev/null || true; rm -rf --one-file-system "$wr" 2>/dev/null || true
  fi
  if [[ -n "$job" ]]; then
    local rfs sdir idir; rfs="$(cat "$STATE/rootfsdir" 2>/dev/null || true)"
    sdir="$(cat "$STATE/sessiondir" 2>/dev/null || true)"; idir="$(cat "$STATE/imagesdir" 2>/dev/null || true)"
    timeout 60 srun --quiet --jobid="$job" --overlap --nodes=1 --ntasks=1 --chdir=/tmp \
      rm -rf "$SESSION_DIR" ${rfs:+"$rfs"} ${sdir:+"$sdir"} ${idir:+"$idir"} >> "$LOGS/finalize.log" 2>&1 || true
  fi
  # By name too: a salloc killed while pending never wrote its id.
  scancel --quiet --name="$JOB_NAME" --user="$(id -u)" >> "$LOGS/finalize.log" 2>&1 || true
  [[ -n "$job" ]] && scancel --quiet "$job" >> "$LOGS/finalize.log" 2>&1 || true
  for _ in $(seq 36); do
    if [[ -z "$(squeue -h -u "$(id -u)" -n "$JOB_NAME" -o %A 2>>"$LOGS/finalize.log")" ]]; then break; fi
    sleep 5
  done
  if [[ -s "$STATE/stage" ]]; then
    local stage_dir base; stage_dir="$(stage)"; base="$(shared_root)/.cpuprobe-$(id -u)"
    if [[ "$(dirname "$stage_dir")" == "$base" && "$(basename "$stage_dir")" == "${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}-"* && ! -L "$stage_dir" ]]; then
      rm -rf "$stage_dir" >> "$LOGS/finalize.log" 2>&1 || say "stage removal failed"
    else
      say "refusing unsafe stage cleanup"
    fi
  fi
  if [[ -s "$STATE/imgdir" ]]; then
    local img keep=1; img="$(img_dir)"
    [[ -e "$STATE/run-done" && "${CPUPROBE_KEEP_IMAGES:-false}" != true ]] && keep=0
    # The parallel copies are not repeated from the cache: remove it however the run ended.
    [[ "${CPUPROBE_SCALE:-false}" == true && "${CPUPROBE_KEEP_IMAGES:-false}" != true ]] && keep=0
    # Caches of other bundles are never reused.
    find "$(dirname "$img")" -mindepth 1 -maxdepth 1 -name 'img-*' ! -path "$img" -exec rm -rf {} + \
      >> "$LOGS/finalize.log" 2>&1 || true
    if (( keep == 0 )); then
      if rm -rf "$img" >> "$LOGS/finalize.log" 2>&1 && [[ ! -e "$img" ]]; then say "image cache removed"
      else say "image cache removal failed"; fi
    else
      find "$img" -maxdepth 1 \( -name '.import-work-*' -o -name '*.tmp' \) -exec rm -rf {} + 2>/dev/null || true
      say "image cache kept for the next run: $(find "$img" -maxdepth 1 -name '*.digest' | wc -l) images"
    fi
  fi
  rm -rf "$LOGS" "$STATE"
  say "phase=released"
}

clean() {
  # Removes the one image cache named by CPUPROBE_CLEAN_CACHE (16 hex digits, from images.json) that
  # an earlier run left in the private directory. Needs no node. Prints only numbers and fixed
  # words. Anything unexpected stops it before a deletion.
  local root base img key="${CPUPROBE_CLEAN_CACHE:-}" i w others foreign
  stop_clean() { say "cleanup stopped, nothing deleted: $1"; rm -rf "$LOGS" "$STATE"; exit 1; }
  cache_size() {
    [[ -e "$img" ]] || { say "image cache $1: files=0 entries=0 mib=0"; return 0; }
    say "image cache $1: files=$(find -P "$img" -type f 2>/dev/null | wc -l) entries=$(find -P "$img" -mindepth 1 2>/dev/null | wc -l) mib=$(( $({ du -skP "$img" 2>/dev/null || true; } | awk '{n = $1} END {print n + 0}') / 1024 ))"
  }
  [[ "$key" =~ ^[0-9a-f]{16}$ ]] || stop_clean "bad cache name"
  root="$(realpath -e "$(shared_root)")" || stop_clean "no shared root"
  base="$root/.cpuprobe-$(id -u)"; img="$base/img-$key"
  [[ -d "$base" && ! -L "$base" && "$(realpath -e "$base")" == "$base" && "$(stat -c '%u %a' "$base")" == "$(id -u) 700" ]] \
    || stop_clean "private directory not as expected"
  others=$(find -P "$base" -mindepth 1 -maxdepth 1 -name 'img-*' ! -name "img-$key" | wc -l)
  say "other image caches: $others, other entries: $(find -P "$base" -mindepth 1 -maxdepth 1 ! -name 'img-*' | wc -l)"
  (( others == 0 )) || stop_clean "other image caches present"
  if [[ ! -e "$img" && ! -L "$img" ]]; then
    say "image cache: already gone"; rm -rf "$LOGS" "$STATE"; return 0
  fi
  [[ -d "$img" && ! -L "$img" && "$(realpath -e "$img")" == "$img" && "$(stat -c %u "$img")" == "$(id -u)" ]] \
    || stop_clean "cache folder not as expected"
  foreign=$(find -P "$img" ! -user "$(id -u)" | wc -l)
  (( foreign == 0 )) || stop_clean "entries of another user: $foreign"
  cache_size before
  for i in 1 2 3; do
    find -P "$img" -type d ! -perm -u+rwx -exec chmod u+rwx {} \; 2>> "$LOGS/clean.log" || true
    rm -rf --one-file-system "$img" 2>> "$LOGS/clean.log" || true
    [[ -e "$img" ]] || break
    (( i == 3 )) || sleep 20
  done
  for w in "Directory not empty" "Permission denied" "Device or resource busy" "Stale file handle" "Read-only file system" "Input/output error"; do
    i=$(grep -c "$w" "$LOGS/clean.log" 2>/dev/null) || true
    (( ${i:-0} == 0 )) || say "removal errors: $w x$i"
  done
  cache_size after
  rm -rf "$LOGS" "$STATE"
  if [[ -e "$img" ]]; then say "image cache NOT fully removed"; return 1; fi
  say "image cache folder is gone"
}

case "${1:-}" in
  clean) clean ;;
  fetch) fetch ;;
  import) import_images ;;
  allocate) allocate ;;
  run) run ;;
  finalize) finalize ;;
  *) say "usage: fetch|import|allocate|run|finalize|clean"; exit 2 ;;
esac
