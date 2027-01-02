# shellcheck shell=bash
# CollectiveX shared launcher helpers (sourced, not executed). Logging goes to stderr so
# functions can `echo` a single result on stdout.

unset COLLECTIVEX_OPERATOR_CONFIG_LOADED
COLLX_RUNTIME_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

collx_log() { printf '[collectivex] %s\n' "$*" >&2; }
collx_die() { printf '[collectivex] FATAL: %s\n' "$*" >&2; exit 1; }

COLLX_DEEPEP_V2_REPO="https://github.com/deepseek-ai/DeepEP"
# Upstream DeepEP main: it carries single-node V2 init, the fence.proxy.async in
# LOW_LATENCY_COMBINE_RECV (without it Blackwell low-latency combine corrupts), the system-scope
# release before the GIN barrier, NCCL Device API compat and pip-wheel SO-name resolution. The
# backend cache is keyed on this value.
COLLX_DEEPEP_V2_COMMIT="01dc3aaac82068020353dce2c302e38153c0bfaa"

# Pools whose registry network block sets deepep_efa_fork (b300) build AWS's EFA fork of the same
# V2: amazon-contributing/DeepEP main is the pin above plus its EFA commits, chiefly unordered
# hybrid kernels that need only the weak GIN signals the aws-ofi-nccl proxy provides. Upstream
# treats EFA as unsupported (deepseek-ai/DeepEP#369).
COLLX_DEEPEP_V2_EFA_REPO="https://github.com/amazon-contributing/DeepEP"
COLLX_DEEPEP_V2_EFA_COMMIT="d064549689fadafbe2ddabec7e17c406deaa459b"
# ElasticBuffer needs NCCL >= 2.30.4. "image" uses the image's own (vLLM v0.32.0 carries 2.30.7),
# as vLLM's installer does. The fork sets GIN signal requirements (ginStrongSignalsRequired,
# ginVaSignalsRequired) that NCCL first declares in 2.32, so it installs that wheel into its venv.
# Part of the venv cache key.
COLLX_DEEPEP_V2_NCCL_SPEC="image"
COLLX_DEEPEP_V2_EFA_NCCL_SPEC="nvidia-nccl-cu13==2.32.3"

# Selects this pool's DeepEP V2 source into COLLX_DEEPEP_V2_REPO/COMMIT/NCCL_SPEC/TORCH_SPEC (the venv cache is keyed
# on the commit, so the two sources never share a build).
collx_select_deepep_v2_source() {
  # Opt-in per pool (registry network.deepep_efa_fork), not per fabric. Only b300 opts in: on
  # h100-dgxc (p5) the fork finds no GIN type (nccl.cu:163), so that pool stays on upstream.
  case "${COLLX_DEEPEP_EFA_FORK:-}" in 1|gda) ;; *) return 0 ;; esac
  COLLX_DEEPEP_V2_REPO="$COLLX_DEEPEP_V2_EFA_REPO"
  COLLX_DEEPEP_V2_COMMIT="$COLLX_DEEPEP_V2_EFA_COMMIT"
  COLLX_DEEPEP_V2_NCCL_SPEC="$COLLX_DEEPEP_V2_EFA_NCCL_SPEC"
  # 2.10.0+cu130's bundled CUDA userland poisons the CUDA context during nvshmem symmetric-heap
  # init over MNNVL on sm103/driver 580.159.03 (gb300).
  COLLX_DEEPEP_V2_TORCH_SPEC="torch==2.11.0"
}

# DeepEP V2.6 (deepep-v26): EPBuffer replaces ElasticBuffer, V1 and NVSHMEM are gone, and kernels
# compile at run time through DeepJIT. Upstream main: the V2.6 release (091d508) plus the hybrid
# tail-signal fix, runtime GIN backend selection (#862) and the split signal/data windows (#863).
# Both key the venv cache.
COLLX_DEEPEP_V26_REPO="https://github.com/deepseek-ai/DeepEP"
COLLX_DEEPEP_V26_COMMIT="009ee50ae7f076c2e73a15318a4429a442971c5f"
# V2.6 requires NCCL 2.32.3 (the vLLM v0.32.0 image carries 2.30.7). Part of the venv cache key.
COLLX_DEEPEP_V26_NCCL_SPEC="nvidia-nccl-cu13==2.32.3"
COLLX_DEEPEP_V26_BUILD_GEN="v26-3"

# Must match the image's CUDA line: the cu12 wheel's r12 host library on cu130 images survives
# on sm90/sm100 but poisons the CUDA context during symmetric-heap init over MNNVL on sm103
# (gb300); every CUDA call after buffer creation fails cudaErrorUnknown. Part of the venv cache key.
COLLX_DEEPEP_V2_NVSHMEM_SPEC="nvidia-nvshmem-cu13==3.4.5"

# "image" builds against the image's torch (vLLM v0.32.0: 2.13.0). Part of the venv cache key.
COLLX_DEEPEP_V2_TORCH_SPEC="image"

# Build-recipe generation for the DeepEP venv cache key: bump when build flags change without
# any pin changing, so venvs that already carry .ready are not reused with a stale recipe.
COLLX_DEEPEP_V2_BUILD_GEN="imgstack3-top16"

COLLX_UCCL_REPO="https://github.com/uccl-project/uccl"
COLLX_UCCL_COMMIT="df000fd3001da04a397253fd6a2204bde62d32aa"

# nccl-extensions (github.com/NVIDIA/nccl-extensions) owns nccl.ep, which nccl4py >= 0.4 does
# not bundle; its combine-recv fence (DeepEP's LOW_LATENCY_COMBINE_RECV analogue) releases the
# low-latency ladder clamp. nccl4py and cuda-core are pinned alongside so a rebuild resolves the
# same tree. The NCCL core wheel is not pinned: this nightly's own bound conflicts with 2.32.3, and
# each result records the libnccl that loaded (runtime.collective_libraries). Whitespace-separated
# pip specs: the install site word-splits this deliberately, and the whole string keys the shared
# cache dir.
COLLX_NCCL_EP_SPEC="nccl-extensions[cu13]==0.2.0.dev20261021 nccl4py[cu13]==0.5.0 cuda-core==1.2.1"
# A FlashInfer newer than the v0.32.0 image's own (0.7.0.post1) and the companions its one-sided
# all-to-all imports, installed over the image's. The cubin and jit-cache wheels must match flashinfer-python's version or
# it refuses to import. jit-cache goes in without deps: its per-arch providers hold no all-to-all
# kernel, which JIT-builds once into the cache. Whitespace-separated pip specs, hashed into the cache key.
COLLX_FLASHINFER_SPEC="flashinfer-python==0.7.1 flashinfer-cubin==0.7.1 apache-tvm-ffi==0.1.11 \
nvidia-cutlass-dsl[cu13]==4.8.0 cuda-tile==1.6.0 cuda-core==1.2.1 nvidia-cudnn-frontend==1.31.0 \
nccl4py==0.6.0 nccl-extensions==0.1.0"
COLLX_FLASHINFER_JIT_CACHE_SPEC="flashinfer-jit-cache==0.7.1+cu130"
# aws-ofi-nccl that prepare_backend.sh builds for multi-node EFA shards whose host plugin predates
# 1.21 (h100's 1.20). That proxy thread applies every GIN signal with an inline gdrcopy
# read-modify-write of device memory; 1.21 hands signals to a worker and drops the read (1.3-4.5x on
# b300 EP16). 1.22 adds the EFA GDA device layout (backend version 2) that NCCL 2.32 requests;
# 1.21 refuses it.
COLLX_OFI_NCCL_VERSION="1.23.1"
COLLX_OFI_NCCL_SHA256="0e9e95d5ffbc4e0e23e3eb1fdfcde1921d270e7659b14c2612f33dfe89480cdd"
# aws-ofi-nccl's configure requires hwloc headers, which runtime images (vLLM's) do not carry. A
# static, position-independent build of this release goes into the plugin's cache, so the plugin
# has no runtime hwloc dependency. 2.10.0 is the h100-dgxc hosts' distro version.
COLLX_HWLOC_VERSION="2.10.0"
COLLX_HWLOC_SHA256="c7fd8a1404a9719c76aadc642864b9f77aed1dc1fc8882d6af861a9260ba240d"
COLLX_PCIACCESS_VERSION="0.16"
COLLX_PCIACCESS_SHA256="84413553994aef0070cf420050aa5c0a51b1956b404920e21b81e96db6a61a27"

# A tail lands in the CI job log, which is public, so redact.py masks addresses and host names
# first. Its own errors are dropped too: a traceback names paths on this host.
collx_log_tail() {
  local log_path="$1"
  if [ -s "$log_path" ]; then
    collx_note_allocation_hosts
    collx_log "--- command log tail ---"
    tail -n 100 -- "$log_path" \
      | python3 "$COLLX_RUNTIME_DIR/redact.py" "$(hostname 2>/dev/null),${COLLX_TAIL_HOSTS:-}" \
        >&2 2>/dev/null \
      || collx_log "log tail withheld: it could not be redacted"
    collx_log "--- end command log tail ---"
  fi
}

collx_launcher_prologue() {
  JOB_ID=""
  COLLX_SCHEDULER_LOG=""
  COLLX_TAIL_HOSTS=""
  # One stable timestamp per launcher invocation: the refresh path discards only
  # squashes staged before this moment, across salloc retries and both nodes.
  : "${COLLX_LAUNCH_EPOCH:=$(date +%s)}"
  export COLLX_LAUNCH_EPOCH
  collx_install_launcher_fail_safe
  [ -n "${COLLX_SHARD_FILE:-}" ] || collx_die "COLLX_SHARD_FILE is required"
  collx_load_operator_config
}

collx_set_placement() {
  source "$COLLX_RUNTIME_DIR/../../inferencex-e2e/benchmarks/check_env.sh" || exit 1
  check_env_vars COLLX_NODES COLLX_GPUS_PER_NODE COLLX_SCALE_UP_DOMAIN COLLX_TIME
  NODES="$COLLX_NODES"; GPN="$COLLX_GPUS_PER_NODE"
  SCALE_UP_DOMAIN="$COLLX_SCALE_UP_DOMAIN"
  NGPUS=$((NODES * GPN))
  export COLLX_NGPUS="$NGPUS" COLLX_NODES="$NODES"
  export COLLX_GPUS_PER_NODE="$GPN" COLLX_SCALE_UP_DOMAIN="$SCALE_UP_DOMAIN"
  COLLX_TRANSPORT="$1"
  [ "$1" = mnnvl ] || [ "$NODES" -le 1 ] || COLLX_TRANSPORT="$1-rdma"
  export COLLX_TRANSPORT
}

# Stages the repository and the bench's pinned source on compute-visible storage before
# allocation (the submit host has network; compute nodes may not), then mounts the isolated
# backend cache beside it. Sets MOUNT_SRC and CONTAINER_MOUNTS.
collx_stage_with_backend_cache() {
  MOUNT_SRC="$(collx_stage_path "$REPO_ROOT" "${COLLX_STAGE_DIR:-}")"
  collx_stage_repo "$REPO_ROOT" "$MOUNT_SRC"
  case "$COLLX_BENCH" in
    deepep-v2) collx_prepare_deepep_source "$MOUNT_SRC" \
      || collx_die "cannot stage the pinned DeepEP source" ;;
    deepep-v26) collx_prepare_deepep_v26_source "$MOUNT_SRC" \
      || collx_die "cannot stage the pinned DeepEP V2.6 source" ;;
    uccl-ep) collx_prepare_uccl_source "$MOUNT_SRC" \
      || collx_die "cannot stage the pinned UCCL source" ;;
  esac
  export COLLX_BACKEND_SOURCE_ROOT=/ix/collectivex/.collx_sources
  collx_prepare_backend_cache "$COLLX_SQUASH_DIR" \
    || collx_die "cannot prepare the isolated backend cache"
  CONTAINER_MOUNTS="$MOUNT_SRC:/ix,$COLLX_PREPARED_BACKEND_CACHE:/cx-cache"
  export COLLX_BACKEND_CACHE_ROOT=/cx-cache
}

collx_execute_and_collect() {
  local mount_src="$1" repo_root="$2" run_rc=0 collect_rc=0
  collx_run_shard || run_rc=$?
  collx_collect_results "$mount_src" "$repo_root" || collect_rc=$?
  FINAL_RC="$run_rc"
  [ "$FINAL_RC" != 0 ] || FINAL_RC="$collect_rc"
}

# Operator JSON values are never sourced or evaluated as shell.
collx_load_operator_config() {
  [ -n "${COLLECTIVEX_OPERATOR_CONFIG_LOADED:-}" ] \
    && [ "$COLLECTIVEX_OPERATOR_CONFIG_LOADED" = "$$" ] && return 0
  local config_path parsed_path key value
  unset COLLX_IMAGE COLLX_IMAGE_PLATFORM
  unset COLLX_PARTITION COLLX_ACCOUNT COLLX_QOS COLLX_SQUASH_DIR COLLX_STAGE_DIR COLLX_ENROOT_CACHE_PATH
  unset ENROOT_CACHE_PATH
  unset COLLX_EXCLUDE_NODES COLLX_NODELIST COLLX_LOCK_DIR COLLX_MASTER_PORT
  unset COLLX_SOCKET_IFNAME COLLX_RDMA_DEVICES COLLX_IB_GID_INDEX COLLX_RDMA_SERVICE_LEVEL
  unset COLLX_RDMA_TRAFFIC_CLASS COLLX_RAIL_ISOLATED COLLX_SINGLE_NODE_RDMA_DEVICES COLLX_RDMA_FABRIC
  unset COLLX_RDMA_RELAXED_ORDERING COLLX_RDMA_GBS COLLX_HOST_VERBS_PROVIDER COLLX_NVSHMEM_NIC_AUTO
  unset COLLX_UCCL_RDMA_RECV_TOKENS COLLX_UCCL_INFLIGHT_BYTES COLLX_DEEPEP_EFA_FORK COLLX_MORI_SOCKET_CONTROL
  unset COLLX_UCCL_RELAXED_ORDERING
  unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE
  config_path="${COLLECTIVEX_OPERATOR_CONFIG:-${XDG_CONFIG_HOME:-${HOME}/.config}/inferencex/collectivex.json}"
  if [ ! -e "$config_path" ]; then
    # No operator document: the SKU uses the tracked platform_config.json baseline ("-" sentinel).
    config_path="-"
  fi
  umask 077
  parsed_path="$(mktemp /tmp/inferencex-collectivex-parsed.XXXXXX)" \
    || collx_die "cannot parse runner configuration"
  if ! python3 "$COLLX_RUNTIME_DIR/config.py" operator-config "$config_path" \
      "${COLLX_RUNNER:-${COLLX_SHARD_SKU:-}}" \
      > "$parsed_path"
  then
    rm -f -- "$parsed_path"
    unset COLLECTIVEX_OPERATOR_CONFIG
    collx_die "runner-local configuration failed"
  fi
  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    printf -v "$key" '%s' "$value"
    export "${key?}"
  done < "$parsed_path"
  rm -f -- "$parsed_path"
  unset COLLECTIVEX_OPERATOR_CONFIG
  # A suite whose benchmark ships in its own image (swap-blocks runs official vLLM images) names
  # it on the matrix shard; the pool's platform, storage and network settings still apply.
  [ -z "${COLLX_IMAGE_OVERRIDE:-}" ] || export COLLX_IMAGE="$COLLX_IMAGE_OVERRIDE"
  COLLECTIVEX_OPERATOR_CONFIG_LOADED="$$"
}

# Callers parse these logs for markers (salloc grant, per-node network selectors), so they are
# a data channel, not just failure display. They persist after the run for postmortem.
collx_private_log_path() {
  local path="${COLLX_LOG_DIR:-/tmp/inferencex-collectivex-$(id -u)/logs}/$1.log"
  mkdir -p "${path%/*}" || collx_die "cannot create log directory"
  : > "$path" || collx_die "cannot create runtime log"
  printf '%s' "$path"
}

# Host-side utility steps never receive the complete runner environment.
collx_host_exports() {
  printf '%s' 'HOME,PATH,USER,XDG_CACHE_HOME,ENROOT_CACHE_PATH'
}

collx_require_vars() {
  local name
  local -a missing=()
  for name in "$@"; do
    [ -n "${!name:-}" ] || missing+=("$name")
  done
  [ "${#missing[@]}" -eq 0 ] || collx_die \
    "missing platform or runner configuration: ${missing[*]}"
}

# Allocation attempts 2 and 3 get their own log so a retry keeps the failure that caused it.
collx_attempt_label() {
  case "$2" in
    1) printf '%s' "$1" ;;
    2|3) printf '%s-a%s' "$1" "$2" ;;
    *) return 1 ;;
  esac
}

collx_export_gid_index_for_link_layer() {
  local link_layer="$1"
  unset NVSHMEM_IB_GID_INDEX NCCL_IB_GID_INDEX UCCL_IB_GID_INDEX
  [ -n "${COLLX_IB_GID_INDEX:-}" ] || return 0
  case "$link_layer" in
    roce)
      export NVSHMEM_IB_GID_INDEX="$COLLX_IB_GID_INDEX"
      export NCCL_IB_GID_INDEX="$COLLX_IB_GID_INDEX"
      # UCCL-EP reads only its own UCCL_IB_GID_INDEX (not NCCL_IB_GID_INDEX); unset, it picks a
      # GID itself, so the registry's known-good index is passed explicitly.
      export UCCL_IB_GID_INDEX="$COLLX_IB_GID_INDEX"
      ;;
    infiniband|efa) ;;
    *) collx_die "unsupported RDMA link layer" ;;
  esac
}

# Where collx_efa_host_mounts binds the host's rdma-core inside the container.
COLLX_EFA_HOST_ROOT=/opt/collectivex/host-efa

# The EFA pools' enroot hooks need not give a container the host EFA user space (b300's binds only
# /dev/infiniband), and the image's own (rdma-core 50, libfabric 1.17, no aws-ofi-nccl) predates the
# hosts' efa.ko, so multi-node EFA shards bind the host's read-only: /opt/amazon/{efa,ofi-nccl} in
# place, and libibverbs, libefa and libmlx5 under both their soname and the linker name NCCL dlopens
# first (an image copy found under either name is a second libibverbs that loads no provider). A
# provider must come from the same rdma-core as libibverbs, which looks for
# lib<driver>-rdmav<its private ABI>.so, so the host's whole multiarch libdir is bound privately as
# well: its libibverbs/ providers are symlinks into their parent and resolve there, without the
# launcher naming the host's ABI. The EFA profile puts all of it first on the loader path.
collx_efa_host_libdir() {
  case "$1" in
    linux/amd64) echo /usr/lib/x86_64-linux-gnu ;;
    linux/arm64) echo /usr/lib/aarch64-linux-gnu ;;
    *) return 1 ;;
  esac
}

collx_efa_host_mounts() {
  local libdir name mounts
  libdir="$(collx_efa_host_libdir "$1")" || return 1
  mounts="/opt/amazon/efa:/opt/amazon/efa:ro,/opt/amazon/ofi-nccl:/opt/amazon/ofi-nccl:ro"
  mounts+=",$libdir:$COLLX_EFA_HOST_ROOT/libdir:ro"
  for name in libibverbs libefa libmlx5; do
    mounts+=",$libdir/$name.so.1:$COLLX_EFA_HOST_ROOT/lib/$name.so.1:ro"
    mounts+=",$libdir/$name.so.1:$COLLX_EFA_HOST_ROOT/lib/$name.so:ro"
  done
  printf '%s' "$mounts"
}

# Adds the host EFA user space to a staged shard's CONTAINER_MOUNTS when it crosses an EFA fabric.
collx_add_efa_host_mounts() {
  local mounts
  [ "${COLLX_RDMA_FABRIC:-}" = efa ] && [ "${NODES:-1}" -gt 1 ] \
    && [ "${COLLX_TRANSPORT:-}" != mnnvl ] || return 0
  mounts="$(collx_efa_host_mounts "${COLLX_IMAGE_PLATFORM:-}")" \
    || collx_die "no host EFA user space layout for this image platform"
  # UCCL-EP compiles its EFA transport in the container, against the host rdma-core headers that
  # match the bound libefa (the image's efadv.h lacks fields UCCL uses).
  if [ "${COLLX_BENCH:-}" = uccl-ep ]; then
    mounts+=",/usr/include/infiniband:$COLLX_EFA_HOST_ROOT/include/infiniband:ro"
    mounts+=",/usr/include/rdma:$COLLX_EFA_HOST_ROOT/include/rdma:ro"
  fi
  CONTAINER_MOUNTS="$CONTAINER_MOUNTS,$mounts"
}

# Where collx_add_host_verbs_provider_mount binds a host verbs provider inside the container.
COLLX_HOST_VERBS_ROOT=/opt/collectivex/host-verbs

# Some NIC vendors replace the host's rdma-core provider with their own build for an out-of-tree
# kernel driver (the MI300X/MI325X pools' Broadcom bnxt_re 237.x speaks kernel ABI 8; rdma-core's stock bnxt_re
# provider, the image's, supports only ABI 1, so libibverbs lists no device). Multi-node shards
# bind the registry-named host provider read-only; backend preparation installs it into the
# container over the image's file (verbs_provider_prepare in prepare_backend.sh).
collx_add_host_verbs_provider_mount() {
  local provider="${COLLX_HOST_VERBS_PROVIDER:-}"
  [ -n "$provider" ] && [ "${NODES:-1}" -gt 1 ] && [ "${COLLX_TRANSPORT:-}" != mnnvl ] || return 0
  [[ "$provider" =~ ^/[A-Za-z0-9_./-]+/lib[a-z0-9_]+-rdmav[0-9]+\.so$ ]] && [[ "$provider" != *..* ]] \
    || collx_die "invalid host verbs provider path"
  CONTAINER_MOUNTS="$CONTAINER_MOUNTS,$provider:$COLLX_HOST_VERBS_ROOT/${provider##*/}:ro"
}

# AWS EFA scale-out (b300: p6-b300.48xlarge, 16 EFA devices per node; h100-dgxc: p5.48xlarge, 32).
# EFA is not a verbs HCA: its ports report link_layer Unspecified, it has no GID table, service
# level or traffic class, and NCCL reaches it only through the aws-ofi-nccl libfabric plugin from
# the host EFA user space (collx_efa_host_mounts). So the whole IB/RoCE selector family
# (NCCL_IB_*, NVSHMEM_HCA_LIST/IBGDA, MORI_*, UCCL_IB_*) stays unset: the plugin enumerates and
# rails the EFA devices itself, and the operator's rdma_devices list is consumed only by the
# network-profile probe as the set of ports that must be ACTIVE. NVSHMEM (deepep-v2) has its own
# libfabric transport; point it at EFA the same way.
# NCCL_GIN_TYPE=2 runs GIN through the plugin's CPU proxy. The plugin's GPU-initiated backend
# (type 5, EFA GDA, aws-ofi-nccl 1.21 on EFA installer 1.50.0) has only weak signals, and nccl.ep
# and upstream DeepEP both require strong ones ("GIN strong signals are required, but the GIN
# plugin does not support them"), yet NCCL picks it when left to choose. Before 1.21 NCCL picked its
# built-in GDAKI on the nodes' two ConnectX-7 IB ports instead, which are not the GPU fabric, and
# window registration failed on most ranks (error 6) while the rest waited.
# Ranks load the plugin build their rank env names (COLLX_OFI_NCCL_LIB_DIR); otherwise the host's.
# The AWS fork's unordered hybrid kernels need only weak signals, so DeepEP V2 on the fork can use
# the plugin's GPU-initiated backend (EFA GDA) where the registry sets deepep_efa_fork to "gda".
# b300 does. Its createContext fails in host_register_iomem unless the NVIDIA driver is loaded with
# NVreg_RegistryDwords="PeerMappingOverride=1". NCCL's own symmetric GIN kernels, initialized at
# window registration, also request strong signals; DeepEP does not use them, so they are disabled.
# nccl-ep and UCCL always stay on the proxy: nccl.ep requires strong signals.
collx_efa_gda_requested() {
  [ "${COLLX_BENCH:-}" = deepep-v2 ] && [ "${COLLX_DEEPEP_EFA_FORK:-}" = gda ]
}

collx_apply_efa_profile() {
  local root="$COLLX_EFA_HOST_ROOT" path dir joined=""
  export NCCL_NET_PLUGIN=ofi NCCL_GIN_TYPE=2
  # Type 5 excludes the proxy, so a plugin without a usable GDA backend fails GIN init, not falls back.
  ! collx_efa_gda_requested || export NCCL_GIN_TYPE=5 NCCL_SYM_GIN_KERNELS_ENABLE=0
  if [ -n "${COLLX_OFI_NCCL_LIB_DIR:-}" ]; then
    export NCCL_NET_PLUGIN="$COLLX_OFI_NCCL_LIB_DIR/libnccl-net-ofi.so" \
      NCCL_TUNER_PLUGIN="$COLLX_OFI_NCCL_LIB_DIR/libnccl-ofi-tuner.so"
  fi
  export FI_PROVIDER=efa FI_EFA_FORK_SAFE=1
  export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=efa
  unset NVSHMEM_IB_ENABLE_IBGDA NVSHMEM_IBGDA_NIC_HANDLER NVSHMEM_HCA_LIST NVSHMEM_ENABLE_NIC_PE_MAPPING
  # Only inside a container that has the binds; the rank wrapper re-applies this profile over the
  # environment backend preparation persisted, so the prefix is moved to the front, not repeated.
  [ -d "$root/lib" ] || return 0
  path=":${LD_LIBRARY_PATH:-}:"
  for dir in "$root/lib" "$root/libdir/libibverbs" /opt/amazon/efa/lib /opt/amazon/ofi-nccl/lib; do
    while [[ "$path" == *":$dir:"* ]]; do path="${path/":$dir:"/:}"; done
    joined="$joined${joined:+:}$dir"
  done
  path="${path#:}"
  path="${path%:}"
  export LD_LIBRARY_PATH="$joined${path:+:$path}"
}

# Selector values are interface/HCA identifiers, never addresses.
collx_apply_network_profile() {
  local nodes="$1" transport="$2"
  local selector rdma_name rdma_names="" ep_nic=""
  local -a selectors
  [[ "$nodes" =~ ^[1-9][0-9]*$ ]] || collx_die "invalid network placement"
  unset NCCL_NET NCCL_NET_PLUGIN NCCL_TUNER_PLUGIN NCCL_GIN_TYPE NCCL_SYM_GIN_KERNELS_ENABLE NCCL_SOCKET_IFNAME
  unset GLOO_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_DISABLE
  unset NCCL_IB_GID_INDEX NCCL_IB_SL NCCL_IB_TC NCCL_IB_MERGE_NICS NCCL_CROSS_NIC
  unset NVSHMEM_ENABLE_NIC_PE_MAPPING
  unset NVSHMEM_HCA_LIST NVSHMEM_IB_GID_INDEX NVSHMEM_IB_SL NVSHMEM_IB_TRAFFIC_CLASS
  unset NVSHMEM_IB_ENABLE_IBGDA NVSHMEM_IBGDA_NIC_HANDLER
  unset EP_NIC_NAME EP_OVERRIDE_RDMA_SL
  unset MORI_RDMA_DEVICES MORI_SOCKET_IFNAME
  unset MORI_RDMA_TC MORI_IO_TC MORI_RDMA_SL MORI_IO_SL
  unset UCCL_SOCKET_IFNAME UCCL_IB_HCA UCCL_IB_GID_INDEX UCCL_IB_SL UCCL_IB_TC
  unset UCCL_IB_MAX_INFLIGHT_BYTES UCCL_IB_MAX_INFLIGHT_NORMAL UCCL_EP_ENABLE_AGGRESSIVE_ATOMIC
  # UCCL reads these at run time too: the proxy thread's sleep policy and transport, and the
  # configs Buffer.get_dispatch_config / get_combine_config return in place of the recommended ones.
  unset UCCL_RDMA_ADAPTIVE_SLEEP UCCL_EP_TRANSPORT UCCL_EP_DISPATCH_CONFIG UCCL_EP_COMBINE_CONFIG
  # Likewise proxy pinning and timeout, the low-latency inflight budget, and NIC/address selection.
  unset UCCL_EP_DISABLE_CPU_AFFINITY UCCL_EP_CPU_TIMEOUT_SECS UCCL_IB_MAX_INFLIGHT_LOW_LATENCY
  unset UCCL_EP_DEDICATED_NIC_PER_GPU UCCL_IB_ROUTABLE_FLID_GID_INDEX UCCL_IB_ROCE_VERSION_NUM
  unset UCCL_UDP_SPORT_BASE UCCL_IB_ADDR_FAMILY UCCL_IB_ADDR_RANGE UCCL_ATOMICS_USE_HOST_MEMORY
  # The patched DeepEP V2 GIN window (deepep_install) reads this on every placement; only the
  # registry flag below sets it. V2.6 has no such reader.
  unset EP_WIN_RELAXED_ORDERING
  # CDNA needs UCCL's aggressive host-atomic path on every placement (its ROCm build default).
  [ "${COLLX_VENDOR:-nvidia}" != amd ] || export UCCL_EP_ENABLE_AGGRESSIVE_ATOMIC=1
  # Single-node and MNNVL runs need only the scrub above. Single-node low-latency kernels run
  # over NVLink/XGMI (DeepEP allow_nvlink_for_low_latency_mode) and must NOT force IBGDA
  # (/dev/gdrdrv is absent on h200). Exception: a SKU may pin a single-node HCA list.
  # DeepEP's legacy LL Buffer self-enables IBGDA even single-node, and on b300 the image's baked
  # NVSHMEM_HCA_PE_MAPPING steers that init onto the GPU-fabric RoCE rails, where ibv_create_ah
  # fails at every GID index; the storage-IB rails accept AH/DCT creation and carry init-time
  # traffic only. NVSHMEM_HCA_LIST wins over the baked mapping.
  if [ "$nodes" -le 1 ] && [ -n "${COLLX_SINGLE_NODE_RDMA_DEVICES:-}" ]; then
    [[ "$COLLX_SINGLE_NODE_RDMA_DEVICES" =~ ^[A-Za-z][A-Za-z0-9_.-]{0,31}(:[1-9][0-9]*)?(,[A-Za-z][A-Za-z0-9_.-]{0,31}(:[1-9][0-9]*)?)*$ ]] \
      || collx_die "invalid private single-node RDMA device selector"
    export NVSHMEM_HCA_LIST="$COLLX_SINGLE_NODE_RDMA_DEVICES"
  fi
  { [ "$nodes" -gt 1 ] && [ "$transport" != mnnvl ]; } || return 0
  [ -n "${COLLX_RDMA_DEVICES:-}" ] \
    || collx_die "RDMA execution requires a private device selector"
  [[ "${COLLX_RDMA_FABRIC:-}" =~ ^(efa)?$ ]] || collx_die "invalid private RDMA fabric"
  if [ -n "${COLLX_SOCKET_IFNAME:-}" ]; then
    [[ "$COLLX_SOCKET_IFNAME" =~ ^[A-Za-z][A-Za-z0-9_.-]{0,31}$ ]] \
      || collx_die "invalid private socket interface selector"
    # MoRI's shmem bootstrap otherwise picks its own interface, which can be a rail without a
    # kernel route to the root rank (per-rail /31 links on the Broadcom pools).
    export NCCL_SOCKET_IFNAME="$COLLX_SOCKET_IFNAME" GLOO_SOCKET_IFNAME="$COLLX_SOCKET_IFNAME" \
      MORI_SOCKET_IFNAME="$COLLX_SOCKET_IFNAME"
  fi
  [[ "$COLLX_RDMA_DEVICES" =~ ^[A-Za-z][A-Za-z0-9_.-]{0,31}(:[1-9][0-9]*)?(,[A-Za-z][A-Za-z0-9_.-]{0,31}(:[1-9][0-9]*)?)*$ ]] \
    || collx_die "invalid private RDMA device selector"
  IFS=, read -r -a selectors <<< "$COLLX_RDMA_DEVICES"
  for selector in "${selectors[@]}"; do
    rdma_name="${selector%%:*}"
    rdma_names="${rdma_names}${rdma_names:+,}${rdma_name}"
    [ -n "$ep_nic" ] || ep_nic="$rdma_name"
  done
  if [ "${COLLX_RDMA_FABRIC:-}" = efa ]; then
    collx_apply_efa_profile
    return 0
  fi
  export NVSHMEM_HCA_LIST="$COLLX_RDMA_DEVICES"
  # Positional mapping gives PE i the i-th listed NIC, and is what makes NVSHMEM honour the list.
  # A pool whose guests hide the GPU-NIC topology (registry nvshmem_nic_auto) lets NVSHMEM choose.
  export NVSHMEM_ENABLE_NIC_PE_MAPPING=1
  if [ -n "${COLLX_NVSHMEM_NIC_AUTO:-}" ]; then
    [[ "$COLLX_NVSHMEM_NIC_AUTO" =~ ^[01]$ ]] \
      || collx_die "invalid nvshmem_nic_auto: $COLLX_NVSHMEM_NIC_AUTO"
    [ "$COLLX_NVSHMEM_NIC_AUTO" != 1 ] || export NVSHMEM_ENABLE_NIC_PE_MAPPING=0
  fi
  # RCCL selects its own net plugin; NCCL_NET=IB breaks AMD SKUs.
  if [ "${COLLX_VENDOR:-nvidia}" = amd ]; then
    unset NCCL_NET
    # RCCL only carries torch.distributed control messages for MoRI. Where its verbs registration
    # fails (registry mori_socket_control) it uses sockets; MoRI keeps its own RDMA path.
    if [ -n "${COLLX_MORI_SOCKET_CONTROL:-}" ]; then
      [[ "$COLLX_MORI_SOCKET_CONTROL" =~ ^[01]$ ]] \
        || collx_die "invalid mori_socket_control: $COLLX_MORI_SOCKET_CONTROL"
      [ "${COLLX_BENCH:-}" != mori ] || [ "$COLLX_MORI_SOCKET_CONTROL" != 1 ] || export NCCL_IB_DISABLE=1
    fi
  else
    export NCCL_NET=IB
  fi
  export NCCL_IB_HCA="=$COLLX_RDMA_DEVICES"
  export MORI_RDMA_DEVICES="$rdma_names" EP_NIC_NAME="$ep_nic"
  # UCCL-EP (ep/src/rdma.cpp) honors NCCL's leading '=' exact-match and ':port' syntax; a bare
  # name list would prefix-match (mlx5_1 -> mlx5_10..19) and drop the port.
  export UCCL_IB_HCA="=$COLLX_RDMA_DEVICES"
  if [ "${COLLX_VENDOR:-nvidia}" = amd ]; then
    # UCCL's README budget for Pollara (2 MiB; it lists 1.5 MiB for Broadcom Thor-2).
    export UCCL_IB_MAX_INFLIGHT_BYTES=2097152 UCCL_IB_MAX_INFLIGHT_NORMAL=1
  fi
  # A pool's registry uccl_inflight_bytes replaces the byte budget; the adapter labels such rows.
  if [ -n "${COLLX_UCCL_INFLIGHT_BYTES:-}" ]; then
    [[ "$COLLX_UCCL_INFLIGHT_BYTES" =~ ^[1-9][0-9]{0,9}$ ]] \
      || collx_die "invalid private UCCL inflight byte budget"
    export UCCL_IB_MAX_INFLIGHT_BYTES="$COLLX_UCCL_INFLIGHT_BYTES"
  fi
  # NCCL's default dual-port fusion collapses each card into one "fused" device, and NCCL's IB GIN
  # does not run on fused devices; the deep_ep EP16 hybrid path then asserts
  # railedGinType == NCCL_GIN_TYPE_NONE.
  export NCCL_IB_MERGE_NICS=0
  if [ -n "${COLLX_RAIL_ISOLATED:-}" ]; then
    [[ "$COLLX_RAIL_ISOLATED" =~ ^[01]$ ]] \
      || collx_die "invalid private rail isolation flag"
    # On rail-isolated fabrics (per-port subnets, no cross-rail routing) cross-NIC pairs
    # black-hole at QP RTR.
    [ "$COLLX_RAIL_ISOLATED" != 1 ] || export NCCL_CROSS_NIC=0
  fi
  # Opts the patched DeepEP V2 GIN window out of strict ordering (deepep_install).
  [ "${COLLX_RDMA_RELAXED_ORDERING:-0}" != 1 ] || export EP_WIN_RELAXED_ORDERING=1
  if [ -n "${COLLX_IB_GID_INDEX:-}" ]; then
    [[ "$COLLX_IB_GID_INDEX" =~ ^[0-9]+$ ]] && [ "$COLLX_IB_GID_INDEX" -le 255 ] \
      || collx_die "invalid private IB GID index"
  fi
  if [ -n "${COLLX_RDMA_SERVICE_LEVEL:-}" ]; then
    [[ "$COLLX_RDMA_SERVICE_LEVEL" =~ ^[0-9]+$ ]] && [ "$COLLX_RDMA_SERVICE_LEVEL" -le 15 ] \
      || collx_die "invalid private RDMA service level"
    export NVSHMEM_IB_SL="$COLLX_RDMA_SERVICE_LEVEL"
    export NCCL_IB_SL="$COLLX_RDMA_SERVICE_LEVEL"
    export EP_OVERRIDE_RDMA_SL="$COLLX_RDMA_SERVICE_LEVEL"
    export MORI_RDMA_SL="$COLLX_RDMA_SERVICE_LEVEL" MORI_IO_SL="$COLLX_RDMA_SERVICE_LEVEL"
    export UCCL_IB_SL="$COLLX_RDMA_SERVICE_LEVEL"
  fi
  if [ -n "${COLLX_RDMA_TRAFFIC_CLASS:-}" ]; then
    [[ "$COLLX_RDMA_TRAFFIC_CLASS" =~ ^[0-9]+$ ]] && [ "$COLLX_RDMA_TRAFFIC_CLASS" -le 255 ] \
      || collx_die "invalid private RDMA traffic class"
    export MORI_RDMA_TC="$COLLX_RDMA_TRAFFIC_CLASS" MORI_IO_TC="$COLLX_RDMA_TRAFFIC_CLASS"
    export UCCL_IB_TC="$COLLX_RDMA_TRAFFIC_CLASS" NCCL_IB_TC="$COLLX_RDMA_TRAFFIC_CLASS"
    export NVSHMEM_IB_TRAFFIC_CLASS="$COLLX_RDMA_TRAFFIC_CLASS"
  fi
  local nic_handler=gpu
  export NVSHMEM_IB_ENABLE_IBGDA=1 NVSHMEM_IBGDA_NIC_HANDLER="$nic_handler"
  if [ -n "${COLLX_RDMA_LINK_LAYER:-}" ]; then
    case "$COLLX_RDMA_LINK_LAYER" in
      roce|infiniband|efa) ;;
      *) collx_die "invalid validated RDMA link layer" ;;
    esac
    collx_export_gid_index_for_link_layer "$COLLX_RDMA_LINK_LAYER"
  fi
}

# vLLM's GPU workers serve with one torch intra-op thread (set_torch_threads_for_runtime) so no OMP
# pool spin-waits beside the step's serial code. Set before Python starts, where OpenMP reads it;
# run_ep.py applies the torch side and records what each rank resolved.
collx_apply_thread_policy() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
}

# Slurm may strip NCCL_IB_HCA's leading '=' exact-match marker while propagating the
# environment; rebuild it at the container boundary rather than accept a prefix-matched list.
collx_restore_exact_hca_selector() {
  if [ "${COLLX_NODES:-1}" -le 1 ] || [ "${COLLX_TRANSPORT:-}" = mnnvl ]; then
    return 0
  fi
  [ -n "${COLLX_RDMA_DEVICES:-}" ] \
    || { collx_log "ERROR: scale-out RDMA selector is unavailable"; return 1; }
  [[ "$COLLX_RDMA_DEVICES" =~ ^[A-Za-z][A-Za-z0-9_.-]{0,31}(:[1-9][0-9]*)?(,[A-Za-z][A-Za-z0-9_.-]{0,31}(:[1-9][0-9]*)?)*$ ]] \
    || { collx_log "ERROR: invalid scale-out RDMA selector"; return 1; }
  # EFA devices are not verbs HCAs to NCCL: the libfabric plugin enumerates them itself and
  # NCCL_IB_HCA would only steer the (unused) builtin IB transport. Leave it unset there.
  [ "${COLLX_RDMA_FABRIC:-}" = efa ] || export NCCL_IB_HCA="=$COLLX_RDMA_DEVICES"
}

collx_default_route_interface() {
  python3 "$COLLX_RUNTIME_DIR/probe.py" default-route-interface
}

# Selector values and node diagnostics stay in the runner-private log.
collx_validate_network_profile_on_job() {
  local job_id="$1" nodes="$2" transport="$3"
  local log_label log rc=0 marker_count link_layer
  { [ "$nodes" -gt 1 ] && [ "$transport" != mnnvl ]; } || return 0
  [[ "$job_id" =~ ^[1-9][0-9]*$ && "$nodes" =~ ^[1-9][0-9]*$ ]] \
    || return 1
  [ -n "${COLLX_RDMA_DEVICES:-}" ] || return 1
  log_label="$(collx_attempt_label network-profile "${COLLX_NETWORK_VALIDATION_ATTEMPT:-1}")" \
    || return 1
  log="$(collx_private_log_path "$log_label")" || return 1
  export COLLX_NETWORK_PROFILE_LOG="$log"
  srun --jobid="$job_id" --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
    --chdir=/tmp --input=all --export="$(collx_host_exports)" \
    python3 /dev/stdin network-profile "${COLLX_SOCKET_IFNAME:-}" \
      "$COLLX_RDMA_DEVICES" "${COLLX_IB_GID_INDEX:-}" "${COLLX_RDMA_FABRIC:-}" \
    < "$COLLX_RUNTIME_DIR/probe.py" > "$log" 2>&1 || rc=$?
  if [ "$rc" != 0 ]; then
    marker="$(grep -aoE '(socket-interface|rdma-(device|port))-[0-9]+=(missing|down|inactive|default-route-missing|gid-missing|gid-empty|link-layer-missing|link-layer-invalid|link-layer-mixed)' "$log" \
      | tail -n 1 || true)"
    [ -z "$marker" ] || collx_log "ERROR: network-profile-$marker"
    return "$rc"
  fi
  socket_ifname="$(
    sed -nE 's/^\[collectivex-private\] socket-interface-selected=([A-Za-z][A-Za-z0-9_.-]{0,31})$/\1/p' "$log" \
      | sort -u
  )"
  marker_count="$(grep -Ec '^\[collectivex-private\] socket-interface-selected=' "$log")"
  socket_unique_count="$(printf '%s\n' "$socket_ifname" | sed '/^$/d' | wc -l | tr -d ' ')"
  if [ "$socket_unique_count" -lt 1 ] || [ "$marker_count" != "$nodes" ]; then
    collx_log "ERROR: network-profile-socket-markers=$marker_count/$nodes unique=$socket_unique_count"
    return 1
  fi
  if [ "$socket_unique_count" = 1 ]; then
    export COLLX_SOCKET_IFNAME="$socket_ifname"
  else
    unset COLLX_SOCKET_IFNAME
  fi
  link_layer="$(
    sed -nE 's/^\[collectivex-private\] rdma-link-layer=(roce|infiniband|efa)$/\1/p' "$log" \
      | sort -u
  )"
  marker_count="$(grep -Ec '^\[collectivex-private\] rdma-link-layer=(roce|infiniband|efa)$' "$log")"
  case "$marker_count:$link_layer" in
    "$nodes":roce|"$nodes":infiniband|"$nodes":efa) ;;
    *) return 1 ;;
  esac
  export COLLX_RDMA_LINK_LAYER="$link_layer"
  collx_export_gid_index_for_link_layer "$link_layer"
}

collx_allocation_nodes_csv() {
  local job_id="$1" nodelist node output=""
  [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || return 1
  nodelist="$(squeue -h -j "$job_id" -o %N 2>/dev/null)" || return 1
  [[ "$nodelist" =~ ^[][A-Za-z0-9._,-]+$ ]] || return 1
  while IFS= read -r node; do
    [ -n "$node" ] || continue
    [[ "$node" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || return 1
    [ -z "$output" ] || output+=,
    output+="$node"
  done < <(scontrol show hostnames "$nodelist" 2>/dev/null)
  [ -n "$output" ] || return 1
  printf '%s' "$output"
}

# Keeps the allocation's node names for collx_log_tail: Slurm stops listing them once the job is
# gone, and a tail printed after that still names them. Ranks log the kernel host name, which a
# pool may set apart from the Slurm node name, so both are kept.
collx_note_allocation_hosts() {
  local nodes hostnames
  [ -n "${JOB_ID:-}" ] && nodes="$(collx_allocation_nodes_csv "$JOB_ID")" || return 0
  hostnames="$(sinfo -h -n "$nodes" -o %n 2>/dev/null | sort -u | paste -sd, -)" || hostnames=""
  [ -z "$hostnames" ] || nodes="$nodes,$hostnames"
  case ",${COLLX_TAIL_HOSTS:-}," in
    *",$nodes,"*) ;;
    *) COLLX_TAIL_HOSTS="${COLLX_TAIL_HOSTS:+$COLLX_TAIL_HOSTS,}$nodes" ;;
  esac
}

collx_resolve_slurm_rendezvous() {
  local job_id="$1" master_addr master_port socket_ifname="${COLLX_SOCKET_IFNAME:-}"
  [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || collx_die "invalid rendezvous allocation"
  # Inside an MNNVL domain the socket interface is never validated, so rank zero keeps resolving
  # by hostname there.
  [ "${COLLX_TRANSPORT:-}" != mnnvl ] || socket_ifname=""
  # Relative node zero hosts global rank 0. Prefer the address on the validated socket interface:
  # a short hostname may resolve onto a management network that ranks cannot use.
  if [[ "$socket_ifname" =~ ^[A-Za-z][A-Za-z0-9_.-]{0,31}$ ]]; then
    master_addr="$(srun --jobid="$job_id" --nodes=1 --ntasks=1 --relative=0 \
      --chdir=/tmp --export="$(collx_host_exports)" bash -s -- "$socket_ifname" \
      2>/dev/null <<'BASH' | head -n1
set -eo pipefail
ip -o -4 address show dev "$1" scope global \
  | awk 'NR == 1 {split($4, address, "/"); print address[1]}'
BASH
)"
    [[ "$master_addr" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] \
      || collx_die "could not resolve the allocated primary interface"
  else
    master_addr="$(srun --jobid="$job_id" --nodes=1 --ntasks=1 --relative=0 \
      --chdir=/tmp --export="$(collx_host_exports)" hostname -s 2>/dev/null | head -n1)"
    [[ "$master_addr" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
      || collx_die "could not resolve the allocated primary node"
  fi
  master_port="${COLLX_MASTER_PORT:-29551}"
  [[ "$master_port" =~ ^[1-9][0-9]*$ ]] && [ "$master_port" -le 65535 ] \
    || collx_die "invalid distributed rendezvous port"
  export MASTER_ADDR="$master_addr" MASTER_PORT="$master_port"
}

# Printed into `bash -c` ahead of the rank wrapper; sources the per-node env written by
# prepare_backend.sh write_rank_env.
collx_source_backend_env() {
  cat <<'BASH'
case "${SLURM_NODEID:-}" in ""|*[!0-9]*) exit 66;; esac
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CUDAFLAGS
. "/ix/collectivex/.collx_backend/env/node-${SLURM_NODEID}.sh" || exit 66
BASH
}

# Printed into `bash -c` for one Slurm task per GPU; rank identity comes from Slurm, never from
# caller-supplied values.
collx_slurm_rank_wrapper() {
  cat <<'BASH'
case "${SLURM_PROCID:-}:${SLURM_NTASKS:-}:${SLURM_LOCALID:-}:${SLURM_NODEID:-}" in
  *[!0-9:]*|:*|*::*|*:) exit 67 ;;
esac
[ "$SLURM_NTASKS" = "$COLLX_NGPUS" ] || exit 67
[ "$SLURM_LOCALID" -lt "$COLLX_GPUS_PER_NODE" ] || exit 67
. /ix/collectivex/runtime/common.sh || exit 68
if [ "${COLLX_NODES:-1}" -gt 1 ] && [ "${COLLX_TRANSPORT:-}" != mnnvl ]; then
  if [ -z "${COLLX_SOCKET_IFNAME:-}" ]; then
    COLLX_SOCKET_IFNAME="$(collx_default_route_interface)" || exit 68
    [[ "$COLLX_SOCKET_IFNAME" =~ ^[A-Za-z][A-Za-z0-9_.-]{0,31}$ ]] || exit 68
    export COLLX_SOCKET_IFNAME
  fi
fi
# Every placement: the image's own defaults for a scrubbed variable reappear inside the container.
collx_apply_network_profile "${COLLX_NODES:-1}" "${COLLX_TRANSPORT:-}" || exit 68
collx_apply_thread_policy
export RANK="$SLURM_PROCID" WORLD_SIZE="$SLURM_NTASKS"
export LOCAL_RANK="$SLURM_LOCALID" LOCAL_WORLD_SIZE="$COLLX_GPUS_PER_NODE"
# config.py case-args leads every argv with the suite's entrypoint.
[ "${1:-}" = --entrypoint ] || exit 67
case "${2:-}" in run_ep|run_swap_blocks) ;; *) exit 67 ;; esac
entry="$2"; shift 2
exec python3 "bench/$entry.py" "$@"
BASH
}

# inferencex-dash samples sacct JobName and joins it against the GHA job's runner_name, so the
# job name must be $RUNNER_NAME. Hand-driven runs get a fixed label.
collx_slurm_job_name() {
  local name="${RUNNER_NAME:-}"
  [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]] || name="collectivex"
  printf '%s' "$name"
}

# True only when Slurm says the job is gone: listed as nothing, or purged ("Invalid job id"). A
# failed query (slurmctld busy or restarting) is not an answer, so it reads as still there.
collx_job_gone() {
  local out
  if out="$(squeue -h -j "$1" -o %A 2>&1)"; then
    [ -z "$out" ]
  else
    [[ "$out" == *"Invalid job id"* ]]
  fi
}

# The job name is prepended so a caller-supplied --job-name wins (salloc takes the last).
collx_salloc_jobid() {
  local log_label log job_id
  set -- --job-name="$(collx_slurm_job_name)" "$@"
  log_label="$(collx_attempt_label scheduler-allocation "${COLLX_SALLOC_ATTEMPT:-1}")" || return 1
  if ! log="$(collx_private_log_path "$log_label")"; then
    collx_log "ERROR: scheduler log is unavailable"
    return 1
  fi
  collx_log "scheduler-request=submit"
  if [ "${COLLX_ALLOCATION:-salloc}" = sbatch ]; then
    collx_sbatch_hold_jobid "$log" "$@"
    return
  fi
  [ "${COLLX_ALLOCATION:-salloc}" = salloc ] || collx_die "COLLX_ALLOCATION must be salloc or sbatch"
  # salloc --no-shell does not notice a job that ends between the grant and its own poll (a node
  # prolog that fails the job ten seconds in leaves it waiting forever), so the job is watched
  # here: once Slurm no longer lists the queued job and no grant was logged, salloc is stopped.
  # No subshell around salloc, so cleanup's TERM reaches it and it withdraws the request.
  COLLX_SCHEDULER_LOG="$log"
  salloc "$@" --no-shell > "$log" 2>&1 &
  local salloc_pid=$! queued=""
  while kill -0 "$salloc_pid" 2>/dev/null; do
    sleep 10
    grep -q "Granted job allocation" "$log" && break
    [ -n "$queued" ] || queued="$(sed -nE 's/.*Pending job allocation ([1-9][0-9]*).*/\1/p' "$log" | head -n1)"
    if [ -n "$queued" ] && collx_job_gone "$queued" \
        && ! grep -q "Granted job allocation" "$log"; then
      COLLX_SCHEDULER_LOG=""
      collx_log "ERROR: scheduled job $queued ended before its allocation was granted"
      kill -TERM "$salloc_pid" 2>/dev/null
      wait "$salloc_pid" 2>/dev/null
      collx_log_tail "$log"
      return 1
    fi
  done
  if ! wait "$salloc_pid"; then
    COLLX_SCHEDULER_LOG=""
    collx_log "ERROR: scheduler allocation failed"
    collx_log_tail "$log"
    return 1
  fi
  job_id="$(sed -nE \
      's/.*Granted job allocation ([1-9][0-9]*).*/\1/p' "$log" | head -n1)"
  [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || return 1
  JOB_ID="$job_id"
  COLLX_SCHEDULER_LOG=""
  collx_note_allocation_hosts
}

# COLLX_ALLOCATION=sbatch holds the same nodes with a batch job that only sleeps, for pools whose
# controller fails interactive allocations (salloc granted, then killed at MessageTimeout) while
# batch jobs run. Every later step already goes through `srun --jobid`, which is unaffected.
collx_sbatch_hold_jobid() {
  local log="$1" job_id state
  shift
  COLLX_SCHEDULER_LOG="$(mktemp "$log.id.XXXXXX")" || return 1
  if ! sbatch --parsable "$@" --output=/dev/null --wrap 'exec sleep infinity' >"$COLLX_SCHEDULER_LOG" 2>>"$log"; then
    collx_log "ERROR: scheduler allocation failed"
    collx_log_tail "$log"
    return 1
  fi
  job_id="$(cat "$COLLX_SCHEDULER_LOG")" || return 1
  job_id="${job_id%%;*}"
  [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || return 1
  # Recorded before the wait, so an interrupted launch still cancels the queued job.
  JOB_ID="$job_id"
  COLLX_SCHEDULER_LOG=""
  printf 'Pending job allocation %s (sbatch hold)\n' "$job_id" >> "$log"
  while :; do
    if state="$(squeue -h -j "$job_id" -o %T 2>/dev/null)"; then
      case "$state" in
        RUNNING) break ;;
        ""|PENDING|CONFIGURING) ;;
        *)
          collx_log "ERROR: scheduled job $job_id ended in state $state before its allocation was granted"
          return 1 ;;
      esac
      if [ -z "$state" ] && collx_job_gone "$job_id"; then
        collx_log "ERROR: scheduled job $job_id ended before its allocation was granted"
        return 1
      fi
    fi
    sleep 5
  done
  printf 'Granted job allocation %s\n' "$job_id" >> "$log"
  collx_note_allocation_hosts
}

# Cancels only this launcher's own allocation, by job id.
collx_cleanup_allocation() {
  local job_id="${JOB_ID:-}" active
  [ -n "$job_id" ] || return 0
  [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || return 1
  scancel "$job_id" >/dev/null 2>&1 || true
  for _ in {1..30}; do
    active="$(squeue -h -j "$job_id" -o %A 2>/dev/null)" || active=unknown
    [ -n "$active" ] || return 0
    sleep 1
  done
  collx_log "ERROR: scheduled allocation did not terminate during cleanup"
  return 1
}

# Enroot cannot reliably import a digest-qualified Docker Hub reference non-interactively, so the
# import uses the tag; offline reuse requires a valid digest sidecar.
collx_select_image() {
  local image="$1" digest
  [[ "$image" =~ ^[A-Za-z0-9._/-]+:[A-Za-z0-9._-]+$ ]] \
    || collx_die "configured image reference is malformed"
  export COLLECTIVEX_IMAGE="$image"
  if [[ ! "${COLLX_IMAGE_DIGEST:-}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    digest="$(python3 "$COLLX_RUNTIME_DIR/probe.py" image-digest "$image" \
      2>/dev/null)" || digest=""
    if [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
      export COLLX_IMAGE_DIGEST="$digest"
      collx_log "image digest $digest"
    else
      unset COLLX_IMAGE_DIGEST
      collx_log "image digest unresolved; requiring a stamped squash"
    fi
  fi
}

# Only the fixed /cx-cache mount enters the container; the operator host path does not.
collx_prepare_backend_cache() {
  local cache
  unset COLLX_PREPARED_BACKEND_CACHE
  cache="$(python3 "$COLLX_RUNTIME_DIR/probe.py" prepare-cache "$1")" || return 1
  [[ "$cache" = /* ]] || return 1
  export COLLX_PREPARED_BACKEND_CACHE="$cache"
}

# Fetches one pinned commit into the stage as <name>-<commit>, then initializes any submodule
# paths given after the label. The submit host has network; compute nodes may not.
collx_prepare_pinned_source() {
  local mount_src="$1" name="$2" repo="$3" commit="$4" label="$5" root source temporary log
  shift 5
  root="$mount_src/collectivex/.collx_sources"
  source="$root/$name-$commit"
  [ ! -d "$source" ] || return 0
  mkdir -p -- "$root" && chmod 700 "$root" || return 1
  temporary="$(mktemp -d "$root/.$name.XXXXXX")" || return 1
  log="$(collx_private_log_path "backend-source-$name")" || return 1
  # On b300 the NFS export can realize a new stage dir as UID 0 while git runs as another UID,
  # tripping git's "dubious ownership" guard. The exemption rides the environment, so it reaches
  # the submodule child git without touching the user's ~/.gitconfig.
  if (export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory \
        GIT_CONFIG_VALUE_0='*'
      git init -q "$temporary" > "$log" 2>&1 \
      && git -C "$temporary" remote add origin "$repo" >> "$log" 2>&1 \
      && git -C "$temporary" fetch -q --no-tags --depth 1 origin "$commit" >> "$log" 2>&1 \
      && git -C "$temporary" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD \
        >> "$log" 2>&1 \
      && [ "$(git -C "$temporary" rev-parse HEAD)" = "$commit" ] \
      && { [ "$#" -eq 0 ] || git -C "$temporary" submodule update -q \
        --init --depth 1 "$@" >> "$log" 2>&1; } \
      && mv -- "$temporary" "$source" >> "$log" 2>&1); then
    return 0
  fi
  rm -rf -- "$temporary"
  collx_log "ERROR: $label source preparation failed"
  collx_log_tail "$log"
  return 1
}

collx_prepare_deepep_source() {
  collx_select_deepep_v2_source
  collx_prepare_pinned_source "$1" deepep-v2 "$COLLX_DEEPEP_V2_REPO" "$COLLX_DEEPEP_V2_COMMIT" \
    DeepEP third-party/fmt
}

collx_prepare_deepep_v26_source() {
  collx_prepare_pinned_source "$1" deepep-v26 "$COLLX_DEEPEP_V26_REPO" "$COLLX_DEEPEP_V26_COMMIT" \
    "DeepEP V2.6" third-party/deep_jit
}

# Skips the thirdparty submodules (rccl/mscclpp, for other targets) but keeps the whole tree:
# the ROCm path (common_hip.hpp) includes top-level util/gpu_rt.h.
collx_prepare_uccl_source() {
  collx_prepare_pinned_source "$1" uccl "$COLLX_UCCL_REPO" "$COLLX_UCCL_COMMIT" UCCL
}

# Copies a staged <name>-<commit> tree (see collx_prepare_pinned_source) to $2.
collx_materialize_source() {
  local source="${COLLX_BACKEND_SOURCE_ROOT:-}/$1" destination="$2"
  [ -n "${COLLX_BACKEND_SOURCE_ROOT:-}" ] && [ -d "$source" ] || return 1
  rm -rf -- "$destination" && cp -R -- "$source" "$destination"
}

# One squash per (platform, image reference): never per run (re-copies 30-65GB) and never per
# digest (a transient registry blip would miss the staged file and re-import). The digest lives
# in a `<sq>.digest` sidecar and decides staleness.
collx_squash_path() {
  local squash_dir="$1" image="$2" platform
  case "${COLLX_IMAGE_PLATFORM:-}" in
    linux/amd64) platform="" ;;
    linux/arm64) platform="_linux_arm64" ;;
    *) return 1 ;;
  esac
  printf '%s' "$squash_dir/${platform}_$(printf '%s' "$image" | sed 's#[/:@#]#_#g').sqsh"
}

# Echoes "reuse" or why to re-import (callers hold the import lock). refresh_epoch discards only
# files staged before this launch, so concurrent legs of a refreshing run still import once.
collx_squash_verdict() {
  local sq="$1" digest="$2" refresh_epoch="$3" stamp="" mtime
  [ -e "$sq" ] || { printf 'absent'; return; }
  if [ -n "$refresh_epoch" ]; then
    # GNU stat on the clusters; the BSD fallback keeps the seam testable on macOS.
    mtime="$(stat -c %Y "$sq" 2>/dev/null || stat -f %m "$sq" 2>/dev/null || echo 0)"
    [ "$mtime" -ge "$refresh_epoch" ] || { printf 'refresh-requested'; return; }
  fi
  [ -f "$sq.digest" ] || { printf 'missing-stamp'; return; }
  IFS= read -r stamp < "$sq.digest" 2>/dev/null || stamp=""
  [[ "$stamp" =~ ^sha256:[0-9a-f]{64}$ ]] || { printf 'invalid-stamp'; return; }
  if [ -n "$digest" ] && [ "$stamp" != "$digest" ]; then
    printf 'digest-moved'; return
  fi
  printf 'reuse'
}

# A shard may name an operator-staged image cache (COLLX_STAGED_IMAGE_DIR) for a pool that cannot
# import its image itself. The file name is the serving launchers' image-tag convention. Echoes the
# staged path, or fails when there is none or a refresh was requested.
collx_staged_squash() {
  local image="$1" staged verdict
  [ "${COLLX_IMAGE_REFRESH:-0}" = 0 ] && [ -n "${COLLX_STAGED_IMAGE_DIR:-}" ] || return 1
  staged="$COLLX_STAGED_IMAGE_DIR/$(printf '%s' "$image" | sed 's#[/:@#]#_#g').sqsh"
  verdict="$(collx_squash_verdict "$staged" "$COLLX_IMAGE_DIGEST" "")"
  if [ "$verdict" != reuse ]; then
    collx_log "rejected operator-staged squash ($verdict)"
    return 1
  fi
  if unsquashfs -l "$staged" >/dev/null 2>&1; then
    collx_log "using operator-staged image: $staged"
    printf '%s' "$staged"
    return 0
  fi
  collx_log "requested image is not staged: $staged"
  return 1
}

collx_probe_tag() {
  python3 "$COLLX_RUNTIME_DIR/probe.py" image-digest "$1"
}

collx_stamp_import() {
  local sq="$1" image="$2" digest="$3" observed
  observed="$(collx_probe_tag "$image")" || return 1
  if [ -z "$observed" ] || [ "$observed" != "$digest" ]; then
    echo "image digest changed or unresolved after import" >&2
    return 1
  fi
  printf '%s\n' "$digest" > "$sq.digest" && chmod a+r "$sq.digest"
}

collx_ensure_squash() {
  local squash_dir="$1" image="$2" key sq locks lock_fd log verdict refresh_epoch=""
  local enroot_local="" import_rc=0 machine
  collx_staged_squash "$image" && return 0
  if [ "${COLLX_IMAGE_REFRESH:-0}" = 1 ]; then
    refresh_epoch="${COLLX_LAUNCH_EPOCH:-$(date +%s)}"
  fi
  log="$(collx_private_log_path container-import)"
  machine="$(uname -m)"
  case "${COLLX_IMAGE_PLATFORM:-}:$machine" in
    linux/amd64:x86_64|linux/amd64:amd64|linux/arm64:aarch64|linux/arm64:arm64) ;;
    *) collx_log_tail "$log"; return 1 ;;
  esac
  mkdir -p "$squash_dir" 2>> "$log" \
    || { collx_log_tail "$log"; return 1; }
  sq="$(collx_squash_path "$squash_dir" "$image")" \
    || { collx_log_tail "$log"; return 1; }
  key="${sq##*/}"
  key="${key%.sqsh}"
  locks="$squash_dir/.locks"
  # A lock directory another account owns (a CI runner's) falls back to a per-user one.
  { mkdir -p "$locks" && touch "$locks/${key}.lock"; } 2>/dev/null \
    || locks="/tmp/inferencex-collectivex-locks-$(id -u)"
  mkdir -p "$locks" 2>> "$log" \
    || { collx_log_tail "$log"; return 1; }
  { exec {lock_fd}>"$locks/${key}.lock"; } 2>> "$log" \
    || { collx_log_tail "$log"; return 1; }
  # A concurrent leg holds the content-keyed lock for its full import (~18 minutes for a ~30 GB
  # squash on b300), so the wait must outlast an import, and a timeout must log: the
  # empty import log would otherwise make this a silent launcher death.
  flock -w 2700 "$lock_fd" 2>> "$log" \
    || { collx_log "ERROR: timed out waiting for the container import lock"
         collx_log_tail "$log"; return 1; }
  verdict="$(collx_squash_verdict "$sq" "${COLLX_IMAGE_DIGEST:-}" "$refresh_epoch")"
  [ "$verdict" != reuse ] || unsquashfs -l "$sq" >/dev/null 2>&1 || verdict=invalid
  if [ "$verdict" = reuse ]; then
    collx_log "container squash ready (reusing staged import)"
  else
    collx_log "rejected cached squash ($verdict)"
    [[ "$COLLX_IMAGE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || return 1
    collx_log "importing configured container image ($verdict)"
    # Never replace another user's image: shared image dirs need not be sticky.
    if [ -e "$sq" ] && [ ! -O "$sq" ]; then
      collx_log "ERROR: $sq is $verdict but belongs to another user;" \
        "set squash_dir to storage you own"
      return 1
    fi
    rm -f "$sq" "$sq.digest" 2>> "$log" \
      || { collx_log_tail "$log"; return 1; }
    # </dev/null: never block on an interactive password prompt.
    enroot_local="$(mktemp -d /tmp/inferencex-collectivex-enroot.XXXXXX)" \
      || { collx_log_tail "$log"; return 1; }
    (
      trap 'rm -rf -- "$enroot_local"' EXIT
      export ENROOT_TEMP_PATH="$enroot_local/tmp"
      export ENROOT_CACHE_PATH="$enroot_local/cache"
      export ENROOT_DATA_PATH="$enroot_local/data"
      export ENROOT_RUNTIME_PATH="$enroot_local/run"
      mkdir -p "$ENROOT_TEMP_PATH" "$ENROOT_CACHE_PATH" \
        "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
      enroot import -o "$sq" "docker://$image" </dev/null
    ) >> "$log" 2>&1 || import_rc=$?
    rm -rf -- "$enroot_local" >/dev/null 2>&1 || true
    [ "$import_rc" = 0 ] \
      || { collx_log_tail "$log"; return 1; }
    unsquashfs -l "$sq" >> "$log" 2>&1 \
      || { collx_log_tail "$log"; return 1; }
    # World-readable so another account's launcher can reuse the squash instead of dying on
    # pyxis's "Invalid image format" against a 0600 file.
    chmod a+r "$sq" 2>/dev/null || true
    collx_stamp_import "$sq" "$image" "$COLLX_IMAGE_DIGEST" || return 1
    # Retired per-run names of this image; the age gate spares a file a concurrent old-generation
    # run may still be reading.
    find "$squash_dir" -maxdepth 1 -type f -user "$(id -u)" \
      -name "*_$(printf '%s' "$image" | sed 's#[/:@#]#_#g').sqsh" ! -name "${sq##*/}" \
      -mmin +2880 -delete 2>/dev/null || true
  fi
  flock -u "$lock_fd"
  exec {lock_fd}>&-
  echo "$sq"
}

# Importing on an allocated compute node makes multiarch tags resolve for the target
# architecture. The squash directory must be shared with the submit host.
collx_ensure_squash_on_job() {
  local job_id="$1" squash_dir="$2" image="$3" lock_dir="${4:-}" sq key lock
  local log_label log attempt rc refresh_epoch=""
  collx_staged_squash "$image" && return 0
  if [ "${COLLX_IMAGE_REFRESH:-0}" = 1 ]; then
    refresh_epoch="${COLLX_LAUNCH_EPOCH:-$(date +%s)}"
  fi
  # Squash storage can be a soft-mounted network filesystem: gb300's /data is NFSv3 over RDMA
  # (proto=rdma, soft), and a transport gap surfaces as `mkdir: cannot create directory '/data':
  # Protocol family not supported` that clears minutes later. Retrying is safe because the remote
  # block re-takes the lock and removes a partial file before re-importing.
  local max_attempts="${COLLX_IMPORT_ATTEMPTS:-3}"
  [[ "$job_id" =~ ^[0-9]+$ ]] || return 1
  log_label="$(collx_attempt_label container-import "${COLLX_SALLOC_ATTEMPT:-1}")" || return 1
  sq="$(collx_squash_path "$squash_dir" "$image")" || return 1
  key="${sq##*/}"
  key="${key%.sqsh}"
  [ -n "$lock_dir" ] || lock_dir="$squash_dir/.locks"
  lock="$lock_dir/${key}.lock"
  for attempt in $(seq 1 "$max_attempts"); do
    # collx_private_log_path truncates, so one log per attempt keeps the failure that caused the retry.
    if [ "$attempt" -eq 1 ]; then
      log="$(collx_private_log_path "$log_label")"
    else
      log="$(collx_private_log_path "${log_label}-r${attempt}")"
    fi
    rc=0
    # Run once per node because some clusters use node-local squash storage.
    srun --jobid="$job_id" --nodes="${COLLX_NODES:-1}" --ntasks="${COLLX_NODES:-1}" \
      --ntasks-per-node=1 --chdir=/tmp \
      --export="$(collx_host_exports)" \
      bash -s -- "$sq" "$lock" "$image" "$COLLX_IMAGE_PLATFORM" "$refresh_epoch" \
      "${COLLX_IMAGE_DIGEST:-}" "$(printf '%s' "$image" | sed 's#[/:@#]#_#g')" \
      > "$log" 2>&1 <<< "$(collx_squash_import_script)" || rc=$?
    grep -E '^rejected cached squash |^image digest changed or unresolved after import$' "$log" >&2 || true
    [ "$rc" = 0 ] && { printf '%s' "$sq"; return 0; }
    # 13 is the remote block's architecture guard; a platform mismatch never improves on retry.
    if [ "$rc" = 13 ]; then
      collx_log "ERROR: container image platform does not match the allocated architecture"
      collx_log_tail "$log"
      return 1
    fi
    if [ "$rc" = 16 ]; then
      collx_log "ERROR: cannot resolve or stamp the image digest"
      return 1
    fi
    if [ "$rc" = 15 ]; then
      collx_log "ERROR: a stale or unreadable image there belongs to another user;" \
        "set squash_dir to storage you own or exclude the node"
      collx_log_tail "$log"
      return 1
    fi
    if [ "$attempt" -lt "$max_attempts" ]; then
      collx_log "container import attempt $attempt/$max_attempts failed (rc=$rc); retrying"
      collx_log_tail "$log"
      sleep "$((attempt * 30))"
    fi
  done
  collx_log "ERROR: container import failed after $max_attempts attempts"
  collx_log_tail "$log"
  return 1
}

# The per-node import block for collx_ensure_squash_on_job. It carries collx_squash_verdict
# because storage may be node-local, so each node judges its own staged file.
collx_squash_import_script() {
  declare -f collx_squash_verdict collx_stamp_import
  # Compute nodes may not see the launcher checkout.
  cat <<'PROBE'
collx_probe_tag() {
  python3 - image-digest "$1" <<'PYTHON'
PROBE
  cat "$COLLX_RUNTIME_DIR/probe.py"
  printf 'PYTHON\n}\n'
  cat <<'BASH'
set -eo pipefail
sq="$1"; lock="$2"; image="$3"; platform="$4"
refresh_epoch="${5:-}"; digest="${6:-}"; sanitized="${7:-}"
machine="$(uname -m)"
case "$platform:$machine" in
  linux/amd64:x86_64|linux/amd64:amd64|linux/arm64:aarch64|linux/arm64:arm64) ;;
  *) exit 13 ;;
esac
compute_home="$(mktemp -d /tmp/inferencex-collectivex-home.XXXXXX)"
trap 'rm -rf -- "$compute_home"' EXIT
export HOME="$compute_home" XDG_CACHE_HOME="$compute_home/.cache"
export ENROOT_TEMP_PATH="$compute_home/enroot-tmp"
export ENROOT_CACHE_PATH="$compute_home/enroot-cache"
export ENROOT_DATA_PATH="$compute_home/enroot-data"
export ENROOT_RUNTIME_PATH="$compute_home/enroot-run"
mkdir -p "$(dirname "$sq")" \
  "$ENROOT_TEMP_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
# A lock directory another account owns (a CI runner's) falls back to a per-user one.
{ mkdir -p "$(dirname "$lock")" && touch "$lock"; } 2>/dev/null \
  || { lock="/tmp/inferencex-collectivex-locks-$(id -u)/${lock##*/}"
       mkdir -p "$(dirname "$lock")"; }
exec 9>"$lock"
# Shared storage serializes the import; node-local storage imports in parallel.
flock 9
verdict="$(collx_squash_verdict "$sq" "$digest" "$refresh_epoch")"
[ "$verdict" != reuse ] || unsquashfs -l "$sq" >/dev/null 2>&1 || verdict=invalid
if [ "$verdict" = reuse ]; then
  echo 'container squash ready (reusing staged import)'
else
  echo "rejected cached squash ($verdict)" >&2
  [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 16
  echo "importing configured container image ($verdict)"
  enroot version || true
  df -hT "$ENROOT_TEMP_PATH" "$(dirname "$sq")" || true
  findmnt -T "$ENROOT_TEMP_PATH" -o TARGET,SOURCE,FSTYPE,OPTIONS || true
  for scratch in /tmp /var/tmp /dev/shm /scratch /local; do
    [ ! -d "$scratch" ] || df -hT "$scratch" || true
  done
  converter="$(command -v enroot-aufs2ovlfs || true)"
  [ -z "$converter" ] || getcap "$converter" || true
  # Never replace another user's image: node-local image dirs need not be sticky.
  if [ -e "$sq" ] && [ ! -O "$sq" ]; then
    echo "$sq is $verdict but belongs to another user" >&2
    exit 15
  fi
  rm -f -- "$sq" "$sq.digest"
  enroot import -o "$sq" "docker://$image" </dev/null
  unsquashfs -l "$sq" >/dev/null 2>&1
  chmod a+r "$sq" 2>/dev/null || true
  collx_stamp_import "$sq" "$image" "$digest" || exit 16
  # Retired per-run names of this image never get touched again; the age gate
  # spares a file a concurrent old-generation run may still be reading.
  find "$(dirname "$sq")" -maxdepth 1 -type f -user "$(id -u)" -name "*_${sanitized}.sqsh" \
    ! -name "${sq##*/}" -mmin +2880 -delete 2>/dev/null || true
fi
BASH
}

# Collectives are barriers, so one throttled device paces every rank. `--gres` makes the step
# see the devices it judges; `--time` bounds nvidia-smi wedging in D-state on sick hardware,
# which Python's own timeout cannot reap.
collx_validate_gpu_health_on_job() {
  collx_probe_gpus_on_job "$1" "$2" "$3" gpu-health COLLX_GPU_HEALTH_LOG 5 gpu-health
}

# A clean nvidia-smi inventory does not prove a cancelled workload released every CUDA context;
# retaining each primary context catches poisoned allocations before a shard fails every case.
collx_validate_cuda_context_on_job() {
  collx_probe_gpus_on_job "$1" "$2" "$3" cuda-context COLLX_CUDA_CONTEXT_LOG "" cuda-context "$3"
}

# One probe.py check per node over its GPUs; $5 names the variable that exports the log path and
# $6 is an optional step time limit in minutes. The rest is the probe command line.
collx_probe_gpus_on_job() {
  local job_id="$1" nodes="$2" gpus_per_node="$3" log_label log_var="$5" time_limit="$6" log
  log_label="$(collx_attempt_label "$4" "${COLLX_SALLOC_ATTEMPT:-1}")" || return 1
  shift 6
  log="$(collx_private_log_path "$log_label")"
  export "$log_var=$log"
  srun --jobid="$job_id" --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
    --gres=gpu:"$gpus_per_node" ${time_limit:+"--time=$time_limit"} --chdir=/tmp --input=all \
    --export="$(collx_host_exports)" python3 /dev/stdin "$@" \
    < "$COLLX_RUNTIME_DIR/probe.py" >"$log" 2>&1
}

# Resolved before any copy starts so the EXIT trap can remove an interrupted partial stage.
collx_stage_path() {
  local repo_root="$1" stage_base="${2:-}" tag stage_path
  tag="${COLLECTIVEX_EXECUTION_ID:-manual-$$}"
  [[ "$tag" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
    || collx_die "invalid staging execution identity"
  if [ -z "$stage_base" ] || [ "$stage_base" = "$repo_root" ]; then
    [ -n "${COLLX_SQUASH_DIR:-}" ] \
      || collx_die "CollectiveX staging requires COLLX_STAGE_DIR or COLLX_SQUASH_DIR"
    stage_base="$COLLX_SQUASH_DIR"
    stage_path="${stage_base%/}/.collectivex-stage-$tag"
  else
    stage_path="${stage_base%/}/job_$tag"
  fi
  python3 "$COLLX_RUNTIME_DIR/stage.py" validate-stage-path "$repo_root" "$stage_base" \
    "$stage_path"
}

collx_stage_repo() {
  local repo_root="$1" stage_dir="$2" log
  python3 "$COLLX_RUNTIME_DIR/stage.py" create-stage "$stage_dir" \
    || collx_die "cannot create the configured stage directory"
  collx_log "staging CollectiveX on compute-visible storage"
  log="$(collx_private_log_path repository-stage)"
  if ! python3 "$COLLX_RUNTIME_DIR/stage.py" copy-repository \
      "$repo_root/collectivex" \
      "$stage_dir/collectivex" > "$log" 2>&1; then
    rm -rf -- "$stage_dir" >/dev/null 2>&1 \
      || collx_log "ERROR: cannot remove the incomplete execution stage"
    collx_log "ERROR: repository staging failed"
    collx_log_tail "$log"
    return 1
  fi
}

# Results are uploaded from the checkout, so the staged result JSONs are copied back to its
# results/<sku>/, replacing older files for the same cases.
collx_collect_results() {
  local mount_src="$1" repo_root="$2" dst log
  local -a files
  [ "$mount_src" = "$repo_root" ] && return 0
  log="$(collx_private_log_path "result-collection-$$-${RANDOM}")"
  dst="$repo_root/collectivex/results/$RUNNER"
  mkdir -p "$dst" 2>> "$log" \
    || { collx_log "ERROR: cannot create checkout result directory"; return 1; }
  shopt -s nullglob
  files=("$mount_src/collectivex/results/$RUNNER/"*.json)
  local -a pending=("$mount_src/collectivex/results/$RUNNER/"*.json.pending)
  shopt -u nullglob
  if [ "$COLLX_BENCH" = swap-blocks ] && [ "${#pending[@]}" -gt 0 ]; then
    local archive="$repo_root/collectivex/results/.attempts/$COLLECTIVEX_EXECUTION_ID"
    mkdir -p "$archive" && mv -- "${pending[@]}" "$archive/" || return 1
  fi
  [ "${#files[@]}" -gt 0 ] || { collx_log "ERROR: staged run produced no result JSON"; return 1; }
  cp -- "${files[@]}" "$dst/" >> "$log" 2>&1 \
    || { collx_log "ERROR: staged result collection failed"; return 1; }
  collx_log "collected results into collectivex/results/$RUNNER"
}

collx_cleanup_stage() {
  local mount_src="$1" repo_root="$2"
  [ "$mount_src" != "$repo_root" ] || return 0
  if ! python3 "$COLLX_RUNTIME_DIR/stage.py" validate-cleanup "$mount_src"; then
    collx_log "ERROR: refusing to remove an invalid stage directory"
    return 1
  fi
  rm -rf -- "$mount_src" >/dev/null 2>&1 || {
    collx_log "ERROR: cannot remove generated stage directory"
    return 1
  }
  collx_log "removed generated per-execution stage directory"
}

collx_confirm_image_digest() {
  local stamps stamp count=0
  # Squash storage can be node-local, even when every rank sees the same path.
  stamps="$(srun --jobid="$JOB_ID" --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 \
    --chdir=/tmp cat "$SQUASH_FILE.digest")" || return 1
  while IFS= read -r stamp; do
    [[ "$stamp" =~ ^sha256:[0-9a-f]{64}$ ]] || return 1
    [ -z "$COLLX_IMAGE_DIGEST" ] || [ "$stamp" = "$COLLX_IMAGE_DIGEST" ] || return 1
    export COLLX_IMAGE_DIGEST="$stamp"
    count=$((count + 1))
  done <<< "$stamps"
  [ "$count" = "$NODES" ]
}

collx_case_timeout() {
  if [ -n "$COLLX_RUN_TIMEOUT" ]; then
    printf '%s' "$COLLX_RUN_TIMEOUT"
  elif [ "$COLLX_BENCH" = swap-blocks ]; then
    # Two cases share 45 minutes with preparation, kill grace and collection.
    printf '1200'
  else
    printf '5400'
  fi
}

collx_finish_case() {
  # Only the scheduler sees teardown failures on ranks other than the writer.
  local rc=0
  wait "$1" || rc=$?
  if [ "$rc" = 0 ]; then
    mv -- "$2.pending" "$2"
    return
  fi
  [ "$COLLX_BENCH" != swap-blocks ] || return "$rc"
  if [ -f "$2.pending" ]; then
    python3 - "$2" "$rc" <<'PYTHON' || collx_log "ERROR: failed to publish invalid result"
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
pending = Path(str(out) + ".pending")
doc = json.loads(pending.read_text())
doc["outcome"]["status"] = "invalid"
doc["outcome"]["reasons"].append(f"benchmark step failed (exit {sys.argv[2]})")
pending.write_text(json.dumps(doc) + "\n")
pending.replace(out)
PYTHON
  fi
  return "$rc"
}

# Per-case benchmark inputs travel as benchmark argv decoded from the shard control (config.py
# case-args), never as env; launchers supply only allocation/container policy.
# shellcheck disable=SC2153
collx_run_shard() {
  local build_log expected_cases ci=0 failed_cases=0
  local runtime_log argv_file shard wrap
  local -a container_args ep_args
  [ "${NODES:-0}" -ge 1 ] && [ "${NGPUS:-0}" = "$((NODES * GPN))" ] \
    || collx_die "invalid shard launcher placement"
  [ -n "${JOB_ID:-}" ] && [ -n "${SQUASH_FILE:-}" ] \
    && [ -n "${CONTAINER_MOUNTS:-}" ] || collx_die "shard launcher is incomplete"
  collx_confirm_image_digest || collx_die "missing or inconsistent image digest stamps"
  wrap="$(collx_source_backend_env)"$'\n'"$(collx_slurm_rank_wrapper)"

  collx_resolve_slurm_rendezvous "$JOB_ID"
  collx_apply_network_profile "$NODES" "${COLLX_TRANSPORT:-}"
  mkdir -p "$MOUNT_SRC/collectivex/results/$RUNNER"
  container_args=(--container-mounts="$CONTAINER_MOUNTS" --no-container-mount-home
    --container-workdir=/ix/collectivex --no-container-entrypoint)
  if declare -p COLLX_DISTRIBUTED_CONTAINER_ARGS >/dev/null 2>&1; then
    container_args+=("${COLLX_DISTRIBUTED_CONTAINER_ARGS[@]}")
  fi
  local container_name="cxep_${JOB_ID}"

  shard="${COLLX_SHARD_FILE:-}"
  [ -f "$shard" ] || shard="$COLLX_DIR/$shard"
  [ -f "$shard" ] || collx_die "shard control is unavailable"
  expected_cases="$(python3 "$COLLX_RUNTIME_DIR/config.py" case-count "$shard")" \
    && [[ "$expected_cases" =~ ^[1-9][0-9]*$ ]] \
    || collx_die "could not enumerate shard cases"

  collx_log "shard backend preparation: bench=$COLLX_BENCH nodes=$NODES"
  build_log="$(collx_private_log_path backend-prepare)"
  if ! srun --jobid="$JOB_ID" --nodes="$NODES" --ntasks-per-node=1 --chdir=/tmp \
    --container-name="$container_name" --container-image="$SQUASH_FILE" \
    "${container_args[@]}" --export=ALL \
    bash /ix/collectivex/runtime/prepare_backend.sh \
    </dev/null >"$build_log" 2>&1; then
    collx_log "ERROR: backend preparation failed"
    collx_log_tail "$build_log"
    return 1
  fi

  collx_confirm_image_digest || collx_die "image digest stamps changed during backend preparation"

  argv_file="$(mktemp)" || return 1
  while [ "$ci" -lt "$expected_cases" ]; do
    python3 "$COLLX_RUNTIME_DIR/config.py" case-args "$shard" "$ci" "$RUNNER" \
      "$NGPUS" "$NODES" "$GPN" "$SCALE_UP_DOMAIN" > "$argv_file" \
      || { rm -f "$argv_file"; collx_die "shard case $ci does not decode against this allocation"; }
    mapfile -d '' -t ep_args < "$argv_file"
    [ "${#ep_args[@]}" -gt 0 ] \
      || { rm -f "$argv_file"; collx_die "case $ci produced no benchmark arguments"; }
    collx_log "case[$((ci + 1))/$expected_cases] $COLLX_BENCH ranks=$NGPUS"
    runtime_log="$(collx_private_log_path "runtime-c$(printf '%03d' "$ci")")"
    local result="$MOUNT_SRC/collectivex/${ep_args[-1]}"
    if [ "$COLLX_BENCH" = swap-blocks ]; then ep_args[-1]+=.pending; fi
    timeout -k 30 "$(collx_case_timeout)" \
      srun --jobid="$JOB_ID" --nodes="$NODES" \
      --ntasks="$NGPUS" --ntasks-per-node="$GPN" --chdir=/tmp \
      --container-name="$container_name" --container-image="$SQUASH_FILE" \
      "${container_args[@]}" \
      --export=ALL \
      bash -c "$wrap" _ "${ep_args[@]}" \
      </dev/null >"$runtime_log" 2>&1 &
    if ! collx_finish_case "$!" "$result"; then
      collx_log "ERROR: case $ci failed"
      collx_log_tail "$runtime_log"
      failed_cases=$((failed_cases + 1))
    fi
    ci=$((ci + 1))
  done
  rm -f "$argv_file"
  [ "$failed_cases" = 0 ] || {
    collx_log "ERROR: $failed_cases/$expected_cases case(s) failed"
    return 1
  }
}

# With pyxis container_scope=global the named --container-writable container (cxep_<jobid>)
# survives job teardown, and its unpacked rootfs (tens of GB per node) accumulates until the
# next writable extraction fails with ENOSPC. Best-effort and bounded: teardown must never hang.
collx_remove_distributed_container() {
  local job_id="$1" nodes="${2:-1}"
  [ -n "$job_id" ] || return 0
  [ "$nodes" -ge 1 ] 2>/dev/null || return 0
  timeout 120 srun --jobid="$job_id" --nodes="$nodes" --ntasks-per-node=1 \
    --chdir=/tmp enroot remove -f "pyxis_cxep_${job_id}" \
    </dev/null >/dev/null 2>&1 || true
}

# Stops a queued salloc or a running case step. Prints nothing: a failed write would end the
# launcher under errexit before the allocation is released.
collx_stop_launch_children() {
  local pid
  for pid in $(jobs -pr); do
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null
}

# An interrupt can land while the request is still queued, or after the grant but before JOB_ID
# records it. Either way the scheduler log names the one job this launch submitted.
collx_adopt_interrupted_request() {
  local job_id
  [ -n "${COLLX_SCHEDULER_LOG:-}" ] || return 0
  if [[ "$COLLX_SCHEDULER_LOG" = *.id.?????? ]]; then
    job_id="$(cat "$COLLX_SCHEDULER_LOG" 2>/dev/null)" || return 0
    job_id="${job_id%%;*}"
  else
    job_id="$(sed -nE 's/.*(Pending|Granted) job allocation ([1-9][0-9]*).*/\2/p' \
      "$COLLX_SCHEDULER_LOG" 2>/dev/null | tail -n 1)" || return 0
  fi
  [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || return 0
  JOB_ID="$job_id"
}

collx_launcher_cleanup() {
  local rc="$1" stage_root="${MOUNT_SRC:-}"
  # A second signal must not end the cleanup before the allocation is released.
  trap - EXIT
  trap '' HUP INT TERM
  collx_stop_launch_children
  if [ -n "${JOB_ID:-}" ]; then
    collx_remove_distributed_container "$JOB_ID" "${NODES:-1}"
  else
    # No step ever ran in a job taken over here, so it has no container to remove.
    collx_adopt_interrupted_request
  fi
  if [ -n "${JOB_ID:-}" ] && ! collx_cleanup_allocation; then
    [ "$rc" != 0 ] || rc=1
    exit "$rc"
  fi
  if [ -n "${REPO_ROOT:-}" ] && [ -n "$stage_root" ] \
      && [ "$stage_root" != "$REPO_ROOT" ]; then
    if [ "$rc" != 0 ] && [ -d "$stage_root/collectivex" ]; then
      collx_collect_results "$stage_root" "$REPO_ROOT" || true
    fi
    if ! collx_cleanup_stage "$stage_root" "$REPO_ROOT"; then
      [ "$rc" != 0 ] || rc=1
    fi
  fi
  exit "$rc"
}

collx_install_launcher_fail_safe() {
  trap 'collx_launcher_cleanup "$?"' EXIT
  trap 'collx_launcher_cleanup 129' HUP
  trap 'collx_launcher_cleanup 130' INT
  trap 'collx_launcher_cleanup 143' TERM
  # A handler, not '': children must inherit the default SIGPIPE.
  trap : PIPE
}
