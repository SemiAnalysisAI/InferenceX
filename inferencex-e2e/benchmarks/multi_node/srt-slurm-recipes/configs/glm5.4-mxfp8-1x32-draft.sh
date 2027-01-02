#!/usr/bin/env bash
# GLM-5.4 MTP draft directory for vLLM TP engines that run MXFP8 with 1x32 activations.
# The recipe's hf-overrides drop weight_block_size from the target's quantization_config. vLLM does
# not pass that override to the MTP draft, which it reads from the same checkpoint, and it refuses
# to start when the two differ. This links the checkpoint's files into a directory whose config.json
# has the same quantization_config as the target. Weights, scales and the vLLM image are unchanged.
set -eo pipefail
python3 - <<'PY'
import fcntl
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = "cd20088dd857fdd2f08cf7a040e7d82a1133e32c"
source = Path(snapshot_download("zai-org/GLM-5.4", revision=REVISION, local_files_only=True))
# The run identity reads the repo from models--<org>--<name>.
target = Path("/tmp/models--zai-org--GLM-5.4/mxfp8-1x32")
target.mkdir(parents=True, exist_ok=True)
with open(target / ".lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    for path in source.iterdir():
        link = target / path.name
        if path.name != "config.json" and not link.exists():
            link.symlink_to(path.resolve())
    config = json.loads((source / "config.json").read_text())
    if config["quantization_config"].pop("weight_block_size") != [1, 32]:
        raise SystemExit("unexpected GLM-5.4 weight_block_size")
    config["quantization_config"]["modules_to_not_convert"] = [
        "visual", "embed_tokens", "loop_damp_gates", "*.mlp.gate", "*.indexer.weights_proj", "eh_proj"
    ]
    staged = target / f".config.{os.getpid()}"
    staged.write_text(json.dumps(config, indent=2))
    staged.replace(target / "config.json")
print(f"GLM-5.4 MTP draft directory: {target} -> {source}")
PY
