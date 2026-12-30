"""Dry-run the script launch path locally: parse the request, resolve the cluster, run every
pre-flight check the driver does, and stop before any container or scheduler call.

Usage: python dryrun_script_launch.py <env.json>
The JSON holds the environment the workflow would export. Prints one line per check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from infx.clusters import resolve_cluster
from infx.launch import policy
from infx.launch.context import LaunchError
from infx.launch import drivers
from infx.launch.drivers import script
from infx.launch.policy import LaunchPath, launch_path
from infx.launch.request import LaunchRequest, ScriptRequest


def main(argv: list[str]) -> int:
    env = {key: str(value) for key, value in json.load(open(argv[1])).items()}
    failures = 0
    request = LaunchRequest.from_env(env)
    print(f"request: {type(request).__name__}")
    cluster = resolve_cluster(env["RUNNER_NAME"], Path("configs/runners.yaml"))
    print(f"cluster: {cluster.id} scheduler={cluster.scheduler}")
    drivers.check_tables({cluster.id: cluster}, only=cluster.id)
    print("policy tables: consistent with the cluster record")
    path = launch_path(cluster.id, request)
    print(f"launch path: {path.value}")
    if path is not LaunchPath.SCRIPT:
        print("FAIL: this dry run only covers the script path")
        return 1

    try:
        script_request = ScriptRequest.from_env(env)
        print(f"script request: {script_request.bench_script_override} gpus={script_request.gpu_count}")
        limit = policy.salloc_time_limit(cluster.id, request)
        print(f"salloc minutes: {limit}")
        if limit is None:
            raise LaunchError("SALLOC_TIME_LIMIT missing")
        if script.HF_HOME_VOLUME not in cluster.scheduler_settings.volumes:
            raise LaunchError(f"cluster has no {script.HF_HOME_VOLUME} volume")
        print(f"volumes: {sorted(cluster.scheduler_settings.volumes)}")
        model, staged = script.resolve_model(cluster, request)
        print(f"model: {model.dir} staged={staged} volume={model.volume}")
        workdir = script.container_workspace(request.image)
        outputs = script.script_outputs(request, workdir)
        print(f"workdir: {workdir} outputs={[str(o) for o in outputs]}")
        script_path = Path(env["GITHUB_WORKSPACE"]) / request.bench_script_override
        if not script_path.is_file():
            raise LaunchError(f"bench script missing: {script_path}")
        print(f"bench script: {script_path} ({script_path.stat().st_size} bytes)")
    except LaunchError as error:
        print(f"FAIL: {error}")
        failures += 1
    print("DRY RUN " + ("FAILED" if failures else "OK"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
