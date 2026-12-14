from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any

from specs.video_spec import canonical_json_bytes, load_spec, plan_for, plan_sha256

SPECS = Path(__file__).resolve().parent.parent / "specs"
MAX_FILE_BYTES = 64 * 1024 * 1024
BOUNDARY = "submit_to_downloaded_media"
MODE = "closed_loop"
ABSOLUTE_PATH = re.compile(r"^(?:/|[A-Za-z]:[\\/]|~/)")
EMBEDDED_PATH = re.compile(r"(?:^|[\s\"'=(:])(?:(?:/[\w.~-]+){2,}|[A-Za-z]:\\)")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
HOST_FLAG = re.compile(
    r"--?[\w-]*(?:host|addr|address|endpoint)[\w-]*(?:=|\s+)([^\s\"']+)", re.IGNORECASE
)
INTERNAL_SUFFIXES = (".local", ".internal", ".lan", ".corp", ".intranet", ".cluster")
URL_HOST = re.compile(r"[a-z][a-z0-9+.-]*://(\[[^\]]+\]|[^/\s:\"'?#]+)", re.IGNORECASE)


RULES = json.loads(
    (Path(__file__).resolve().parent.parent / "previews" / "manifest-rules.json").read_text()
)
KNOWN_WORKLOADS: dict[str, str] = RULES["known_workloads"]


def _apply_rule(value: Any, rule: dict[str, Any], where: str, siblings: dict, errors) -> None:
    """Check ``value`` against one node of manifest-rules.json, which the app importer shares."""
    name = where or "manifest"
    message = f"{name} {rule.get('description', 'is malformed')}"
    if "const" in rule:
        errors.need(
            value == rule["const"] and type(value) is type(rule["const"]),
            f"{name} must be {json.dumps(rule['const'])}",
        )
        return
    kind = rule.get("type")
    if kind == "object":
        if not errors.need(isinstance(value, dict), f"{name} must be an object"):
            return
        keys = rule["keys"]
        errors.need(set(value) == set(keys), f"{name} must have exactly the keys {sorted(keys)}")
        for key, child in keys.items():
            if key in value:
                _apply_rule(value[key], child, f"{where}.{key}" if where else key, value, errors)
    elif kind == "array":
        ok = isinstance(value, list) and len(value) >= rule.get("min_items", 0)
        if errors.need(ok, message):
            for index, item in enumerate(value):
                _apply_rule(item, rule["items"], f"{where}[{index}]", {}, errors)
    elif kind == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
        errors.need(ok and value >= rule.get("minimum", value), message)
    elif kind == "string":
        ok = isinstance(value, str)
        if ok and rule.get("nonempty"):
            ok = bool(value.strip())
        if ok and "pattern" in rule:
            ok = re.fullmatch(rule["pattern"], value) is not None
        if ok and "not_pattern" in rule:
            ok = re.search(rule["not_pattern"], value) is None
        if ok and "enum" in rule:
            ok = value in rule["enum"]
        if "template" in rule:
            expected = rule["template"].format(**siblings) if siblings else None
            errors.need(ok and value == expected, f"{name} must be {expected}")
            return
        errors.need(ok, message)


class _Errors(list):
    def need(self, condition: bool, message: str) -> bool:
        if not condition:
            self.append(message)
        return condition


def _reason(exc: Exception) -> str:
    """The error without the checker's own absolute paths, so a report can be pasted."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return str(exc)


def _read(path: Path) -> bytes:
    """Read a bounded regular file that is not a symlink."""
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{path.name} must be a regular file, not a link or device")
    if metadata.st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB")
    return path.read_bytes()


def _json(data: bytes, name: str) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {name}")
            result[key] = value
        return result

    def constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value {value!r} in {name}")

    def finite(text: str) -> float:
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON number {text!r} in {name}")
        return value

    value = json.loads(data, object_pairs_hook=unique, parse_constant=constant, parse_float=finite)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must hold a JSON object")
    return value


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _relative(value: Any, where: str, errors: _Errors) -> PurePosixPath | None:
    if not errors.need(_text(value), f"{where} must be a relative path"):
        return None
    path = PurePosixPath(value)
    ok = not path.is_absolute() and ".." not in path.parts and "\\" not in value
    return path if errors.need(ok, f"{where} must stay inside the bundle: {value!r}") else None


def released_workload(workload_id: str) -> str:
    """The plan hash of ``<spec file>/<release set>``, as the runner records it."""
    spec_name, _, set_id = workload_id.partition("/")
    path = SPECS / spec_name
    if PurePosixPath(spec_name).name != spec_name or path.suffix not in {".yaml", ".yml"}:
        raise ValueError(f"workload.id names no spec file: {workload_id!r}")
    if not path.is_file():
        raise ValueError(f"workload.id names no spec under video-generation/specs: {spec_name}")
    if not set_id.startswith("release-v"):
        raise ValueError(f"workload.id must name a released set (release-v<N>): {workload_id!r}")
    spec = load_spec(path)
    if set_id not in spec["sets"]:
        raise ValueError(f"{spec_name} has no set {set_id!r}")
    return plan_sha256(plan_for(spec, set_id))


def _loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _internal(host: str) -> bool:
    """An IP literal or a name that resolves only inside the submitter's network."""
    if _loopback(host):
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return "." not in host or host.lower().endswith(INTERNAL_SUFFIXES)


def _strings(value: Any, where: str):
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{where}.{key}" if where else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{where}[{index}]")


def _bare_addresses(text: str):
    """Non-loopback IP literals, and the host given to a host or address flag."""
    for candidate in IPV4.findall(text):
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if not (address.is_loopback or address.is_unspecified):
            yield candidate
    for value in HOST_FLAG.findall(text):
        if "://" in value:
            continue
        try:
            host = str(ipaddress.ip_address(value.strip("[]")))
        except ValueError:
            host = value.rsplit("]", 1)[0].strip("[") if value.startswith("[") else value
            host = host.split(":")[0].split("/")[0]
        if not host:
            continue
        if not (_loopback(host) or host in {"0.0.0.0", "::"} or IPV4.fullmatch(host)):
            yield host


def _private_fields(run: dict[str, Any], name: str) -> list[str]:
    """Values the importer drops and that must not reach a public repository as received."""
    found = []
    for where, text in _strings(run, ""):
        public_ok = where != "configuration.endpoint"
        hosts = sorted(
            {
                h
                for h in URL_HOST.findall(text)
                if _internal(h) or (not public_ok and not _loopback(h))
            }
        )
        if hosts:
            found.append(f"{name}: {where} names host {', '.join(map(repr, hosts))}")
        if ABSOLUTE_PATH.match(text) or EMBEDDED_PATH.search(text):
            found.append(f"{name}: {where} holds a local absolute path")
        addresses = sorted(set(_bare_addresses(text)) - set(hosts))
        if addresses:
            found.append(f"{name}: {where} names address {', '.join(map(repr, addresses))}")
    for index, record in enumerate(run.get("records") or []):
        if not isinstance(record, dict):
            continue
        if record.get("job_id"):
            found.append(f"{name}: records[{index}].job_id is a provider job ID")
        if record.get("error") is not None:
            found.append(f"{name}: records[{index}].error holds free-text engine output")
    return found


def _check_run(
    run: dict[str, Any],
    name: str,
    chips: int,
    manifest: dict[str, Any],
    frozen: str | None,
    errors: _Errors,
) -> None:
    configuration = run.get("configuration") if isinstance(run.get("configuration"), dict) else {}
    measurement = run.get("measurement") if isinstance(run.get("measurement"), dict) else {}
    serving = run.get("serving") if isinstance(run.get("serving"), dict) else {}
    plan = run.get("plan")
    errors.need(run.get("status") == "complete", f"{name}: status must be complete")
    errors.need(isinstance(plan, dict), f"{name}: plan must be an object")
    if isinstance(plan, dict):
        recorded = hashlib.sha256(canonical_json_bytes(plan)).hexdigest()
        errors.need(
            run.get("plan_sha256") == recorded == configuration.get("plan_sha256"),
            f"{name}: plan_sha256 does not match the recorded plan",
        )
        if frozen is not None:
            errors.need(
                recorded == frozen,
                f"{name}: plan is not the frozen workload {manifest['workload']['id']}",
            )
    errors.need(
        measurement.get("boundary") == BOUNDARY, f"{name}: measurement.boundary must be {BOUNDARY}"
    )
    errors.need(serving.get("mode") == MODE, f"{name}: serving.mode must be {MODE}")
    errors.need(measurement.get("concurrency") == 1, f"{name}: measurement.concurrency must be 1")
    precision = manifest.get("precision")
    label = configuration.get("hardware_label")
    errors.need(
        isinstance(label, str)
        and isinstance(precision, str)
        and re.fullmatch(rf".+ x{chips} / {re.escape(precision.upper())}", label) is not None,
        f"{name}: hardware_label {label!r} must end with ' x{chips} / {str(precision).upper()}'",
    )
    engine = manifest.get("engine") if isinstance(manifest.get("engine"), dict) else {}
    model = manifest.get("model") if isinstance(manifest.get("model"), dict) else {}
    errors.need(
        configuration.get("runtime_revision") == engine.get("revision"),
        f"{name}: configuration.runtime_revision differs from engine.revision",
    )
    errors.need(
        configuration.get("model_id") == model.get("id")
        and configuration.get("model_revision") == model.get("revision"),
        f"{name}: configuration model differs from manifest model",
    )
    records = run.get("records") if isinstance(run.get("records"), list) else []
    measured = [r for r in records if isinstance(r, dict) and r.get("phase") == "measurement"]
    valid = [
        r
        for r in measured
        if r.get("status") == "succeeded"
        and r.get("outcome") == "completed"
        and r.get("error") is None
        and isinstance(r.get("media"), dict)
        and r["media"].get("valid") is True
        and isinstance(r.get("latency_seconds"), (int, float))
        and _positive((r["media"].get("video") or {}).get("duration_seconds"))
    ]
    summary = run.get("summary") if isinstance(run.get("summary"), dict) else {}
    scheduled = (
        len(plan.get("cases") or []) * plan.get("repetitions", 0) if isinstance(plan, dict) else 0
    )
    errors.need(
        scheduled > 0 and summary.get("scheduled") == scheduled == len(measured),
        f"{name}: expected {scheduled} measured records, found {len(measured)}",
    )
    errors.need(
        summary.get("valid") == len(valid) == scheduled,
        f"{name}: {len(valid)} of {scheduled} measured clips are valid; every one must have"
        " succeeded, completed without error, be timed and carry media.video.duration_seconds",
    )


def _check_command(
    root: Path, entry: dict[str, Any], chips: int, where: str, listed: set, errors: _Errors
) -> list[str]:
    """Hash the engine launch command that served this chip count and scan it for private values."""
    path = _relative(entry.get("server_command"), f"{where}.server_command", errors)
    if path is None or path != PurePosixPath(f"{chips}/server_command.txt"):
        return []
    errors.need(path not in listed, f"{where}.server_command {path} is listed twice")
    listed.add(path)
    try:
        raw = _read(root / path)
    except (OSError, ValueError) as exc:
        errors.append(f"{path}: {_reason(exc)}")
        return []
    digest = hashlib.sha256(raw).hexdigest()
    errors.need(
        entry.get("server_command_sha256") == digest,
        f"{where}.server_command_sha256 must be {digest}",
    )
    try:
        command = raw.decode("utf-8")
    except UnicodeDecodeError:
        errors.append(f"{path}: must be UTF-8 text")
        return []
    errors.need(bool(command.strip()), f"{path}: must hold the full engine launch command")
    limit = RULES["server_command_max_bytes"]
    errors.need(len(raw) <= limit, f"{path}: exceeds {limit // 1024} KiB")
    return _private_fields({"server_command": command}, str(path))


def check_preview(directory: str | Path) -> dict[str, Any]:
    """Return ``{"status", "id", "errors", "private_fields", "runs"}`` for one bundle."""
    root = Path(directory)
    errors = _Errors()
    private: list[str] = []
    runs_out: list[dict[str, Any]] = []
    result = {"status": "invalid", "id": None, "errors": errors, "private_fields": private}
    try:
        manifest = _json(_read(root / "manifest.json"), "manifest.json")
    except (OSError, ValueError) as exc:
        errors.append(f"manifest.json: {_reason(exc)}")
        return result
    _apply_rule(manifest, RULES["manifest"], "", {}, errors)
    bundle_id = manifest.get("id")
    result["id"] = bundle_id
    errors.need(bundle_id == root.resolve().name, f"id {bundle_id!r} must equal the directory name")
    workload = manifest.get("workload") if isinstance(manifest.get("workload"), dict) else {}
    frozen = KNOWN_WORKLOADS.get(workload.get("id"))
    if frozen is not None:
        errors.need(
            workload.get("frozen_spec_sha256") == frozen,
            f"workload.frozen_spec_sha256 must be {frozen}, the plan hash of {workload['id']}",
        )

    listed = {PurePosixPath("manifest.json")}
    runs = manifest.get("runs")
    if isinstance(runs, list):
        seen: set[int] = set()
        for index, entry in enumerate(runs):
            where = f"runs[{index}]"
            entry = entry if isinstance(entry, dict) else {}
            chips = entry.get("chip_count")
            if not (isinstance(chips, int) and not isinstance(chips, bool) and chips >= 1):
                continue
            errors.need(chips not in seen, f"{where}.chip_count {chips} repeats")
            seen.add(chips)
            path = _relative(entry.get("run_json"), f"{where}.run_json", errors)
            if path is None or path != PurePosixPath(f"{chips}/run.json"):
                continue
            listed.add(path)
            private.extend(_check_command(root, entry, chips, where, listed, errors))
            try:
                raw = _read(root / path)
                run = _json(raw, str(path))
            except (OSError, ValueError) as exc:
                errors.append(f"{path}: {_reason(exc)}")
                continue
            digest = hashlib.sha256(raw).hexdigest()
            errors.need(
                entry.get("run_json_sha256") == digest, f"{where}.run_json_sha256 must be {digest}"
            )
            try:
                _check_run(run, str(path), chips, manifest, frozen, errors)
                private.extend(_private_fields(run, str(path)))
            except (TypeError, AttributeError, KeyError) as exc:
                errors.append(f"{path}: a field has the wrong type ({type(exc).__name__}: {exc})")
                continue
            summary = run.get("summary") if isinstance(run.get("summary"), dict) else {}
            runs_out.append(
                {
                    "chip_count": chips,
                    "run_json_sha256": digest,
                    "valid": summary.get("valid"),
                    "latency_median_seconds": summary.get("latency_median_seconds"),
                }
            )
    evidence = manifest.get("evidence")
    if isinstance(evidence, list):
        for index, entry in enumerate(evidence):
            where = f"evidence[{index}]"
            entry = entry if isinstance(entry, dict) else {}
            path = _relative(entry.get("path"), f"{where}.path", errors)
            if path is None:
                continue
            errors.need(path not in listed, f"{where}.path {path} is listed twice")
            listed.add(path)
            try:
                digest = hashlib.sha256(_read(root / path)).hexdigest()
            except (OSError, ValueError) as exc:
                errors.append(f"{path}: {_reason(exc)}")
                continue
            errors.need(entry.get("sha256") == digest, f"{where}.sha256 must be {digest}")
    for file in sorted(root.rglob("*")):
        if file.is_file() or file.is_symlink():
            relative = PurePosixPath(file.relative_to(root).as_posix())
            errors.need(relative in listed, f"{relative} is not listed in the manifest")
    result["runs"] = sorted(runs_out, key=lambda run: run["chip_count"])
    result["status"] = "valid" if not errors else "invalid"
    return result
