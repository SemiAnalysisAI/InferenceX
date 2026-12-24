from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from . import media

PLAN_FIELDS = ("model_id", "model_revision", "generation", "fairness")
CASE_FIELDS = ("case_id", "prompt", "seed", "requires_motion", "requires_sound")
CELL_FACTS = {
    "aggregate.json": (
        "cluster",
        "framework",
        "runtime_revision",
        "image",
        "num_gpus",
        "precision",
    ),
    "spec.json": ("server",),
}
# The facts a pairing lets its two cells differ in; any other difference is refused.
PAIRINGS = {"repeat": {"run"}, "precision-twin": {"run", "precision"}}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checksums(root: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match or match[2] in sums:
            raise ValueError(f"{root.name}: malformed or duplicate checksum entry")
        sums[match[2]] = match[1]
    return sums


def _workload(descriptor: dict) -> str:
    """The plan hash a launch binds for the descriptor's spec and set."""
    from specs import video_spec  # needs PyYAML; srt-finalize builds the parser without it

    spec = video_spec.load_spec(Path(video_spec.__file__).parents[1] / descriptor["spec"])
    return video_spec.plan_sha256(video_spec.plan_for(spec, descriptor["set"]))


def _references(descriptor: dict, directory: Path) -> dict[str, tuple[dict, Path]]:
    references = {}
    for case in descriptor["cases"]:
        path = directory / case["asset"]
        if (
            not path.is_file()
            or path.stat().st_size != case["bytes"]
            or _digest(path) != case["sha256"]
        ):
            raise ValueError(f"reference asset {case['asset']} does not match the descriptor")
        references[case["case_id"]] = (case, path)
    return references


def _measured(
    root: Path, sums: dict[str, str], manifest: dict, run_id: str, artifact_id: int
) -> Iterator[tuple[dict, dict, dict]]:
    for cell in json.loads((root / "serving-smoke.json").read_bytes())["cells"]:
        cell_id = f"c{cell['concurrency']}"
        base = PurePosixPath("gpu", cell_id, "baseline")
        if not (root / base / "run.json").is_file():
            continue
        run = json.loads((root / base / "run.json").read_bytes())
        for record in run.get("records") or []:
            if record.get("phase") != "measurement":
                continue
            relative = PurePosixPath(record.get("artifact_path") or "")
            safe = relative.parts and not relative.is_absolute() and ".." not in relative.parts
            yield (
                run["plan"],
                record,
                {
                    "run_id": run_id,
                    "artifact_id": artifact_id,
                    "source_id": manifest["run_id"],
                    "manifest_sha256": sums["manifest.json"],
                    "cell_id": cell_id,
                    "slot_id": record.get("slot_id"),
                    "case_id": record.get("case_id"),
                    "prompt": record.get("prompt"),
                    "seed": record.get("seed"),
                    "media_path": (base / relative).as_posix() if safe else None,
                    "media_sha256": record.get("sha256"),
                },
            )


def _runner_sku(manifest: dict) -> str:
    """The SKU prefix of the sealed CI runner name, such as ``h100`` in ``h100-dgxc-new_00``."""
    runner = manifest["ci"]["runner_name"]
    if not isinstance(runner, str) or not runner:
        raise ValueError("manifest.json names no runner")
    return runner.split("-", 1)[0]


def _invalid(root: Path, sums: dict[str, str], record: dict, clip: dict) -> str | None:
    path = clip["media_path"]
    if (
        record.get("status") != "succeeded"
        or (record.get("media") or {}).get("valid") is not True
        or path is None
        or not (root / path).is_file()
    ):
        return "invalid_candidate"
    if not (clip["media_sha256"] == sums.get(path) == _digest(root / path)):
        return "checksum_mismatch"
    return None


def _recorded(plan: dict, clip: dict) -> dict:
    planned = [case for case in plan.get("cases") or [] if case.get("case_id") == clip["case_id"]]
    return {
        **(planned[0] if len(planned) == 1 else {}),
        **{field: clip[field] for field in ("case_id", "prompt", "seed")},
    }


def _unscored_reason(
    root: Path,
    sums: dict[str, str],
    plan: dict,
    record: dict,
    candidate: dict,
    descriptor: dict,
    references: dict[str, tuple[dict, Any]],
) -> tuple[str, list[str]] | None:
    invalid = _invalid(root, sums, record, candidate)
    if invalid is not None:
        return invalid, []
    if candidate["case_id"] not in references:
        return "no_reference", []
    reference = references[candidate["case_id"]][0]
    recorded = _recorded(plan, candidate)
    fields = [field for field in PLAN_FIELDS if plan.get(field) != descriptor[field]]
    fields += [field for field in CASE_FIELDS if recorded.get(field) != reference[field]]
    return ("settings_mismatch", fields) if fields else None


def _error(error: Exception) -> str:
    if isinstance(error, OSError) and error.filename:
        return f"{type(error).__name__}: {Path(error.filename).name}"
    return f"{type(error).__name__}: {error}"


def _open(artifact_id: int, path: Path, scratch: Path) -> tuple[Path, dict[str, str]]:
    root = path
    if path.is_file():
        root = scratch / str(artifact_id)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(root)
    return root, _checksums(root)


def _manifest(root: Path, sums: dict[str, str]) -> dict:
    if sums.get("manifest.json") != _digest(root / "manifest.json"):
        raise ValueError("manifest.json does not match SHA256SUMS")
    return json.loads((root / "manifest.json").read_bytes())


def _score_bundle(
    artifact_id: int,
    path: Path,
    scratch: Path,
    run_id: str,
    descriptor: dict,
    workload: str,
    references: dict[str, tuple[dict, Path]],
) -> tuple[list[dict], list[dict]]:
    from specs import video_spec

    root, sums = _open(artifact_id, path, scratch)
    manifest = _manifest(root, sums)
    # Settle ownership from the sealed workload before reading the rest, so another workload's
    # bundle, broken or not, is left to that workload's descriptor.
    if video_spec.plan_sha256(manifest.get("workload_plan")) != workload:
        return [], []
    covered = descriptor.get("hardware")
    if covered is not None and _runner_sku(manifest) not in covered:
        # References whose noise came from another GPU generation show a different scene.
        return [], []
    pairs, unscored = [], []
    for plan, record, candidate in _measured(root, sums, manifest, run_id, artifact_id):
        failure = _unscored_reason(root, sums, plan, record, candidate, descriptor, references)
        if failure is not None:
            reason, fields = failure
            unscored.append({"candidate": candidate, "reason": reason, "fields": fields})
            continue
        case, reference = references[candidate["case_id"]]
        pairs.append(
            {
                "candidate": candidate,
                "reference": {
                    "receipt_sha256": case["receipt_sha256"],
                    "case_id": case["case_id"],
                    "media_path": case["asset"],
                    "media_sha256": case["sha256"],
                },
                "comparison": media.compare_media(reference, root / candidate["media_path"]),
            }
        )
    return pairs, unscored


def score_quality(
    *,
    bundles: dict[int, Path],
    references: Path,
    descriptor: Path,
    run_id: str,
    source_revision: str,
    output: Path,
) -> dict[str, Any]:
    """Score every measured clip against its public reference; unscorable clips and bundles stay listed."""
    _check_request(source_revision, output)
    raw = descriptor.read_bytes()
    spec = json.loads(raw)
    known = _references(spec, references)
    workload = _workload(spec)
    pairs, unscored, unreadable = [], [], []
    with tempfile.TemporaryDirectory() as scratch:
        for artifact_id, path in sorted(bundles.items()):
            try:
                scored, skipped = _score_bundle(
                    artifact_id, path, Path(scratch), run_id, spec, workload, known
                )
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                zipfile.BadZipFile,
            ) as error:
                unreadable.append({"artifact_id": artifact_id, "error": _error(error)})
                continue
            pairs += scored
            unscored += skipped
    body = {
        "references": {
            "descriptor": descriptor.name,
            "descriptor_sha256": hashlib.sha256(raw).hexdigest(),
            "release": spec["release"],
        },
        "pairs": pairs,
        "unscored": unscored,
        "unreadable": unreadable,
    }
    _write(output, source_revision, body, {descriptor.name: raw})
    return {**_summary(output, pairs, unscored), "unreadable": len(unreadable)}


def _cells(root: Path, sums: dict[str, str], run_id: str, artifact_id: int) -> dict[str, dict]:
    cells: dict[str, dict] = {}
    for plan, record, clip in _measured(root, sums, _manifest(root, sums), run_id, artifact_id):
        if clip["cell_id"] not in cells:
            facts = {"run": clip["manifest_sha256"]}
            for name, fields in CELL_FACTS.items():
                path = f"gpu/{clip['cell_id']}/{name}"
                if sums.get(path) != _digest(root / path):
                    raise ValueError(f"artifact {artifact_id}: {path} does not match SHA256SUMS")
                document = json.loads((root / path).read_bytes())
                facts.update({field: document[field] for field in fields})
            cells[clip["cell_id"]] = {"facts": facts, "plan": plan, "clips": []}
        cells[clip["cell_id"]]["clips"].append((record, clip))
    return cells


def score_pairs(
    *,
    reference: tuple[int, Path],
    candidate: tuple[int, Path],
    run_ids: tuple[str, str],
    pairing: str,
    source_revision: str,
    output: Path,
) -> dict[str, Any]:
    """Score a bundle's measured clips against another bundle's clips of the same prompt and seed.

    The two cells may differ only in what the pairing names; otherwise every clip stays unscored.
    """
    _check_request(source_revision, output)
    pairs, unscored = [], []
    with tempfile.TemporaryDirectory() as scratch:
        try:
            base_root, base_sums = _open(*reference, Path(scratch))
            root, sums = _open(*candidate, Path(scratch))
            bases = _cells(base_root, base_sums, run_ids[0], reference[0])
            for cell_id, cell in _cells(root, sums, run_ids[1], candidate[0]).items():
                base = bases.get(cell_id)
                if base is None:
                    unscored += [
                        {"candidate": clip, "reason": "no_reference", "fields": []}
                        for _, clip in cell["clips"]
                    ]
                    continue
                differing = sorted(
                    fact for fact, value in cell["facts"].items() if base["facts"][fact] != value
                )
                descriptor = {field: base["plan"].get(field) for field in PLAN_FIELDS}
                references = {
                    clip["case_id"]: (_recorded(base["plan"], clip), clip)
                    for record, clip in base["clips"]
                    if _invalid(base_root, base_sums, record, clip) is None
                }
                for record, clip in cell["clips"]:
                    failure = (
                        ("pairing_mismatch", differing)
                        if set(differing) != PAIRINGS[pairing]
                        else _unscored_reason(
                            root, sums, cell["plan"], record, clip, descriptor, references
                        )
                    )
                    if failure is not None:
                        reason, fields = failure
                        unscored.append({"candidate": clip, "reason": reason, "fields": fields})
                        continue
                    twin = references[clip["case_id"]][1]
                    pairs.append(
                        {
                            "candidate": clip,
                            "reference": twin,
                            "comparison": media.compare_media(
                                base_root / twin["media_path"], root / clip["media_path"]
                            ),
                        }
                    )
        except (OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
            raise ValueError(f"unreadable bundle: {_error(error)}") from error
    _write(output, source_revision, {"pairing": pairing, "pairs": pairs, "unscored": unscored}, {})
    return {"pairing": pairing, **_summary(output, pairs, unscored)}


def _check_request(source_revision: str, output: Path) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", source_revision):
        raise ValueError("source revision must be a 40-character git commit")
    if output.exists():
        raise ValueError(f"output already exists: {output}")


def _write(output: Path, source_revision: str, body: dict, copies: dict[str, bytes]) -> None:
    attachment = {
        "schema_version": 1,
        "quality_status": "unjudged",
        "release_qualified": False,
        "scorer": {
            "name": "evaluator.media.compare_media",
            "method": "decoded-rgb24-all-frames",
            "source_revision": source_revision,
            "sha256": _digest(Path(media.__file__)),
        },
        **body,
    }
    quality = json.dumps(attachment, indent=2, sort_keys=True, allow_nan=False) + "\n"
    files = {**copies, "quality.json": quality.encode()}
    output.mkdir(parents=True)
    for name, content in files.items():
        (output / name).write_bytes(content)
    (output / "SHA256SUMS").write_text(
        "".join(f"{_digest(output / name)}  {name}\n" for name in sorted(files))
    )


def _summary(output: Path, pairs: list[dict], unscored: list[dict]) -> dict[str, Any]:
    return {
        "output": str(output),
        "pairs": len(pairs),
        "compatible": sum(pair["comparison"]["compatible"] for pair in pairs),
        "unscored": dict(sorted(Counter(item["reason"] for item in unscored).items())),
    }
