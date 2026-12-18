"""Verify full-sweep coverage using the dispatched matrix and result validators."""

from __future__ import annotations

import json
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from infx.core.identity import row_concs
from infx.core.scenario import is_agentic
from infx.results import artifacts, eval_artifacts

from . import github
from .github import VerificationError
from .models import OwnedCandidate, family_keys, utc

if TYPE_CHECKING:
    from infx.matrix.revision import Revision


def benchmark_entries(matrix: dict) -> list[dict]:
    """Return every single-node and multi-node benchmark entry of ``matrix``."""
    return [
        entry
        for group in ("single_node", "multi_node")
        for rows in matrix.get(group, {}).values()
        for entry in rows
    ]


def benchmark_points(entries: list[dict]) -> set[tuple]:
    """Return the (recipe fingerprint, concurrency, image) point of each entry concurrency."""
    return {
        (entry["recipe-fingerprint"], int(conc), entry["image"])
        for entry in entries
        for conc in row_concs(entry)
    }


LEGACY_AGGREGATE = "results_bmk"


def is_fixed_artifact(name: str) -> bool:
    """Whether ``name`` is one benchmark job's fixed-sequence ``bmk_*`` result artifact."""
    return name.startswith("bmk_") and not name.startswith("bmk_agentic_") and name != "bmk_"


def fixed_point_files(directory: Path) -> list[Path]:
    """The per-job fixed-sequence result files under ``directory``.

    A run that has none falls back to its legacy ``results_bmk`` aggregate.
    """
    jobs = sorted(
        path
        for job in directory.glob("bmk_*")
        if job.is_dir() and is_fixed_artifact(job.name)
        for path in job.rglob("*.json")
    )
    return jobs or sorted((directory / LEGACY_AGGREGATE).glob("*.json"))


def latest_attempt_rows(rows: list[dict]) -> list[dict]:
    """``rows`` without any point a later ``run_attempt`` of the same point superseded.

    Per-job artifact names carry the attempt, so a rerun job leaves both uploads behind.
    Rows without an integer ``run_attempt`` are kept for the duplicate check to judge.
    """

    def point(row: dict) -> tuple:
        return (row.get("recipe_fingerprint"), artifacts.as_int(row.get("conc")), row.get("image"))

    latest: dict[tuple, int] = {}
    for row in rows:
        if type(row.get("run_attempt")) is int:
            latest[point(row)] = max(row["run_attempt"], latest.get(point(row), 0))
    return [
        row
        for row in rows
        if type(row.get("run_attempt")) is not int or row["run_attempt"] == latest[point(row)]
    ]


def result_rows(directory: Path) -> list[dict]:
    """The fixed-sequence point rows then the AgentX point rows of sweep artifacts."""
    fixed = latest_attempt_rows(
        [
            row
            for _, row in artifacts.json_rows(fixed_point_files(directory))
            if row.get("scenario_type") != "agentic-coding"
        ]
    )
    agentic = [row for _, row in artifacts.json_rows(artifacts.agentic_point_files(directory))]
    return fixed + agentic


def project_prefix(repository: str, head: str) -> str:
    """The end-to-end project directory at ``head``: ``inferencex-e2e/`` or the root."""
    tree = github.read(repository, f"git/trees/{head}")
    return "inferencex-e2e/" if "inferencex-e2e" in {item["path"] for item in tree["tree"]} else ""


def canonical_matrix(repository: str, head: str, family: str) -> dict:
    """Return the family's AgentX matrix generated from exact-head YAML by trusted local code.

    Candidate source is data only. A future generator-policy change can require manual
    inspection of an older run; it cannot silently waive points or required evals.
    """
    from infx import yamlio
    from infx.matrix.evals import mark_eval_entries
    from infx.matrix.fingerprint import recipe_fingerprint
    from infx.matrix.generate import generate_test_config_sweep
    from infx.matrix.validation import (
        srt_recipe_references,
        validate_master_config,
        validate_runner_config,
    )
    from infx.srt_slurm.workload import NATIVE_TELEMETRY_BLOCK, SHARED_BLOCKS, TELEMETRY_BLOCK

    OwnedCandidate(id="0" * 16 + "-" + "0" * 16, family=family, base=head)
    source, keys = family.split(":", 1)[0], family_keys(family)
    prefix = project_prefix(repository, head)
    master = yamlio.safe_load(github.file_at(repository, head, prefix + source))
    runners = yamlio.safe_load(github.file_at(repository, head, prefix + "configs/runners.yaml"))
    family_config = {key: master[key] for key in keys}
    with tempfile.TemporaryDirectory(prefix="klaud-recipes-") as temp:
        root = Path(temp)
        references = srt_recipe_references(family_config)
        paths = {reference.partition(":")[0] for key in keys for reference in references[key]}
        blocks = [
            block.as_posix()
            for block in (*SHARED_BLOCKS.values(), TELEMETRY_BLOCK, NATIVE_TELEMETRY_BLOCK)
        ]
        for path in [*paths, *blocks]:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(github.file_at(repository, head, prefix + path))
        entries = [
            entry
            for entry in generate_test_config_sweep(
                SimpleNamespace(config_keys=keys),
                validate_master_config(family_config, root),
                validate_runner_config(runners),
                root,
            )
            if is_agentic(entry)
        ]
        fingerprinted = [
            {**row, "recipe-fingerprint": recipe_fingerprint(row, root)} for row in entries
        ]
        evals = [
            dict(row, **{"eval-only": True})
            for row in mark_eval_entries(deepcopy(entries), root)
            if row.get("run-eval")
        ]
    return {"single_node": {"all": fingerprinted}, "evals": evals}


PRODUCER_UNAVAILABLE = "Baseline producer family cannot be regenerated"


class ProducerRegenerationError(VerificationError):
    """A producer revision's own tooling could not regenerate its family.

    The message is the fixed public reason; ``stderr`` holds the failing tool's output for
    the operator and never becomes public.
    """

    def __init__(self, stderr: str) -> None:
        """Store the tool's ``stderr`` and carry the fixed public reason as the message."""
        super().__init__(PRODUCER_UNAVAILABLE)
        self.stderr = stderr


def producer_matrix(repository: str, head: str, family: str) -> dict:
    """Regenerate a published producer's family with the producer revision's own tooling.

    This runs another revision's code, which inherits only ``INHERITED_ENV``: call it only
    where no credentials are held, as the ``regenerate-producers`` step does.
    """
    from infx.matrix.revision import snapshot

    OwnedCandidate(id="0" * 16 + "-" + "0" * 16, family=family, base=head)
    try:
        missing = subprocess.run(
            ["git", "cat-file", "-e", f"{head}^{{commit}}"], capture_output=True, check=False
        ).returncode
        if missing:
            subprocess.run(
                ["git", "fetch", "--quiet", "--no-tags", f"https://github.com/{repository}", head],
                capture_output=True,
                check=True,
                timeout=300,
            )
        with snapshot(head) as producer:
            rows = throughput_rows(producer, producer_keys(producer, family))
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError("the generator did not print a list of matrix rows")
            rows = [row for row in rows if is_agentic(row)]
            fingerprints = producer.fingerprints(rows)
    except subprocess.SubprocessError as error:
        stderr = getattr(error, "stderr", None) or b""
        text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        raise ProducerRegenerationError(text) from error
    except (OSError, ValueError) as error:
        raise ProducerRegenerationError(str(error)) from error
    return {
        "single_node": {
            "all": [
                {**row, "recipe-fingerprint": fingerprint}
                for row, fingerprint in zip(rows, fingerprints, strict=True)
            ]
        }
    }


def producer_keys(producer: Revision, family: str) -> list[str]:
    """Return the keys of ``family`` that the producer revision's master configs define.

    A curve key added after the producer ran has no rows from it. Raises ValueError if none.
    """
    import yaml

    from infx import yamlio

    present: set[str] = set()
    for path in map(Path, producer.master_configs):
        if path.is_file():
            try:
                master = yamlio.safe_load(path.read_text())
            except yaml.YAMLError as error:
                raise ValueError(f"{path.name} is not valid YAML") from error
            if isinstance(master, dict):
                present.update(master)
    keys = [key for key in family_keys(family) if key in present]
    if not keys:
        raise ValueError("the producer revision defines none of the family's config keys")
    return keys


def throughput_rows(producer: Revision, keys: list[str]) -> list[dict]:
    """Return the producer's throughput rows for config ``keys`` without eval-only rows.

    Producers too old for ``--no-evals`` have their eval rows stripped here instead.
    """
    try:
        return producer.generate(keys, ["--no-evals"])
    except subprocess.CalledProcessError as error:
        if "unrecognized arguments: --no-evals" not in (error.stderr or ""):
            raise
    rows = producer.generate(keys, [])
    if not isinstance(rows, list):
        return rows
    return [
        {**row, "run-eval": False} if isinstance(row, dict) and row.get("run-eval") else row
        for row in rows
        if not (isinstance(row, dict) and row.get("eval-only"))
    ]


def check_matrix(matrix: dict, canonical: dict, head: str, family: str) -> None:
    """Raise VerificationError unless ``matrix`` matches ``canonical`` for ``head`` and ``family``.

    Checks the selected curve, per-point settings, duplicate points, coverage and default evals.
    """
    from pydantic import TypeAdapter

    from infx.matrix.validation import (
        MultiNodeAgenticMatrixEntry,
        MultiNodeMatrixEntry,
        SingleNodeAgenticMatrixEntry,
        SingleNodeMatrixEntry,
    )

    schema = TypeAdapter(
        SingleNodeMatrixEntry
        | SingleNodeAgenticMatrixEntry
        | MultiNodeMatrixEntry
        | MultiNodeAgenticMatrixEntry
    )

    metadata = matrix["changelog_metadata"]
    if metadata["head_ref"] != head:
        raise VerificationError("Matrix was generated from a different head")
    entries = metadata["entries"]
    if (
        len(entries) != 1
        or entries[0].get("append-only")
        or set(entries[0]["config-keys"]) != set(family_keys(family))
    ):
        raise VerificationError("Final changelog must select exactly the candidate curve")
    expected = benchmark_points(benchmark_entries(canonical))
    generated = {
        point: schema.validate_python(entry).model_dump(by_alias=True, exclude_none=True)
        for entry in benchmark_entries(canonical)
        for point in benchmark_points([entry])
    }
    for entry in benchmark_entries(matrix):
        # Sweeps set up before scores left the workflows still carry "priority".
        measured = {
            key: value for key, value in entry.items() if key not in ("priority", "queue-token")
        }
        normalized = schema.validate_python(measured).model_dump(by_alias=True, exclude_none=True)
        if any(generated.get(point) != normalized for point in benchmark_points([entry])):
            raise VerificationError("Matrix settings do not match the canonical recipe")
    count = sum(len(row_concs(entry)) for entry in benchmark_entries(matrix))
    if count != len(benchmark_points(benchmark_entries(matrix))):
        raise VerificationError("Duplicate point in final matrix")
    if not expected or benchmark_points(benchmark_entries(matrix)) != expected:
        raise VerificationError("Final matrix omits or changes canonical benchmark points")
    if expected_evals(matrix) != expected_evals(canonical):
        raise VerificationError("Final matrix does not match canonical default evals")


def expected_evals(matrix: dict) -> set[tuple]:
    """Return the artifact identities of every default eval in ``matrix``."""
    return {key for key, _, _ in eval_identities(matrix)}


def eval_identities(matrix: dict) -> list[tuple[tuple, dict, Any]]:
    """Each default eval's artifact identity with its matrix entry and concurrency."""
    identities = []
    for bucket in (
        "evals",
        "agentic_evals",
        "multinode_evals",
        "multinode_agentic_evals",
    ):
        for entry in matrix.get(bucket, []):
            multi = entry.get("prefill") is not None
            row = {key.replace("-", "_"): value for key, value in entry.items()}
            row.update(
                is_multinode=multi,
                hw=entry["runner"],
                model_prefix=entry["model-prefix"],
                eval_suite=entry.get("eval-suite") or "gsm8k",
                isl=entry.get("isl", 0),
                osl=entry.get("osl", 0),
                dp_attention=entry.get("dp-attn", False),
            )
            for role in ("prefill", "decode") if multi else ():
                for key, value in entry[role].items():
                    name = {"dp-attn": "dp_attention", "num-worker": "num_workers"}.get(
                        key, key.replace("-", "_")
                    )
                    row[f"{role}_{name}"] = value
            concs = (
                entry["conc"]
                if multi and entry.get("eval-all-concs")
                else [entry["eval-conc"] if multi else entry["conc"]]
            )
            identities.extend(
                (eval_artifacts.eval_key({**row, "conc": conc}), entry, conc) for conc in concs
            )
    return identities


def check_coverage(
    directory: Path, manifest: dict, run: dict, family: str, canonical: dict
) -> None:
    """Raise VerificationError unless the artifacts in ``directory`` cover the sweep.

    ``manifest`` must match ``run``, and its matrix must match ``canonical`` for ``family``.
    """
    if (
        manifest["head"] != run["head_sha"]
        or manifest["run-id"] != run["id"]
        or manifest["run-attempt"] != run["run_attempt"]
        or manifest["full-sweep"] is not True
    ):
        raise VerificationError("Full-sweep provenance mismatch")
    matrix = manifest["matrix"]
    check_matrix(matrix, canonical, run["head_sha"], family)
    expected = benchmark_points(benchmark_entries(matrix))
    actual = [
        (row["recipe_fingerprint"], int(row["conc"]), row["image"])
        for row in result_rows(directory)
    ]
    errors = artifacts.duplicate_identity_errors("benchmark", actual)
    errors += artifacts.validate_identity_set("benchmark", expected, set(actual))
    eval_artifacts.dedupe_reran_evals(directory)
    eval_rows, eval_errors = eval_artifacts.inspect_eval_artifacts(directory)
    errors += eval_errors
    found_evals = {row[:-1] for row in eval_rows}
    errors += artifacts.validate_identity_set("eval", expected_evals(matrix), found_evals)
    if errors:
        raise VerificationError(
            "Full-sweep result coverage or consistency failed; "
            + coverage_summary("benchmark point", point_labels(canonical), set(actual))
            + "; "
            + coverage_summary("eval", eval_labels(canonical), found_evals)
        )


def point_labels(matrix: dict) -> dict[tuple, str]:
    """Each benchmark point identity of ``matrix`` with its experiment name and concurrency."""
    return {
        (entry["recipe-fingerprint"], int(conc), entry["image"]): f"{entry['exp-name']} c{conc}"
        for entry in benchmark_entries(matrix)
        for conc in row_concs(entry)
    }


def eval_labels(matrix: dict) -> dict[tuple, str]:
    """Each default eval identity of ``matrix`` with its experiment name, suite and concurrency."""
    return {
        key: f"{entry['exp-name']} {entry.get('eval-suite') or 'gsm8k'} c{conc}"
        for key, entry, conc in eval_identities(matrix)
    }


COVERAGE_LABELS = 5


def listed(labels: list[str]) -> str:
    """The first COVERAGE_LABELS ``labels`` separated by commas, with how many more there are."""
    more = len(labels) - COVERAGE_LABELS
    return ", ".join(labels[:COVERAGE_LABELS]) + (f" and {more} more" if more > 0 else "")


def coverage_summary(kind: str, labels: dict[tuple, str], found: set[tuple]) -> str:
    """Count the ``kind`` identities missing from or extra to ``labels``, naming a few missing.

    Names come only from the canonical matrix, so the text never repeats artifact content.
    """
    missing = sorted(label for key, label in labels.items() if key not in found)
    extra = len(found - labels.keys())
    named = f" ({listed(missing)})" if missing else ""
    return f"{len(missing)} {kind}(s) missing{named}, {extra} unexpected"


def select_artifacts(inventory: list[dict], run: dict, attempt: dict) -> list[dict]:
    """Return the newest ``inventory`` artifact of each wanted name in ``run``, never overlaid.

    Points from before ``attempt`` may be retained, but the manifest must be current and an
    older aggregate only stands if none of its producers reran. Per-job ``bmk_*`` results
    replace the legacy ``results_bmk`` aggregate whenever the run has any. Raises
    VerificationError.
    """
    selected: dict[str, dict] = {}
    per_job = any(is_fixed_artifact(artifact["name"]) for artifact in inventory)
    for artifact in inventory:
        name = artifact["name"]
        wanted = (
            name == "klaud-sweep-manifest"
            or (name == LEGACY_AGGREGATE and not per_job)
            or name.startswith("bmk_")
            or (name.startswith("eval_") and not name.startswith("eval_server_logs_"))
        )
        if not wanted:
            continue
        if "/" in name or "\\" in name or name in (".", ".."):
            raise VerificationError("Invalid artifact name")
        producer = artifact.get("workflow_run", {})
        if producer.get("id") != run["id"] or producer.get("head_sha") != run["head_sha"]:
            raise VerificationError("Artifact run or head mismatch")
        if utc(artifact["created_at"]) < utc(run["created_at"]) or utc(
            artifact["created_at"]
        ) > utc(run["updated_at"]):
            raise VerificationError("Artifact outside run lifetime")
        previous = selected.get(name)
        if previous is None or (utc(artifact["created_at"]), artifact["id"]) > (
            utc(previous["created_at"]),
            previous["id"],
        ):
            selected[name] = artifact
    for name, artifact in selected.items():
        if artifact["expired"]:
            raise VerificationError("Latest result artifact has expired")
        if utc(artifact["created_at"]) < utc(attempt["run_started_at"]):
            if name == "klaud-sweep-manifest":
                raise VerificationError("Manifest belongs to an earlier run attempt")
            if name in (LEGACY_AGGREGATE, "eval_results_all"):
                prefix = "bmk_" if name == LEGACY_AGGREGATE else "eval_"
                if any(
                    a["name"].startswith(prefix)
                    and a["name"] != name
                    and not a["name"].startswith("eval_server_logs_")
                    and utc(a["created_at"]) >= utc(attempt["run_started_at"])
                    for a in inventory
                ):
                    raise VerificationError("Stale aggregate after a point producer reran")
    if "klaud-sweep-manifest" not in selected:
        raise VerificationError("Missing final-sweep manifest")
    return list(selected.values())


def verify_sweep(repository: str, run: dict, family: str) -> tuple[dict, list[dict], list[dict]]:
    """Verify the passed final sweep ``run`` for ``family`` and return its data.

    Return the canonical matrix, benchmark rows and eval rows, or raise VerificationError.
    """
    if run["status"] != "completed" or run["conclusion"] != "success":
        raise VerificationError("Final sweep has not passed")
    attempt = github.read(repository, f"actions/runs/{run['id']}/attempts/{run['run_attempt']}")
    inventory = select_artifacts(github.artifacts(repository, run["id"]), run, attempt)
    canonical = canonical_matrix(repository, run["head_sha"], family)
    with tempfile.TemporaryDirectory(prefix="klaud-validation-") as temp:
        directory = Path(temp)
        for artifact in inventory:
            github.download_json(repository, artifact, directory / artifact["name"])
        manifest = json.loads((directory / "klaud-sweep-manifest/sweep_manifest.json").read_text())
        check_coverage(directory, manifest, run, family, canonical)
        rows = result_rows(directory)
        evals = [
            row for _, row in artifacts.json_rows((directory / "eval_results_all").glob("*.json"))
        ]
        return canonical, rows, evals
