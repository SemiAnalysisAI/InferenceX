import argparse
import copy
import re
import subprocess
import traceback
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from infx import yamlio
from infx.config import MASTER_CONFIGS, RUNNER_CONFIG, git_path_at_ref
from infx.core.scenario import (
    AGENTIC_CODING,
    FIXED_SEQ_LEN,
    SCENARIOS,
    VIDEO_GENERATION,
    is_agentic,
    is_video,
)

from .evals import EvalMode, drop_app_colliding_evals, row_identity, trim_conc
from .fingerprint import ROW_EXCLUDED, check_kv_offload_pools, recipe_fingerprint
from .generate import generate_config_matrix
from .revision import GENERATOR, Revision, generator_arguments, snapshot
from .rows import seq_len_itos, video_not_run
from .validation import (
    ChangelogEntry,
    ChangelogMatrixEntry,
    ChangelogMetadata,
    config_root,
    load_config_files,
    load_runner_file,
)

# An entry without scenario-type reruns these; video runs only for entries that name it.
DEFAULT_SCENARIO_TYPES = (FIXED_SEQ_LEN, AGENTIC_CODING)


def get_added_lines(base_ref: str, head_ref: str, filepath: str) -> str:
    """Return the lines ``filepath`` gained between two git refs, joined by newlines.

    Raise RuntimeError when git diff fails and ValueError when any non-blank line was deleted.
    """
    result = subprocess.run(
        [
            "git",
            "diff",
            f"{base_ref}:{git_path_at_ref(base_ref, filepath)}",
            f"{head_ref}:{git_path_at_ref(head_ref, filepath)}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git diff of {filepath} failed: {result.stderr.strip()}")

    added_lines = []
    in_hunk = False
    for line in result.stdout.split("\n"):
        if line.startswith("@@"):
            in_hunk = True
        elif not in_hunk:
            continue
        elif line.startswith("-"):
            deleted_content = line[1:]
            if deleted_content.strip():
                raise ValueError(
                    f"Deletions are not allowed in {filepath}. "
                    f"Only additions to the changelog are permitted. "
                    f"Found deleted line: {deleted_content}"
                )
        elif line.startswith("+"):
            added_lines.append(line[1:])

    return "\n".join(added_lines)


PULL_REQUEST_LINK = re.compile(
    r"https?://(?:www\.)?github\.com/([^/\s]+/[^/\s]+)/pull/([0-9]+)(?:[/?#]\S*)?", re.IGNORECASE
)


def entries_from_repository(entries: list, repository: str, pull_request: int | None) -> list:
    """Return the entries except those linking another repository's pull request.

    A link numbered ``pull_request``, the pull request the push merged, is kept whatever its owner.
    """

    def elsewhere(entry: object) -> bool:
        link = str(entry.get("pr-link", "")).strip() if isinstance(entry, dict) else ""
        match = PULL_REQUEST_LINK.fullmatch(link)
        return (
            match is not None
            and match.group(1).lower() != repository.lower()
            and int(match.group(2)) != pull_request
        )

    return [entry for entry in entries if not elsewhere(entry)]


def filter_eval_rows_by_prefill_ep(eval_rows: list[dict], min_prefill_ep: int | None) -> list[dict]:
    """Keep rows with no prefill block or a prefill EP of at least ``min_prefill_ep`` if set."""
    if min_prefill_ep is None:
        return eval_rows
    kept: list[dict] = []
    for row in eval_rows:
        prefill = row.get("prefill")
        if isinstance(prefill, dict):
            ep = prefill.get("ep", 1)
            try:
                if int(ep) < min_prefill_ep:
                    continue
            except (TypeError, ValueError):
                continue
        kept.append(row)
    return kept


def get_config_keys_from_master(config_keys: list[str], master_config: dict) -> list[str]:
    """Expand ``*`` wildcards against the master config and return the matching keys in order.

    Raise ValueError for a key or pattern that matches nothing.
    """
    resolved_keys = {}
    for key in config_keys:
        if "*" in key:
            pattern = re.compile(re.escape(key).replace(r"\*", ".*"))
            matched_keys = [k for k in master_config if pattern.fullmatch(k)]
            if not matched_keys:
                raise ValueError(
                    f"No config keys matched the wildcard pattern '{key}' in master configs."
                )
            for matched_key in matched_keys:
                resolved_keys.setdefault(matched_key, None)
        elif key not in master_config:
            raise ValueError(f"Config key '{key}' not found in master configs.")
        else:
            resolved_keys.setdefault(key, None)
    return list(resolved_keys)


def _offload_mode(entry: dict) -> str:
    """Return whether a matrix row offloads KV cache: ``"on"`` or ``"off"``."""
    return "off" if entry.get("kv-offloading") in (None, "", "none") else "on"


def _matrix_visual_series_key(entry: dict) -> tuple:
    """Return the fields that place a matrix row on one visual curve of the dashboard."""
    agentic = is_agentic(entry)
    prefill = entry.get("prefill") or {}
    decode = entry.get("decode") or {}
    return (
        entry.get("model"),
        entry.get("model-prefix"),
        entry.get("precision"),
        entry.get("framework"),
        entry.get("runner"),
        bool(entry.get("disagg", False)),
        "agentic_traces" if agentic else "single_turn",
        None if agentic else entry.get("isl"),
        None if agentic else entry.get("osl"),
        _offload_mode(entry),
        "" if agentic else entry.get("spec-decoding", "none"),
        prefill.get("hardware"),
        decode.get("hardware"),
    )


def _matrix_concurrencies(entry: dict) -> tuple[int, ...]:
    """Return a row's concurrencies as a tuple, or raise ValueError if they are not ints."""
    if is_video(entry):
        raise ValueError("video-generation requires a regular sweep; append-only is not supported")
    conc = entry.get("conc")
    if isinstance(conc, int):
        return (conc,)
    if isinstance(conc, list) and conc and all(isinstance(value, int) for value in conc):
        return tuple(conc)
    raise ValueError(f"append-only matrix entry has invalid concurrency value: {conc!r}")


def append_only_delta(base_entries: list[dict], head_entries: list[dict]) -> list[dict]:
    """Return the head rows trimmed to the concurrency points the base revision lacks.

    Raise ValueError when head removes base curves or points, adds nothing, or adds points to a
    curve without exactly one unchanged image. An agentic curve spans its offload modes, so
    points in an offload mode the base lacks must match the image of the curve's other mode.
    """
    base_groups: dict[tuple, set[int]] = defaultdict(set)
    head_groups: dict[tuple, set[int]] = defaultdict(set)
    for entry in base_entries:
        base_groups[row_identity(entry, ROW_EXCLUDED)].update(_matrix_concurrencies(entry))
    for entry in head_entries:
        head_groups[row_identity(entry, ROW_EXCLUDED)].update(_matrix_concurrencies(entry))

    if not base_groups:
        raise ValueError("append-only requires an existing curve in the base revision")

    removed_curves = base_groups.keys() - head_groups.keys()
    if removed_curves:
        raise ValueError("append-only may not remove or modify existing generated recipes")

    for key, base_concurrencies in base_groups.items():
        removed_points = base_concurrencies - head_groups[key]
        if removed_points:
            raise ValueError(
                f"append-only may not remove existing concurrency points: {sorted(removed_points)}"
            )

    delta: list[dict] = []
    emitted_concurrencies: dict[tuple, set[int]] = defaultdict(set)
    for entry in head_entries:
        key = row_identity(entry, ROW_EXCLUDED)
        added = head_groups[key] - base_groups.get(key, set())
        conc = entry.get("conc")
        if isinstance(conc, int):
            if conc in added and conc not in emitted_concurrencies[key]:
                delta.append(entry)
                emitted_concurrencies[key].add(conc)
            continue
        added_in_source_order = []
        for value in conc:
            if value in added and value not in emitted_concurrencies[key]:
                added_in_source_order.append(value)
                emitted_concurrencies[key].add(value)
        if added_in_source_order:
            delta_entry = copy.deepcopy(entry)
            delta_entry["conc"] = added_in_source_order
            delta.append(delta_entry)

    if not delta:
        raise ValueError("append-only did not add any generated points")

    base_images_by_series: dict[tuple, set[str | None]] = defaultdict(set)
    for entry in base_entries:
        base_images_by_series[_matrix_visual_series_key(entry)].add(entry.get("image"))
    for entry in delta:
        series_key = _matrix_visual_series_key(entry)
        base_images = base_images_by_series.get(series_key, set())
        if not base_images and is_agentic(entry):
            other_mode = _matrix_visual_series_key(
                {**entry, "kv-offloading": "none" if _offload_mode(entry) == "on" else "dram"}
            )
            base_images = base_images_by_series.get(other_mode, set())
        image = entry.get("image")
        if image is None or base_images != {image}:
            raise ValueError(
                "append-only additions must belong to an existing visual curve "
                "with one unchanged non-null image"
            )
    return delta


def validate_append_only_scope(
    base_master: dict,
    head_master: dict,
    selected_config_scenarios: dict[str, set[str]],
) -> None:
    """Raise ValueError if append-only edits touch unselected configs or scenarios."""
    selected_configs = selected_config_scenarios.keys()
    all_keys = base_master.keys() | head_master.keys()
    unrelated_changes = [
        key
        for key in all_keys
        if key not in selected_configs and base_master.get(key) != head_master.get(key)
    ]
    if unrelated_changes:
        raise ValueError(
            "append-only PR changed configs not selected by its changelog entry: "
            f"{sorted(unrelated_changes)}"
        )

    for config, allowed_scenarios in selected_config_scenarios.items():
        base_config = base_master[config]
        head_config = head_master[config]
        base_scenarios = base_config.get("scenarios", {})
        head_scenarios = head_config.get("scenarios", {})
        if base_scenarios.keys() != head_scenarios.keys():
            raise ValueError(f"append-only added or removed a scenario in config {config!r}")

        unselected_scenarios = base_scenarios.keys() - allowed_scenarios
        base_top_level = {key: value for key, value in base_config.items() if key != "scenarios"}
        head_top_level = {key: value for key, value in head_config.items() if key != "scenarios"}
        if unselected_scenarios and base_top_level != head_top_level:
            raise ValueError(
                "append-only changed config-wide fields that can affect scenarios "
                f"outside its changelog scope: {config!r}"
            )

        for scenario in base_scenarios:
            if (
                scenario in unselected_scenarios
                and base_scenarios[scenario] != head_scenarios[scenario]
            ):
                raise ValueError(
                    "append-only changed a scenario outside its changelog scope: "
                    f"{config!r} / {scenario!r}"
                )


def group_unseen_scenarios(
    config_keys: list[str],
    scenarios: tuple[str, ...],
    seen: dict[str, set[str]],
) -> dict[tuple[str, ...], list[str]]:
    """Group configs by the requested scenarios not yet in ``seen``, marking them as seen."""
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for config in config_keys:
        unseen = tuple(
            scenario
            for scenario in SCENARIOS
            if scenario in scenarios and scenario not in seen[config]
        )
        if unseen:
            seen[config].update(unseen)
            groups[unseen].append(config)
    return groups


class MatrixGenerationError(ValueError):
    def __init__(self, command: list[str], cause: Exception) -> None:
        """Wrap the generation error ``cause`` with the equivalent generator ``command``."""
        super().__init__(str(cause))
        self.command, self.cause = command, cause


def _check_modifiers(entries: list[ChangelogEntry], sweep_evals: bool) -> bool:
    """Raise ValueError for entries one sweep cannot combine; return whether it is append-only.

    ``sweep_evals`` is whether the sweep's own modifiers select evals.
    """
    if any(entry.retired for entry in entries) and sweep_evals:
        raise ValueError("retired entries cannot use all-evals or evals-only modifiers")
    if any(entry.no_evals for entry in entries) and sweep_evals:
        raise ValueError("no-evals entries cannot use all-evals or evals-only modifiers")
    append_only = any(entry.append_only for entry in entries)
    if append_only and not all(entry.append_only for entry in entries):
        raise ValueError("append-only entries cannot share a sweep with regular changelog entries")
    if append_only and sweep_evals:
        raise ValueError("append-only sweeps cannot use all-evals or evals-only modifiers")
    return append_only


def _entry_configs(entry: ChangelogEntry, master_config: dict) -> list[str]:
    """Return the config keys an entry selects.

    Wildcards may match video configs a non-video entry means to skip, but a video config the
    entry names must plan a job: raise ValueError otherwise.
    """
    configs = get_config_keys_from_master(entry.config_keys, master_config)
    selected = set(entry.scenario_type or DEFAULT_SCENARIO_TYPES)
    empty = [
        key
        for key in entry.config_keys
        if "*" not in key
        and "video-generation" in master_config[key]["scenarios"]
        and not selected & master_config[key]["scenarios"].keys()
    ]
    if empty:
        fix = "add video-generation to the entry's scenario-type"
        if set(empty) != set(configs):
            fix += " and keep fixed-seq-len and agentic-coding for its other configs"
        raise ValueError(
            f"{fix}; under {sorted(selected)} these video configs plan no jobs: {empty}"
        )
    return configs


def _placed(benchmarks: list[dict], evals: list[dict], root: Path) -> dict:
    """Return the plan's rows by node type and sweep job, each benchmark row fingerprinted.

    Raise ValueError for a fixed-sequence point with no sweep job in run-sweep.yml and for an
    agentic recipe that does not declare its KV offload pools.
    """
    plan: dict = {"single_node": {}, "multi_node": {}}
    for result in benchmarks:
        result["recipe-fingerprint"] = recipe_fingerprint(result, root)
        node_type = "multi_node" if result.get("prefill") is not None else "single_node"
        if is_agentic(result):
            scenario = "agentic"
            if result.get("srt-recipe"):
                check_kv_offload_pools(result, root)
        elif is_video(result):
            scenario = "video"
        else:
            scenario = seq_len_itos.get((result["isl"], result["osl"]))
            if scenario is None:
                raise ValueError(
                    f"{result['exp-name']}: fixed-sequence isl={result['isl']} "
                    f"osl={result['osl']} has no sweep job; supported: "
                    f"{', '.join(seq_len_itos.values())}"
                )
        plan[node_type].setdefault(scenario, []).append(result)
    for result in drop_app_colliding_evals(evals):
        if result.get("run-eval"):
            prefix = "multinode_" if result.get("prefill") is not None else ""
            suffix = "agentic_evals" if is_agentic(result) else "evals"
            plan.setdefault(prefix + suffix, []).append(result)
    return plan


def _head_generator(
    master_config: dict, config_files: list[str], runner_config: str, root: Path
) -> Callable[[list[str], EvalMode, tuple[str, ...] | None], list[dict]]:
    """Return a function that generates the working tree's rows for config keys.

    It reads the runner config on first use. A failure raises MatrixGenerationError with the
    generator command that reproduces it.
    """
    runner_data = None

    def generate(keys: list[str], mode: EvalMode, scenarios: tuple[str, ...] | None) -> list[dict]:
        """Generate the working tree's rows for ``keys``, or raise MatrixGenerationError."""
        nonlocal runner_data
        try:
            if runner_data is None:
                runner_data = load_runner_file(runner_config)
            return generate_config_matrix(
                keys,
                master_config,
                runner_data,
                scenario_types=scenarios,
                eval_mode=mode,
                root=root,
            )
        except Exception as error:
            flags = _generation_flags(mode, scenarios)
            arguments = generator_arguments(keys, flags, config_files, runner_config)
            command = ["python3", "-m", GENERATOR.module, *arguments]
            raise MatrixGenerationError(command, error) from error

    return generate


def _check_append_only_scope(
    resolved_entries: list[tuple[ChangelogEntry, list[str]]], base_master: dict, head_master: dict
) -> None:
    """Raise ValueError unless every selected config exists in the base and only it changed."""
    selected_config_scenarios: dict[str, set[str]] = defaultdict(set)
    for entry, configs in resolved_entries:
        for config in configs:
            selected_config_scenarios[config].update(entry.scenario_type or DEFAULT_SCENARIO_TYPES)
    missing_from_base = selected_config_scenarios.keys() - base_master.keys()
    if missing_from_base:
        raise ValueError(
            "append-only requires every selected config to exist in the base "
            f"revision; missing: {sorted(missing_from_base)}"
        )
    validate_append_only_scope(base_master, head_master, selected_config_scenarios)


def _entry_rows(
    resolved_entries: list[tuple[ChangelogEntry, list[str]]],
    generate: Callable[[list[str], EvalMode, tuple[str, ...] | None], list[dict]],
    base: Revision | None,
    *,
    all_evals: bool,
    evals_only: bool,
) -> tuple[list[dict], list[dict], list[str]]:
    """Return the benchmark rows, eval rows and video configs the entries select, in entry order.

    Each config's scenario runs throughput once and evals once per selection. An append-only
    entry keeps the points ``base`` lacks and runs no evals.
    """
    benchmark_rows: list[dict] = []
    eval_rows: list[dict] = []
    video_configs: list[str] = []
    benchmark_scenarios_seen = defaultdict(set)
    # Eval rows depend on the selection mode and EP floor, so only an equal selection is a repeat.
    eval_scenarios_seen: defaultdict[tuple[EvalMode, int | None], defaultdict[str, set[str]]]
    eval_scenarios_seen = defaultdict(lambda: defaultdict(set))
    for entry, all_configs in resolved_entries:
        entry_scenarios = tuple(entry.scenario_type or DEFAULT_SCENARIO_TYPES)
        if not (evals_only or entry.evals_only or entry.all_evals):
            benchmark_groups = group_unseen_scenarios(
                all_configs, entry_scenarios, benchmark_scenarios_seen
            )
            for scenarios, benchmark_configs in benchmark_groups.items():
                selection = scenarios if scenarios != DEFAULT_SCENARIO_TYPES else None
                head_results = generate(benchmark_configs, "none", selection)
                if entry.append_only:
                    if base is None:
                        raise AssertionError
                    try:
                        base_results = base.generate(
                            benchmark_configs, _generation_flags("none", selection)
                        )
                    except subprocess.CalledProcessError as error:
                        print(error.stderr)
                        raise
                    head_results = append_only_delta(base_results, head_results)
                benchmark_rows.extend(head_results)
                if VIDEO_GENERATION in scenarios:
                    video_configs.extend(benchmark_configs)
        if entry.append_only or entry.no_evals:
            continue
        mode: EvalMode = "all" if all_evals or entry.all_evals else "subset"
        seen = eval_scenarios_seen[mode, entry.eval_min_prefill_ep]
        for scenarios, eval_configs in group_unseen_scenarios(
            all_configs, entry_scenarios, seen
        ).items():
            rows = generate(eval_configs, mode, scenarios)
            eval_rows.extend(filter_eval_rows_by_prefill_ep(rows, entry.eval_min_prefill_ep))
    return benchmark_rows, eval_rows, video_configs


def build_plan(
    changelog_data: list[dict],
    *,
    base_ref: str,
    head_ref: str,
    config_files: list[str] | None = None,
    runner_config: str = RUNNER_CONFIG,
    trim: bool = False,
    all_evals: bool = False,
    evals_only: bool = False,
) -> ChangelogMatrixEntry:
    """Build the sweep matrix for changelog entries added between ``base_ref`` and ``head_ref``.

    Raise ValueError for invalid entry combinations, append-only violations, and fixed-sequence
    points with no sweep job in run-sweep.yml, and MatrixGenerationError when generation fails.
    """
    if not changelog_data:
        raise ValueError("No valid YAML entries found in the changelog additions.")

    with ExitStack() as stack:
        parsed_entries = [ChangelogEntry.model_validate(entry) for entry in changelog_data]
        has_append_only = _check_modifiers(parsed_entries, all_evals or evals_only)
        config_files = MASTER_CONFIGS if config_files is None else config_files
        master_config = load_config_files(config_files)
        root = config_root(config_files)
        resolved_entries = []
        base = None
        base_master = {}
        for entry in parsed_entries:
            if entry.retired:
                if base is None:
                    base = stack.enter_context(snapshot(base_ref))
                    base_master = load_config_files(base.master_configs, validate=False)
                retired_configs = get_config_keys_from_master(entry.config_keys, base_master)
                still_active = sorted(set(retired_configs) & master_config.keys())
                if still_active:
                    raise ValueError(f"retired configs still exist in head: {still_active}")
                continue
            resolved_entries.append((entry, _entry_configs(entry, master_config)))

        if has_append_only:
            base = stack.enter_context(snapshot(base_ref))
            base_master = load_config_files(base.master_configs, validate=False)
            _check_append_only_scope(resolved_entries, base_master, master_config)

        resolved_entries.sort(
            key=lambda item: (not item[0].all_evals, item[0].eval_min_prefill_ep or 0)
        )

        generate = _head_generator(master_config, config_files, runner_config, root)
        benchmark_rows, eval_rows, video_configs = _entry_rows(
            resolved_entries, generate, base, all_evals=all_evals, evals_only=evals_only
        )
        if trim:
            benchmark_rows = trim_conc(benchmark_rows)
        plan = _placed(benchmark_rows, eval_rows, root)
        plan["video_not_run"] = video_not_run(video_configs, master_config)
        plan["changelog_metadata"] = {
            "base_ref": base_ref,
            "head_ref": head_ref,
            "entries": changelog_data,
        }
        return ChangelogMatrixEntry.model_validate(plan)


def main() -> None:
    """Print the sweep matrix, as JSON, for the changelog lines added between two refs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ref", type=str, required=True)
    parser.add_argument("--head-ref", type=str, required=True)
    parser.add_argument("--changelog-file", type=str, required=True)
    parser.add_argument("--trim-conc", action="store_true")
    parser.add_argument(
        "--all-evals",
        action="store_true",
        help="Expand every changelog entry's eval selection without changing throughput.",
    )
    parser.add_argument(
        "--evals-only",
        action="store_true",
        help="Suppress throughput for every changelog entry without expanding eval selection.",
    )
    parser.add_argument(
        "--repository",
        help="Leave out entries whose pr-link is a pull request in another owner/name repository.",
    )
    parser.add_argument(
        "--pull-request",
        type=int,
        help="Number of the pull request the push merged; --repository keeps entries linking it.",
    )
    args = parser.parse_args()

    added_yaml = get_added_lines(args.base_ref, args.head_ref, args.changelog_file)

    if not added_yaml.strip():
        raise ValueError("No additions found in the changelog file.")

    changelog_data = yamlio.load(added_yaml, yamlio.UniqueKeySafeLoader)
    if args.repository and isinstance(changelog_data, list):
        changelog_data = entries_from_repository(changelog_data, args.repository, args.pull_request)
        if not changelog_data:
            metadata = ChangelogMetadata(base_ref=args.base_ref, head_ref=args.head_ref, entries=[])
            empty = ChangelogMatrixEntry(changelog_metadata=metadata)
            print(empty.model_dump_json(by_alias=True, exclude_none=True))
            return

    try:
        result = build_plan(
            changelog_data,
            base_ref=args.base_ref,
            head_ref=args.head_ref,
            trim=args.trim_conc,
            all_evals=args.all_evals,
            evals_only=args.evals_only,
        )
    except MatrixGenerationError as error:
        stderr = "".join(traceback.format_exception(error.cause))
        print(stderr)
        raise subprocess.CalledProcessError(1, error.command, stderr=stderr) from None
    print(result.model_dump_json(by_alias=True, exclude_none=True))


def _generation_flags(mode: EvalMode, scenarios: tuple[str, ...] | None) -> list[str]:
    """Return the generator flags that select ``mode`` evals and the given scenario types."""
    flags = ["--no-evals"] if mode == "none" else ["--evals-only"]
    if mode == "all":
        flags.append("--all-evals")
    if scenarios is not None:
        flags.extend(["--scenario-type", *scenarios])
    return flags


if __name__ == "__main__":
    main()
