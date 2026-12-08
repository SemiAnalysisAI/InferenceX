import argparse
import fnmatch
import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from pathlib import Path

# Other packages import these from the generator.
from .evals import (
    EvalMode,
    freeze_config_value,
    mark_eval_entries as mark_eval_entries,
    row_concs,
    select_matrix_evals,
)
from .rows import (
    SCENARIO_TYPES,
    _hardware_family as _hardware_family,
    agentic_rows,
    check_fabric_references,
    fixed_sequence_rows,
    multinode_agentic_exp_name as multinode_agentic_exp_name,
    seq_len_stoi,
    video_rows,
)
from .validation import config_root, load_config_files, load_runner_file


@dataclass(frozen=True)
class FullSweepOptions:
    model_prefix: list[str] | None = None
    precision: list[str] | None = None
    framework: list[str] | None = None
    runner_type: list[str] | None = None
    seq_lens: list[str] | None = None
    scenario_types: list[str] | None = None
    runner_node_filter: str | None = None
    single_node: bool = True
    multi_node: bool = True
    step_size: int = 2
    min_conc: int | None = None
    max_conc: int | None = None
    max_tp: int | None = None
    max_ep: int | None = None


def _concurrency_range(start: int, end: int, step: int) -> list[int]:
    """Return ``start``, ``start * step``, and so on, capped so the last value is ``end``."""
    values = []
    while start <= end:
        values.append(start)
        if start == end:
            break
        start = min(start * step, end)
    return values


def _agentic_concurrencies(
    benchmark: dict, conc_filter: list[int] | None, full_sweep: FullSweepOptions | None
) -> list[int]:
    """Return an agentic benchmark's concurrencies after the sweep and ``--conc`` filters."""
    options = full_sweep or FullSweepOptions()
    conc_values = benchmark.get("conc-list") or _concurrency_range(
        benchmark["conc-start"], benchmark["conc-end"], options.step_size
    )
    if options.min_conc is not None:
        conc_values = [c for c in conc_values if c >= options.min_conc]
    if options.max_conc is not None:
        conc_values = [c for c in conc_values if c <= options.max_conc]
    if conc_filter:
        conc_values = [c for c in conc_values if c in conc_filter]
    return conc_values


def generate_full_sweep(
    args: argparse.Namespace,
    all_config_data: dict,
    runner_data: dict,
    root: Path | None = None,
) -> list[dict]:
    """Return the full-sweep rows selected by the parsed command-line ``args``."""
    options = FullSweepOptions(
        **{
            field.name: getattr(args, field.name)
            for field in fields(FullSweepOptions)
            if field.name != "scenario_types"
        },
        scenario_types=getattr(args, "scenario_type", None),
    )
    return expand_full_sweep(all_config_data, runner_data, options=options, root=root)


def expand_full_sweep(
    master_config: dict,
    runner_data: dict,
    *,
    options: FullSweepOptions = FullSweepOptions(),
    root: Path | None = None,
) -> list[dict]:
    """Return rows for every master config that passes the full-sweep filters in ``options``.

    Raise ValueError for invalid options or filters that match no config.
    """
    if options.step_size <= 1:
        raise ValueError("step_size must be greater than 1")
    if (
        options.min_conc is not None
        and options.max_conc is not None
        and options.min_conc > options.max_conc
    ):
        raise ValueError("min_conc must be less than or equal to max_conc")
    if options.runner_type:
        valid_runner_types = set(runner_data["labels"])
        invalid_runners = set(options.runner_type) - valid_runner_types
        if invalid_runners:
            raise ValueError(
                f"Invalid runner type(s): {invalid_runners}. "
                f"Valid runner types are: {', '.join(sorted(valid_runner_types))}"
            )
    precisions = {config["precision"] for config in master_config.values()}
    frameworks = {config["framework"] for config in master_config.values()}
    for label, requested, exists in (
        (
            "model prefix",
            options.model_prefix,
            lambda p: any(k.startswith(f"{p}-") for k in master_config),
        ),
        ("precision", options.precision, precisions.__contains__),
        ("framework", options.framework, frameworks.__contains__),
    ):
        if missing := [value for value in requested or () if not exists(value)]:
            raise ValueError(f"No config has {label}: {', '.join(missing)}")

    seq_filter = {seq_len_stoi[sl] for sl in options.seq_lens} if options.seq_lens else None
    configs = (
        config
        for key, config in master_config.items()
        if (not options.model_prefix or any(key.startswith(f"{p}-") for p in options.model_prefix))
        and (not options.precision or config["precision"] in options.precision)
        and (not options.framework or config["framework"] in options.framework)
        and (not options.runner_type or config["runner"] in options.runner_type)
    )
    return _expand_configs(
        configs,
        runner_data,
        seq_filter=seq_filter,
        scenario_types=options.scenario_types,
        runner_node_filter=options.runner_node_filter,
        full_sweep=options,
        root=root,
    )


def _fixed_sequence_concurrencies(
    benchmark: dict,
    *,
    multinode: bool,
    full_sweep: FullSweepOptions | None,
    concurrencies: list[int] | None,
) -> list[int] | None:
    """Return a fixed-sequence benchmark's concurrencies after the sweep or ``--conc`` filters.

    Return None when the filters leave nothing to run.
    """
    if full_sweep is None:
        values = (
            benchmark["conc-list"]
            if "conc-list" in benchmark
            else _concurrency_range(benchmark["conc-start"], benchmark["conc-end"], 2)
        )
        return ([c for c in values if c in concurrencies] or None) if concurrencies else values

    minimum, maximum = full_sweep.min_conc, full_sweep.max_conc
    values = benchmark.get("conc-list")
    if not values:
        start, end = benchmark["conc-start"], benchmark["conc-end"]
        if not multinode:
            if minimum is not None:
                if minimum <= 0 or end < minimum:
                    return None
                start = max(start, minimum)
            if maximum is not None:
                if maximum <= 0:
                    return None
                start, end = min(start, maximum), min(end, maximum)
            return _concurrency_range(start, end, full_sweep.step_size)
        values = _concurrency_range(start, end, full_sweep.step_size)

    if minimum is not None:
        if minimum <= 0:
            return None
        values = [c for c in values if c >= minimum]
        if not values:
            return None
    if maximum is not None:
        if maximum <= 0:
            return None
        values = [c for c in values if c <= maximum] or [maximum]
    return values


def _capped_benchmarks(benchmarks: list[dict], options: FullSweepOptions) -> Iterator[dict]:
    """Yield single-node benchmarks within the sweep's TP limit, EP capped, each shape once."""
    emitted = set()
    for benchmark in benchmarks:
        tp, ep = benchmark["tp"], benchmark.get("ep")
        if options.max_tp is not None and (options.max_tp <= 0 or tp > options.max_tp):
            continue
        if options.max_ep is not None:
            if options.max_ep <= 0:
                continue
            if ep is not None:
                ep = min(ep, options.max_ep)
        capped = {**benchmark, "ep": ep}
        identity = freeze_config_value(capped)
        if identity not in emitted:
            emitted.add(identity)
            yield capped


def _runner_values_for_filter(
    runner: str,
    runner_data: dict,
    runner_node_filter: str | None,
    *,
    include_label: bool = True,
) -> list[str]:
    """Return the runner label, or its nodes and itself, that match ``runner_node_filter``."""
    if not runner_node_filter:
        return [runner]
    candidates = runner_data["labels"].get(runner, [])
    if not include_label:
        return [node for node in candidates if runner_node_filter in node]
    if runner_node_filter in runner:
        candidates = [runner, *candidates]
    return list(dict.fromkeys(node for node in candidates if runner_node_filter in node))


def generate_test_config_sweep(
    args: argparse.Namespace,
    all_config_data: dict,
    runner_data: dict | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Return the rows of the config keys named on the ``test-config`` command line."""
    return _expand_selected_configs(
        args.config_keys,
        all_config_data,
        runner_data,
        runner_node_filter=getattr(args, "runner_node_filter", None),
        seq_lens=getattr(args, "seq_lens", None),
        scenario_types=getattr(args, "scenario_type", None),
        concurrencies=getattr(args, "conc", None),
        root=root,
    )


def _expand_selected_configs(
    config_keys: list[str],
    all_config_data: dict,
    runner_data: dict | None,
    *,
    runner_node_filter: str | None = None,
    seq_lens: list[str] | None = None,
    scenario_types: tuple[str, ...] | list[str] | None = None,
    concurrencies: list[int] | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Return rows for the selected config keys, with the given filters applied.

    Raise ValueError when a requested concurrency is generated by no row.
    """
    resolved_keys = expand_config_keys(config_keys, all_config_data.keys())
    rows = _expand_configs(
        (all_config_data[key] for key in resolved_keys),
        runner_data or {},
        runner_node_filter=runner_node_filter,
        seq_filter={seq_len_stoi[sl] for sl in seq_lens} if seq_lens else None,
        scenario_types=scenario_types,
        concurrencies=concurrencies,
        root=root,
    )
    if concurrencies:
        generated = {conc for row in rows for conc in row_concs(row)}
        if missing := [conc for conc in concurrencies if conc not in generated]:
            raise ValueError(
                "--conc value(s) not generated by the selected configs: "
                + ", ".join(map(str, missing))
            )
    return rows


def _scenarios(config: dict, name: str, scenario_types: Iterable[str] | None) -> list[dict]:
    """Return the config's scenarios of type ``name``, or none when the selection leaves it out."""
    if scenario_types and name not in scenario_types:
        return []
    return config["scenarios"].get(name, [])


def _expand_configs(
    configs: Iterable[dict],
    runner_data: dict,
    *,
    runner_node_filter: str | None = None,
    seq_filter: set[tuple[int, int]] | None = None,
    scenario_types: tuple[str, ...] | list[str] | None = None,
    concurrencies: list[int] | None = None,
    full_sweep: FullSweepOptions | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Return the rows of each config's selected scenarios that pass the filters.

    Video runs only when ``scenario_types`` names it. With ``root``, raise ValueError when a
    selected recipe references an unknown fabric field.
    """
    rows = []
    for config in configs:
        multinode = bool(config.get("multinode", False))
        if full_sweep is not None:
            # A full sweep reads the scenarios even of a config its runner filter leaves out.
            fixed = _scenarios(config, "fixed-seq-len", scenario_types)
        runners = _runner_values_for_filter(
            config["runner"], runner_data, runner_node_filter, include_label=full_sweep is None
        )
        if not runners:
            continue
        if full_sweep is None:
            fixed = _scenarios(config, "fixed-seq-len", scenario_types)
        node_allowed = full_sweep is None or (
            full_sweep.multi_node if multinode else full_sweep.single_node
        )
        for sequence in fixed:
            if seq_filter and (sequence["isl"], sequence["osl"]) not in seq_filter:
                continue
            benchmarks = sequence["search-space"]
            if node_allowed and full_sweep is not None and not multinode:
                benchmarks = _capped_benchmarks(benchmarks, full_sweep)
            for benchmark in benchmarks:
                # A config of the other node type still walks its fixed-seq-len search space.
                if not node_allowed:
                    continue
                values = _fixed_sequence_concurrencies(
                    benchmark,
                    multinode=multinode,
                    full_sweep=full_sweep,
                    concurrencies=concurrencies,
                )
                if values is not None:
                    rows += fixed_sequence_rows(
                        config, sequence, benchmark, values, runners, runner_data, root
                    )
        agentic = _scenarios(config, "agentic-coding", scenario_types)
        if not node_allowed:
            continue
        for scenario in agentic:
            for benchmark in scenario["search-space"]:
                values = _agentic_concurrencies(benchmark, concurrencies, full_sweep)
                rows += agentic_rows(config, benchmark, values, runners, runner_data, root)
        # Video is opt-in: a selection that names no scenario type keeps the LLM scenarios.
        if scenario_types and "video-generation" in scenario_types:
            for scenario in config["scenarios"].get("video-generation", []):
                for benchmark in scenario["search-space"]:
                    values = [
                        conc
                        for conc in benchmark["conc-list"]
                        if concurrencies is None or conc in concurrencies
                    ]
                    rows += video_rows(config, scenario, benchmark, values, runners)
    if root is not None:
        selected = {
            (row[field], row["runner"])
            for row in rows
            for field in ("srt-recipe", "eval-srt-recipe")
            if row.get(field)
        }
        for srt_recipe, label in sorted(selected):
            check_fabric_references(root, srt_recipe, label, runner_data)
    return rows


def expand_config_keys(config_keys: Iterable[str], available_keys: Iterable[str]) -> list[str]:
    """Return the config keys, with glob patterns expanded, in order and without duplicates.

    Raise ValueError for a key or pattern that matches nothing.
    """
    available = list(available_keys)
    seen = {}
    for key in config_keys:
        if ("*" in key or "?" in key) and key not in available:
            matches = fnmatch.filter(available, key)
            if not matches:
                raise ValueError(
                    f"Pattern '{key}' matched no config keys.\n"
                    f"Available keys: {', '.join(sorted(available))}"
                )
            for m in matches:
                seen.setdefault(m, None)
        else:
            if key not in available:
                raise ValueError(
                    f"Config key(s) not found: {key}.\n"
                    f"Available keys: {', '.join(sorted(available))}"
                )
            seen.setdefault(key, None)
    return list(seen)


def filter_exp_names(entries: list[dict], exp_names: list[str]) -> list[dict]:
    """Return the rows named in ``exp_names``, raising ValueError unless each matches one row."""
    requested = set(exp_names)
    if len(requested) != len(exp_names):
        raise ValueError("--exp-names contains duplicate values")
    matches: dict[str, int] = dict.fromkeys(exp_names, 0)
    for entry in entries:
        exp_name = entry.get("exp-name")
        if exp_name in matches:
            matches[exp_name] += 1
    missing = sorted(name for name, count in matches.items() if count == 0)
    ambiguous = sorted(name for name, count in matches.items() if count > 1)
    if missing:
        raise ValueError("Experiment name(s) not found: " + ", ".join(missing))
    if ambiguous:
        raise ValueError("Experiment name(s) matched multiple rows: " + ", ".join(ambiguous))
    return [entry for entry in entries if entry.get("exp-name") in requested]


def apply_node_type_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Enable both node types in ``args`` when neither is set, and return ``args``."""
    if (
        hasattr(args, "single_node")
        and hasattr(args, "multi_node")
        and not args.single_node
        and not args.multi_node
    ):
        args.single_node = True
        args.multi_node = True
    return args


def generate_config_matrix(
    config_keys: list[str],
    master_config: dict,
    runner_data: dict,
    *,
    scenario_types: tuple[str, ...] | list[str] | None = None,
    eval_mode: EvalMode = "default",
    root: Path | None = None,
) -> list[dict]:
    """Return the JSON-ready rows of the config keys with ``eval_mode`` eval selection applied."""
    rows = _expand_selected_configs(
        config_keys, master_config, runner_data, scenario_types=scenario_types, root=root
    )
    rows = select_matrix_evals(rows, mode=eval_mode, root=root)
    return json.loads(json.dumps(rows))


def with_fingerprints(rows: list[dict], root: Path) -> list[dict]:
    """``rows`` with the ``recipe-fingerprint`` changelog plans give the same throughput rows.

    Eval selection copies it to the rows it derives. A row whose recipe cannot be bound gets
    none and a warning, and its job fails when it binds the recipe. The fingerprint module is
    imported here because it imports this module through srt_slurm.
    """
    from infx.matrix.fingerprint import recipe_fingerprint

    fingerprinted = []
    for row in rows:
        try:
            fingerprint = recipe_fingerprint(row, root)
        except ValueError as error:
            if row.get("scenario-type") == "video-generation":
                raise
            print(f"WARNING: no recipe fingerprint: {error}", file=sys.stderr)
            fingerprinted.append(row)
        else:
            fingerprinted.append({**row, "recipe-fingerprint": fingerprint})
    return fingerprinted


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser of the ``full-sweep`` and ``test-config`` commands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config-files",
        nargs="+",
        required=True,
        help="One or more configuration files (YAML format)",
    )
    common.add_argument(
        "--runner-config",
        default="configs/runners.yaml",
        help="Configuration file holding runner information (YAML format, defaults to configs/runners.yaml)",
    )
    eval_group = common.add_mutually_exclusive_group()
    eval_group.add_argument(
        "--no-evals",
        action="store_true",
        help="When specified, skip evals (throughput benchmarks only).",
    )
    eval_group.add_argument(
        "--evals-only",
        action="store_true",
        help="When specified, run ONLY the eval subset (excludes non-eval configs).",
    )
    common.add_argument(
        "--all-evals",
        action="store_true",
        help=(
            "Expand eval selection to every eligible 8k1k fixed-sequence and agentic config "
            "and emit only those eval-only jobs, with or without --evals-only."
        ),
    )
    common.add_argument(
        "--smoke",
        action="store_true",
        help="Minimum-concurrency throughput plus canonical representative evals.",
    )
    common.add_argument(
        "--trim-conc",
        action="store_true",
        help=(
            "Trim each generated deployment shape to its minimum concurrency "
            "after applying eval selection."
        ),
    )
    common.add_argument(
        "--runner-node-filter",
        help='Filter runner nodes by substring match (e.g., "amd" to only include nodes containing that string). Expands each config to individual matching nodes.',
    )
    common.add_argument(
        "--scenario-type",
        nargs="+",
        choices=list(SCENARIO_TYPES),
        help="Scenario type(s) to include. If not specified, fixed-seq-len and agentic-coding are generated; video-generation runs only when named.",
    )

    parser = argparse.ArgumentParser(
        description="Generate benchmark configurations from YAML config files"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    full_sweep = subparsers.add_parser(
        "full-sweep",
        parents=[common],
        add_help=False,
        help="Generate full sweep configurations with optional filtering by model, precision, framework, runner type, and sequence lengths",
    )
    for flag, help_text in (
        ("--model-prefix", "Model prefix(es) to filter configurations"),
        ("--precision", "Precision(s) to filter by (e.g., fp4, fp8)"),
        ("--framework", "Framework(s) to filter by (e.g., vllm, trt, sglang)"),
        ("--runner-type", "Runner type(s) to filter by (e.g., h200, h100)"),
    ):
        full_sweep.add_argument(
            flag,
            nargs="+",
            help=f"{help_text} (optional, can specify multiple)",
        )
    full_sweep.add_argument(
        "--seq-lens",
        nargs="+",
        choices=list(seq_len_stoi.keys()),
        help=f"Sequence length configurations to include: {', '.join(seq_len_stoi.keys())}. If not specified, all sequence lengths are included.",
    )
    full_sweep.add_argument(
        "--step-size", type=int, default=2, help="Step size for concurrency values (default: 2)"
    )
    for flag, help_text in (
        (
            "--min-conc",
            (
                "Drop concurrencies below this value. A single-node fixed-sequence "
                "conc-start/conc-end range that begins lower starts at this value instead."
            ),
        ),
        (
            "--max-conc",
            (
                "Drop concurrencies above this value. A single-node fixed-sequence range that "
                "ends higher ends at it, and a fixed-sequence config with nothing left runs at it."
            ),
        ),
        ("--max-tp", "Drop single-node fixed-sequence configs whose TP exceeds this value"),
        ("--max-ep", "Cap the EP of single-node fixed-sequence configs at this value"),
    ):
        full_sweep.add_argument(flag, type=int, help=help_text)
    for node_type, flag in (("single-node", "--single-node"), ("multi-node", "--multi-node")):
        full_sweep.add_argument(
            flag,
            action="store_true",
            help=f"Only generate {node_type} configurations. If neither --single-node nor --multi-node is specified, both types are generated.",
        )
    full_sweep.add_argument("-h", "--help", action="help", help="Show this help message and exit")

    test_config = subparsers.add_parser(
        "test-config",
        parents=[common],
        add_help=False,
        help="Generate full sweep for specific config keys. Validates that all specified keys exist before generating.",
    )
    test_config.add_argument(
        "--config-keys",
        nargs="+",
        required=True,
        help="One or more config keys to generate sweep for (e.g., dsr1-fp4-b200-sglang dsr1-fp8-h200-trt)",
    )
    test_config.add_argument(
        "--conc",
        nargs="+",
        type=int,
        help="Only include these concurrency values. Values must exist in the config conc-range/list.",
    )
    test_config.add_argument(
        "--exp-names",
        nargs="+",
        help=(
            "Only include exact generated experiment names. Each name must "
            "match exactly one row after config and concurrency filtering."
        ),
    )
    test_config.add_argument(
        "--seq-lens",
        nargs="+",
        choices=list(seq_len_stoi.keys()),
        help="Only include these sequence length configurations (e.g., 1k1k 8k1k)",
    )
    test_config.add_argument("-h", "--help", action="help", help="Show this help message and exit")
    return parser


def main() -> list[dict]:
    """Parse the command line, print the generated matrix rows as JSON, and return them."""
    parser = _parser()
    args = parser.parse_args()
    apply_node_type_defaults(args)
    if args.command == "full-sweep" and args.step_size <= 1:
        parser.error("--step-size must be greater than 1")
    if (
        args.command == "full-sweep"
        and args.min_conc is not None
        and args.max_conc is not None
        and args.min_conc > args.max_conc
    ):
        parser.error("--min-conc must be less than or equal to --max-conc")
    if args.no_evals and args.all_evals:
        parser.error("--all-evals cannot be combined with --no-evals")

    all_config_data = load_config_files(args.config_files)
    runner_data = load_runner_file(args.runner_config)
    root = config_root(args.config_files)

    if args.command == "full-sweep":
        matrix_values = generate_full_sweep(args, all_config_data, runner_data, root)
    else:
        matrix_values = generate_test_config_sweep(args, all_config_data, runner_data, root)
    matrix_values = with_fingerprints(matrix_values, root)

    if args.command == "test-config" and args.exp_names:
        try:
            matrix_values = filter_exp_names(matrix_values, args.exp_names)
        except ValueError as error:
            parser.error(str(error))

    if args.smoke and (args.trim_conc or args.no_evals or args.evals_only or args.all_evals):
        parser.error("--smoke cannot be combined with trimming or eval overrides")

    if args.smoke:
        mode = "smoke"
    elif args.no_evals:
        mode = "none"
    elif args.all_evals:
        mode = "all"
    elif args.evals_only:
        mode = "subset"
    else:
        mode = "default"
    matrix_values = select_matrix_evals(matrix_values, mode=mode, trim=args.trim_conc, root=root)
    print(json.dumps(matrix_values))
    return matrix_values


if __name__ == "__main__":
    main()
