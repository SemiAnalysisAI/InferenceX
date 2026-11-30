import itertools
import re

import pytest
import yaml

from infx import yamlio
from infx.tests.object_graphs import graphs, mutable_parts, same_graph

LOADERS = (yaml.SafeLoader, yamlio.UniqueKeyLoader, yamlio.UniqueKeySafeLoader)


def outcome(load, text, loader):
    try:
        return "value", load(text, loader)
    except yaml.YAMLError as error:
        return "error", (type(error), str(error))


def assert_loads_as_pyyaml(text):
    for loader in LOADERS:
        kind, expected = outcome(lambda t, l: yaml.load(t, Loader=l), text, loader)  # noqa: S506
        results = [outcome(yamlio.load, text, loader) for _ in range(2)]
        for result in results:
            assert result[0] == kind, (loader, text)
            if kind == "error":
                assert result[1] == expected, (loader, text)
            else:
                assert same_graph(result[1], expected), (loader, text)
        if kind == "value":
            assert not mutable_parts(results[0][1]) & mutable_parts(results[1][1]), (loader, text)


def test_every_short_text_loads_as_pyyaml_loads_it_on_a_miss_and_a_hit():
    alphabet = "a1:- \n&*[]{},!?<|#"
    for length in range(4):
        for chars in itertools.product(alphabet, repeat=length):
            assert_loads_as_pyyaml("".join(chars))


def test_every_small_shared_or_cyclic_graph_round_trips_as_pyyaml_loads_it():
    for root in graphs(("dict", "list"), max_containers=2, max_slots=1):
        assert_loads_as_pyyaml(yaml.safe_dump(root))
        assert_loads_as_pyyaml(yaml.safe_dump(root, default_flow_style=True))


def test_stream_errors_name_the_file_with_pyyamls_wording(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("a: [1\n")

    with path.open() as stream, pytest.raises(yaml.YAMLError) as error:
        yamlio.safe_load(stream)

    assert str(error.value) == (
        f'while parsing a flow sequence\n  in "{path}", line 1, column 4\n'
        f"expected ',' or ']', but got '<stream end>'\n  in \"{path}\", line 2, column 1"
    )


def test_a_text_that_fails_to_parse_raises_on_every_load():
    for _ in range(2):
        with pytest.raises(yaml.YAMLError, match="expected ',' or ']'"):
            yamlio.safe_load("a: [1\n")


def test_custom_loader_constructors_apply():
    with pytest.raises(yaml.YAMLError, match="found duplicate key 'a'"):
        yamlio.load("x: 1\ny: {a: 1, a: 2}\n", yamlio.UniqueKeyLoader)


def test_one_text_loads_through_each_loader_separately():
    text = "a: 1\na: 2\n"

    assert yamlio.safe_load(text) == {"a": 2}
    with pytest.raises(yaml.YAMLError, match="found duplicate key 'a'"):
        yamlio.load(text, yamlio.UniqueKeyLoader)


def test_safe_unique_key_loader_merges_and_rejects_repeated_own_keys():
    merged = "base: &b {x: 1, y: 1}\nk: {<<: *b, y: 2}\n"
    repeated = "base: &b {x: 1}\nk: {<<: *b, y: 2, y: 3}\n"

    assert yamlio.load(merged, yamlio.UniqueKeySafeLoader) == {
        "base": {"x": 1, "y": 1},
        "k": {"x": 1, "y": 2},
    }
    with pytest.raises(yaml.YAMLError, match="found duplicate key 'y'"):
        yamlio.load(repeated, yamlio.UniqueKeySafeLoader)


@pytest.mark.parametrize("load", [yamlio.load, lambda text, loader: yaml.load(text, Loader=loader)])
@pytest.mark.parametrize(
    ("merging", "expected"), [("{<<: *b}", {"k": 2}), ("!!set {<<: *b}", {"k"})]
)
def test_safe_unique_key_loader_allows_overriding_a_mapping_flattened_elsewhere_first(
    load, merging, expected
):
    text = f"x:\n  b: &b {{<<: &a {{k: 1}}, k: 2}}\ny: {merging}\n"

    assert load(text, yamlio.UniqueKeySafeLoader) == {"x": {"b": {"k": 2}}, "y": expected}


def test_safe_unique_key_loader_reports_a_non_mapping_map_as_safeloader_does():
    with pytest.raises(yaml.constructor.ConstructorError, match="expected a mapping node"):
        yamlio.load("a: !!map x\n", yamlio.UniqueKeySafeLoader)


def test_repeated_loads_return_independent_values():
    text = "roles:\n  agg: {gpus: 8}\n"
    first = yamlio.safe_load(text)
    first["roles"]["agg"]["gpus"] = 4

    assert yamlio.safe_load(text) == {"roles": {"agg": {"gpus": 8}}}


def test_repeated_loads_keep_anchor_sharing():
    text = "base: &env {A: '1'}\nother: *env\n"
    yamlio.safe_load(text)

    loaded = yamlio.safe_load(text)

    assert loaded["base"] is loaded["other"]


def test_a_deep_alias_chain_loads_as_pyyaml_builds_it():
    chain = "".join(f"k{i}: &a{i} [{f'*a{i - 1}' if i else 'x'}]\n" for i in range(1200))
    text = "first: null\n" + chain + "first: *a1199\n"
    yamlio.safe_load(text)

    loaded = yamlio.safe_load(text)

    depth, node = 0, loaded["first"]
    while isinstance(node, list):
        depth, node = depth + 1, node[0]
    assert (depth, node, loaded["first"] is loaded["k1199"]) == (1200, "x", True)


def test_text_errors_keep_pyyamls_snippet_without_a_chained_cause():
    with pytest.raises(yaml.YAMLError) as error:
        yamlio.safe_load("a: [1\n")

    assert str(error.value) == (
        'while parsing a flow sequence\n  in "<unicode string>", line 1, column 4:\n'
        "    a: [1\n       ^\nexpected ',' or ']', but got '<stream end>'\n"
        '  in "<unicode string>", line 2, column 1:\n    \n    ^'
    )
    assert (error.value.__cause__, error.value.__context__) == (None, None)


@pytest.mark.parametrize(
    "loader", [yaml.SafeLoader, yamlio.UniqueKeySafeLoader, yamlio.UniqueKeyLoader]
)
@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("command: [pyt?hon3, -m]\n", "expected ',' or ']', but got '?'"),
        ("a: 1\nb: x\ty\n", "found character '\\t' that cannot start any token"),
    ],
)
def test_text_pyyaml_rejects_and_libyaml_accepts_still_fails(loader, text, message):
    with pytest.raises(yaml.YAMLError, match=re.escape(message)):
        yamlio.load(text, loader)


def test_a_byte_order_mark_inside_a_document_is_content():
    assert yamlio.safe_load("a: 1\n\ufeffb: 2\n") == {"a": 1, "\ufeffb": 2}


def test_nesting_deeper_than_pyyaml_can_compose_raises_recursion_error():
    with pytest.raises(RecursionError):
        yamlio.safe_load("[" * 100_000 + "]" * 100_000)


def test_nesting_within_pyyamls_reach_loads_whole():
    loaded = yamlio.safe_load("[" * 300 + "x" + "]" * 300)

    depth = 0
    while isinstance(loaded, list):
        depth, loaded = depth + 1, loaded[0]
    assert (depth, loaded) == (300, "x")


def test_safe_load_after_a_unique_key_load_of_the_same_text_is_independent_of_it():
    accepted = "env: &e {A: '1'}\nroles: {agg: {env: *e}}\n"
    rejected = "a: 1\na: 2\n"
    first = yamlio.load(accepted, yamlio.UniqueKeySafeLoader)
    first["env"]["A"] = "changed"
    with pytest.raises(yaml.YAMLError, match="found duplicate key 'a'"):
        yamlio.load(rejected, yamlio.UniqueKeySafeLoader)

    loaded = yamlio.safe_load(accepted)

    assert (loaded, loaded["env"] is loaded["roles"]["agg"]["env"]) == (
        {"env": {"A": "1"}, "roles": {"agg": {"env": {"A": "1"}}}},
        True,
    )
    assert yamlio.safe_load(rejected) == {"a": 2}


def test_repeated_stream_loads_return_independent_values(tmp_path):
    path = tmp_path / "runners.yaml"
    path.write_text("labels:\n  h100: [a, b]\n")
    with path.open() as stream:
        first = yamlio.load(stream, yamlio.UniqueKeySafeLoader)
    first["labels"]["h100"].append("c")

    with path.open() as stream:
        assert yamlio.load(stream, yamlio.UniqueKeySafeLoader) == {"labels": {"h100": ["a", "b"]}}


def test_unique_key_loader_rejects_merge_keys_a_merging_loader_accepted_first():
    text = "base: &b {x: 1}\nk: {<<: *b, y: 2}\n"

    assert yamlio.load(text, yamlio.UniqueKeySafeLoader) == {
        "base": {"x": 1},
        "k": {"x": 1, "y": 2},
    }
    with pytest.raises(yaml.constructor.ConstructorError, match="tag:yaml.org,2002:merge"):
        yamlio.load(text, yamlio.UniqueKeyLoader)
