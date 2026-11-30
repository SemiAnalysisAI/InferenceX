import copy
import datetime

from infx import fastcopy
from infx.tests.object_graphs import graphs, mutable_parts, same_graph


def test_matches_copy_deepcopy_on_every_small_graph_and_shares_nothing_mutable():
    checked = 0
    for root in graphs(("dict", "list", "tuple"), max_containers=2, max_slots=2):
        result = fastcopy.deepcopy(root)
        assert same_graph(result, copy.deepcopy(root)), root
        assert not mutable_parts(result) & mutable_parts(root), root
        checked += 1
    assert checked > 20_000


def test_values_outside_dicts_and_lists_keep_their_sharing():
    shared = {"a"}
    value = {"set": shared, "again": [shared], "when": datetime.date(2026, 1, 2)}

    result = fastcopy.deepcopy(value)

    assert result == value
    assert result["set"] is result["again"][0]
    assert result["set"] is not shared
