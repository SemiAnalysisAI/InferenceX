"""Forced routing with an exact number of distinct experts on every EP rank.

``{"kind": "distinct", "per_rank": [c0, c1, ...]}`` asks for a [rows, top_k] table of expert ids
whose union inside rank r's expert block is exactly ``per_rank[r]`` ids. Blocks are contiguous -
rank r owns ``experts // len(per_rank)`` experts starting at ``r * that``, the layout
``vllm/models/ergo/nvidia/mega_moe.py`` uses (``experts_start_idx=ep_group.rank_in_group *
n_local_physical_experts``) - and every row's ``top_k`` ids are distinct, as a real top-k is.

The table is deterministic, so every rank plans the same ids: the kernel dispatches rows to the
ranks that own their experts, so a rank's work follows the ids, not the planner's own rank.

Feasibility for ``rows`` rows, ``top_k`` ids per row and ``R`` ranks:

- ``sum(per_rank) <= rows * top_k``: every distinct expert read needs a slot in some row.
- ``sum(per_rank) >= top_k``: a row's ids are distinct, so the union needs at least top_k experts.
- ``per_rank[r] <= experts / R``: ids come from the rank's own block.

At ``R = top_k = 8`` the two slot bounds make ``rows * 8 >= sum(per_rank) >= 8``, so 9 rows cannot
read 16 distinct experts per rank: the most a uniform plan can reach is 9 per rank (72 / 8).
"""

from __future__ import annotations


def plan(rows: int, experts: int, top_k: int, per_rank: list[int]) -> list[list[int]]:
    """``rows`` rows of top_k distinct ids, the union in rank r's block exactly per_rank[r]."""
    ranks = len(per_rank)
    if ranks < 1 or experts % ranks:
        raise ValueError(f"experts={experts} does not divide over {ranks} ranks")
    block = experts // ranks
    for r, c in enumerate(per_rank):
        if not isinstance(c, int) or isinstance(c, bool) or c < 1:
            raise ValueError(f"per_rank[{r}] = {c!r}: every rank is read at least once")
        if c > block:
            raise ValueError(f"per_rank[{r}] = {c} exceeds the rank's {block} experts")
    total = sum(per_rank)
    if total < top_k:
        raise ValueError(f"{total} distinct experts cannot fill a row of {top_k} distinct ids")
    if total > rows * top_k:
        raise ValueError(f"{total} distinct experts need {rows * top_k} slots ({rows} rows x {top_k})")

    # Each rank reads the first per_rank[r] ids of its own block, so the union is a prefix per block.
    union = [r * block + j for r, c in enumerate(per_rank) for j in range(c)]
    rowspec: list[list[int]] = [[] for _ in range(rows)]
    for i, e in enumerate(union):  # every distinct expert lands in some row
        rowspec[i % rows].append(e)
    for ids in rowspec:  # then each row is topped up from the union, never repeating an id
        for e in union:
            if len(ids) >= top_k:
                break
            if e not in ids:
                ids.append(e)
        if len(ids) != top_k:
            raise ValueError(f"a row holds {len(ids)} distinct ids, top_k is {top_k}")
    return rowspec


def check(table: list[list[int]], experts: int, top_k: int, per_rank: list[int]) -> None:
    """Raise unless ``table`` has the requested per-rank distinct counts."""
    ranks, block = len(per_rank), experts // len(per_rank)
    seen = [set() for _ in range(ranks)]
    for row, ids in enumerate(table):
        if len(ids) != top_k:
            raise ValueError(f"row {row} has {len(ids)} ids, top_k is {top_k}")
        if len(set(ids)) != top_k:
            raise ValueError(f"row {row} repeats an id: {ids}")
        for e in ids:
            if not 0 <= e < experts:
                raise ValueError(f"row {row} id {e} outside 0..{experts - 1}")
            seen[min(e // block, ranks - 1)].add(e)
    got = [len(s) for s in seen]
    if got != per_rank:
        raise ValueError(f"distinct experts per rank {got}, wanted {per_rank}")
