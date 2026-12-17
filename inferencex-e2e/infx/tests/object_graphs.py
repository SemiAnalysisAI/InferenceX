import itertools

ATOMS = (None, "a", 0, True, 1.5)


def same_graph(left, right):
    """Whether two object graphs match in types, values, key order and shared references."""
    pairs = {}
    keep = []

    def walk(a, b):
        if type(a) is not type(b):
            return False
        if a is None or type(a) in (str, int, float, bool):
            return a == b
        keep.extend((a, b))
        if id(a) in pairs:
            return pairs[id(a)] is b
        if any(other is b for other in pairs.values()):
            return False
        pairs[id(a)] = b
        if type(a) is dict:
            return list(a) == list(b) and all(walk(a[k], b[k]) for k in a)
        if type(a) in (set, frozenset):
            return a == b
        return len(a) == len(b) and all(walk(x, y) for x, y in zip(a, b, strict=True))

    return walk(left, right)


def mutable_parts(value):
    """The ids of every dict, list and set reachable from value."""
    found, stack = {}, [value]
    while stack:
        node = stack.pop()
        if type(node) in (dict, list, tuple, set) and id(node) not in found:
            found[id(node)] = node
            stack.extend(node.values() if type(node) is dict else node)
    return {key for key, node in found.items() if type(node) is not tuple}


def graphs(kinds, max_containers, max_slots):
    """Every graph of up to max_containers containers of the given kinds, each holding up to
    max_slots atoms or container references.

    References may point back at their own container, so cycles and shared children are included.
    A tuple can only hold a container built before it, so tuple-to-tuple cycles are skipped.
    """
    for count in range(1, max_containers + 1):
        targets = [("atom", atom) for atom in ATOMS] + [("ref", index) for index in range(count)]
        slots = [
            choice
            for size in range(max_slots + 1)
            for choice in itertools.product(targets, repeat=size)
        ]
        for chosen in itertools.product(kinds, repeat=count):
            for contents in itertools.product(slots, repeat=count):
                built = _build(chosen, contents)
                if built is not None:
                    yield built


def _build(kinds, contents):
    objects = [{} if kind == "dict" else [] if kind == "list" else None for kind in kinds]
    for index in sorted(range(len(kinds)), key=lambda i: kinds[i] != "tuple"):
        children = []
        for tag, value in contents[index]:
            child = value if tag == "atom" else objects[value]
            if tag == "ref" and child is None:
                return None
            children.append(child)
        if kinds[index] == "tuple":
            objects[index] = tuple(children)
        elif kinds[index] == "dict":
            objects[index].update((f"k{slot}", child) for slot, child in enumerate(children))
        else:
            objects[index].extend(children)
    return objects[0]
