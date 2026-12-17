"""PyYAML loading on libyaml that parses each repeated text once per process."""

from __future__ import annotations

import contextlib
import functools
import io
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import IO, Any

import yaml
from yaml.constructor import ConstructorError
from yaml.resolver import BaseResolver

from infx import fastcopy

_MERGE_TAG = "tag:yaml.org,2002:merge"
_VALUE_TAG = "tag:yaml.org,2002:value"
_CACHED_TEXTS = 512
_NATIVE_DEPTH = 200
_LOADER_TABLES = (
    "yaml_constructors",
    "yaml_multi_constructors",
    "yaml_implicit_resolvers",
    "yaml_path_resolvers",
)


class _TooDeepError(Exception):
    """A document nests deeper than ``_NATIVE_DEPTH`` nodes."""


class _NativeLoader(yaml.CSafeLoader):
    """libyaml's safe loader that stops composing a document nested deeper than
    ``_NATIVE_DEPTH`` nodes, before libyaml's recursion can exhaust the C stack."""

    _depth = 0

    def descend_resolver(self, current_node: Any, current_index: Any) -> None:
        """Count one more level of nesting, raising ``_TooDeepError`` past the limit."""
        self._depth += 1
        if self._depth > _NATIVE_DEPTH:
            raise _TooDeepError
        super().descend_resolver(current_node, current_index)

    def ascend_resolver(self) -> None:
        """Count one level of nesting less."""
        self._depth -= 1
        super().ascend_resolver()


_twins: dict[type, type] = {}


def _native_twin(loader: type) -> type | None:
    """A libyaml loader that shares ``loader``'s constructors and resolvers, or None when
    ``loader`` is not a safe loader of this module or libyaml is missing."""
    if loader not in _NATIVE_LOADERS or not yaml.__with_libyaml__:
        return None
    twin = _twins.get(loader)
    if twin is None or any(
        getattr(twin, name) is not getattr(loader, name) for name in _LOADER_TABLES
    ):
        tables = {name: getattr(loader, name) for name in _LOADER_TABLES}
        twin = _twins[loader] = type(loader.__name__, (_NativeLoader,), tables)
    return twin


def _replay(stream: IO[Any], data: str | bytes) -> IO[Any]:
    """A stream that gives ``data`` again under ``stream``'s name, as PyYAML marks name it."""
    replay: IO[Any] = io.StringIO(data) if isinstance(data, str) else io.BytesIO(data)
    if hasattr(stream, "name"):
        replay.name = stream.name  # type: ignore[misc]
    return replay


_SCANNED_APART = re.compile(r"(?:^|[\s\[{,])!|[|>][-+0-9]*#", re.MULTILINE)


def _scanned_alike(text: str) -> bool:
    """Whether libyaml's scanner reads ``text`` as PyYAML's does: PyYAML rejects tabs in places
    libyaml accepts them, ends a plain scalar in a flow collection at a question mark, reads
    a byte order mark after the start as content, resolves an empty scalar under the
    non-specific ``!`` tag to None where libyaml gives an empty string, and rejects a comment
    right after a block scalar indicator."""
    return (
        "\t" not in text
        and "\ufeff" not in text
        and not ("?" in text and ("[" in text or "{" in text))
        and not _SCANNED_APART.search(text)
    )


def _yaml_load(stream: str | bytes | IO[Any], loader: type) -> Any:
    """Return what ``yaml.load(stream, Loader=loader)`` returns or raises.

    The safe loaders of this module parse text that both scanners read alike on libyaml, with
    the same constructors and resolvers. A document libyaml cannot load, or one nested deeper
    than ``_NATIVE_DEPTH`` nodes, is parsed again by PyYAML's own loader: errors keep PyYAML's
    wording, marks and snippets, and a document too deep for PyYAML's recursive composer still
    fails as it does there.
    """
    twin = _native_twin(loader)
    if twin is None:
        return yaml.load(stream, Loader=loader)  # noqa: S506
    if isinstance(stream, (str, bytes)):
        data, retry = stream, stream
    else:
        data = stream.read()
        retry = _replay(stream, data)
    if isinstance(data, str) and _scanned_alike(data):
        with contextlib.suppress(Exception):
            return yaml.load(data, Loader=twin)  # noqa: S506
    return yaml.load(retry, Loader=loader)  # noqa: S506


_parsed: OrderedDict[tuple[str, type], Any] = OrderedDict()
_parsed_lock = threading.Lock()


def _parse(text: str, stream: Callable[[], str | IO[str]], loader: type) -> Any:
    """Return ``yaml.load(stream(), Loader=loader)`` for a ``stream()`` that holds ``text``.

    Each text is parsed once per process and loader while it is among the last 512 parsed, and
    a ``SafeLoader`` text takes the value ``UniqueKeySafeLoader`` built from it, the same value
    wherever that stricter loader accepts a text. Only values are kept: a text that fails raises
    again on every load.
    """
    keys = [(text, loader), *([(text, UniqueKeySafeLoader)] if loader is yaml.SafeLoader else [])]
    with _parsed_lock:
        for key in keys:
            if key in _parsed:
                _parsed.move_to_end(key)
                return _parsed[key]
    value = _yaml_load(stream(), loader)
    with _parsed_lock:
        _parsed[text, loader] = value
        if len(_parsed) > _CACHED_TEXTS:
            _parsed.popitem(last=False)
    return value


def load(stream: str | IO[str], loader: type = yaml.SafeLoader) -> Any:
    """Return what ``yaml.load(stream, Loader=loader)`` returns or raises.

    A ``str``, or the text a text stream holds, is parsed once per process and loader, and
    every call gets a fresh deep copy. Constructors added to a loader after it parsed a text do
    not apply to that cached text. Other streams are parsed on each call.
    """
    if type(stream) is str:
        text, replay = stream, functools.partial(str, stream)
    elif isinstance(stream, io.TextIOBase):
        text = stream.read()
        replay = functools.partial(_replay, stream, text)
    else:
        return _yaml_load(stream, loader)
    value = _parse(text, replay, loader)
    try:
        return fastcopy.deepcopy(value)
    except RecursionError:
        return _yaml_load(replay(), loader)


def safe_load(stream: str | IO[str]) -> Any:
    """Return what ``yaml.safe_load(stream)`` returns, using the same cache as ``load``."""
    return load(stream, yaml.SafeLoader)


class UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def construct_unique_mapping(
    loader: UniqueKeyLoader,
    node: yaml.Node,
    deep: bool = False,
) -> dict[Any, Any]:
    """Construct a mapping while rejecting keys that would overwrite values."""
    if not isinstance(node, yaml.MappingNode):
        raise ConstructorError(
            None, None, f"expected a mapping node, but found {node.id}", node.start_mark
        )
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found unhashable key {key!r}",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


class UniqueKeySafeLoader(yaml.SafeLoader):
    """SafeLoader, merge keys included, that rejects a key repeated within one mapping."""


def _reject_repeated_keys(loader: UniqueKeySafeLoader, node: yaml.MappingNode) -> None:
    """Check ``node``'s own keys, and those of the mappings it merges, before PyYAML's
    ``flatten_mapping`` rewrites any of them in place. Checked nodes stay referenced on the
    loader so a later document cannot reuse their ids."""
    checked = loader.__dict__.setdefault("_infx_checked_mappings", {})
    if id(node) in checked:
        return
    checked[id(node)] = node
    seen = set()
    for key_node, value_node in node.value:
        if key_node.tag == _MERGE_TAG:
            sources = (
                value_node.value if isinstance(value_node, yaml.SequenceNode) else [value_node]
            )
            for source in sources:
                if isinstance(source, yaml.MappingNode):
                    _reject_repeated_keys(loader, source)
            continue
        if key_node.tag == _VALUE_TAG:
            key = loader.construct_scalar(key_node)
        else:
            key = loader.construct_object(key_node)
        try:
            duplicate = key in seen
        except TypeError:
            continue
        if duplicate:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)


def construct_unique_safe_mapping(
    loader: UniqueKeySafeLoader, node: yaml.Node
) -> Iterator[dict[Any, Any]]:
    """``SafeConstructor.construct_yaml_map`` after checking the mapping's own keys."""
    data: dict[Any, Any] = {}
    yield data
    if isinstance(node, yaml.MappingNode):
        _reject_repeated_keys(loader, node)
    data.update(loader.construct_mapping(node))


def construct_unique_safe_set(loader: UniqueKeySafeLoader, node: yaml.Node) -> Iterator[set[Any]]:
    """``SafeConstructor.construct_yaml_set`` after checking the mapping's own keys."""
    data: set[Any] = set()
    yield data
    if isinstance(node, yaml.MappingNode):
        _reject_repeated_keys(loader, node)
    data.update(loader.construct_mapping(node))


UniqueKeyLoader.add_constructor(BaseResolver.DEFAULT_MAPPING_TAG, construct_unique_mapping)
UniqueKeySafeLoader.add_constructor(BaseResolver.DEFAULT_MAPPING_TAG, construct_unique_safe_mapping)
UniqueKeySafeLoader.add_constructor("tag:yaml.org,2002:set", construct_unique_safe_set)

_NATIVE_LOADERS = frozenset({yaml.SafeLoader, UniqueKeyLoader, UniqueKeySafeLoader})
