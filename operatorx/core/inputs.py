from __future__ import annotations

from typing import Callable, Iterator, Mapping


class Inputs(Mapping):
    """An op's reference data ({name: host tensor}), generated when first read."""

    def __init__(self, make: Callable[[], dict]):
        self._make, self._data = make, None

    def _load(self) -> dict:
        if self._data is None:
            self._data = self._make()
        return self._data

    def __getitem__(self, name: str):
        return self._load()[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())
