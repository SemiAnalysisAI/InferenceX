"""Directory copies for fixtures that need a project tree of their own."""

import atexit
import ctypes
import errno
import os
import shutil
import sys
import tempfile
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def clone_tree(source: Path, destination: Path) -> None:
    """Copy the file or directory ``source`` to the new path ``destination``, symlinks as symlinks.

    APFS clones a whole tree copy-on-write in one ``clonefile`` call, about 25 times faster than
    copying a few hundred files one by one. Elsewhere this is ``shutil.copytree``.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(source), os.fsencode(destination), 0) == 0:
            return
        code = ctypes.get_errno()
        if code not in {errno.ENOTSUP, errno.EXDEV}:
            raise OSError(code, os.strerror(code), str(destination))
    if source.is_dir() and not source.is_symlink():
        shutil.copytree(source, destination, symlinks=True)
    else:
        shutil.copy2(source, destination, follow_symlinks=False)


def clone_contents(source: Path, destination: Path) -> None:
    """Copy each entry of the directory ``source`` into the directory ``destination``."""
    for entry in source.iterdir():
        clone_tree(entry, destination / entry.name)


@cache
def _package() -> Path:
    """This process's copy of the checkout's ``infx`` package, without bytecode caches."""
    copy = Path(tempfile.mkdtemp(prefix="infx-package-")) / "infx"
    atexit.register(shutil.rmtree, copy.parent, ignore_errors=True)
    shutil.copytree(ROOT / "infx", copy, ignore=shutil.ignore_patterns("__pycache__"))
    return copy


def copy_package(destination: Path) -> None:
    """Copy the checkout's ``infx`` package, without bytecode caches, to ``destination``."""
    clone_tree(_package(), destination)
