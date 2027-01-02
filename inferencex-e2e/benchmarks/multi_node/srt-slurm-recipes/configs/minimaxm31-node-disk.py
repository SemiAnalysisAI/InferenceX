from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

REQUIRED = (
    "SRT_NODE_DISK_DIR",
    "SRT_NODE_DISK_MIN_FREE_GB",
    "SRT_NODE_DISK_LINK_ROOT",
    "SLURM_JOB_ID",
    "USER",
)
MEMORY_FILESYSTEMS = ("tmpfs", "ramfs")


def absolute_path(value: str, name: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or path == Path("/"):
        raise ValueError(f"{name} must be an absolute path without parent traversal")
    return path


def check_directory(path: Path, *, required: bool, owned: bool) -> None:
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError(f"directory must not traverse a symlink: {parent}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        if required:
            raise ValueError(f"directory does not exist: {path}") from None
        return
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"not a directory: {path}")
    if owned and info.st_uid != os.getuid():
        raise ValueError(f"directory is not owned by the current user: {path}")


def filesystem_type(path: Path) -> str:
    result = subprocess.run(
        ["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise ValueError(f"stat failed for {path}: {result.stderr.strip()}")
    filesystem = result.stdout.strip()
    if not filesystem:
        raise ValueError(f"stat reported no filesystem type for {path}")
    return filesystem


@dataclass(frozen=True)
class Settings:
    scratch: Path
    minimum_free: int
    link_root: Path
    user_cache: Path
    job_cache: Path
    link: Path

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        missing = [name for name in REQUIRED if not env.get(name)]
        if missing:
            raise ValueError(f"required environment variables are not set: {', '.join(missing)}")
        job = env["SLURM_JOB_ID"]
        user = env["USER"]
        if re.fullmatch(r"[0-9]+", job) is None:
            raise ValueError("SLURM_JOB_ID must contain only decimal digits")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", user) is None:
            raise ValueError("USER must be a safe username component")
        minimum = env["SRT_NODE_DISK_MIN_FREE_GB"]
        if re.fullmatch(r"[0-9]+", minimum) is None or int(minimum) <= 0:
            raise ValueError("SRT_NODE_DISK_MIN_FREE_GB must be a positive integer")
        scratch = absolute_path(env["SRT_NODE_DISK_DIR"], "SRT_NODE_DISK_DIR")
        link_root = absolute_path(env["SRT_NODE_DISK_LINK_ROOT"], "SRT_NODE_DISK_LINK_ROOT")
        user_cache = scratch / f"srt-node-disk-{user}"
        job_cache = user_cache / job
        if link_root.is_relative_to(user_cache):
            raise ValueError("SRT_NODE_DISK_LINK_ROOT must be outside the job caches")
        return cls(
            scratch,
            int(minimum) * 10**9,
            link_root,
            user_cache,
            job_cache,
            link_root / f"srt-node-disk-{job}",
        )

    def check_paths(self) -> None:
        check_directory(self.scratch, required=True, owned=False)
        check_directory(self.link_root, required=True, owned=False)
        for path in (self.user_cache, self.job_cache, self.job_cache / "tmp"):
            check_directory(path, required=False, owned=True)

    def check_link(self) -> str:
        try:
            info = self.link.lstat()
        except FileNotFoundError:
            return "missing"
        if info.st_uid != os.getuid():
            raise ValueError(f"link location is not owned by the current user: {self.link}")
        if stat.S_ISLNK(info.st_mode):
            if self.link.readlink() != self.job_cache / "tmp":
                raise ValueError(f"refusing an incompatible symlink: {self.link}")
            return "symlink"
        if stat.S_ISDIR(info.st_mode) and not any(self.link.iterdir()):
            return "empty-directory"
        raise ValueError(f"refusing an existing file or nonempty directory: {self.link}")


def prepare(settings: Settings) -> None:
    settings.check_paths()
    link_kind = settings.check_link()
    filesystem = filesystem_type(settings.scratch)
    if filesystem in MEMORY_FILESYSTEMS:
        raise ValueError(f"scratch must be disk-backed, found filesystem {filesystem!r}")
    available = shutil.disk_usage(settings.scratch).free
    if available < settings.minimum_free:
        raise ValueError(
            f"scratch has {available} free bytes, requires {settings.minimum_free}: {settings.scratch}"
        )
    (settings.job_cache / "tmp").mkdir(parents=True, exist_ok=True)
    if link_kind == "empty-directory":
        settings.link.rmdir()
    if link_kind != "symlink":
        settings.link.symlink_to(settings.job_cache / "tmp", target_is_directory=True)
    print(f"Prepared node disk cache: {settings.link} -> {settings.job_cache / 'tmp'}")


def cleanup(settings: Settings) -> None:
    settings.check_paths()
    link_kind = settings.check_link()
    if link_kind == "symlink":
        settings.link.unlink()
    if settings.job_cache.exists():
        shutil.rmtree(settings.job_cache)
    print(f"Cleaned node disk cache: {settings.job_cache}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "cleanup"))
    args = parser.parse_args()
    try:
        settings = Settings.from_env(os.environ)
        if args.action == "prepare":
            prepare(settings)
        else:
            cleanup(settings)
    except (OSError, ValueError) as error:
        print(f"Node disk setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
