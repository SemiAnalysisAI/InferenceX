#!/usr/bin/env python3
"""Verify the job's backing mount and create the isolated Mooncake owner directory."""
import json
import os
from pathlib import Path
import subprocess

RAM_FSTYPES = {"tmpfs", "ramfs", "devtmpfs", "overlay", "squashfs"}
OS_ROOT = Path("/")


def mount_of(path):
    """Return the topmost mount backing the path."""
    return json.loads(subprocess.check_output(
        ["findmnt", "--json", "--target", str(path), "--output", "SOURCE,FSTYPE"],
        text=True,
    ))["filesystems"][-1]


def disks_of(source):
    """Physical disks (lsblk TYPE disk) under a block device source."""
    parents = subprocess.check_output(
        ["lsblk", "--inverse", "--noheadings", "--raw", "--output", "KNAME,TYPE", source],
        text=True,
    )
    return [name for name, kind in (line.split() for line in parents.splitlines()) if kind == "disk"]


def refuse_rootfs(root, info, disks):
    """Raise if root is a RAM fs, is on the / filesystem, or shares a physical disk with /."""
    if info.get("fstype") in RAM_FSTYPES:
        raise ValueError(f"SSD path is on a RAM/overlay filesystem: {info}")
    if root.stat().st_dev == OS_ROOT.stat().st_dev:
        raise ValueError(f"SSD path {root} is on the root filesystem")
    os_source = mount_of(OS_ROOT)["source"].split("[", 1)[0]
    if os_source.startswith("/dev/"):
        shared = sorted(set(disks) & set(disks_of(os_source)))
        if shared:
            raise ValueError(f"SSD path shares the OS root disk(s) {shared} ({os_source})")


def main():
    node_scratch = Path(os.environ["SRT_NODE_DISK_DIR"]).resolve(strict=True)
    job = os.environ["SLURM_JOB_ID"]
    if not job.isdecimal():
        raise ValueError("Expected a numeric SLURM_JOB_ID")
    link = Path(f"/tmp/srt-node-disk-{job}")
    root = link.resolve(strict=True)
    if not link.is_symlink() or not root.is_relative_to(node_scratch) or root.stat().st_uid != os.getuid():
        raise ValueError(f"Expected a job-owned node-local root, got {root}")
    info = mount_of(root)
    source = info["source"].split("[", 1)[0]
    if not source.startswith("/dev/"):
        raise ValueError(f"SSD path is not backed by a local block device: {info}")
    disks = disks_of(source)
    if not disks or not all(name.startswith("nvme") for name in disks):
        raise ValueError(f"SSD path is not backed exclusively by NVMe: {disks} ({source})")
    refuse_rootfs(root, info, disks)
    (root / "mooncake-ssd").mkdir(mode=0o700, exist_ok=False)
    print(json.dumps({"ready": True, "ssd_root": str(root), "nvme_devices": disks, "mount": info}))


if __name__ == "__main__":
    main()
