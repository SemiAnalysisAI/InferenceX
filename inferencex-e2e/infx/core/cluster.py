"""What a point reads from its cluster: runner labels, hardware families and fabric references."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# A runner label naming a whole cluster is this prefix and the cluster id.
CLUSTER_LABEL_PREFIX = "cluster:"
# A recipe value naming a cluster's fabric field is this prefix and the field's name.
FABRIC_REFERENCE = "@fabric."
# The CPU power exporter sources a cluster may declare (srt-slurm.cpu-power-exporter).
CPU_POWER_SOURCES = ("acpi", "rapl")
_CLUSTER_PREFIX = re.compile(r"\A" + re.escape(CLUSTER_LABEL_PREFIX))


def hardware_family(label: str) -> str:
    """Return the hardware family of a label, such as b200 for cluster:b200-dgxc."""
    return _CLUSTER_PREFIX.sub("", label, count=1).split("-", 1)[0]


def resolve_fabric(node: Any, fabric: Mapping[str, str | None], where: str = "") -> Any:
    """``node`` with each ``'@fabric.<name>'`` value replaced by the cluster's rendering.

    ``fabric`` maps every field name to its rendering, None where the cluster sets none.
    """
    if isinstance(node, Mapping):
        return {
            key: resolve_fabric(value, fabric, f"{where}.{key}" if where else str(key))
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            resolve_fabric(item, fabric, f"{where}[{index}]") for index, item in enumerate(node)
        ]
    if not isinstance(node, str) or FABRIC_REFERENCE not in node:
        return node
    name = node[len(FABRIC_REFERENCE) :]
    if not node.startswith(FABRIC_REFERENCE) or name not in fabric:
        raise ValueError(
            f"{where}: {node!r} is not a whole '@fabric.<name>' value naming one of: "
            + ", ".join(fabric)
        )
    value = fabric[name]
    if value is None:
        raise ValueError(f"{where}: this cluster sets no srt-slurm.fabric.{name}")
    return value
