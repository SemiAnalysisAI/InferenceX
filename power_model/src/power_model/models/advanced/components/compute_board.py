# SPDX-License-Identifier: GPL-3.0-only
"""One CPU with exactly two GPUs: the board shape every NVL72 compute tray holds twice."""

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import Field

from power_model.base import (
    DEFAULT_OPERATING_STATE,
    FrozenModel,
    OperatingState,
    PositiveCount,
    PowerComponentBreakdown,
)


class ComputeBoard(FrozenModel, ABC):
    gpu_count: PositiveCount = Field(default=2, ge=2, le=2)
    gpu_tdp_w: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Maximum design power of one GPU module; separate from actual input watts",
    )
    gpu_family: ClassVar[str]

    @abstractmethod
    def estimate_breakdown(
        self,
        gpu_level_power_per_gpu: float,
        *,
        cpu_and_dram_measured_power_per_socket: float | None = None,
        cpu_measured_power_per_socket: float | None = None,
        operating_state: OperatingState = DEFAULT_OPERATING_STATE,
    ) -> PowerComponentBreakdown:
        """Board load downstream of the tray converter; details carry its air_heat_w."""
