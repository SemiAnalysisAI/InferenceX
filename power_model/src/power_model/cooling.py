# SPDX-License-Identifier: GPL-3.0-only
"""The requested facility PUE policy; independent of equipment fan power."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

CoolingMode = Literal["air", "liquid"]
PuePresetId = Literal["liquid-default", "air-default", "openai-2026-implied", "uptime-2025-average"]
PueEvidence = Literal["Measured", "Modelled", "Assumed", "Inference"]


class PueSource(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    title: str
    publisher: str
    year: int
    url: str


class PuePreset(BaseModel):
    """A named facility PUE; source is None when no public document supports the value."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    id: PuePresetId
    pue: Annotated[float, Field(ge=1, allow_inf_nan=False)]
    label: str
    evidence: PueEvidence
    source: PueSource | None = None


PUE_PRESETS: dict[PuePresetId, PuePreset] = {
    preset.id: preset
    for preset in (
        PuePreset(
            id="liquid-default",
            pue=1.1,
            label="Liquid-cooled default (assumed, no public source)",
            evidence="Assumed",
        ),
        PuePreset(
            id="air-default",
            pue=1.3,
            label="Air-cooled default (assumed, no public source)",
            evidence="Assumed",
        ),
        PuePreset(
            id="openai-2026-implied",
            # The paper states no PUE: its mean query uses 2.9 Wh, of which 2.5 Wh is IT energy.
            pue=1.16,
            label="Implied by OpenAI, December 2026",
            evidence="Inference",
            source=PueSource(
                title="Inference Water and Energy Use",
                publisher="OpenAI",
                year=2026,
                url="https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf",
            ),
        ),
        PuePreset(
            id="uptime-2025-average",
            pue=1.54,
            label="Uptime Institute 2025 survey average",
            evidence="Measured",
            source=PueSource(
                title="Uptime Institute Global Data Center Survey 2025",
                publisher="Uptime Institute",
                year=2025,
                url="https://datacenter.uptimeinstitute.com/rs/711-RIA-145/images/2025.Annual.Survey.Report.pdf",
            ),
        ),
    )
}
DEFAULT_PUE_PRESET: dict[CoolingMode, PuePresetId] = {
    "air": "air-default",
    "liquid": "liquid-default",
}


class CoolingProfile(BaseModel):
    """pue_preset applies one named PUE whatever the mode; None keeps the mode's default."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    mode: CoolingMode
    pue_preset: PuePresetId | None = None

    @property
    def pue(self) -> float:
        return PUE_PRESETS[self.pue_preset or DEFAULT_PUE_PRESET[self.mode]].pue


def with_pue_preset(cooling: CoolingProfile, pue_preset: PuePresetId | None) -> CoolingProfile:
    """A chosen preset replaces the profile's PUE and keeps its mode; None keeps the profile."""
    if pue_preset is None:
        return cooling
    return CoolingProfile(mode=cooling.mode, pue_preset=pue_preset)
