"""Golden curve identities: which runs select a curve, how it was collected, and the audit.

``identities.yaml`` gives every curve a ``select`` block, which ``select_curve`` matches against
a run's speculative config, and a ``collection`` block, which ``compare`` checks a run against.
The curve file name is derived from the identity (``canonical_name``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from infx import yamlio

IDENTITY_DIR = Path(__file__).resolve().parent
IDENTITIES_STEM = "identities"
SOURCES = ("explicit", "documented", "assumed", "default", "unknown")
FACTS = (
    "draft_sample", "verify", "adaptive", "topology",
    "draft_precision", "draft_kv_cache_dtype", "kv_cache_dtype",
)  # fmt: skip
ENGINES = ("vllm", "sglang", "trtllm", "atom", "tilert", "tokenspeed")
METHODS = ("mtp", "eagle3", "dspark", "dflash")
DRAFT_FAMILIES = ("default", "gqa")
SAMPLERS = ("greedy", "probabilistic")
VERIFIERS = ("standard", "block", "relaxed", "fly")
# Spellings of one KV cache dtype; "auto" leaves the engine default.
DTYPE_ALIASES = {"fp8_e4m3": "fp8", "bfloat16": "bf16", "auto": None}
# A Hugging Face cache path names its repo as models--<org>--<name>.
HF_CACHE_REPO = re.compile(r"models--([^/]+)--([^/]+)")


@dataclass(frozen=True)
class Fact:
    """A drafting or verification setting and how it is known; null when default or unknown."""

    value: Any
    source: str

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"Fact source {self.source!r} is not one of {', '.join(SOURCES)}")
        if (self.value is None) != (self.source in ("default", "unknown")):
            raise ValueError(
                "A fact has a null value exactly when its source is default or unknown"
            )

    @property
    def known(self) -> bool:
        return self.value is not None

    def render(self) -> str:
        return self.source if not self.known else f"{self.value} ({self.source})"


@dataclass(frozen=True)
class Collection:
    """How drafting and verification ran, for a curve's collection or for a launch."""

    engine: str
    draft: str
    draft_sample: Fact
    verify: Fact
    adaptive: Fact
    topology: Fact
    draft_precision: Fact
    draft_kv_cache_dtype: Fact
    kv_cache_dtype: Fact


@dataclass(frozen=True)
class Selector:
    """The runs that select a curve."""

    model_prefixes: tuple[str, ...]
    method: str
    engine: str | None = None
    draft: str | None = None
    draft_family: str | None = None
    draft_sample: str | None = None
    verify: str | None = None
    draft_kv_cache_dtype: str | None = None

    @property
    def specificity(self) -> int:
        return sum(
            key is not None
            for key in (
                self.engine,
                self.draft,
                self.draft_family,
                self.draft_sample,
                self.verify,
                self.draft_kv_cache_dtype,
            )
        )


@dataclass(frozen=True)
class CurveIdentity:
    name: str
    select: Selector
    collection: Collection
    provisional: bool = False


@dataclass(frozen=True)
class Finding:
    """One way a run differs from its curve's collection.

    ``kind`` is ``mismatch`` (both values known and different), ``unverified`` (either side
    is an engine default or unknown, and they are not the same engine's default),
    ``adaptive`` (the run adapts verification, so no fixed-k curve applies), ``provisional``
    (the curve was not measured for this model) or ``engine``.
    """

    kind: str
    field: str
    run: str
    curve: str

    def as_list(self) -> list[str]:
        return [self.kind, self.field, self.run, self.curve]


def normalize_method(model_prefix: str, method: str, engine: str | None = None) -> str:
    """The identity vocabulary's method for an engine's method name.

    SGLang names a model-native MTP head EAGLE or NEXTN; MiniMax-M3's EAGLE head and TRT-LLM's
    Eagle one-model drafter are EAGLE3.
    """
    method = method.lower()
    if method == "eagle" and engine == "trtllm":
        return "eagle3"
    if method in ("eagle", "nextn"):
        return "eagle3" if model_prefix == "minimaxm3" else "mtp"
    return method


def draft_family(draft_model: str) -> str:
    return "gqa" if "gqa" in draft_model.lower() else "default"


def normalize_kv_dtype(dtype: Any) -> str | None:
    """A KV cache dtype in the identity vocabulary; None for the engine default."""
    if not isinstance(dtype, str):
        return dtype
    return DTYPE_ALIASES.get(dtype.lower(), dtype.lower())


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.rsplit("/", 1)[-1].lower()).strip("-")


def draft_slug(draft_model: str) -> str:
    """The draft repo's name as ``_slug`` spells it, for a repo id, a local copy or an HF cache
    snapshot path."""
    draft_model = draft_model.rstrip("/")
    if cached := HF_CACHE_REPO.search(draft_model):
        draft_model = cached[2]
    return _slug(draft_model)


def canonical_name(model: str, identity: CurveIdentity) -> str:
    """``<model>__<method>__<draft>__<draft_sample>-<verify>``, "default" for unset settings,
    with ``__draft-kv-<dtype>`` and ``__<engine>`` when the curve selects on them."""
    collection = identity.collection
    parts = [
        _slug(model),
        identity.select.method,
        _slug(collection.draft),
        "-".join(
            str(fact.value) if fact.source == "explicit" else "default"
            for fact in (collection.draft_sample, collection.verify)
        ),
    ]
    if identity.select.draft_kv_cache_dtype:
        parts.append(f"draft-kv-{identity.select.draft_kv_cache_dtype}")
    if identity.select.engine:
        parts.append(identity.select.engine)
    return "__".join(parts)


def _fact(field: str, data: Any) -> Fact:
    if not isinstance(data, Mapping) or set(data) != {"value", "source"}:
        raise ValueError(f"{field} must be {{value, source}}")
    return Fact(data["value"], data["source"])


def parse_identity(name: str, data: Any) -> CurveIdentity:
    """One curve's identity from ``identities.yaml``, or ValueError naming the curve."""
    try:
        if not isinstance(data, Mapping):
            raise ValueError("an identity must be a mapping")
        select, collection = data["select"], data["collection"]
        prefixes = tuple(select["model_prefixes"])
        selector = Selector(
            model_prefixes=prefixes,
            method=select["method"],
            engine=select.get("engine"),
            draft=select.get("draft"),
            draft_family=select.get("draft_family"),
            draft_sample=select.get("draft_sample"),
            verify=select.get("verify"),
            draft_kv_cache_dtype=select.get("draft_kv_cache_dtype"),
        )
        if not prefixes or selector.method not in METHODS:
            raise ValueError("select needs model_prefixes and a known method")
        if selector.engine is not None and selector.engine != collection["engine"]:
            raise ValueError("select engine must equal the collection's engine")
        if selector.draft is not None and selector.draft != collection["draft"]:
            raise ValueError("select draft must equal the collection's draft")
        if selector.draft_family not in (None, *DRAFT_FAMILIES):
            raise ValueError(f"draft_family must be one of {', '.join(DRAFT_FAMILIES)}")
        if selector.draft_sample not in (None, *SAMPLERS):
            raise ValueError(f"select draft_sample must be one of {', '.join(SAMPLERS)}")
        if selector.verify not in (None, *VERIFIERS):
            raise ValueError(f"select verify must be one of {', '.join(VERIFIERS)}")
        dtype = selector.draft_kv_cache_dtype
        if dtype is not None and normalize_kv_dtype(dtype) != dtype:
            raise ValueError("select draft_kv_cache_dtype must be a normalized dtype such as fp8")
        identity = CurveIdentity(
            name=name,
            select=selector,
            collection=Collection(
                engine=collection["engine"],
                draft=collection["draft"],
                **{field: _fact(field, collection[field]) for field in FACTS},
            ),
            provisional=data.get("provisional", False) is True,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid identity of golden curve {name}: {error}") from error
    if identity.collection.engine not in ENGINES:
        raise ValueError(f"Identity of {name} names unknown engine {identity.collection.engine!r}")
    return identity


def load_identities(golden_dir: Path = IDENTITY_DIR) -> dict[str, CurveIdentity]:
    """Every curve identity in ``golden_dir``'s ``identities.yaml``, by curve name."""
    path = golden_dir / f"{IDENTITIES_STEM}.yaml"
    if not path.is_file():
        raise ValueError(f"No committed golden curve identities {path.name} in {golden_dir}")
    data = yamlio.safe_load(path.read_text())
    if not isinstance(data, Mapping):
        raise ValueError(f"{IDENTITIES_STEM}.yaml must map curve names to identities")
    return {str(name): parse_identity(str(name), value) for name, value in data.items()}


def _selects(
    selector: Selector,
    model_prefix: str,
    spec: Mapping[str, Any],
    verify: str | None,
    engine: str | None = None,
) -> bool:
    if model_prefix not in selector.model_prefixes:
        return False
    if normalize_method(model_prefix, str(spec.get("method", "")), engine) != selector.method:
        return False
    if selector.engine and engine != selector.engine:
        return False
    if selector.draft and draft_slug(str(spec.get("model") or "")) != draft_slug(selector.draft):
        return False
    if selector.draft_family and draft_family(str(spec.get("model", ""))) != selector.draft_family:
        return False
    if selector.verify and verify != selector.verify:
        return False
    if (
        selector.draft_kv_cache_dtype
        and normalize_kv_dtype(spec.get("kv_cache_dtype")) != selector.draft_kv_cache_dtype
    ):
        return False
    return not selector.draft_sample or spec.get("draft_sample_method") == selector.draft_sample


def select_curve(
    model_prefix: str,
    spec: Mapping[str, Any],
    golden_dir: Path = IDENTITY_DIR,
    verify: str | None = None,
    engine: str | None = None,
) -> str:
    """The most specific curve whose ``select`` block matches, or ValueError.

    ``verify`` and ``engine`` are None when unknown; an unknown value matches only curves that
    do not select on it. Ties for the most specific match are an error.
    """
    identities = load_identities(golden_dir).values()
    matches = [i for i in identities if _selects(i.select, model_prefix, spec, verify, engine)]
    if matches:
        best = max(i.select.specificity for i in matches)
        names = [i.name for i in matches if i.select.specificity == best]
        if len(names) == 1:
            return names[0]
        method = normalize_method(model_prefix, str(spec.get("method", "")), engine)
        raise ValueError(f"{model_prefix} {method} matches several golden curves: {names}")
    method = normalize_method(model_prefix, str(spec.get("method", "")), engine)
    near = [
        i.select
        for i in identities
        if model_prefix in i.select.model_prefixes and i.select.method == method
    ]
    if near:
        options = "; ".join(
            ", ".join(
                f"{key}={value}"
                for key, value in (
                    ("engine", s.engine),
                    ("draft", s.draft),
                    ("draft_family", s.draft_family),
                    ("draft_sample", s.draft_sample),
                    ("verify", s.verify),
                    ("draft_kv_cache_dtype", s.draft_kv_cache_dtype),
                )
                if value
            )
            for s in near
        )
        raise ValueError(
            f"No {model_prefix} {method} golden curve for engine {engine!r}, draft model "
            f"{spec.get('model')!r}, draft sampling {spec.get('draft_sample_method')!r} and "
            f"verify {verify!r}; curves need {options}"
        )
    raise ValueError(f"No golden curve for model prefix {model_prefix!r} and method {method!r}")


def compare(run: Collection, curve: CurveIdentity) -> list[Finding]:
    """Where ``run`` differs from ``curve``'s collection, in field order."""
    theirs_all = curve.collection
    same_engine = run.engine == theirs_all.engine
    findings = []
    if run.adaptive.value is True:
        findings.append(
            Finding("adaptive", "adaptive", run.adaptive.render(), theirs_all.adaptive.render())
        )
    for field in FACTS:
        mine, theirs = getattr(run, field), getattr(theirs_all, field)
        if field == "adaptive" and mine.value is True:
            continue
        if mine.known and theirs.known:
            if mine.value != theirs.value:
                findings.append(Finding("mismatch", field, mine.render(), theirs.render()))
        elif not (same_engine and mine.source == theirs.source == "default"):
            findings.append(Finding("unverified", field, mine.render(), theirs.render()))
    if curve.provisional:
        findings.append(Finding("provisional", "values", "-", "not measured for this model"))
    if not same_engine:
        findings.append(Finding("engine", "engine", run.engine, theirs_all.engine))
    return findings
