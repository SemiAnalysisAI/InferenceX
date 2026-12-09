"""Shared helpers: cached reads of the public InferenceX API, and least squares."""

import csv
import gzip
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://inferencex.semianalysis.com"
HERE = Path(__file__).parent
CACHE = Path(os.environ.get("POWERX_ANALYSIS_CACHE", HERE / ".cache"))
_last_request = 0.0


def get_json(path: str, params: dict | None = None) -> dict | list:
    """GET a public API path once; later calls read the on-disk copy."""
    global _last_request
    url = BASE_URL + path + ("?" + urllib.parse.urlencode(params) if params else "")
    cached = CACHE / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    time.sleep(max(0.0, _last_request + 1.0 - time.monotonic()))
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "Accept-Encoding": "gzip"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    _last_request = time.monotonic()
    data = json.loads(body)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(data))
    with (CACHE / "requests.log").open("a") as log:
        log.write(f"{time.strftime('%FT%TZ', time.gmtime())} {url}\n")
    return data


def benchmark_models() -> list[str]:
    """Display model names the benchmarks route accepts, from the OpenAPI document."""
    parameters = get_json("/api/openapi.json")["paths"]["/api/v1/benchmarks"]["get"]["parameters"]
    return next(p for p in parameters if p["name"] == "model")["schema"]["enum"]


def power_rows() -> list[dict]:
    """Every strictV2 power-valid benchmark row, all models, latest snapshot."""
    return [
        row
        for model in benchmark_models()
        for row in get_json("/api/v1/benchmarks", {"model": model, "powerValid": "strictV2"})
    ]


def gpu_count(row: dict) -> int:
    """GPUs whose energy is in the row: summed watts over mean watts per GPU."""
    return round(row["metrics"]["avg_total_gpu_power_w"] / row["metrics"]["avg_power_w"])


def client_tokens(metrics: dict) -> tuple[float, float]:
    """Input and output tokens the producer divided window GPU energy by (client record sums)."""
    energy = metrics["total_gpu_energy_j"]
    return energy / metrics["joules_per_input_token"], energy / metrics["joules_per_output_token"]


def active_tokens(tokens_in: float, tokens_out: float, hit_rate: float) -> float:
    """Tokens with cached input weighted zero."""
    return tokens_in * (1 - hit_rate) + tokens_out


def as_columns(points: list[dict]) -> dict:
    return {key: np.array([p[key] for p in points]) for key in points[0]}


def subset(table: dict, mask: np.ndarray) -> dict:
    return {key: values[mask] for key, values in table.items()}


def labels(table: dict, keys: tuple) -> np.ndarray:
    """One " · "-joined label per row from the key columns."""
    return np.array(
        [" · ".join(map(str, values)) for values in zip(*(table[k] for k in keys), strict=True)]
    )


def dummies(names: np.ndarray, drop: int = 1) -> np.ndarray:
    """Indicator columns of a label array, without the first `drop` levels."""
    return (names[:, None] == np.unique(names)[drop:]).astype(float)


def ols(y: np.ndarray, *regressors: np.ndarray, intercept: bool = True) -> dict:
    """Least squares of y on the regressors (1-D columns or 2-D blocks).

    r2 is 1 - SSE/SST about the mean of y, also without an intercept, so a
    proportional and an affine fit of one y are comparable (it can be negative).
    """
    y = np.asarray(y, float)
    design = np.column_stack([np.ones_like(y)] * intercept + list(regressors))
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    sse = float(residual @ residual)
    return {
        "coef": coef,
        "r2": 1 - sse / float(((y - y.mean()) ** 2).sum()),
        "sse": sse,
        "dof": len(y) - rank,
    }


def write_csv(name: str, table: dict | list[dict], fields: tuple | None = None) -> None:
    """Write columns or dict rows to data/<name>.csv with 6 significant figures.

    `fields` selects and orders the columns of dict rows; a row may lack some of them.
    """
    rows = (
        table
        if isinstance(table, list)
        else [dict(zip(table, v, strict=True)) for v in zip(*table.values(), strict=True)]
    )
    path = HERE / "data" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields or rows[0].keys(), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows
        )


def md_table(rows: list[dict], digits: int = 3) -> str:
    """Dict rows as a GitHub Markdown table."""
    lines = [" | ".join(rows[0]), " | ".join("---" for _ in rows[0])]
    lines += [
        " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row.values())
        for row in rows
    ]
    return "\n".join(f"| {line} |" for line in lines)
