"""Shared test doubles. Import after the caller has put collectivex/bench on sys.path."""
from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import ep_backend


def stub_torch(**attrs):
    """Just enough torch for an adapter to import: dtype names as strings, `torch.compile` passing
    the function through (as a decorator or a call), and a WORLD group. `attrs` add or override."""
    torch = types.ModuleType("torch")
    for name in ("bfloat16", "float32", "int32", "int64", "float8_e4m3fn", "float8_e4m3fnuz"):
        setattr(torch, name, name)
    torch.compile = lambda fn=None, **_: fn if fn is not None else (lambda inner: inner)
    torch._dynamo = types.SimpleNamespace(config=types.SimpleNamespace(cache_size_limit=8))
    dist = types.ModuleType("torch.distributed")
    dist.group = types.SimpleNamespace(WORLD="world")
    torch.distributed = dist
    for name, value in attrs.items():
        setattr(torch, name, value)
    return {"torch": torch, "torch.distributed": dist}


def stub_vllm(torch, ue8m0=False, fnuz=False, native=True, version="0.32.0"):
    """vLLM's block quantize as ep_backend.vllm_timed_quantizer binds it, against a fake `torch`:
    the modules to install, with the calls recorded on `modules["vllm"].quantized`. `native=False`
    leaves the `_C` operator unregistered, as a build without vLLM's extension would."""
    names = (
        "vllm", "vllm.model_executor", "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization", "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.layers.quantization.utils.fp8_utils",
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        "vllm.platforms", "vllm.utils", "vllm.utils.deep_gemm",
    )
    modules = {name: types.ModuleType(name) for name in names}
    for name, module in modules.items():
        module.__path__ = []
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
    vllm = modules["vllm"]
    vllm.__version__, vllm.quantized = version, []

    def per_token_group_quant_fp8(x, group_size, **kwargs):
        vllm.quantized.append((x, group_size, kwargs))
        return f"vllm-q({x})", f"vllm-s({x})"

    dtype = torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
    limit = 224.0 if fnuz else 448.0
    modules[names[5]].per_token_group_quant_fp8 = per_token_group_quant_fp8
    modules[names[6]].get_fp8_min_max = lambda: (-limit, limit)
    modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        fp8_dtype=lambda: dtype, is_cuda_alike=lambda: True)
    modules["vllm.utils.deep_gemm"].is_deep_gemm_e8m0_used = lambda: ue8m0
    torch.ops = types.SimpleNamespace(_C=types.SimpleNamespace(
        **({"per_token_group_fp8_quant": object()} if native else {})))
    return modules


def stub_aiter(version="0.1.9"):
    """AITER's `get_hip_quant` as vLLM's MoRI prepare() calls it; calls land on `.quantized`."""
    aiter = types.ModuleType("aiter")
    aiter.__version__, aiter.quantized = version, []
    aiter.QuantType = types.SimpleNamespace(per_1x128="per_1x128", per_Token="per_Token")

    def get_hip_quant(kind):
        def quantize(x, **kwargs):
            aiter.quantized.append((kind, x, kwargs))
            return f"aiter-q({x})", f"aiter-s({x})"
        return quantize

    aiter.get_hip_quant = get_hip_quant
    return {"aiter": aiter}


def fresh_import(name, modules, also_pop=()):
    """A fresh import of `name` against the fake `modules`, which are withdrawn afterwards: a fake
    torch left in sys.modules makes genuinely torch-dependent tests error instead of skipping."""
    with mock.patch.dict(sys.modules, modules):
        for module in (*also_pop, name):
            sys.modules.pop(module, None)
        return importlib.import_module(name)


# Per-operation device cost in the stub clock (ms). Distinct primes so that any window
# reports a sum unique to the operations it actually brackets.
DISPATCH_MS = 3.0
STAGE_MS = 7.0
COMBINE_MS = 5.0


class _Clock:
    """Stub device clock; only the fake backend's operations advance it."""

    def __init__(self):
        self.now_ms = 0.0

    def advance(self, ms):
        self.now_ms += ms


class _Combined:
    """Just enough combined-output tensor for the chain's final-output capture."""

    def __init__(self, value):
        self.value = value
        self.cloned = False

    def fill_(self, value):
        self.value = value
        return self

    def clone(self):
        detached = _Combined(self.value)
        detached.cloned = True
        return detached


class _ChainBackend(ep_backend.EPBackend):
    """Records the call order and charges each operation a fixed slice of the stub clock."""

    name = "chain-stub"

    def __init__(self, stage_device_work=True, fp8_consume="native", precision="fp8",
                 dispatch_schedule=None):
        self.calls: list[str] = []
        self.consumed: list = []
        self.clock = _Clock()
        self.stage_device_work = stage_device_work
        self.fp8_consume = fp8_consume
        self.precision = precision
        self.device = "cpu"
        # Per-dispatch cost overrides, consumed in order; the constant cost applies after.
        self._dispatch_schedule = list(dispatch_schedule or [])

    def create_buffer(self, spec):  # pragma: no cover - unused
        raise NotImplementedError

    def dispatch(self, problem):
        self.calls.append("dispatch")
        cost = self._dispatch_schedule.pop(0) if self._dispatch_schedule else DISPATCH_MS
        self.clock.advance(cost)
        return types.SimpleNamespace(combine_input=None)

    def stage(self, problem, handle):
        self.calls.append("stage")
        self.clock.advance(STAGE_MS)
        handle.combine_input = "staged-by-stage"

    def combine(self, problem, handle):
        self.calls.append("combine")
        self.consumed.append(handle.combine_input)
        self.clock.advance(COMBINE_MS)
        return _Combined(handle.combine_input)

    def recv_tokens(self, handle):
        return 0

    def inspect_dispatch(self, problem, handle):  # pragma: no cover - unused
        return {}

    def combine_transformed(self, problem, handle, transformed):  # pragma: no cover
        return transformed
