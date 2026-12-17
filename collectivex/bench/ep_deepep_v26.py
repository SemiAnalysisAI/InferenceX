"""deepep-v26: DeepEP V2.6's EPBuffer under vLLM's `deepep_v2` call configuration.

A library row: the vLLM and SGLang images still build V2's ElasticBuffer. V2.6 keeps the
constructor and the dispatch/combine arguments the V2 adapter passes, so this subclass changes only
what V2.5 and V2.6 changed.
"""

from __future__ import annotations

from ep_deepep_v2 import DeepEPV2Backend


class DeepEPV26Backend(DeepEPV2Backend):
    name = "deepep-v26"
    maturity = "candidate"  # no engine image ships V2.6 yet
    # V2.5 removed V1, including the legacy low-latency Buffer and NVSHMEM. EPBuffer has one
    # dispatch for both uses; the no-sync dispatch `normal` already runs is its decode path.
    SUPPORTED_MODES = ("normal",)
    CUDA_GRAPH_MODES = ("normal",)
    kernel_generation = "v26-ep-buffer-vllm-nosync"
    _buffer_class = "EPBuffer"
    _default_source = ""
    _source_patches = ""  # built unpatched
    # vLLM constructs deep_ep.ElasticBuffer, which V2.6 no longer exports: these rows make vLLM's
    # deepep_v2 calls (dispatch flags, ID globalization, async combine) on a buffer it cannot load.
    _engine_contract = "vllm-v2-call-compatible"
    _handle_copy = False  # asserted off since V2.5: handle copying was removed
    # Upstream registers the data window relaxed-ordering itself (#863), so there is no opt-out.
    _window_opt_out = False
