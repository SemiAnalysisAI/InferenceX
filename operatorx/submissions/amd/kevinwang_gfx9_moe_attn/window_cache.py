"""vLLM reads this cache in the platform's FP8 format, FNUZ on gfx942; amd/vllm writes it in OCP."""
import torch

from submissions.amd.vllm import attention


def inputs(eng, module, seen: dict, t: dict, a: dict) -> None:
    # the empty batch lets amd/vllm's loader write a ratio-128 layer's cached rows
    from vllm.models.deepseek_v4.common.ops.cache_utils import quantize_and_insert_k_cache
    from vllm.platforms import current_platform
    attention._dsv4_inputs(eng, module, seen, t, {**a, "batch": {"groups": []}})
    window, rows = module.swa_cache_layer, t["window_kv"]
    cache = window.kv_cache
    if cache.dtype != torch.uint8 or not len(rows) or not current_platform.is_fp8_fnuz():
        return
    slots, per = attention._paged(eng, seen["blocks"], window.prefix, t["window_request"], t["window_positions"])
    quantize_and_insert_k_cache(rows.to(torch.bfloat16).contiguous(), cache.view(cache.shape[0], -1),
                                slots.contiguous(), block_size=per, use_fnuz=True)
