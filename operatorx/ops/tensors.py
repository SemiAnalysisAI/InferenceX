from __future__ import annotations

import torch

FLOAT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def plain(dtype: str) -> torch.dtype:
    """The dtype a tensor of this element type is handed over in: its own when that is a float
    type, bf16 when it is a quantized one (quantizing it is the implementation's job)."""
    return FLOAT.get(dtype, torch.bfloat16)


def normal(shape: tuple[int, int], generator: torch.Generator, sigma: float = 1.0,
           dtype: torch.dtype = torch.bfloat16, piece_elements: int = 1 << 27) -> torch.Tensor:
    """N(0, sigma) [rows, cols] in dtype, drawn in row pieces so only one is ever held in fp32."""
    rows, cols = shape
    step = max(1, piece_elements // cols)
    pieces = [(torch.randn(min(step, rows - i), cols, generator=generator, device=generator.device) * sigma).to(dtype)
              for i in range(0, rows, step)]
    return torch.cat(pieces) if pieces else torch.empty(shape, dtype=dtype, device=generator.device)
