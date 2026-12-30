import torch

INT_OF_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def compare_tensor(old: torch.Tensor, new: torch.Tensor) -> dict:
    result = {"shape": list(old.shape), "dtype": str(old.dtype), "values": old.numel()}
    if old.shape != new.shape or old.dtype != new.dtype:
        return result | {
            "status": "FAIL",
            "reason": f"new is {list(new.shape)} {new.dtype}",
            "mismatches": None,
            "largest_difference": None,
        }
    equal = torch.equal(old, new)
    differs = old != new
    wide = torch.float64 if old.is_floating_point() else torch.int64
    gap = (old[differs].to(wide) - new[differs].to(wide)).abs()
    # A NaN on either side has no distance; the mismatch count still includes it.
    finite = gap[~gap.isnan()] if old.is_floating_point() else gap
    bits = INT_OF_SIZE[old.element_size()]
    result |= {
        "mismatches": int(differs.sum()),
        "largest_difference": float(finite.max()) if finite.numel() else None,
        # Counts sign-of-zero changes, which torch.equal accepts.
        "bit_mismatches": int((old.view(bits) != new.view(bits)).sum()),
        "nonfinite": int((~old.isfinite()).sum() + (~new.isfinite()).sum())
        if old.is_floating_point()
        else 0,
        "status": "PASS" if equal else "FAIL",
    }
    if not equal:
        result["reason"] = "values differ"
    elif not old.numel() or not bool(old.any()):
        # Two arms that both wrote nothing would compare equal.
        result |= {"status": "FAIL", "reason": "output is empty or all zero"}
    return result


def compare_outputs(old: dict, new: dict) -> dict:
    results = {}
    for name in sorted(old.keys() | new.keys()):
        if name not in old or name not in new:
            missing = "old" if name not in old else "new"
            results[name] = {
                "status": "FAIL",
                "reason": f"missing from the {missing} arm",
                "mismatches": None,
                "largest_difference": None,
            }
        else:
            results[name] = compare_tensor(old[name], new[name])
    return results


def corrupted(outputs: dict) -> tuple[dict, str]:
    """Return a copy of ``outputs`` with one bit of one value changed, and the changed name."""
    name = max(outputs, key=lambda key: outputs[key].numel())
    changed = outputs[name].clone()
    bits = changed.view(INT_OF_SIZE[changed.element_size()]).view(-1)
    index = int(torch.nonzero(changed.view(-1))[0])
    bits[index] ^= 1
    return {**outputs, name: changed}, name
