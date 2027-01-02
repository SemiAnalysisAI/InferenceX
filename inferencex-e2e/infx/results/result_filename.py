"""Bound artifact basenames without losing recipe or point identity."""

from __future__ import annotations

import argparse
import os

from infx.core.names import compact, point_filename


def result_stem(base: str, fingerprint: str = "") -> str:
    """Return the result basename for ``base`` and an optional recipe ``fingerprint``, capped at 120 bytes."""
    value = base + (f"_recipe-{fingerprint}" if fingerprint else "")
    return compact(value, 120)


def main() -> None:
    """Print a point filename for ``--point``, else the result stem from RESULT_FILENAME_BASE."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--point", nargs=6, metavar=("STEM", "CONFIG", "CONC", "GPUS", "CTX", "GEN")
    )
    args = parser.parse_args()
    print(
        point_filename(*args.point)
        if args.point
        else result_stem(
            os.environ["RESULT_FILENAME_BASE"], os.environ.get("RECIPE_FINGERPRINT", "")
        )
    )


if __name__ == "__main__":
    main()
