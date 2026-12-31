"""GB200 bench shim: when GB200_AR_HOOK=1, run the all-reduce bench on the
server's own 8-rank group the first time init_process_group returns. Never
merge; gated by an env var the recipe sets only for bench runs."""

import os

if os.environ.get("GB200_SGLANG_OVERLAY") == "1":
    try:
        from sglang_overlay import install as install_overlay

        install_overlay()
    except Exception as exc:  # noqa: BLE001
        import traceback

        print("[sglang-overlay] install failed:", repr(exc), flush=True)
        traceback.print_exc()

if os.environ.get("GB200_AR_HOOK") == "1":
    try:
        from gb200_ar_hook import install

        install()
    except Exception as exc:  # noqa: BLE001
        print("[ar-hook] install failed:", repr(exc), flush=True)
