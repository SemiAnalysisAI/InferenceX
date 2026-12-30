"""Compare a routed-expert dump's acceptance with the same run's server log.

The dump records, per step, how many rows each request had accepted, so the mean acceptance
length in the capture window is 1 + mean(accepted - 1). The engine logs the same quantity per
logging interval in its `SpecDecoding metrics:` lines (mean acceptance length plus the accepted
and drafted token counts for that interval), with a wall-clock timestamp. Intersecting those
intervals with the dump's own step timestamps gives a same-run comparison at interval grain.

Usage:
    python3 utils/ergo_dump_acceptance.py DUMP.npz SERVER.log [--utc-offset -5]
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys

import numpy as np

LINE = re.compile(
    r"(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}).*?"
    r"Mean acceptance length:\s*([\d.]+).*?"
    r"Accepted:\s*(\d+)\s*tokens,\s*Drafted:\s*(\d+)\s*tokens"
)


def parse_log(paths: list[str], year: int, utc_offset: float) -> list[tuple[float, int, int]]:
    rows: list[tuple[float, int, int]] = []
    for path in paths:
        with open(path, errors="replace") as handle:
            for line in handle:
                match = LINE.search(line)
                if not match:
                    continue
                month, day, hour, minute, second = (int(g) for g in match.groups()[:5])
                stamp = dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.UTC)
                # Log timestamps are local to the driver; utc_offset shifts them to UTC.
                rows.append(
                    (
                        stamp.timestamp() - utc_offset * 3600.0,
                        int(match.group(7)),
                        int(match.group(8)),
                    )
                )
    rows.sort()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dump")
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument(
        "--utc-offset",
        type=float,
        default=0.0,
        help="Hours to add to log timestamps to reach UTC (driver timezone).",
    )
    parser.add_argument("--interval", type=float, default=10.0, help="Logging interval, seconds.")
    parser.add_argument("--slack", type=float, default=15.0, help="Interval edge tolerance.")
    args = parser.parse_args()

    data = np.load(args.dump, allow_pickle=False)
    times = data["step_time_unix"].astype(np.float64)
    steps = np.flatnonzero(data["step_full"])
    times = times[steps]
    start, end = float(times.min()), float(times.max())
    accepted = data["accepted_rows"][steps]
    mean_rows = float(accepted.mean())
    dump_al = 1.0 + mean_rows - 1.0

    rows = parse_log(args.logs, args.year, args.utc_offset)
    if not rows:
        print("no SpecDecoding metrics lines found")
        return 2

    inside = [
        row
        for row in rows
        if start - args.slack <= row[0] <= end + args.interval + args.slack
    ]
    print(f"dump window {dt.datetime.fromtimestamp(start, dt.UTC):%Y-%m-%d %H:%M:%S} .. "
          f"{dt.datetime.fromtimestamp(end, dt.UTC):%H:%M:%S} UTC, {len(steps)} steps")
    print(f"log lines {len(rows)} total, {len(inside)} in window "
          f"({dt.datetime.fromtimestamp(rows[0][0], dt.UTC):%H:%M:%S} .. "
          f"{dt.datetime.fromtimestamp(rows[-1][0], dt.UTC):%H:%M:%S} UTC)")
    print(f"dump mean acceptance length {dump_al:.3f} "
          f"(accepted rows {mean_rows:.3f} per request-step)")
    if not inside:
        print("FAIL: no log interval overlaps the capture window; check --utc-offset")
        return 1

    total_accepted = sum(row[1] for row in inside)
    total_drafted = sum(row[2] for row in inside)
    if not total_drafted:
        print("FAIL: window has no drafted tokens")
        return 1
    log_al = 1.0 + total_accepted / total_drafted
    plain = sum(1.0 + row[1] / row[2] for row in inside) / len(inside) if all(r[2] for r in inside) else float("nan")
    delta = (dump_al - log_al) / log_al * 100.0
    print(f"log acceptance length over the window {log_al:.3f} "
          f"(unweighted interval mean {plain:.3f}, accepted {total_accepted}, drafted {total_drafted})")
    print(f"delta {delta:+.2f}% (limit 3%)")
    print("PASS" if abs(delta) <= 3.0 else "FAIL")
    return 0 if abs(delta) <= 3.0 else 1


if __name__ == "__main__":
    sys.exit(main())
