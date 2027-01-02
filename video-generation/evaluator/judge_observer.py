"""Read the two pads and the synthetic stereo tone without the answer key."""

from pathlib import Path

import av
import numpy as np


def _pad(frame: av.VideoFrame) -> str:
    gray = frame.to_ndarray(format="gray")
    if gray.shape != (216, 384):
        raise ValueError("expected a 384x216 control")
    left, right = (np.median(gray[104:113, x - 4 : x + 5]) for x in (96, 288))
    if left < 90 and right < 90:
        return "off"
    if left > 180 and right < 90:
        return "left"
    if left < 90 and right > 180:
        return "right"
    return "unknown"


def _sound(path: Path) -> tuple[str, float | None]:
    peak = None
    with av.open(path) as source:
        if not source.streams.audio:
            return "unknown", None
        for frame in source.decode(audio=0):
            if frame.format.name != "fltp" or frame.pts is None:
                raise ValueError("expected timestamped planar float samples")
            level = np.abs(frame.to_ndarray()).max(axis=0)
            peak = max(peak or 0, float(level.max()))
            loud = np.flatnonzero(level > 0.04)
            if len(loud):
                return "yes", frame.time + int(loud[0]) / frame.sample_rate
    return ("no" if peak is not None and peak < 0.002 else "unknown"), None


def observe(task: str, files: list[Path], fps: int) -> str:
    if task in ("audible", "aligned"):
        if len(files) != 1:
            return "unknown"
        audible, onset = _sound(files[0])
        if task == "audible":
            return audible
        if onset is None:
            return "unknown"

    episodes = []
    previous = "off"
    for file in files:
        with av.open(file) as source:
            for frame in source.decode(video=0):
                pad = _pad(frame)
                if pad == "unknown":
                    return "unknown"
                if pad != "off" and pad != previous:
                    episodes.append((pad, frame.time))
                previous = pad

    sides = tuple(side for side, _ in episodes)
    if task == "aligned" and sides == ("left",):
        return "yes" if abs(episodes[0][1] - onset) <= 1 / fps else "no"
    if task == "left_flash" and sides in (("left",), ("right",)):
        return "yes" if sides[0] == "left" else "no"
    if task == "left_first" and sides in (("left", "right"), ("right", "left")):
        return "yes" if sides[0] == "left" else "no"
    return "unknown"
