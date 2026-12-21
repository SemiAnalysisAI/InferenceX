"""Render matched controls with opposite answers and a shared timeline."""

import random
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


RATE = 32_000
PROFILES = {"h3": (124, 24), "wan": (81, 16)}


def uniform_indices(count: int) -> list[int]:
    return [(i * (count - 1) + 5) // 10 for i in range(11)]


def _event_starts(rng: random.Random, count: int, quantity: int, visible: bool) -> list[int]:
    samples = uniform_indices(count)
    if visible:
        return sorted(rng.sample(samples[2:-2], quantity))
    sampled = set(samples)
    candidates = [
        start for start in range(5, count - 5) if sampled.isdisjoint(range(start, start + 3))
    ]
    if quantity == 1:
        return [rng.choice(candidates)]
    return list(rng.choice([(a, b) for a in candidates for b in candidates if b - a >= 9]))


def _distractor_moves(rng: random.Random, count: int, pulse: int) -> list[int]:
    phases = [
        [i for i in range(5, count - 5) if i % 6 == phase and (i < pulse - 5 or i > pulse + 7)]
        for phase in range(6)
    ]
    return sorted(
        rng.sample(rng.choice([positions for positions in phases if len(positions) >= 9]), 9)
    )


def _scenes() -> dict[int | None, np.ndarray]:
    y, x = np.ogrid[:216, :384]
    base = np.empty((216, 384, 3), dtype=np.uint8)
    for channel, start, slope in ((0, 11, 28), (1, 17, 21), (2, 29, 14)):
        base[:, :, channel] = start + y // slope
    base[31:33, 34:350] = (41, 60, 78)
    base[184:186, 34:350] = (38, 53, 68)
    for center in (96, 288):
        base[151:155, center - 43 : center + 43] = (42, 62, 78)
        base[156:164, center - 30 : center + 30] = (24, 37, 52)
        distance = (x - center) ** 2 + (y - 108) ** 2
        for radius, color in (
            (42, (7, 13, 24)),
            (36, (55, 79, 97)),
            (32, (18, 29, 43)),
            (27, (93, 117, 130)),
            (23, (46, 58, 67)),
        ):
            base[distance < radius**2] = color
        base[(distance >= 20**2) & (distance < 21**2)] = (79, 97, 106)
    scenes: dict[int | None, np.ndarray] = {None: base}
    for pad, center in ((0, 96), (1, 288)):
        bright = base.copy()
        distance = (x - center) ** 2 + (y - 108) ** 2
        bright[distance < 21**2] = (176, 217, 230)
        bright[distance < 14**2] = (244, 249, 250)
        scenes[pad] = bright
    return scenes


def _write_clip(
    path: Path,
    profile: str,
    events: list[tuple[int, int, int]],
    tone_frame: int | None,
    scenes: dict[int | None, np.ndarray],
    moves: list[int] | None = None,
) -> None:
    count, fps = PROFILES[profile]
    states: list[int | None] = [None] * count
    for pad, start, length in events:
        states[start : start + length] = [pad] * length
    bar_scenes = {}
    if moves is not None:
        for state, scene in scenes.items():
            for side, left in ((0, 5), (1, 199)):
                moved = scene.copy()
                moved[3:29, left : left + 180] = (92, 105, 116)
                bar_scenes[state, side] = moved
    with av.open(str(path), "w") as output:
        video = output.add_stream("libx264", rate=fps)
        video.width, video.height, video.pix_fmt = 384, 216, "yuv420p"
        video.time_base = Fraction(1, fps)
        video.codec_context.sample_aspect_ratio = Fraction(1, 1)
        video.codec_context.gop_size = 1
        video.codec_context.max_b_frames = 0
        video.codec_context.options = {
            "preset": "ultrafast",
            "qp": "0",
            "keyint": "1",
            "min-keyint": "1",
            "scenecut": "0",
            "bframes": "0",
        }
        audio = None
        if profile == "h3":
            audio = output.add_stream("aac", rate=RATE)
            audio.layout, audio.bit_rate = "stereo", 128_000
        side = 0
        for index, state in enumerate(states):
            if moves is not None and index in moves:
                side ^= 1
            pixels = scenes[state] if moves is None else bar_scenes[state, side]
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in video.encode(frame):
                output.mux(packet)
        for packet in video.encode():
            output.mux(packet)
        if audio is not None:
            total = (count * RATE + fps // 2) // fps
            pcm = np.zeros((2, total), dtype=np.float32)
            if tone_frame is not None:
                onset = (tone_frame * RATE + fps // 2) // fps
                duration = RATE // 4
                t = np.arange(duration)
                fade = np.minimum(1, np.minimum(t, duration - 1 - t) / (RATE / 1000))
                tone = (0.25 * fade * np.sin(2 * np.pi * 880 * t / RATE)).astype(np.float32)
                pcm[:, onset : onset + duration] = tone
            for offset in range(0, total, 1024):
                frame = av.AudioFrame.from_ndarray(
                    pcm[:, offset : offset + 1024].copy(), format="fltp", layout="stereo"
                )
                frame.sample_rate, frame.pts = RATE, offset
                frame.time_base = Fraction(1, RATE)
                for packet in audio.encode(frame):
                    output.mux(packet)
            for packet in audio.encode():
                output.mux(packet)


def generate(directory: Path, seed: int):
    rng = random.Random(seed)
    scheduled = []

    def pair(profile, task, visible, yes, no, tones=(None, None), moves=None):
        name = rng.getrandbits(96)
        for answer, events, tone in zip(("yes", "no"), (yes, no), tones):
            row = dict(
                profile=profile,
                task=task,
                visible=visible,
                distraction=bool(moves),
                pair=name,
                answer=answer,
            )
            scheduled.append((row, events, tone, moves))

    for profile, (count, _) in PROFILES.items():
        for task in ("left_flash", "left_first"):
            for visible in (True, False):
                starts = _event_starts(rng, count, 1 if task == "left_flash" else 2, visible)
                yes = [(i, start, rng.choice((2, 3))) for i, start in enumerate(starts)]
                no = [(1 - pad, start, n) for pad, start, n in yes]
                pair(profile, task, visible, yes, no)
                if visible and task == "left_flash":
                    flash = starts[0]

        if profile == "h3":
            starts = rng.sample([s for s in uniform_indices(count)[3:-3] if s != flash], 3)
            for start, offset in zip(starts, (None, 6, -6)):
                task = "audible" if offset is None else "aligned"
                event = [(0, start, rng.choice((2, 3)))]
                tones = (start, None if offset is None else start + offset)
                pair(profile, task, False, event, event, tones)

    for profile, (count, _) in PROFILES.items():
        distractor = random.Random(f"{seed}:distraction:{profile}")
        start = distractor.choice(uniform_indices(count)[2:-2])
        length = distractor.choice((2, 3))
        moves = _distractor_moves(distractor, count, start)
        pair(profile, "left_flash", True, [(0, start, length)], [(1, start, length)], moves=moves)

    rng.shuffle(scheduled)
    scenes = _scenes()
    for i, (row, events, tone, moves) in enumerate(scheduled):
        clip = directory / f"{i}.mp4"
        _write_clip(clip, row["profile"], events, tone, scenes, moves)
        yield row, clip
