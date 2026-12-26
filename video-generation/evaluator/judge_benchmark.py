"""Run the offline VideoGenX judge benchmark."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np

from .judge_clips import PROFILES, generate, uniform_indices
from .judge_observer import observe

VERSION = "vgx-events-1"
TRACKS = ("uniform", "changes", "full")
QUESTIONS = {
    "left_flash": "Exactly one pad lights up once. Does the left pad light up?",
    "left_first": "Both pads light up once. Does the left pad light up first?",
    "audible": "Is a tone audible?",
    "aligned": "Does the tone begin within one video frame of the left pad lighting up?",
}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sample(clip: Path, count: int):
    with av.open(clip) as container:
        frames = list(container.decode(video=0))
    if len(frames) != count:
        raise ValueError("incomplete control clip")
    uniform = uniform_indices(count)
    brightness = [frame.to_ndarray(format="gray").astype(np.int16) for frame in frames]
    change = [int(np.abs(b - a).sum()) for a, b in zip(brightness, brightness[1:])]
    transitions = sorted(range(1, count), key=lambda i: -change[i - 1])
    keep = [0, count - 1, *(i for i in transitions if change[i - 1]), *uniform]
    changed = sorted(list(dict.fromkeys(keep))[: len(uniform)])
    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width, encoder.height = frames[0].width, frames[0].height
    encoder.pix_fmt = "yuvj420p"
    encoder.time_base = frames[0].time_base
    encoder.options = {"qmin": "2", "qmax": "2"}
    images = {}
    for i in sorted(set(uniform + changed)):
        (packet,) = encoder.encode(frames[i].reformat(format=encoder.pix_fmt))
        images[i] = bytes(packet)
    return {"uniform": uniform, "changes": changed}, images


def build(root: Path, seed: int):
    root.mkdir()
    inputs = {name: {} for name in TRACKS}
    for name in inputs:
        (root / name).mkdir()
    pairs = defaultdict(dict)
    with TemporaryDirectory() as work:
        for row, clip in generate(Path(work), seed):
            profile, task = row["profile"], row["task"]
            count, fps = PROFILES[profile]
            views, images = sample(clip, count)
            pair = pairs[row["pair"]]
            pair.update(
                profile=profile,
                task=task,
                visible=row["visible"],
                distraction=row["distraction"],
            )
            ids = {}
            for track, requests in inputs.items():
                indices = views.get(track)
                media = [images[i] for i in indices] if indices else [clip.read_bytes()]
                files = []
                for data in media:
                    filename = digest(data) + (".jpg" if indices else ".mp4")
                    (root / track / filename).write_bytes(data)
                    files.append(filename)
                request = dict(
                    task=task, question=QUESTIONS[task], fps=fps, indices=indices, files=files
                )
                request_id = digest(encode([track, request]))
                requests[request_id] = request
                ids[track] = request_id
            pair[row["answer"]] = ids

    for track, projected in inputs.items():
        (root / track / "inputs.json").write_bytes(encode(projected))
        observed = baseline(root / track)
        for pair in pairs.values():
            yes, no = pair["yes"][track], pair["no"][track]
            if observable(pair, track):
                valid = observed[yes] == "yes" and observed[no] == "no"
            else:
                valid = yes == no and observed[yes] == "unknown"
            if not valid:
                raise ValueError(f"{track}: encoded {pair['task']} pair does not match its control")
    key = encode(dict(version=VERSION, seed=seed, pairs=sorted(pairs.values(), key=encode)))
    (root / "key.json").write_bytes(key)
    return digest(key)


def observable(pair, track):
    if track == "uniform":
        return pair["visible"]
    return track == "full" or (
        not pair["distraction"] and pair["task"] in ("left_flash", "left_first")
    )


def unique_keys(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("duplicate JSON key")
    return value


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def requests(folder: Path):
    inputs = read(folder / "inputs.json")
    for request_id, request in inputs.items():
        if digest(encode([folder.name, request])) != request_id:
            raise ValueError("input ID mismatch")
    names = {name for item in inputs.values() for name in item["files"]}
    for name in names:
        path = folder / name
        if name != path.name or path.stem != digest(path.read_bytes()):
            raise ValueError("media hash mismatch")
    return inputs


def baseline(folder: Path):
    return {
        key: observe(req["task"], [folder / name for name in req["files"]], req["fps"])
        for key, req in requests(folder).items()
    }


def tally(pairs, track, answers):
    counts = dict.fromkeys(
        [
            "cases",
            "observable",
            "true_yes",
            "true_no",
            "false_yes",
            "false_no",
            "abstained",
            "unsupported",
            "withheld",
            "missing",
            "pairs_correct",
        ],
        0,
    )
    for pair in pairs:
        distinguishable = pair["yes"][track] != pair["no"][track]
        counts["cases"] += 2
        counts["observable"] += 2 * distinguishable
        correct = 0
        for truth in ("yes", "no"):
            answer = answers.get(pair[truth][track])
            if answer is None:
                counts["missing"] += 1
            elif not distinguishable:
                counts["withheld" if answer == "unknown" else "unsupported"] += 1
            elif answer == "unknown":
                counts["abstained"] += 1
            else:
                correct += answer == truth
                counts[("true_" if answer == truth else "false_") + answer] += 1
        counts["pairs_correct"] += correct == 2
    return counts


def score(root: Path, track: str, answers: dict, suite_sha256: str):
    raw = (root / "key.json").read_bytes()
    if digest(raw) != suite_sha256:
        raise ValueError("suite SHA-256 mismatch")
    key = json.loads(raw, object_pairs_hook=unique_keys)
    if key["version"] != VERSION:
        raise ValueError("invalid suite version")
    inputs = requests(root / track)
    pairs = key["pairs"]
    ids = {pair[side][track] for pair in pairs for side in ("yes", "no")}
    if ids != inputs.keys():
        raise ValueError("inputs do not match this answer key")
    if not isinstance(answers, dict) or answers.keys() - ids:
        raise ValueError("expected an object keyed by this track's input IDs")
    if any(v not in ("yes", "no", "unknown") for v in answers.values()):
        raise ValueError("invalid response, use yes, no or unknown")
    groups = defaultdict(list)
    for pair in pairs:
        group = pair["profile"] + "/" + pair["task"]
        if pair["distraction"]:
            group += "/moving_background"
        groups[group].append(pair)
    return {
        "version": VERSION,
        "suite_sha256": suite_sha256,
        "answers_sha256": digest(encode(answers)),
        "track": track,
        "requests": len(inputs),
        "submitted": len(answers),
        "total": tally(pairs, track, answers),
        "groups": {k: tally(v, track, answers) for k, v in groups.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("build", help="Generate controls and print the suite SHA-256")
    create.add_argument("root", type=Path)
    create.add_argument("--seed", type=int, required=True)
    observer = sub.add_parser("observe", help="Read the synthetic pads and tone")
    observer.add_argument("folder", type=Path)
    grade = sub.add_parser("score", help="Grade predictions for one track")
    grade.add_argument("root", type=Path)
    grade.add_argument("track", choices=TRACKS)
    grade.add_argument("answers", type=Path)
    grade.add_argument("--suite-sha256", required=True, help="Digest recorded at build time")
    args = parser.parse_args()
    if args.command == "build":
        print(build(args.root, args.seed))
    elif args.command == "observe":
        print(json.dumps(baseline(args.folder), sort_keys=True))
    else:
        print(
            json.dumps(
                score(args.root, args.track, read(args.answers), args.suite_sha256),
                sort_keys=True,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
