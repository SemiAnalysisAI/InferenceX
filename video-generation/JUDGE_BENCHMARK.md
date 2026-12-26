# VideoGenX event benchmark for automated judges

Can a video judge tell two opposite events apart? If it gets identical inputs for
both, can it withhold an answer? `vgx-events-1` is an offline development set
for testing those two behaviors. It has no effect on sweeps, delivery checks,
reference scores or rankings.

## Run locally

From `video-generation`, use Python 3.12 with the dependencies in
[pyproject.toml](pyproject.toml). No model, network service or GPU is required.

```bash
suite=$(python -m evaluator.judge_benchmark build events --seed 17)
python -m evaluator.judge_benchmark observe events/uniform > predictions.json
python -m evaluator.judge_benchmark score events uniform predictions.json --suite-sha256 "$suite"
```

Use a new directory for each build. Save the suite digest and archive the files.
The seed determines event timing, but different encoder builds can produce
different bytes. Scores are comparable on the same suite and track.

## What changes within a pair

Each pair has a yes clip and a no clip. The synthetic 384 × 216 controls use
H3 timing (124 frames at 24 fps, with stereo AAC) or Wan timing (81 at 16 fps,
silent). Neither model generated these scenes.

- One pad lights up, or both light up in sequence. Swap left and right while
  holding the onset times and pulse widths fixed. Place pulses on or between
  uniform sample points. In a separate pair, move a background bar nine times
  while the target pulse remains on a sample point.
- Keep the picture fixed. Mute a tone, or move its onset 250 ms before or
  after a light. The alignment tolerance is one video frame.

The build reads the encoded controls back before issuing a key. The
[reference observer](evaluator/judge_observer.py) reads pad brightness and
the first loud audio sample. It sees no answer key. It must recover both
answers where expected and abstain on byte-identical inputs elsewhere.

| Track | Input per request | Steady background pairs resolved | Moving background | Tone and timing |
| --- | --- | ---: | ---: | ---: |
| `uniform` | 11 equally spaced JPEGs with frame indices | 4/8 | 2/2 | 0/3 |
| `changes` | 11 JPEGs with frame indices, favoring the largest adjacent changes in brightness | 8/8 | 0/2 | 0/3 |
| `full` | Original MP4 with all frames and available audio | 8/8 | 2/2 | 3/3 |

These are reference observer counts on deliberately balanced controls. They
do not estimate how often an event occurs or a model misses it in natural
video. Both JPEG tracks include the endpoints. Selecting by change examines
every frame, so equal image counts do not imply equal processing costs.

### A limit on sparse observations

For a fixed sampling schedule including both endpoints, the longest run of
unseen frames is the largest gap between adjacent indices minus one.
With 11 uniform samples, an entire 12-frame H3 event or 7-frame Wan event
can fall in a gap.

To hit every possible run of `k` frames in a clip of
`N` frames requires at least `1 + ceil((N - 1) / k)` samples with no gap
larger than `k`. Capturing one frame of an event does not establish its order,
duration or meaning.

## Evaluate another judge

Record the suite digest, track, judge revision, prompt, preprocessing and
retry policy before the run. Give the judge just the question and media for
one request at a time. For JPEGs, preserve order and use `indices / fps`
for times. Keep `key.json`, other tracks, the seed and the other requests
out of the judge's context.

Each track's `inputs.json` maps opaque IDs to requests. Identical
observations in a track share an ID and get one response. Replace the
observer output with a JSON object mapping each ID to `"yes"`, `"no"` or
`"unknown"`. Leave failed requests out. Retain raw answers and record
elapsed time, cost, failures and repeat disagreements separately.

## Read the score

The scorer checks the saved suite digest, input IDs and media hashes.
`requests` counts distinct inputs. Each of the 13 pairs contributes two
cases to `total` and its profile/task group, including any missing answers.

- For observable cases, `true_yes` and `true_no` count correct answers.
  `false_yes` and `false_no` count incorrect answers. `abstained` counts
  explicit unknowns. `pairs_correct` requires both opposing answers.
- For identical inputs, even a lucky guess counts as `unsupported` on both
  cases. An explicit unknown counts as `withheld` on both.
- `missing` counts every case with no response. It never earns credit.

Report these counts together. A judge that always abstains resolves zero
pairs. A judge that always says yes also resolves zero pairs.

This public set can be memorized. Changing the seed varies timing but adds
no new kind of action. Before using a judge to decide a production question,
test it on held-out scenes with independently known answers for that question.
Pad order does not establish natural action recognition, and tone alignment
does not establish speech or lip sync.
