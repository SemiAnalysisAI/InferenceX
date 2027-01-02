import os
import random
from typing import Any

import datasets

LETTERS = "ABCD"


def process_docs(
    dataset: datasets.Dataset, n_repeats: int = 2, seed: int = 3407
) -> datasets.Dataset:
    """Return dataset repeated n_repeats times with answers shuffled into A to D by seed.

    Questions and options are stripped. Each row gets its correct letter in answer and its repeat index in repeat_id.
    """
    rng = random.Random(seed)  # noqa: S311
    docs = list(dataset)

    rows = []
    for r in range(n_repeats):
        for doc in docs:
            base_choices = [
                doc[key].strip()
                for key in (
                    "Correct Answer",
                    "Incorrect Answer 1",
                    "Incorrect Answer 2",
                    "Incorrect Answer 3",
                )
            ]
            perm = rng.sample(range(4), 4)

            new_choices = [base_choices[j] for j in perm]
            correct_letter = LETTERS[perm.index(0)]

            new_doc = dict(doc)
            new_doc["Question"] = doc["Question"].strip()
            new_doc["A"], new_doc["B"], new_doc["C"], new_doc["D"] = new_choices
            new_doc["answer"] = correct_letter
            new_doc["repeat_id"] = r
            rows.append(new_doc)

    return datasets.Dataset.from_list(rows)


def mmmu_pro_docs(
    dataset: datasets.Dataset, per_subject: int = 13, seed: int = 3407
) -> datasets.Dataset:
    """Return the same per_subject questions of every subject each time; a larger count adds to them."""
    per_subject = int(os.environ.get("MMMU_PER_SUBJECT", per_subject))
    by_subject: dict[str, list[int]] = {}
    for index, subject in enumerate(dataset["subject"]):
        by_subject.setdefault(subject, []).append(index)
    rng = random.Random(seed)  # noqa: S311
    chosen = []
    for _, indices in sorted(by_subject.items()):
        chosen += rng.sample(indices, len(indices))[:per_subject]
    return dataset.select(chosen)


def mmmu_pro_image(doc: dict[str, Any]) -> list[Any]:
    """Return the question's screenshot, without the alpha channel servers disagree on."""
    image = doc["image"].convert("RGB")
    small = image.resize((max(image.width // 4, 1), max(image.height // 4, 1)))
    return [small.resize(image.size)]
