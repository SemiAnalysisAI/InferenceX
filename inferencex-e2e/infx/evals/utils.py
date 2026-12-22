import random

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
