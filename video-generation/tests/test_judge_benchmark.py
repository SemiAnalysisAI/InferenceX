import pytest

from evaluator.judge_benchmark import baseline, build, read, score


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    root = tmp_path_factory.mktemp("judge") / "suite"
    return root, build(root, 17)


@pytest.mark.parametrize(
    ("track", "steady", "moving", "sound"),
    [("uniform", 2, 1, 0), ("changes", 4, 0, 0), ("full", 4, 1, 3)],
)
def test_encoded_controls_preserve_or_erase_the_event(suite, track, steady, moving, sound):
    root, sha = suite
    result = score(root, track, baseline(root / track), sha)
    groups = result["groups"]
    for profile in ("h3", "wan"):
        assert groups[f"{profile}/left_first"]["pairs_correct"] == steady // 2
        assert groups[f"{profile}/left_flash"]["pairs_correct"] == steady // 2
        assert groups[f"{profile}/left_flash/moving_background"]["pairs_correct"] == moving
    assert groups["h3/audible"]["pairs_correct"] + groups["h3/aligned"]["pairs_correct"] == sound
    correct = (steady + moving) * 2 + sound
    total = result["total"]
    assert total["cases"] == 26
    assert total["observable"] == 2 * correct
    assert total["true_yes"] == total["true_no"] == total["pairs_correct"] == correct
    assert total["withheld"] == 26 - 2 * correct


def test_no_credit_for_guessing_or_omitting_an_identical_input(suite):
    root, sha = suite
    pairs = read(root / "key.json")["pairs"]
    hidden = next(p for p in pairs if p["task"] == "audible")
    visible = next(p for p in pairs if p["distraction"])
    answers = {
        hidden["yes"]["uniform"]: "no",
        visible["no"]["uniform"]: "yes",
        visible["yes"]["uniform"]: "unknown",
    }
    total = score(root, "uniform", answers, sha)["total"]
    assert total["unsupported"] == 2
    assert total["false_yes"] == total["abstained"] == 1
    assert total["missing"] == 22
    assert total["true_no"] == total["withheld"] == total["pairs_correct"] == 0
    with pytest.raises(ValueError, match="input IDs"):
        score(root, "changes", answers, sha)


def test_changed_key_or_payload_invalidates_a_submission(suite, tmp_path):
    root, sha = suite
    (tmp_path / "key.json").write_bytes(b'{"pairs":[]}')
    with pytest.raises(ValueError, match="suite SHA-256"):
        score(tmp_path, "uniform", {}, sha)

    (tmp_path / "key.json").write_bytes((root / "key.json").read_bytes())
    folder = tmp_path / "uniform"
    folder.mkdir()
    for path in (root / "uniform").iterdir():
        (folder / path.name).write_bytes(path.read_bytes() if path.suffix == ".json" else b"")
    with pytest.raises(ValueError, match="media hash"):
        score(tmp_path, "uniform", {}, sha)
