from pathlib import Path

import pytest

from dbscout.gym.step_scores import (
    TSV_HEADER,
    StepScores,
    load_all,
    save,
    step_scores,
    tsv_rows,
)


def two_groups(step: int = 1) -> StepScores:
    return StepScores(
        step,
        scores=(1.0, 0.25, 0.0, -1.0, 1.0, 1.0, 1.0, 1.0),
        uids=("a", "a", "a", "a", "b", "b", "b", "b"),
    )


def test_exact_rate_is_the_share_of_samples_scoring_one() -> None:
    assert two_groups().exact_rate == pytest.approx(5 / 8)


def test_a_group_ties_only_when_all_its_samples_score_the_same() -> None:
    assert two_groups().tied_share == pytest.approx(1 / 2)


def test_near_misses_and_format_failures_are_counted() -> None:
    scores = two_groups()

    assert (scores.partial_samples, scores.format_samples) == (1, 1)


def test_padding_rows_after_the_real_samples_are_dropped() -> None:
    scores = step_scores(3, [1.0, 0.0, 0.0], ["a", "a"], pad_size=1)

    assert scores.scores == (1.0, 0.0)


def test_rows_that_do_not_match_the_uids_are_rejected() -> None:
    with pytest.raises(ValueError, match="2 unpadded rows for 3 uids"):
        step_scores(3, [1.0, 0.0], ["a", "a", "b"], pad_size=0)


def test_saved_steps_load_back_in_step_order(tmp_path: Path) -> None:
    for step in (10, 2, 1):
        save(two_groups(step), tmp_path)
    (tmp_path / "global_step_1_training_input.pkl").write_bytes(b"")

    loaded = load_all(tmp_path)

    assert [s.step for s in loaded] == [1, 2, 10]
    assert loaded[0] == two_groups(1)


def test_tsv_lists_rates_and_counts_per_step() -> None:
    [row] = tsv_rows([two_groups(7)])

    assert len(TSV_HEADER.split("\t")) == len(row.split("\t"))
    assert row == "7\t8\t0.6250\t2\t0.5000\t1\t1"
