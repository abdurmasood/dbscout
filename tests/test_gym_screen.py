import pytest

from dbscout.gym.screen import (
    LEARNABLE,
    ScreenedQuestion,
    ScreenKind,
    count_kinds,
    screen_kind,
    screened_questions,
)


@pytest.mark.parametrize(
    ("scores", "kind"),
    [
        ([1.0] * 5, ScreenKind.ALL_EXACT),
        ([0.0] * 5, ScreenKind.ALL_ZERO),
        ([0.25] * 5, ScreenKind.TIED_PARTIAL),
        ([-1.0] * 5, ScreenKind.ALL_FORMAT),
        ([1.0, 0.0, 0.0, 0.25, 1.0], ScreenKind.SOME_EXACT),
        ([1.0, 1.0, 1.0, 1.0, -1.0], ScreenKind.SOME_EXACT),
        ([0.0, 0.25, 0.0, 0.0, 0.0], ScreenKind.NO_EXACT_DIFFERING),
        ([0.0, -1.0, 0.0, 0.0, 0.0], ScreenKind.NO_EXACT_DIFFERING),
    ],
)
def test_scores_map_to_their_screen_kind(scores: list[float], kind: ScreenKind) -> None:
    assert screen_kind(scores) is kind


def test_only_questions_with_differing_scores_are_learnable() -> None:
    assert LEARNABLE == {ScreenKind.SOME_EXACT, ScreenKind.NO_EXACT_DIFFERING}


def test_samples_are_grouped_by_question_in_sample_order() -> None:
    scores = {"q-7#1": 0.0, "q-7#0": 1.0, "q-3#0": 0.25, "q-3#1": 0.25}

    questions = screened_questions(scores, {"q-7": 7, "q-3": 3}, samples=2)

    assert questions == [
        ScreenedQuestion("q-7", 7, (1.0, 0.0)),
        ScreenedQuestion("q-3", 3, (0.25, 0.25)),
    ]


def test_a_missing_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="1 missing samples"):
        screened_questions({"q-1#0": 1.0}, {"q-1": 1}, samples=2)


def test_a_sample_of_an_unlisted_question_is_rejected() -> None:
    scores = {"q-1#0": 1.0, "q-2#0": 0.0}

    with pytest.raises(ValueError, match="1 unexpected"):
        screened_questions(scores, {"q-1": 1}, samples=1)


def test_a_question_row_records_exact_passes_scores_and_kind() -> None:
    question = ScreenedQuestion("q-5", 5, (1.0, 0.0, 1.0, 0.5, -1.0))

    assert question.to_dict() == {
        "question": "q-5",
        "index": 5,
        "exact": 2,
        "scores": [1.0, 0.0, 1.0, 0.5, -1.0],
        "kind": "some_exact",
    }


def test_counts_list_every_kind_and_the_kept_total() -> None:
    questions = [
        ScreenedQuestion("a", 1, (1.0, 1.0)),
        ScreenedQuestion("b", 2, (1.0, 0.0)),
        ScreenedQuestion("c", 3, (0.0, 0.25)),
        ScreenedQuestion("d", 4, (0.0, 0.0)),
    ]

    counts = count_kinds(questions)

    assert counts == {
        "all_exact": 1,
        "all_zero": 1,
        "tied_partial": 0,
        "all_format": 0,
        "some_exact": 1,
        "no_exact_differing": 1,
        "kept": 2,
    }
