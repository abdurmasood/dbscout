import pytest

from dbscout.gym.groups import GroupKind, classify, question_of


@pytest.mark.parametrize(
    ("scores", "kind"),
    [
        ([1.0] * 5, GroupKind.ALL_RIGHT),
        ([0.0] * 5, GroupKind.ALL_WRONG),
        ([-1.0] * 5, GroupKind.ALL_FORMAT),
        ([0.25] * 5, GroupKind.TIED_OTHER),
    ],
)
def test_equal_scores_tie_at_their_value(scores: list[float], kind: GroupKind) -> None:
    assert classify(scores) is kind


def test_a_near_miss_among_wrong_answers_unties_the_group() -> None:
    scores = [0.0, 0.0, 0.25, 0.0, 0.0]

    assert classify(scores) is GroupKind.MIXED


def test_a_format_failure_among_wrong_answers_unties_the_group() -> None:
    assert classify([0.0, -1.0, 0.0, 0.0, 0.0]) is GroupKind.MIXED


def test_skyrl_integer_scores_tie_with_the_gym_float_scores() -> None:
    assert classify([1, 1.0, 1, 1.0, 1]) is GroupKind.ALL_RIGHT


def test_an_empty_group_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one score"):
        classify([])


def test_sample_ids_map_to_their_question() -> None:
    assert question_of("bird-train-17#3") == "bird-train-17"
    assert question_of("bird-train-17") == "bird-train-17"
