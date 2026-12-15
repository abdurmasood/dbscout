from dbscout.eval.vote import Vote, majority_vote

ROWS_A = frozenset({(1,), (2,)})
ROWS_B = frozenset({(3,)})
ROWS_C = frozenset()


def test_picks_the_result_most_tries_return() -> None:
    results = [ROWS_B, ROWS_A, ROWS_A, ROWS_B, ROWS_A]

    vote = majority_vote(results)

    assert vote == Vote(winner=1, top_votes=3, tied=False)


def test_tie_goes_to_the_group_holding_the_earliest_try() -> None:
    results = [ROWS_B, ROWS_A, ROWS_A, ROWS_B, ROWS_C]

    vote = majority_vote(results)

    assert vote == Vote(winner=0, top_votes=2, tied=True)


def test_errored_tries_do_not_vote() -> None:
    results = [None, None, None, ROWS_A, ROWS_A]

    vote = majority_vote(results)

    assert vote == Vote(winner=3, top_votes=2, tied=False)


def test_empty_result_is_an_answer_and_votes() -> None:
    results = [ROWS_C, ROWS_C, ROWS_A, None, None]

    vote = majority_vote(results)

    assert vote == Vote(winner=0, top_votes=2, tied=False)


def test_no_winner_when_every_try_errored() -> None:
    results = [None] * 5

    vote = majority_vote(results)

    assert vote == Vote(winner=None, top_votes=0, tied=False)


def test_reordered_rows_count_as_the_same_result() -> None:
    results = [frozenset({(1, "a"), (2, "b")}), frozenset({(2, "b"), (1, "a")})]

    vote = majority_vote(results)

    assert vote == Vote(winner=0, top_votes=2, tied=False)


def test_reordered_columns_count_as_a_different_result() -> None:
    results = [frozenset({(1, "a")}), frozenset({("a", 1)})]

    vote = majority_vote(results)

    assert vote == Vote(winner=0, top_votes=1, tied=True)
