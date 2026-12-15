import random

import pytest

from dbscout.eval.pick import (
    FROZEN_BACKUP,
    FROZEN_MAIN,
    PLAIN_VOTE,
    Grouping,
    Rule,
    TieBreak,
    TryFacts,
    pick,
    pick_by_rows,
)
from dbscout.eval.vote import majority_vote

NO_ROWS = TryFacts(exact=None)


def rows(key: str, n_rows: int = 1, **facts: object) -> TryFacts:
    return TryFacts(exact=key, loose=key, loose_rounded=key, n_rows=n_rows, **facts)


def test_plain_vote_matches_majority_vote() -> None:
    generator = random.Random(0)
    for _ in range(2000):
        keys = [generator.choice(["a", "b", "c", None]) for _ in range(5)]
        tries = [NO_ROWS if k is None else rows(k) for k in keys]

        picked = pick(PLAIN_VOTE, tries)

        assert picked == majority_vote(keys).winner


def test_empty_result_does_not_vote_when_another_try_returned_rows() -> None:
    tries = [rows("empty", n_rows=0), rows("empty", n_rows=0), rows("a")]

    picked = pick(Rule("x", drop_empty=True), tries)

    assert picked == 2


def test_empty_result_wins_when_every_answer_is_empty() -> None:
    tries = [NO_ROWS, rows("empty", n_rows=0), rows("empty", n_rows=0)]

    picked = pick(Rule("x", drop_empty=True), tries)

    assert picked == 1


def test_lone_null_row_does_not_vote_when_another_answer_exists() -> None:
    tries = [rows("null", null_only=True), rows("null", null_only=True), rows("a")]

    picked = pick(Rule("x", drop_null=True), tries)

    assert picked == 2


def test_no_pick_when_every_try_errored() -> None:
    picked = pick(Rule("x", drop_empty=True, drop_null=True), [NO_ROWS] * 3)

    assert picked is None


def test_loose_group_outputs_its_most_common_exact_answer() -> None:
    tries = [
        TryFacts(exact="b", loose="other"),
        TryFacts(exact="b", loose="other"),
        TryFacts(exact="a1", loose="a"),
        TryFacts(exact="a2", loose="a"),
        TryFacts(exact="a2", loose="a"),
    ]

    picked = pick(Rule("x", grouping=Grouping.LOOSE), tries)

    assert picked == 3


def test_tie_break_prefers_the_group_whose_final_sql_was_run_first() -> None:
    tries = [rows("a"), rows("b", run_first=True)]

    picked = pick(Rule("x", tiebreak=(TieBreak.RUN_FIRST,)), tries)

    assert picked == 1


def test_tie_break_signals_apply_in_order() -> None:
    tries = [
        rows("a", turns=2, n_cols=3),
        rows("b", turns=3, n_cols=1),
        rows("c", turns=2, n_cols=1),
    ]
    rule = Rule("x", tiebreak=(TieBreak.FEWER_TURNS, TieBreak.FEWER_COLUMNS))

    picked = pick(rule, tries)

    assert picked == 2


def test_tie_breaks_do_not_override_a_larger_group() -> None:
    tries = [rows("a", hit_limit=True), rows("a", hit_limit=True), rows("b")]

    picked = pick(Rule("x", tiebreak=(TieBreak.NO_LIMIT,)), tries)

    assert picked == 0


def test_weights_can_outvote_a_larger_group() -> None:
    tries = [rows("a", hit_limit=True), rows("a", hit_limit=True), rows("b")]
    rule = Rule("x", weight=lambda f: 0.25 if f.hit_limit else 1.0)

    picked = pick(rule, tries)

    assert picked == 2


def test_frozen_main_outvotes_empty_and_null_answers_with_a_loose_group() -> None:
    tries = [
        rows("empty", n_rows=0),
        rows("null", null_only=True),
        TryFacts(exact="a1", loose_rounded="a", n_rows=1),
        TryFacts(exact="a2", loose_rounded="a", n_rows=1, run_first=True),
        rows("empty", n_rows=0),
    ]

    picked = pick(FROZEN_MAIN, tries)

    assert picked == 3


def test_frozen_backup_differs_from_the_plain_vote_only_on_empty_results() -> None:
    tries = [rows("empty", n_rows=0), rows("empty", n_rows=0), rows("a")]

    assert pick(PLAIN_VOTE, tries) == 0
    assert pick(FROZEN_BACKUP, tries) == 2


def test_pick_by_rows_skips_empty_results_under_the_frozen_backup() -> None:
    empty, found = frozenset(), frozenset({(1,)})

    assert pick_by_rows([empty, empty, found]) == 2
    assert pick_by_rows([None, empty, empty]) == 1
    assert pick_by_rows([None, None]) is None
    assert pick_by_rows([empty, empty, found], PLAIN_VOTE) == 0


def test_pick_by_rows_groups_rows_python_counts_equal() -> None:
    # SkyRL grades by Python equality, so 1 and 1.0 are the same answer.
    assert (
        pick_by_rows([frozenset({(2,)}), frozenset({(1,)}), frozenset({(1.0,)})]) == 1
    )


def test_pick_by_rows_rejects_rules_that_need_more_than_the_rows() -> None:
    with pytest.raises(ValueError, match="needs more than the rows"):
        pick_by_rows([frozenset()], FROZEN_MAIN)
