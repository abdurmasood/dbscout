"""Picking one answer among several tries at a question, without the correct answer.

A generalization of the plain majority vote (dbscout.eval.vote): a rule says how
answers are grouped, which tries vote, how much each vote counts and how ties are
broken. The rule with every option off is the plain vote.
"""

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from enum import Enum


class Grouping(Enum):
    """What makes two answers the same group."""

    EXACT = "exact"  # the same set of row tuples, as SkyRL grades
    LOOSE = "loose"  # the same rows once each row's values are sorted
    LOOSE_ROUNDED = "loose-rounded"  # LOOSE with floats rounded to 4 places


@dataclass(frozen=True)
class TryFacts:
    """What is known about one try without the correct answer.

    Attributes:
        exact: Key of the try's rows as a set of tuples; None when the try errored or
            gave no answer.
        loose: Key of the rows with each row's values sorted (column order ignored).
        loose_rounded: As loose, with floats rounded to 4 places.
        n_rows: Number of distinct rows (0 when exact is None).
        n_cols: Widest row's column count (0 when exact is None or no rows).
        null_only: The answer is a single row holding a single NULL.
        run_first: The final SQL was run in an earlier <sql> block.
        turns: Model turns in the episode.
        hit_limit: The episode used every turn or a turn reached the token limit.
        sql_errors: SQL calls in the episode that errored.
    """

    exact: Hashable | None
    loose: Hashable | None = None
    loose_rounded: Hashable | None = None
    n_rows: int = 0
    n_cols: int = 0
    null_only: bool = False
    run_first: bool = False
    turns: int = 1
    hit_limit: bool = False
    sql_errors: int = 0

    def key(self, grouping: Grouping) -> Hashable | None:
        """The group key under a grouping."""
        return {
            Grouping.EXACT: self.exact,
            Grouping.LOOSE: self.loose,
            Grouping.LOOSE_ROUNDED: self.loose_rounded,
        }[grouping]


class TieBreak(Enum):
    """A signal that, between groups with equal votes, favours the higher mean."""

    RUN_FIRST = "run-first"
    FEWER_TURNS = "fewer-turns"
    NO_LIMIT = "no-limit"
    FEWER_SQL_ERRORS = "fewer-sql-errors"
    FEWER_COLUMNS = "fewer-columns"

    def value(self, facts: TryFacts) -> float:
        """The signal for one try; higher is better."""
        return {
            TieBreak.RUN_FIRST: float(facts.run_first),
            TieBreak.FEWER_TURNS: -float(facts.turns),
            TieBreak.NO_LIMIT: -float(facts.hit_limit),
            TieBreak.FEWER_SQL_ERRORS: -float(facts.sql_errors),
            TieBreak.FEWER_COLUMNS: -float(facts.n_cols),
        }[self]


@dataclass(frozen=True)
class Rule:
    """One way to pick.

    Attributes:
        name: Label for reports.
        grouping: What makes two answers the same group.
        drop_empty: Empty results vote only when no try returned a non-empty one.
        drop_null: A lone NULL row votes only when nothing else could.
        weight: How much a try's vote counts; None counts every vote as 1.
        tiebreak: Signals compared in order between groups with equal votes. The
            group holding the earliest try wins any tie they leave.
    """

    name: str
    grouping: Grouping = Grouping.EXACT
    drop_empty: bool = False
    drop_null: bool = False
    weight: Callable[[TryFacts], float] | None = None
    tiebreak: tuple[TieBreak, ...] = field(default_factory=tuple)


def voters(rule: Rule, tries: Sequence[TryFacts]) -> list[int]:
    """Indexes of the tries that vote under the rule."""
    found = [i for i, facts in enumerate(tries) if facts.exact is not None]
    useful = [
        i
        for i in found
        if not (rule.drop_empty and tries[i].n_rows == 0)
        and not (rule.drop_null and tries[i].null_only)
    ]
    return useful or found


def group_rank(rule: Rule, tries: Sequence[TryFacts], members: list[int]) -> tuple:
    """Sort key for a group: votes, then tie-break means, then earliest try."""
    weight = rule.weight or (lambda _: 1.0)
    votes = round(sum(weight(tries[i]) for i in members), 9)
    signals = tuple(
        sum(signal.value(tries[i]) for i in members) / len(members)
        for signal in rule.tiebreak
    )
    return (votes, *signals, -min(members))


def pick(rule: Rule, tries: Sequence[TryFacts]) -> int | None:
    """The index of the try whose answer the rule outputs.

    Args:
        rule: How to pick.
        tries: Facts about each try, in try order.

    Returns:
        The earliest try holding the chosen answer, or None when no try returned
        rows. Under a loose grouping, the chosen answer is the winning group's most
        common exact answer, since grading is exact.
    """
    candidates = voters(rule, tries)
    if not candidates:
        return None
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for i in candidates:
        groups[tries[i].key(rule.grouping)].append(i)
    winner = max(groups.values(), key=lambda m: group_rank(rule, tries, m))
    forms: dict[Hashable, list[int]] = defaultdict(list)
    for i in winner:
        forms[tries[i].exact].append(i)
    return min(max(forms.values(), key=lambda m: group_rank(rule, tries, m)))


PLAIN_VOTE = Rule("plain vote")

# Frozen on the BIRD train screen before any BIRD dev scoring (docs/picking-frozen.md).
FROZEN_MAIN = Rule(
    "frozen main: empty or lone NULL doesn't vote, loose rounded groups, tie-breaks",
    grouping=Grouping.LOOSE_ROUNDED,
    drop_empty=True,
    drop_null=True,
    tiebreak=(
        TieBreak.RUN_FIRST,
        TieBreak.NO_LIMIT,
        TieBreak.FEWER_TURNS,
        TieBreak.FEWER_COLUMNS,
    ),
)
FROZEN_BACKUP = Rule("frozen backup: empty doesn't vote", drop_empty=True)


def pick_by_rows(
    rows: Sequence[frozenset | None], rule: Rule = FROZEN_BACKUP
) -> int | None:
    """The index of the try to answer with, judged only by the rows each try returned.

    This is the picking step dbscout runs when it answers a question several times
    (dbscout.eval.runner.VotingRunner). It sees each try's rows and nothing else, so
    only rules that need nothing more are accepted: exact groups, no tie-breaks, no
    weights and no lone-NULL check (the plain vote and FROZEN_BACKUP).

    Args:
        rows: Each try's rows as SkyRL's grader returns them (a set of row tuples),
            in try order; None for a try that errored or gave no answer.
        rule: How to pick; FROZEN_BACKUP unless asked otherwise.

    Returns:
        The earliest try holding the chosen rows, or None when no try returned rows.

    Raises:
        ValueError: If the rule reads anything besides the rows' identity and count.
    """
    if (
        rule.grouping is not Grouping.EXACT
        or rule.tiebreak
        or rule.weight is not None
        or rule.drop_null
    ):
        raise ValueError(f"rule {rule.name!r} needs more than the rows to pick")
    return pick(
        rule,
        [
            TryFacts(exact=result, n_rows=0 if result is None else len(result))
            for result in rows
        ],
    )
