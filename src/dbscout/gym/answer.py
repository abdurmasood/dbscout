"""Finds the final SQL in an episode's model turns, or says why there is none.

skyrl-gym 0.4.0's rules (verify_format_and_extract in envs/sql/utils.py), less one:
it also required every observation to be followed by <think>, and scored the whole
answer -1 when one was not. That taught the model to stop querying, so the rule is
gone. What is kept: exactly one <solution>...</solution>, no <think>, <sql> or
<observation> tag inside it, and at least one <think>...</think> somewhere.

Only the model's own turns are read. skyrl-gym also counted tags inside SQL
results, so a database value containing "<solution>" could fail an answer.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from dbscout.gym.scoring import Outcome

SOLUTION_START, SOLUTION_END = "<solution>", "</solution>"
_TAG_IN_SOLUTION = re.compile(r"</?(think|sql|observation)\b", re.IGNORECASE)
_THOUGHT = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class FinalAnswer:
    """The SQL an episode ended with, or why it has none.

    Attributes:
        sql: The stripped text inside <solution>, or None.
        problem: NO_ANSWER or BAD_FORMAT when sql is None, else None.
    """

    sql: str | None
    problem: Outcome | None


def read_answer(model_turns: Sequence[str]) -> FinalAnswer:
    """Extracts the final SQL from everything the model wrote in one episode.

    Args:
        model_turns: The model's turns in order, without the observations.

    Returns:
        The SQL, or the problem that scores -1.
    """
    text = "".join(model_turns)
    if SOLUTION_START not in text:
        return FinalAnswer(None, Outcome.NO_ANSWER)
    if text.count(SOLUTION_START) != 1 or text.count(SOLUTION_END) != 1:
        return _bad_format()
    before, after = text.split(SOLUTION_START, 1)
    if SOLUTION_END not in after:
        return _bad_format()
    solution = after.split(SOLUTION_END, 1)[0]
    if _TAG_IN_SOLUTION.search(solution) or not solution.strip():
        return _bad_format()
    if not _THOUGHT.search(before + after):
        return _bad_format()
    return FinalAnswer(solution.strip(), None)


def _bad_format() -> FinalAnswer:
    return FinalAnswer(None, Outcome.BAD_FORMAT)
