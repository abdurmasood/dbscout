from skyrl_gym.envs.sql.utils import verify_format_and_extract

from dbscout.gym.answer import read_answer
from dbscout.gym.scoring import Outcome

OBSERVATION = "\n\n<observation>  0\n 5\n<reminder>You have 4 turns left.</reminder></observation>\n\n"


def test_reads_the_solution_sql() -> None:
    turns = ["<think>Count them.</think><solution> SELECT COUNT(*) FROM t </solution>"]

    answer = read_answer(turns)

    assert (answer.sql, answer.problem) == ("SELECT COUNT(*) FROM t", None)


def test_missing_think_after_an_observation_still_counts() -> None:
    turns = [
        "<think>Look first.</think><sql>SELECT 1</sql>",
        "<solution>SELECT 1</solution>",
    ]

    answer = read_answer(turns)

    assert answer.sql == "SELECT 1"
    # skyrl-gym failed the same transcript, observation included.
    is_valid, *_ = verify_format_and_extract(turns[0] + OBSERVATION + turns[1])
    assert not is_valid


def test_no_solution_is_no_answer() -> None:
    turns = [
        "<think>a</think><sql>SELECT 1</sql>",
        "<think>b</think><sql>SELECT 2</sql>",
    ]

    assert read_answer(turns).problem is Outcome.NO_ANSWER


def test_two_solutions_are_bad_format() -> None:
    turns = [
        "<think>a</think><solution>SELECT 1</solution><solution>SELECT 2</solution>"
    ]

    assert read_answer(turns).problem is Outcome.BAD_FORMAT


def test_unclosed_solution_is_bad_format() -> None:
    turns = ["<think>a</think><solution>SELECT 1"]

    assert read_answer(turns).problem is Outcome.BAD_FORMAT


def test_tags_inside_the_solution_are_bad_format() -> None:
    turns = ["<think>a</think><solution><sql>SELECT 1</sql></solution>"]

    assert read_answer(turns).problem is Outcome.BAD_FORMAT


def test_empty_solution_is_bad_format() -> None:
    turns = ["<think>a</think><solution>  </solution>"]

    assert read_answer(turns).problem is Outcome.BAD_FORMAT


def test_an_answer_without_any_think_is_bad_format() -> None:
    turns = ["<solution>SELECT 1</solution>"]

    assert read_answer(turns).problem is Outcome.BAD_FORMAT
