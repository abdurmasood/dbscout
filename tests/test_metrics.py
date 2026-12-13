import pytest

from dbscout.eval.metrics import summarize


def record(
    difficulty: str,
    reward: float,
    answer_correct: bool,
    format_ok: bool,
    tool_calls: int,
    sql_errors: int,
) -> dict:
    return {
        "difficulty": difficulty,
        "reward": reward,
        "answer_correct": answer_correct,
        "format_ok": format_ok,
        "tool_calls": tool_calls,
        "sql_errors": sql_errors,
    }


RECORDS = [
    record("simple", 1.0, True, True, 2, 0),
    record("simple", -1.0, True, False, 1, 1),
    record("moderate", 0.0, False, True, 3, 1),
    record("moderate", -1.0, False, False, 0, 0),
]


def test_overall_summary() -> None:
    overall = summarize(RECORDS)["overall"]

    assert overall == {
        "questions": 4,
        "skyrl_correct": 0.25,
        "skyrl_mean_score": pytest.approx(-0.25),
        "answer_correct": 0.5,
        "format_ok": 0.5,
        "avg_tool_calls": 1.5,
        "invalid_sql_rate": pytest.approx(2 / 6),
    }


def test_summary_by_difficulty() -> None:
    summary = summarize(RECORDS)

    assert summary["simple"]["questions"] == 2
    assert summary["simple"]["answer_correct"] == 1.0
    assert summary["moderate"]["skyrl_correct"] == 0.0
    assert summary["moderate"]["invalid_sql_rate"] == pytest.approx(1 / 3)


def test_invalid_sql_rate_is_zero_when_no_sql_ran() -> None:
    summary = summarize([record("simple", -1.0, False, False, 0, 0)])

    assert summary["overall"]["invalid_sql_rate"] == 0.0
