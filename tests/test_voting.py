import dataclasses
from pathlib import Path

import pytest

import dbscout.env.episode as episode_module
from dbscout.eval.pick import PLAIN_VOTE
from dbscout.eval.runner import EpisodeRecord, VotingRunner, vote
from tests.test_runner import EXAMPLE, ScriptedModel, make_runner

COUNT_ORDERS = "SELECT COUNT(*) FROM orders"  # 5
COUNT_SHIPPED = "SELECT COUNT(*) FROM orders WHERE status = 'SHIPPED'"  # 3
NO_ORDERS = "SELECT id FROM orders WHERE status = 'LOST'"  # no rows
BROKEN = "SELECT no_such_column FROM orders"


class GoldTripwire:
    """Stands in for the correct SQL and fails the test if anything reads it."""

    def _read(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("the vote read the correct SQL")

    __str__ = __repr__ = __eq__ = __hash__ = __len__ = __iter__ = _read
    __contains__ = __getitem__ = __format__ = __bool__ = _read

    def __getattr__(self, name: str) -> None:
        self._read()


def attempt(final_sql: str | None, correct: bool = False) -> EpisodeRecord:
    return EpisodeRecord(
        example_id=EXAMPLE.id,
        difficulty=None,
        reward=1.0 if correct else 0.0,
        turns=1,
        tool_calls=0,
        sql_errors=0,
        length_limited_turns=0,
        final_sql=final_sql,
        answer_correct=correct,
        format_ok=True,
        transcript=f"<think>.</think><solution>{final_sql}</solution>",
        seconds=2.0,
    )


def answers(*sqls: str) -> ScriptedModel:
    return ScriptedModel([f"<think>Done.</think><solution>{sql}" for sql in sqls])


def test_keeps_the_answer_most_attempts_agree_on(spider_db_root: Path) -> None:
    model = answers(COUNT_SHIPPED, COUNT_ORDERS, COUNT_ORDERS)
    runner = VotingRunner(make_runner(model, spider_db_root), spider_db_root, 3)

    record = runner.run(EXAMPLE)

    assert len(model.prompts) == 3
    assert record.picked == 1
    assert record.final_sql == COUNT_ORDERS
    assert record.reward == 1.0
    assert record.answer_correct
    assert record.attempt_rows == (1, 1, 1)
    assert [a["final_sql"] for a in record.attempts] == [
        COUNT_SHIPPED,
        COUNT_ORDERS,
        COUNT_ORDERS,
    ]
    assert record.seconds == pytest.approx(sum(a["seconds"] for a in record.attempts))


def test_every_attempt_starts_from_the_same_prompt(spider_db_root: Path) -> None:
    model = answers(COUNT_ORDERS, COUNT_ORDERS)

    VotingRunner(make_runner(model, spider_db_root), spider_db_root, 2).run(EXAMPLE)

    assert model.prompts[0] == model.prompts[1]


def test_voted_record_saves_as_json_with_the_episode_fields(
    spider_db_root: Path,
) -> None:
    model = answers(COUNT_ORDERS, COUNT_ORDERS)

    record = VotingRunner(make_runner(model, spider_db_root), spider_db_root, 2).run(
        EXAMPLE
    )

    saved = record.to_dict()
    assert set(saved) >= {f.name for f in dataclasses.fields(EpisodeRecord)}
    assert saved["picked"] == 0
    assert len(saved["attempts"]) == 2


def test_empty_result_does_not_vote_when_another_attempt_returned_rows(
    spider_db_root: Path,
) -> None:
    attempts = [attempt(NO_ORDERS), attempt(NO_ORDERS), attempt(COUNT_SHIPPED)]

    record = vote(EXAMPLE, attempts, spider_db_root)

    assert record.picked == 2
    assert record.attempt_rows == (0, 0, 1)
    # The plain vote would keep the two empty results.
    assert vote(EXAMPLE, attempts, spider_db_root, PLAIN_VOTE).picked == 0


def test_empty_result_is_kept_when_every_attempt_with_rows_is_empty(
    spider_db_root: Path,
) -> None:
    attempts = [attempt(BROKEN), attempt(NO_ORDERS), attempt(NO_ORDERS)]

    assert vote(EXAMPLE, attempts, spider_db_root).picked == 1


def test_errors_and_missing_answers_do_not_vote(spider_db_root: Path) -> None:
    attempts = [attempt(BROKEN), attempt(None), attempt(BROKEN), attempt(COUNT_ORDERS)]

    record = vote(EXAMPLE, attempts, spider_db_root)

    assert record.picked == 3
    assert record.attempt_rows == (None, None, None, 1)


def test_first_attempt_is_kept_when_no_attempt_returned_rows(
    spider_db_root: Path,
) -> None:
    record = vote(EXAMPLE, [attempt(BROKEN), attempt(None)], spider_db_root)

    assert record.picked == 0
    assert record.final_sql == BROKEN


def test_vote_never_reads_the_correct_answer(
    spider_db_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The correct SQL fails the test if touched, SkyRL's grader may not be called,
    # every SQL the vote runs is checked (SkyRL's executor swallows exceptions),
    # and the attempts' own grades say the lone minority answer is right: the
    # vote must ignore all of it.
    tripwire = GoldTripwire()
    blind = dataclasses.replace(EXAMPLE, gold_sql=tripwire)
    executed: list[str] = []
    run_sql = episode_module.execute_sql_wrapper_single

    def spy(db_file: str, sql: str, *args: object) -> object:
        assert sql is not tripwire, "the vote ran the correct SQL"
        executed.append(sql)
        return run_sql(db_file, sql, *args)

    def no_grading(*_args: object) -> None:
        raise AssertionError("the vote graded an answer")

    monkeypatch.setattr(episode_module, "execute_sql_wrapper_single", spy)
    monkeypatch.setattr(episode_module, "calculate_reward_single", no_grading)
    attempts = [
        attempt(COUNT_SHIPPED, correct=True),
        attempt(COUNT_ORDERS),
        attempt(COUNT_ORDERS),
    ]

    record = vote(blind, attempts, spider_db_root)

    assert record.picked == 1
    assert not record.answer_correct
    assert executed == [COUNT_SHIPPED, COUNT_ORDERS, COUNT_ORDERS]


def test_pick_is_the_same_whichever_answer_is_correct(spider_db_root: Path) -> None:
    picks = {}
    for gold in (COUNT_ORDERS, COUNT_SHIPPED):
        model = answers(COUNT_SHIPPED, COUNT_ORDERS, COUNT_ORDERS)
        runner = VotingRunner(make_runner(model, spider_db_root), spider_db_root, 3)
        record = runner.run(dataclasses.replace(EXAMPLE, gold_sql=gold))
        picks[gold] = (record.picked, record.answer_correct)

    assert picks == {COUNT_ORDERS: (1, True), COUNT_SHIPPED: (1, False)}


def test_rejects_fewer_than_one_attempt(spider_db_root: Path) -> None:
    runner = make_runner(answers(), spider_db_root)

    with pytest.raises(ValueError, match="attempts must be at least 1"):
        VotingRunner(runner, spider_db_root, 0)
