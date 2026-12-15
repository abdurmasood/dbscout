import dataclasses
import threading
from pathlib import Path

import pytest

from dbscout.data.example import DataSource, Example
from dbscout.eval.run_dir import RunDir
from dbscout.eval.runner import EpisodeRecord, EpisodeRunner, RunConfig, evaluate
from dbscout.eval.turns import TurnFormatter, TurnLayout
from dbscout.model_client import Completion, ModelEndpointError, SamplingParams
from tests.conftest import TINY_DB_ID, ChatMLTokenizer

COUNT_ORDERS = "SELECT COUNT(*) FROM orders"


class ScriptedModel:
    """Returns set replies in order and records every prompt it was sent.

    A reply is text (ended by a stop string or the model) or a Completion.
    """

    def __init__(self, replies: list[str | Completion]) -> None:
        self._replies = iter(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str, params: SamplingParams) -> Completion:
        self.prompts.append(prompt)
        reply = next(self._replies)
        if isinstance(reply, Completion):
            return reply
        return Completion(text=reply, finish_reason="stop")


EXAMPLE = Example(
    id="tiny-0",
    db_id=TINY_DB_ID,
    data_source=DataSource.SPIDER,
    question="How many orders?",
    gold_sql=COUNT_ORDERS,
    prompt=({"role": "user", "content": "How many orders?"},),
)


FIRST_PROMPT = "<|im_start|>user\nHow many orders?<|im_end|>\n<|im_start|>assistant\n"


def make_runner(
    model: ScriptedModel,
    db_root: Path,
    max_turns: int = 5,
    layout: TurnLayout = TurnLayout.CONVERSATION,
) -> EpisodeRunner:
    return EpisodeRunner(
        model,
        TurnFormatter(ChatMLTokenizer(), layout),
        RunConfig(db_root=db_root, max_turns=max_turns),
    )


def test_runs_until_solution_and_records_the_result(spider_db_root: Path) -> None:
    # Stop strings are cut off by the server, as the OpenAI API does.
    model = ScriptedModel(
        [
            f"<think>Count.</think><sql>{COUNT_ORDERS}",
            f"<think>It is 5.</think><solution>{COUNT_ORDERS}",
        ]
    )

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    assert record.example_id == "tiny-0"
    assert record.reward == 1.0
    assert record.turns == 2
    assert record.tool_calls == 1
    assert record.final_sql == COUNT_ORDERS


def test_single_message_layout_continues_the_reply_after_the_observation(
    spider_db_root: Path,
) -> None:
    model = ScriptedModel(
        [
            f"<think>a</think><sql>{COUNT_ORDERS}",
            f"<think>b</think><solution>{COUNT_ORDERS}",
        ]
    )
    runner = make_runner(model, spider_db_root, layout=TurnLayout.SINGLE_MESSAGE)

    record = runner.run(EXAMPLE)

    first_action = f"<think>a</think><sql>{COUNT_ORDERS}</sql>"
    assert model.prompts[0] == FIRST_PROMPT
    assert model.prompts[1].startswith(
        FIRST_PROMPT + first_action + "\n\n<observation>"
    )
    assert model.prompts[1].count("<|im_start|>assistant") == 1
    assert record.transcript.startswith(first_action)
    assert record.transcript.endswith(f"<solution>{COUNT_ORDERS}</solution>")


def test_conversation_layout_sends_the_observation_as_a_user_turn(
    spider_db_root: Path,
) -> None:
    model = ScriptedModel(
        [
            f"<think>a</think><sql>{COUNT_ORDERS}",
            f"<think>b</think><solution>{COUNT_ORDERS}",
        ]
    )

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    first_action = f"<think>a</think><sql>{COUNT_ORDERS}</sql>"
    assert model.prompts[1].startswith(
        FIRST_PROMPT + first_action + "<|im_end|>\n<|im_start|>user\n\n\n<observation>"
    )
    assert model.prompts[1].endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert record.transcript.startswith(first_action + "\n\n<observation>")
    assert "<|im_" not in record.transcript
    assert record.reward == 1.0


def test_conversation_layout_leaves_a_turn_cut_at_the_token_limit_open(
    spider_db_root: Path,
) -> None:
    model = ScriptedModel(
        [
            Completion(text="<think>long", finish_reason="length"),
            f"<think>b</think><solution>{COUNT_ORDERS}",
        ]
    )

    make_runner(model, spider_db_root).run(EXAMPLE)

    assert model.prompts[1].startswith(FIRST_PROMPT + "<think>long\n<|im_start|>user\n")


def test_counts_turns_cut_at_the_token_limit(spider_db_root: Path) -> None:
    model = ScriptedModel(
        [
            Completion(text="<think>long", finish_reason="length"),
            f"<think>b</think><solution>{COUNT_ORDERS}",
        ]
    )

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    assert record.length_limited_turns == 1


def test_does_not_double_close_when_server_keeps_the_stop_string(
    spider_db_root: Path,
) -> None:
    model = ScriptedModel([f"<think>t</think><solution>{COUNT_ORDERS}</solution>"])

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    assert record.transcript.count("</solution>") == 1
    assert record.reward == 1.0


def test_ends_at_max_turns_without_a_solution(spider_db_root: Path) -> None:
    model = ScriptedModel(
        ["<think>a</think><sql>SELECT 1", "<think>b</think><sql>SELECT 2"]
    )

    record = make_runner(model, spider_db_root, max_turns=2).run(EXAMPLE)

    assert record.turns == 2
    assert (
        record.tool_calls == 1
    )  # SkyRL ends the episode without running the last call
    assert record.final_sql is None
    assert record.reward == -1.0


def test_record_converts_to_a_json_ready_dict(spider_db_root: Path) -> None:
    model = ScriptedModel([f"<think>t</think><solution>{COUNT_ORDERS}"])

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    as_dict = record.to_dict()
    assert as_dict.pop("seconds") >= 0
    assert as_dict == {
        "example_id": "tiny-0",
        "difficulty": None,
        "reward": 1.0,
        "turns": 1,
        "tool_calls": 0,
        "sql_errors": 0,
        "length_limited_turns": 0,
        "final_sql": COUNT_ORDERS,
        "answer_correct": True,
        "format_ok": True,
        "transcript": f"<think>t</think><solution>{COUNT_ORDERS}</solution>",
    }
    assert isinstance(record, EpisodeRecord)


def test_records_correct_answer_separately_from_bad_format(
    spider_db_root: Path,
) -> None:
    # Right SQL, but no <think> block: SkyRL scores it -1.
    model = ScriptedModel([f"<solution>{COUNT_ORDERS}"])

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    assert record.reward == -1.0
    assert record.answer_correct is True
    assert record.format_ok is False


def test_no_solution_means_answer_not_correct(spider_db_root: Path) -> None:
    model = ScriptedModel(["<think>a</think><sql>SELECT 1"])

    record = make_runner(model, spider_db_root, max_turns=1).run(EXAMPLE)

    assert record.answer_correct is False


def test_counts_sql_calls_that_returned_errors(spider_db_root: Path) -> None:
    model = ScriptedModel(
        [
            "<think>a</think><sql>SELECT nope FROM nowhere",
            f"<think>b</think><sql>{COUNT_ORDERS}",
            f"<think>c</think><solution>{COUNT_ORDERS}",
        ]
    )

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    assert record.tool_calls == 2
    assert record.sql_errors == 1


def test_evaluate_skips_questions_already_recorded(
    spider_db_root: Path, tmp_path: Path
) -> None:
    second = dataclasses.replace(EXAMPLE, id="tiny-1")
    run_dir = RunDir(tmp_path / "run", {"model": "scripted"})
    run_dir.append({"example_id": "tiny-0", "reward": 1.0})
    model = ScriptedModel([f"<think>t</think><solution>{COUNT_ORDERS}"])

    records = evaluate([EXAMPLE, second], make_runner(model, spider_db_root), run_dir)

    assert len(model.prompts) == 1
    assert [r["example_id"] for r in records] == ["tiny-0", "tiny-1"]
    assert [r["example_id"] for r in run_dir.load_records()] == ["tiny-0", "tiny-1"]


class ConcurrentModel:
    """Answers every question correctly; thread-safe, like a model server client.

    Each call waits at a barrier sized to the expected number of calls in flight,
    so a run that sends fewer at once fails instead of passing by luck.
    """

    def __init__(self, in_flight: int, fail_on: str | None = None) -> None:
        self._barrier = threading.Barrier(in_flight, timeout=5)
        self._fail_on = fail_on
        self._lock = threading.Lock()
        self.prompts: list[str] = []

    def complete(self, prompt: str, params: SamplingParams) -> Completion:
        with self._lock:
            self.prompts.append(prompt)
        self._barrier.wait()
        if self._fail_on is not None and self._fail_on in prompt:
            raise ModelEndpointError("server went away")
        return Completion(
            text=f"<think>t</think><solution>{COUNT_ORDERS}", finish_reason="stop"
        )


def make_examples(count: int) -> list[Example]:
    return [
        dataclasses.replace(
            EXAMPLE,
            id=f"tiny-{index}",
            prompt=({"role": "user", "content": f"How many orders? q{index}"},),
        )
        for index in range(count)
    ]


def test_evaluate_runs_questions_at_once_and_saves_each_once(
    spider_db_root: Path, tmp_path: Path
) -> None:
    examples = make_examples(4)
    run_dir = RunDir(tmp_path / "run", {"model": "scripted"})
    seen: list[str] = []

    records = evaluate(
        examples,
        make_runner(ConcurrentModel(in_flight=4), spider_db_root),
        run_dir,
        on_record=lambda record: seen.append(record.example_id),
        concurrency=4,
    )

    assert sorted(r["example_id"] for r in records) == [e.id for e in examples]
    assert all(r["reward"] == 1.0 for r in records)
    assert sorted(seen) == [e.id for e in examples]


def test_concurrent_evaluate_skips_questions_already_recorded(
    spider_db_root: Path, tmp_path: Path
) -> None:
    examples = make_examples(3)
    run_dir = RunDir(tmp_path / "run", {"model": "scripted"})
    run_dir.append({"example_id": "tiny-0", "reward": 1.0})
    model = ConcurrentModel(in_flight=2)

    records = evaluate(
        examples, make_runner(model, spider_db_root), run_dir, concurrency=2
    )

    assert len(model.prompts) == 2
    assert sorted(r["example_id"] for r in records) == ["tiny-0", "tiny-1", "tiny-2"]


def test_concurrent_evaluate_stops_at_a_failure_and_resumes_cleanly(
    spider_db_root: Path, tmp_path: Path
) -> None:
    examples = make_examples(2)
    run_dir = RunDir(tmp_path / "run", {"model": "scripted"})
    failing = ConcurrentModel(in_flight=2, fail_on="q1")

    with pytest.raises(ModelEndpointError):
        evaluate(examples, make_runner(failing, spider_db_root), run_dir, concurrency=2)

    assert {r["example_id"] for r in run_dir.load_records()} <= {"tiny-0"}
    records = evaluate(
        examples,
        make_runner(ConcurrentModel(in_flight=1), spider_db_root),
        run_dir,
        concurrency=2,
    )
    assert sorted(r["example_id"] for r in records) == ["tiny-0", "tiny-1"]


def test_evaluate_rejects_concurrency_below_one(
    spider_db_root: Path, tmp_path: Path
) -> None:
    run_dir = RunDir(tmp_path / "run", {"model": "scripted"})

    with pytest.raises(ValueError, match="at least 1"):
        evaluate(
            [EXAMPLE],
            make_runner(ScriptedModel([]), spider_db_root),
            run_dir,
            concurrency=0,
        )
