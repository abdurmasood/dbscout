from pathlib import Path

from dbscout.data.example import DataSource, Example, Message
from dbscout.eval.runner import EpisodeRecord, EpisodeRunner, RunConfig
from dbscout.model_client import Completion, SamplingParams
from tests.conftest import TINY_DB_ID

COUNT_ORDERS = "SELECT COUNT(*) FROM orders"


class ScriptedModel:
    """Returns set replies in order and records every prompt it was sent."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = iter(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str, params: SamplingParams) -> Completion:
        self.prompts.append(prompt)
        return Completion(text=next(self._replies), finish_reason="stop")


def render_prompt(messages: list[Message]) -> str:
    return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"


EXAMPLE = Example(
    id="tiny-0",
    db_id=TINY_DB_ID,
    data_source=DataSource.SPIDER,
    question="How many orders?",
    gold_sql=COUNT_ORDERS,
    prompt=({"role": "user", "content": "How many orders?"},),
)


def make_runner(
    model: ScriptedModel, db_root: Path, max_turns: int = 5
) -> EpisodeRunner:
    return EpisodeRunner(
        model, render_prompt, RunConfig(db_root=db_root, max_turns=max_turns)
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


def test_next_prompt_continues_with_action_and_observation(
    spider_db_root: Path,
) -> None:
    model = ScriptedModel(
        [
            f"<think>a</think><sql>{COUNT_ORDERS}",
            f"<think>b</think><solution>{COUNT_ORDERS}",
        ]
    )

    record = make_runner(model, spider_db_root).run(EXAMPLE)

    first_prompt = "[user]How many orders?[assistant]"
    first_action = f"<think>a</think><sql>{COUNT_ORDERS}</sql>"
    assert model.prompts[0] == first_prompt
    assert model.prompts[1].startswith(
        first_prompt + first_action + "\n\n<observation>"
    )
    assert record.transcript.startswith(first_action)
    assert record.transcript.endswith(f"<solution>{COUNT_ORDERS}</solution>")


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

    assert record.to_dict() == {
        "example_id": "tiny-0",
        "reward": 1.0,
        "turns": 1,
        "tool_calls": 0,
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
