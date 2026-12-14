import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from dbscout.cli import model_snapshot
from dbscout.eval.turns import TurnFormatter, TurnLayout
from tests.conftest import ChatMLTokenizer

OBSERVATION = "\n\n<observation>5</observation>\n\n"
QUESTION = [{"role": "user", "content": "How many orders?"}]


def test_first_prompt_opens_the_assistant_turn_in_both_layouts() -> None:
    for layout in TurnLayout:
        formatter = TurnFormatter(ChatMLTokenizer(), layout)

        prompt = formatter.first_prompt(QUESTION)

        assert prompt == (
            "<|im_start|>user\nHow many orders?<|im_end|>\n<|im_start|>assistant\n"
        )


def test_conversation_layout_puts_the_observation_in_its_own_user_turn() -> None:
    formatter = TurnFormatter(ChatMLTokenizer(), TurnLayout.CONVERSATION)

    text = formatter.after_turn(OBSERVATION, turn_finished=True)

    assert text == (
        f"<|im_end|>\n<|im_start|>user\n{OBSERVATION}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_conversation_layout_leaves_a_cut_off_turn_unclosed() -> None:
    formatter = TurnFormatter(ChatMLTokenizer(), TurnLayout.CONVERSATION)

    text = formatter.after_turn(OBSERVATION, turn_finished=False)

    assert text.startswith("\n<|im_start|>user\n")


def test_single_message_layout_appends_the_bare_observation() -> None:
    formatter = TurnFormatter(ChatMLTokenizer(), TurnLayout.SINGLE_MESSAGE)

    text = formatter.after_turn(OBSERVATION, turn_finished=True)

    assert text == OBSERVATION


def test_rejects_a_template_that_does_not_end_turns_with_eos() -> None:
    tokenizer = ChatMLTokenizer()
    tokenizer.eos_token = "<|endoftext|>"

    with pytest.raises(ValueError, match="does not end turns"):
        TurnFormatter(tokenizer, TurnLayout.CONVERSATION)


def _qwen3_tokenizer():  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers")
    try:
        path = model_snapshot("Qwen/Qwen3-4B")
    except LocalEntryNotFoundError:
        pytest.skip("Qwen3-4B is not in the Hugging Face cache")
    return transformers.AutoTokenizer.from_pretrained(path)


def test_qwen3_template_matches_skyrl_conversation_turns() -> None:
    formatter = TurnFormatter(_qwen3_tokenizer(), TurnLayout.CONVERSATION)

    text = formatter.after_turn(OBSERVATION, turn_finished=True)

    # SkyRL v0.3.0's tokens for one observation turn after an eos-closed reply.
    assert text == (
        f"<|im_end|>\n<|im_start|>user\n{OBSERVATION}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_qwen3_prompt_tokenizes_like_skyrl_token_in_token_out() -> None:
    tokenizer = _qwen3_tokenizer()
    formatter = TurnFormatter(tokenizer, TurnLayout.CONVERSATION)
    action = "<think>\nCount them.\n</think>\n\n<sql>SELECT COUNT(*) FROM orders</sql>"

    prompt = (
        formatter.first_prompt(QUESTION)
        + action
        + formatter.after_turn(OBSERVATION, turn_finished=True)
    )

    # SkyRL v0.3.0 (skyrl_gym_generator.py): prompt ids, the reply's ids, eos
    # (append_eos_token_after_stop_str_in_multi_turn), then the observation ids:
    # the base conversation plus the observation, minus the base up to its last eos.
    base = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I am a user."},
    ]
    base_ids = tokenizer.apply_chat_template(base, tokenize=True, return_dict=False)
    base_ids = base_ids[: len(base_ids) - base_ids[::-1].index(tokenizer.eos_token_id)]
    observation_ids = tokenizer.apply_chat_template(
        [*base, {"role": "user", "content": OBSERVATION}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )[len(base_ids) :]
    skyrl_ids = (
        tokenizer.apply_chat_template(
            QUESTION, add_generation_prompt=True, tokenize=True, return_dict=False
        )
        + tokenizer.encode(action, add_special_tokens=False)
        + [tokenizer.eos_token_id]
        + observation_ids
    )
    assert tokenizer.encode(prompt, add_special_tokens=False) == skyrl_ids
