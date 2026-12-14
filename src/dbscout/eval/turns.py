"""How model turns and SQL results are laid out in the prompt.

SkyRL's generator has two layouts (generator.use_conversation_multi_turn, v0.3.0):

  conversation (true)        <|im_start|>assistant  turn 1 ... </sql><|im_end|>
                             <|im_start|>user       <observation>...</observation><|im_end|>
                             <|im_start|>assistant  turn 2 ...
  single message (false)     <|im_start|>assistant  turn 1 ... </sql><observation>...</observation>turn 2 ...

Qwen3-4B writes <think> only at the start of an assistant message, so in the single
message it goes on after an observation without one and fails SkyRL's format check.
"""

from enum import StrEnum
from typing import Protocol

from dbscout.data.example import Message

# SkyRL renders observations after this conversation and keeps only what follows it
# (skyrl_gym_generator.py, "fixed-base approach"); same messages here.
_BASE_CONVERSATION: list[Message] = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


class TurnLayout(StrEnum):
    """Where each SQL result goes; SkyRL's generator.use_conversation_multi_turn."""

    CONVERSATION = "conversation"  # true: each result in its own user message
    SINGLE_MESSAGE = "single-message"  # false: everything in one assistant message


class ChatTokenizer(Protocol):
    """The part of a Hugging Face tokenizer this module uses."""

    eos_token: str

    def apply_chat_template(
        self,
        conversation: list[Message],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str: ...


class TurnFormatter:
    """Builds the prompt text the way SkyRL's generator builds its token ids."""

    def __init__(self, tokenizer: ChatTokenizer, layout: TurnLayout) -> None:
        """Creates a formatter.

        Args:
            tokenizer: The model's tokenizer, whose chat template renders turns.
            layout: Where SQL results go.

        Raises:
            ValueError: If the chat template does not end a turn with eos_token,
                which SkyRL's conversation layout relies on.
        """
        self._tokenizer = tokenizer
        self.layout = layout
        base = self._render(_BASE_CONVERSATION, add_generation_prompt=False)
        if tokenizer.eos_token not in base:
            raise ValueError(
                f"chat template does not end turns with {tokenizer.eos_token!r}"
            )
        # Cut after the last end-of-turn token, so what follows the base in a longer
        # rendering is exactly one new turn (SkyRL cuts its token ids the same way).
        self._base = base[: base.rindex(tokenizer.eos_token) + len(tokenizer.eos_token)]

    def first_prompt(self, messages: list[Message]) -> str:
        """Renders the opening messages and opens the model's first turn."""
        return self._render(messages, add_generation_prompt=True)

    def after_turn(self, observation: str, turn_finished: bool) -> str:
        """Returns the text that follows a model turn that ran SQL.

        Args:
            observation: The SQL result SkyRL's environment returned.
            turn_finished: False when the turn was cut off at the token limit. SkyRL
                then appends no end-of-turn token, because none was generated.

        Returns:
            Text to append after the model's turn; the model continues from its end.
        """
        if self.layout is TurnLayout.SINGLE_MESSAGE:
            return observation
        conversation = [*_BASE_CONVERSATION, {"role": "user", "content": observation}]
        rendered = self._render(conversation, add_generation_prompt=True)
        if not rendered.startswith(self._base):
            raise ValueError("chat template renders the base conversation differently")
        end_of_turn = self._tokenizer.eos_token if turn_finished else ""
        return end_of_turn + rendered[len(self._base) :]

    def _render(self, messages: list[Message], add_generation_prompt: bool) -> str:
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
