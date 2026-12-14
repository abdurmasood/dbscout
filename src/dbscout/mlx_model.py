"""Runs a model in-process with MLX on Apple Silicon.

Used instead of mlx_lm.server because the server moves <think>...</think> text into a
separate reasoning channel and its /v1/completions endpoint drops it. SkyRL's grader
requires <think> blocks in the transcript, so we need the raw generated text.
"""

from collections.abc import Iterator

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from dbscout.model_client import (
    Completion,
    SamplingParams,
    collect_until_stop,
    mark_model_end,
)


class MlxModel:
    """Continues prompt text with a model loaded into this process."""

    def __init__(self, model_path: str) -> None:
        """Loads the model and tokenizer.

        Args:
            model_path: A Hugging Face repo id (e.g. Qwen/Qwen3-4B) or local folder.
        """
        self._model, self._tokenizer = load(model_path)

    def complete(self, prompt: str, params: SamplingParams) -> Completion:
        """Continues prompt, stopping at the first stop string or max_tokens."""
        sampler = make_sampler(
            temp=params.temperature, top_p=params.top_p, top_k=params.top_k
        )
        responses = stream_generate(
            self._model,
            self._tokenizer,
            prompt,
            max_tokens=params.max_tokens,
            sampler=sampler,
        )
        texts = _Texts(responses)
        completion = collect_until_stop(iter(texts), params.stop)
        return mark_model_end(completion, texts.finish_reason)


class _Texts:
    """Yields each response's text and keeps the last finish_reason mlx-lm gave."""

    def __init__(self, responses: Iterator) -> None:
        self._responses = responses
        self.finish_reason: str | None = None

    def __iter__(self) -> Iterator[str]:
        for response in self._responses:
            self.finish_reason = response.finish_reason
            yield response.text
