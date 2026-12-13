"""Runs a model in-process with MLX on Apple Silicon.

Used instead of mlx_lm.server because the server moves <think>...</think> text into a
separate reasoning channel and its /v1/completions endpoint drops it. SkyRL's grader
requires <think> blocks in the transcript, so we need the raw generated text.
"""

from collections.abc import Iterator

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from dbscout.model_client import Completion, SamplingParams, collect_until_stop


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
        return collect_until_stop(_texts(responses), params.stop)


def _texts(responses: Iterator) -> Iterator[str]:
    for response in responses:
        yield response.text
