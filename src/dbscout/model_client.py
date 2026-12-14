"""Client for any server with an OpenAI-style /v1/completions endpoint.

Works with mlx_lm.server on a Mac and with vLLM on GPU machines. It uses raw text
completion rather than chat so the prompt text is built exactly as SkyRL builds its
token ids (dbscout.eval.turns), not re-rendered by the server.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class SamplingParams:
    """Generation settings. Defaults are SkyRL's text-to-SQL settings.

    Attributes:
        max_tokens: Most tokens generated per turn (SkyRL: max_generate_length=3000).
        temperature: SkyRL: 0.6.
        top_p: SkyRL: 0.95.
        top_k: 0 means off. Sent explicitly because vLLM otherwise takes Qwen3's
            generation_config.json value (20), while MLX's sampler keeps it off.
        stop: Generation pauses after a tool call or a final answer.
    """

    max_tokens: int = 3000
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 0
    stop: tuple[str, ...] = ("</sql>", "</solution>")


@dataclass(frozen=True)
class Completion:
    """Generated text and why generation stopped ("stop", "length", ...)."""

    text: str
    finish_reason: str | None


class ModelEndpointError(RuntimeError):
    """The model server failed or returned something unusable."""


class CompletionModel(Protocol):
    """Anything that continues a prompt; ModelClient or a test double."""

    def complete(self, prompt: str, params: SamplingParams) -> Completion: ...


class ModelClient:
    """Sends prompts to an OpenAI-style /v1/completions endpoint."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 600.0) -> None:
        """Creates a client.

        Args:
            base_url: Server root, e.g. http://127.0.0.1:8080.
            model: Model name the server should use.
            timeout_s: Seconds to wait for one completion.
        """
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s

    def complete(self, prompt: str, params: SamplingParams) -> Completion:
        """Continues prompt.

        Raises:
            ModelEndpointError: If the server is unreachable, returns an error
                status, or returns a response without a completion.
        """
        body = {
            "model": self._model,
            "prompt": prompt,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "stop": list(params.stop),
        }
        choices = self._request("/v1/completions", body).get("choices") or [{}]
        if "text" not in choices[0]:
            raise ModelEndpointError(
                f"unexpected response from {self._base_url}/v1/completions"
            )
        return Completion(
            text=choices[0]["text"], finish_reason=choices[0].get("finish_reason")
        )

    def get(self, path: str) -> dict[str, Any]:
        """Returns the JSON at path on the server, e.g. vLLM's /version.

        Raises:
            ModelEndpointError: If the server is unreachable or returns an error.
        """
        return self._request(path, body=None)

    def _request(self, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        request = urllib.request.Request(
            url,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise ModelEndpointError(f"{url} returned HTTP {error.code}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise ModelEndpointError(f"{url} unreachable: {error}") from error


def collect_until_stop(chunks: Iterator[str], stop: tuple[str, ...]) -> Completion:
    """Joins streamed text, cutting it at the first stop string.

    Matches OpenAI semantics: the stop string itself is left out. Stops reading
    chunks as soon as one appears, which ends generation early.

    Args:
        chunks: Generated text, piece by piece.
        stop: Strings that end the turn.

    Returns:
        The text before the stop string, with finish_reason "stop", or all the text
        with finish_reason "length" if no stop string appeared.
    """
    text = ""
    for chunk in chunks:
        text += chunk
        # A stop string can span chunks, so search only the region it could end in.
        search_from = max(0, len(text) - len(chunk) - max(map(len, stop), default=0))
        positions = [i for s in stop if (i := text.find(s, search_from)) != -1]
        if positions:
            return Completion(text=text[: min(positions)], finish_reason="stop")
    return Completion(text=text, finish_reason="length")


def mark_model_end(
    completion: Completion, stream_finish_reason: str | None
) -> Completion:
    """Reports "stop" when the model ended its turn itself, as OpenAI servers do.

    collect_until_stop says "length" whenever no stop string appeared, but the stream
    also ends when the model writes its end-of-turn token; mlx-lm then reports
    "stop". The difference matters: SkyRL closes a turn that ended either way, and
    leaves one cut off at the token limit open.

    Args:
        completion: What collect_until_stop returned.
        stream_finish_reason: The generator's own reason for ending, if known.
    """
    if completion.finish_reason == "length" and stream_finish_reason == "stop":
        return Completion(text=completion.text, finish_reason="stop")
    return completion
