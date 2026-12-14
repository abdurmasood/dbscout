import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from dbscout.model_client import (
    Completion,
    ModelClient,
    ModelEndpointError,
    SamplingParams,
    collect_until_stop,
    mark_model_end,
)


class FakeCompletionsServer:
    """A local HTTP server that records requests and replies with a set response."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.status = 200
        self.get_replies: dict[str, dict[str, Any]] = {}
        self.reply: dict[str, Any] = {
            "choices": [
                {"text": "<think>t</think><sql>SELECT 1", "finish_reason": "stop"}
            ]
        }
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.requests.append((self.path, json.loads(body)))
                self._send(fake.reply)

            def do_GET(self) -> None:
                self._send(fake.get_replies.get(self.path, {}))

            def _send(self, reply: dict[str, Any]) -> None:
                payload = json.dumps(reply).encode()
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def fake_server() -> Iterator[FakeCompletionsServer]:
    fake = FakeCompletionsServer()
    thread = threading.Thread(target=fake.server.serve_forever, daemon=True)
    thread.start()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def test_sends_prompt_and_sampling_params_to_completions_endpoint(
    fake_server: FakeCompletionsServer,
) -> None:
    client = ModelClient(fake_server.url, model="qwen")
    params = SamplingParams(max_tokens=100, temperature=0.6, top_p=0.95)

    client.complete("PROMPT", params)

    assert fake_server.requests == [
        (
            "/v1/completions",
            {
                "model": "qwen",
                "prompt": "PROMPT",
                "max_tokens": 100,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 0,
                "stop": ["</sql>", "</solution>"],
            },
        )
    ]


def test_sends_top_k_so_the_server_cannot_fill_in_its_own(
    fake_server: FakeCompletionsServer,
) -> None:
    # vLLM would otherwise take top_k=20 from Qwen3's generation_config.json.
    client = ModelClient(fake_server.url, model="qwen")

    client.complete("PROMPT", SamplingParams())

    assert fake_server.requests[0][1]["top_k"] == 0


def test_get_returns_the_json_at_a_path(fake_server: FakeCompletionsServer) -> None:
    fake_server.get_replies["/version"] = {"version": "0.35.0"}
    client = ModelClient(fake_server.url, model="qwen")

    assert client.get("/version") == {"version": "0.35.0"}


def test_get_raises_when_server_returns_an_error_status(
    fake_server: FakeCompletionsServer,
) -> None:
    fake_server.status = 404
    client = ModelClient(fake_server.url, model="qwen")

    with pytest.raises(ModelEndpointError, match="/version returned HTTP 404"):
        client.get("/version")


def test_returns_generated_text_and_finish_reason(
    fake_server: FakeCompletionsServer,
) -> None:
    client = ModelClient(fake_server.url, model="qwen")

    completion = client.complete("PROMPT", SamplingParams())

    assert completion == Completion(
        text="<think>t</think><sql>SELECT 1", finish_reason="stop"
    )


def test_raises_when_server_returns_an_error_status(
    fake_server: FakeCompletionsServer,
) -> None:
    fake_server.status = 500
    client = ModelClient(fake_server.url, model="qwen")

    with pytest.raises(ModelEndpointError, match="500"):
        client.complete("PROMPT", SamplingParams())


def test_raises_when_response_has_no_choices(
    fake_server: FakeCompletionsServer,
) -> None:
    fake_server.reply = {"error": "something odd"}
    client = ModelClient(fake_server.url, model="qwen")

    with pytest.raises(ModelEndpointError, match="unexpected response"):
        client.complete("PROMPT", SamplingParams())


def test_raises_when_server_is_unreachable() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    client = ModelClient(f"http://127.0.0.1:{closed_port}", model="qwen")

    with pytest.raises(ModelEndpointError, match="unreachable"):
        client.complete("PROMPT", SamplingParams())


def test_collect_cuts_text_at_the_first_stop_string() -> None:
    chunks = iter(["<think>t</think><s", "ql>SELECT 1</s", "ql> more text"])

    completion = collect_until_stop(chunks, stop=("</sql>", "</solution>"))

    assert completion == Completion(
        text="<think>t</think><sql>SELECT 1", finish_reason="stop"
    )


def test_collect_stops_consuming_chunks_once_a_stop_string_appears() -> None:
    consumed: list[str] = []

    def chunks() -> Iterator[str]:
        for chunk in ["<solution>x</solution>", "never needed"]:
            consumed.append(chunk)
            yield chunk

    collect_until_stop(chunks(), stop=("</solution>",))

    assert consumed == ["<solution>x</solution>"]


def test_collect_reports_length_when_no_stop_string_appears() -> None:
    completion = collect_until_stop(
        iter(["<think>still ", "thinking"]), stop=("</sql>",)
    )

    assert completion == Completion(
        text="<think>still thinking", finish_reason="length"
    )


def test_reports_stop_when_the_model_ended_its_own_turn() -> None:
    collected = Completion(text="<think>done</think>", finish_reason="length")

    completion = mark_model_end(collected, stream_finish_reason="stop")

    assert completion == Completion(text="<think>done</think>", finish_reason="stop")


def test_keeps_length_when_the_token_limit_ended_the_turn() -> None:
    collected = Completion(text="<think>still", finish_reason="length")

    completion = mark_model_end(collected, stream_finish_reason="length")

    assert completion.finish_reason == "length"
