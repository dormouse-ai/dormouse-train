"""Contract tests for the demo server: no silent truncation, stop, limits, errors."""

from __future__ import annotations

import http.client
import importlib.util
import json
import threading
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("serve_openai", ROOT / "tools" / "serve_openai.py")
assert SPEC and SPEC.loader
server_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server_mod)
Engine = server_mod.Engine
PromptTooLong = server_mod.PromptTooLong


class StubEngine:
    """Records what the handler forwards; returns a fixed reply."""

    model_id = "dormouse-test1234"
    fingerprint = "dormouse-train-test-test1234"
    version = "0.0.0"
    checkpoint_name = "ckpt.pt"
    created = 0
    max_tokens = 64

    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any, Any]] = []

    def reply(
        self, messages: list[dict[str, Any]], limit: int | None = None, stop: Any = ()
    ) -> dict[str, Any]:
        self.calls.append((messages, limit, stop))
        return {
            "content": "ok",
            "tool_call": None,
            "finish_reason": "stop",
            "prompt_tokens": 3,
            "completion_tokens": 2,
        }


@pytest.fixture()
def server(monkeypatch: pytest.MonkeyPatch) -> tuple[str, int, StubEngine]:
    engine = StubEngine()
    server_mod._Handler.engine = engine  # type: ignore[attr-defined]
    httpd = server_mod._Server(("127.0.0.1", 0), server_mod._Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    yield str(host), int(port), engine
    httpd.shutdown()
    httpd.server_close()


def _post(host: str, port: int, payload: Any) -> tuple[int, dict[str, Any]]:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, json.loads(data)


def test_server_accepts_a_burst_of_eight(server: tuple[str, int, StubEngine]) -> None:
    assert server_mod._Server.request_queue_size >= 8
    host, port, _ = server
    from concurrent.futures import ThreadPoolExecutor

    def call(_: int) -> int:
        status, _ = _post(host, port, {"messages": [{"role": "user", "content": "hi"}]})
        return status

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(call, range(8)))
    assert statuses == [200] * 8


def test_malformed_json_is_a_400(server: tuple[str, int, StubEngine]) -> None:
    host, port, engine = server
    status, body = _post(host, port, b"{not json")
    assert status == 400
    assert "invalid JSON" in body["error"]["message"]
    assert engine.calls == []


def test_empty_messages_is_a_400(server: tuple[str, int, StubEngine]) -> None:
    host, port, engine = server
    status, body = _post(host, port, {"messages": []})
    assert status == 400
    assert "non-empty" in body["error"]["message"]
    assert engine.calls == []


def test_standard_max_tokens_is_forwarded(server: tuple[str, int, StubEngine]) -> None:
    host, port, engine = server
    status, body = _post(
        host,
        port,
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 7},
    )
    assert status == 200
    assert engine.calls[0][1] == 7
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def test_stop_sequence_is_forwarded(server: tuple[str, int, StubEngine]) -> None:
    host, port, engine = server
    status, _ = _post(
        host,
        port,
        {"messages": [{"role": "user", "content": "hi"}], "stop": ["STOP"]},
    )
    assert status == 200
    assert engine.calls[0][2] == ["STOP"]


def test_reply_names_the_served_checkpoint(server: tuple[str, int, StubEngine]) -> None:
    host, port, _ = server
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("GET", "/v1/models")
    response = conn.getresponse()
    models = json.loads(response.read())
    conn.close()
    assert models["data"][0]["id"] == "dormouse-test1234"
    status, body = _post(
        host,
        port,
        {"model": "something-else", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert status == 200
    assert body["model"] == "dormouse-test1234"
    assert body["system_fingerprint"] == "dormouse-train-test-test1234"


class FakeTokenizer:
    """One character per id, so the stop scan is visible in the output."""

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + token) for token in ids)


class FakeModel:
    """Chooses the next token from a fixed sequence."""

    def __init__(self, sequence: list[int]) -> None:
        self.sequence = sequence
        self.position = 0

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        position = self.position
        self.position += 1
        token = self.sequence[position] if position < len(self.sequence) else 0
        logits = torch.full((1, int(batch.shape[1]), 32), -10.0)
        logits[0, :, token] = 10.0
        return logits


def test_generate_uses_one_prefill_then_one_step_per_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The demo path must not sweep the whole window for every new token."""

    class FakeSession:
        def __init__(self) -> None:
            self.prefills = 0
            self.steps = 0
            self.tokens = iter([1, 2, 3, 0])

        def _logits(self, token: int) -> torch.Tensor:
            logits = torch.full((1, 1, 32), -10.0)
            logits[0, -1, token] = 10.0
            return logits

        def prefill(self, ids: torch.Tensor) -> torch.Tensor:
            self.prefills += 1
            return self._logits(next(self.tokens))

        def step(self) -> torch.Tensor:
            self.steps += 1
            return self._logits(next(self.tokens))

    session = FakeSession()
    monkeypatch.setattr(server_mod, "AgentSession", lambda *args, **kwargs: session)
    engine = object.__new__(Engine)
    engine.seq_len = 16
    engine.device = "cpu"
    engine.stop_text = "<|end|>"
    engine.tokenizer = FakeTokenizer()
    engine.model = type("Model", (), {"config": object()})()
    engine.session = None
    text, reason, produced = engine.generate([10], 3)
    assert text == "BCD"
    assert reason == "length"
    assert produced == 3
    assert session.prefills == 1
    assert session.steps == 2
    assert engine.session is session


def test_generate_honours_a_client_stop_sequence() -> None:
    engine = object.__new__(Engine)
    engine.seq_len = 8
    engine.device = "cpu"
    engine.stop_text = "<|end|>"
    engine.tokenizer = FakeTokenizer()
    # A B S T O P -> decode is "ABSTOP"; the stop token is the last four.
    engine.model = FakeModel([0, 1, 18, 19, 14, 15])
    text, reason, produced = engine.generate([10], 8, ["STOP"])
    assert text == "AB"
    assert reason == "stop"
    assert produced == 6


def test_long_prompt_is_an_error_not_a_truncation() -> None:
    engine = object.__new__(Engine)
    engine.seq_len = 4
    with pytest.raises(PromptTooLong):
        engine.generate([1, 2, 3, 4, 5], 1)


def test_reply_clamps_generation_to_the_window() -> None:
    engine = object.__new__(Engine)
    engine.seq_len = 5
    engine.max_tokens = 10
    engine.lock = threading.Lock()
    engine.prompt_ids = lambda messages: [1, 2, 3]  # type: ignore[method-assign]
    seen: list[int] = []

    def generate(prompt: list[int], limit: int, stop: Any = ()) -> tuple[str, str, int]:
        seen.append(limit)
        return "", "length", 0

    engine.generate = generate  # type: ignore[method-assign]
    result = engine.reply([{"role": "user", "content": "hi"}])
    assert seen == [2]
    assert result["finish_reason"] == "length"
