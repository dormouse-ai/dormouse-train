"""Contract tests for the demo server: no silent truncation, stop, limits, errors."""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import importlib.util
import json
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("serve_openai", ROOT / "tools" / "serve_openai.py")
assert SPEC and SPEC.loader
server_mod = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = server_mod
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
    step = 0
    seq_len = 16
    parameters = 1
    device = "cpu"
    dtype = "fp32"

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
            "stopped_by": "model",
            "cut": None,
            "dropped_chars": 0,
            "prompt_tokens": 3,
            "completion_tokens": 2,
        }


class RaisingEngine(StubEngine):
    """A reply that fails the way a permission error did, with a path in the message."""

    def reply(
        self, messages: list[dict[str, Any]], limit: int | None = None, stop: Any = ()
    ) -> dict[str, Any]:
        self.calls.append((messages, limit, stop))
        raise PermissionError("cannot open /home/sehaxe/.ssh/id_ed25519: permission denied")


@contextlib.contextmanager
def _running(engine: Any) -> Iterator[tuple[str, int]]:
    server_mod._Handler.engine = engine  # type: ignore[attr-defined]
    httpd = server_mod._Server(("127.0.0.1", 0), server_mod._Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = httpd.server_address[:2]
        yield str(host), int(port)
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture()
def server() -> Iterator[tuple[str, int, StubEngine]]:
    engine = StubEngine()
    with _running(engine) as (host, port):
        yield host, port, engine


def _post(host: str, port: int, payload: Any) -> tuple[int, dict[str, Any]]:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, json.loads(data)


def _post_stream(
    host: str, port: int, payload: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Send a real `stream: true` request; return every chunk and the final one."""
    body = json.dumps({**payload, "stream": True}).encode()
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200
    raw = response.read().decode()
    conn.close()
    chunks = []
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: ") :]
        if data == "[DONE]":
            continue
        chunks.append(json.loads(data))
    assert chunks
    finish = next(chunk for chunk in reversed(chunks) if chunk.get("choices"))
    return chunks, finish


def _streamed_content(chunks: list[dict[str, Any]]) -> str:
    return "".join(
        choice.get("delta", {}).get("content") or ""
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )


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


class PieceTokenizer:
    """One scripted string per id, so a decode is exactly the script."""

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces

    def encode(self, text: str) -> Any:
        return SimpleNamespace(ids=[0])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.pieces[token] for token in ids)


def _script_engine(pieces: list[str]) -> Any:
    """A real `Engine` whose tokens follow `pieces`, so the stream is exact."""
    engine = object.__new__(Engine)
    engine.seq_len = 64
    engine.max_tokens = 64
    engine.device = "cpu"
    engine.stop_text = "<|end|>"
    engine.tokenizer = PieceTokenizer(pieces)
    engine.model = FakeModel(list(range(len(pieces))))
    engine.session = None
    engine.lock = threading.Lock()
    engine.prompt_ids = lambda messages: [0]  # type: ignore[method-assign]
    engine.model_id = "dormouse-script0000"
    engine.fingerprint = "dormouse-train-test-script0000"
    engine.step = 0
    return engine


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
    text, reason, produced, stopped_by = engine.generate([10], 3)
    assert text == "BCD"
    assert reason == "length"
    assert produced == 3
    assert stopped_by == "budget"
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
    text, reason, produced, stopped_by = engine.generate([10], 8, ["STOP"])
    assert text == "AB"
    assert reason == "stop"
    assert produced == 6
    #: A client stop is the harness ending the turn, not the model's own end token.
    assert stopped_by == "harness"


def test_the_end_token_is_a_model_stop() -> None:
    """Only `<|end|>` counts as the model stopping; a budget cut is not a stop."""

    class EndTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "<|end|>"

    engine = object.__new__(Engine)
    engine.seq_len = 8
    engine.device = "cpu"
    engine.stop_text = "<|end|>"
    engine.tokenizer = EndTokenizer()
    engine.model = FakeModel([0])
    text, reason, produced, stopped_by = engine.generate([10], 4)
    assert (text, reason, produced, stopped_by) == ("", "stop", 1, "model")


def test_the_user_boundary_is_not_a_model_stop() -> None:
    class BoundaryTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "<|user|>"

    engine = object.__new__(Engine)
    engine.seq_len = 8
    engine.device = "cpu"
    engine.stop_text = "<|end|>"
    engine.tokenizer = BoundaryTokenizer()
    engine.model = FakeModel([0])
    assert engine.generate([10], 4)[3] == "harness"


def test_a_partial_tool_call_marker_is_not_streamed() -> None:
    assert server_mod._visible_text("hello <tool_call>{") == "hello "
    assert server_mod._visible_text("abc<tool_ca") == "abc"
    assert server_mod._visible_text("plain") == "plain"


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

    def generate(
        prompt: list[int], limit: int, stop: Any = (), on_text: Any = None
    ) -> tuple[str, str, int, str]:
        seen.append(limit)
        return "", "length", 0, "budget"

    engine.generate = generate  # type: ignore[method-assign]
    result = engine.reply([{"role": "user", "content": "hi"}])
    assert seen == [2]
    assert result["finish_reason"] == "length"


def test_infinite_max_tokens_is_a_400_before_generation(
    server: tuple[str, int, StubEngine],
) -> None:
    """`Infinity`/`1e400` parse as `inf`; `int(inf)` used to kill the connection."""
    host, port, engine = server
    for raw in (
        b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":Infinity}',
        b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1e400}',
    ):
        status, body = _post(host, port, raw)
        assert status == 400, raw
        assert "max_tokens" in body["error"]["message"]
    assert engine.calls == []


def test_a_deeply_nested_body_is_a_400_not_a_disconnect(
    server: tuple[str, int, StubEngine],
) -> None:
    """`json.loads` is recursive; 100k arrays raised `RecursionError` past the handler."""
    host, port, engine = server
    depth = 100_000
    status, body = _post(host, port, b"[" * depth + b"]" * depth)
    assert status == 400
    # Python 3.15's json raises RecursionError; 3.14 decodes deep arrays iteratively
    # and the object check fires instead. Either way the client gets a 400, not a
    # disconnect.
    message = body["error"]["message"]
    assert "nested" in message or "JSON object" in message
    assert engine.calls == []


def test_a_body_over_the_limit_is_refused_before_parsing(
    server: tuple[str, int, StubEngine], monkeypatch: pytest.MonkeyPatch
) -> None:
    host, port, engine = server
    monkeypatch.setattr(server_mod, "MAX_BODY", 64)
    big = json.dumps({"messages": [{"role": "user", "content": "hi"}], "pad": "x" * 200})
    assert len(big.encode()) > 64
    status, body = _post(host, port, big.encode())
    assert status == 413
    assert "0..64" in body["error"]["message"]
    assert engine.calls == []


def test_the_500_body_does_not_echo_the_exception() -> None:
    """The old body printed the exception, and a probe read an absolute key path."""
    with _running(RaisingEngine()) as (host, port):
        status, body = _post(host, port, {"messages": [{"role": "user", "content": "hi"}]})
    assert status == 500
    text = json.dumps(body)
    assert "id_ed25519" not in text
    assert "/home/" not in text
    assert body["error"]["message"] == "the model failed to answer"


def test_the_engine_loads_the_checkpoint_with_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shared checkpoint must be data; `weights_only=False` is code execution."""
    seen: dict[str, Any] = {}

    def fake_load(path: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise RuntimeError("stop after the loader")

    monkeypatch.setattr(server_mod.torch, "load", fake_load)
    monkeypatch.setattr(server_mod, "load_config", lambda _: SimpleNamespace())
    with pytest.raises(RuntimeError, match="stop after the loader"):
        Engine(tmp_path / "cfg.toml", tmp_path / "ckpt.pt", 4, device="cpu")
    assert seen.get("weights_only") is True


def test_a_normal_completion_answers_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hardened handler still serves a real tiny model, not only a stub."""
    import tokenizers

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    small = ModelConfig(
        layers=1,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=64,
        seq_len=16,
    )
    checkpoint = tmp_path / "ckpt.pt"
    torch.save({"model": DormouseModel(small).state_dict()}, checkpoint)

    class TinyTokenizer:
        def encode(self, text: str) -> Any:
            return SimpleNamespace(ids=[1, 2, 3])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "ok"

    monkeypatch.setattr(
        server_mod,
        "load_config",
        lambda _: SimpleNamespace(model=small, data=SimpleNamespace(tokenizer="unused")),
    )
    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda _: TinyTokenizer()))
    engine = Engine(tmp_path / "cfg.toml", checkpoint, 2, device="cpu")
    with _running(engine) as (host, port):
        status, body = _post(
            host,
            port,
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
        )
    assert status == 200, body
    assert body["choices"][0]["message"]["content"] == "ok"
    assert body["choices"][0]["finish_reason"] == "length"


def _tiny_config(**overrides: Any) -> Any:
    from dormouse_train.config import ModelConfig

    base = ModelConfig(
        layers=1,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=64,
        seq_len=16,
    )
    return dataclasses.replace(base, **overrides)


def _tiny_checkpoint(path: Path, config: Any, *, embed: bool = True) -> Path:
    """A real tiny model, with the same config payload the trainer writes."""
    from dormouse_train.model.model import DormouseModel

    payload: dict[str, Any] = {"model": DormouseModel(config).state_dict()}
    if embed:
        payload["config"] = {
            "model": json.loads(json.dumps(dataclasses.asdict(config))),
            "data": {"tokenizer": "unused"},
        }
    torch.save(payload, path)
    return path


def test_an_explicit_config_that_contradicts_the_checkpoint_names_the_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old path reached `load_state_dict` and died on a raw 'Missing key(s)'."""
    config = _tiny_config()
    checkpoint = _tiny_checkpoint(tmp_path / "ckpt.pt", config)
    given = _tiny_config(layers=2)
    monkeypatch.setattr(
        server_mod,
        "load_config",
        lambda _: SimpleNamespace(model=given, data=SimpleNamespace(tokenizer="unused")),
    )
    with pytest.raises(server_mod.LoudError) as caught:
        Engine(tmp_path / "cfg.toml", checkpoint, 4, device="cpu")
    message = str(caught.value)
    assert "model.layers" in message
    assert "2 in the config, 1 in the checkpoint" in message


def test_a_checkpoint_without_a_config_payload_is_refused_by_name(tmp_path: Path) -> None:
    checkpoint = _tiny_checkpoint(tmp_path / "old.pt", _tiny_config(), embed=False)
    with pytest.raises(server_mod.LoudError) as caught:
        Engine.from_checkpoint(checkpoint, 4, device="cpu")
    message = str(caught.value)
    assert "old.pt" in message
    assert "carries no config" in message


def test_from_checkpoint_builds_the_model_its_payload_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No TOML and no corpus: the embedded model table is the only source of shape."""
    import tokenizers

    config = _tiny_config()
    checkpoint = _tiny_checkpoint(tmp_path / "ckpt.pt", config)
    monkeypatch.setattr(
        tokenizers.Tokenizer, "from_file", staticmethod(lambda _: SimpleNamespace())
    )
    engine = Engine.from_checkpoint(checkpoint, 4, device="cpu")
    assert engine.seq_len == config.seq_len
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    engine.model.load_state_dict(payload["model"], strict=True)


def test_a_tokenizer_wider_than_the_model_is_reduced_and_says_so(tmp_path: Path) -> None:
    """The 138M embeds a 32773-id tokenizer path but has a 32768-row embedding."""
    path = tmp_path / "tok.json"
    path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [
                    {
                        "id": 5,
                        "content": "<|x|>",
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                ],
                "normalizer": None,
                "pre_tokenizer": None,
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4},
                    "unk_token": "a",
                },
            }
        )
    )
    tokenizer, note = server_mod._load_tokenizer(path, 5)
    assert note is not None and "<|x|>" in note
    assert max(tokenizer.get_vocab().values()) < 5


def test_visible_text_holds_back_every_control_marker() -> None:
    """A delta may never end where a control marker is starting."""
    assert server_mod._visible_text("F<|end|>") == "F"
    assert server_mod._visible_text("F<|end") == "F"
    assert server_mod._visible_text("a<|us") == "a"
    assert server_mod._visible_text("a<|tool") == "a"
    assert server_mod._visible_text("a<|res") == "a"
    assert server_mod._visible_text("ABSTO", ("STOP",)) == "AB"


def test_a_streamed_model_stop_ships_no_marker_and_reassembles() -> None:
    """The demo's headline turn: the model stops itself, the client sees only prose."""
    pieces = ["H", "i", "<|end|>"]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}
    with _running(_script_engine(pieces)) as (host, port):
        chunks, final = _post_stream(host, port, payload)
    deltas = _streamed_content(chunks)
    with _running(_script_engine(pieces)) as (host, port):
        status, body = _post(host, port, payload)
    assert status == 200
    assert deltas == body["choices"][0]["message"]["content"] == "Hi"
    for marker in ("<|end|>", "<|user|>", "<|tool|>", "<|result|>", "<tool_call>"):
        assert marker not in deltas
    assert final["dormouse"]["stopped_by"] == "model"
    assert final["choices"][0]["finish_reason"] == "stop"


def test_a_streamed_client_stop_is_harness_and_ships_no_stop_string() -> None:
    pieces = ["A", "B", "S", "T", "O", "P"]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stop": ["STOP"]}
    with _running(_script_engine(pieces)) as (host, port):
        chunks, final = _post_stream(host, port, payload)
    deltas = _streamed_content(chunks)
    assert deltas == "AB"
    for marker in ("STOP", "STO", "<|end|>", "<|user|>", "<tool_call>"):
        assert marker not in deltas
    assert final["dormouse"]["stopped_by"] == "harness"


def test_a_streamed_tool_call_ships_neither_the_marker_nor_a_stripped_space() -> None:
    """The non-stream tool reply strips the space before `<tool_call>`; the stream must
    reassemble to that same content."""
    pieces = [
        "H",
        "ey",
        " ",
        "<tool_call>",
        '{"name":"shell","arguments":{"command":"ls"}}',
        "</tool_call>",
    ]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6}
    with _running(_script_engine(pieces)) as (host, port):
        chunks, final = _post_stream(host, port, payload)
    deltas = _streamed_content(chunks)
    assert deltas == "Hey"
    assert "<tool_call>" not in deltas
    calls = final["choices"][0]["delta"]["tool_calls"]
    assert calls[0]["function"]["name"] == "shell"


def test_a_delta_is_written_only_outside_the_generation_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled client must not hold up the next request's generation."""
    engine = _script_engine(["A", "B", "<|end|>"])
    written_under_lock: list[bool] = []
    original = server_mod._Handler._chunk

    def spy(self: Any, payload: dict[str, Any]) -> None:
        written_under_lock.append(engine.lock.locked())
        original(self, payload)

    monkeypatch.setattr(server_mod._Handler, "_chunk", spy)
    with _running(engine) as (host, port):
        _post_stream(host, port, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3})
    assert written_under_lock
    assert not any(written_under_lock)


def test_a_client_disconnect_ends_only_that_stream(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A broken pipe is caught once, silently; it never becomes a traceback per chunk."""
    engine = _script_engine(["A", "B", "<|end|>"])

    def gone(self: Any, payload: dict[str, Any]) -> None:
        raise BrokenPipeError("client went away")

    monkeypatch.setattr(server_mod._Handler, "_chunk", gone)
    with _running(engine) as (host, port):
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True}
            ).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            response = conn.getresponse()
            response.read()
        except OSError:
            pass
        finally:
            conn.close()
    assert "Traceback" not in capsys.readouterr().err


def test_other_control_markers_are_cut_from_the_content() -> None:
    class MarkerTokenizer:
        def __init__(self, text: str) -> None:
            self.text = text

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return self.text

    for marker in ("<|tool|>", "<|result|>"):
        engine = object.__new__(Engine)
        engine.seq_len = 8
        engine.device = "cpu"
        engine.stop_text = "<|end|>"
        engine.tokenizer = MarkerTokenizer(marker)
        engine.model = FakeModel([0])
        engine.session = None
        text, _, _, stopped_by = engine.generate([10], 4)
        assert text == "", marker
        assert stopped_by == "budget", marker


def test_a_malformed_tool_marker_is_not_content() -> None:
    engine = object.__new__(Engine)
    engine.seq_len = 8
    engine.max_tokens = 8
    engine.lock = threading.Lock()
    engine.prompt_ids = lambda messages: [1]  # type: ignore[method-assign]
    engine.generate = lambda prompt, limit, stop=(), on_text=None: (  # type: ignore[method-assign]
        "hi<tool_call>junk",
        "length",
        4,
        "budget",
    )
    result = engine.reply([{"role": "user", "content": "hi"}])
    assert result["content"] == "hi"


def test_a_client_stop_that_prefixes_the_model_marker_does_not_mislabel() -> None:
    """`min((index, marker))` tie-broke on the string, so `<|end` called a model stop
    `harness`."""

    class EndTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "<|end|>"

    engine = object.__new__(Engine)
    engine.seq_len = 8
    engine.device = "cpu"
    engine.stop_text = "<|end|>"
    engine.tokenizer = EndTokenizer()
    engine.model = FakeModel([0])
    engine.session = None
    assert engine.generate([10], 4, ["<|end"])[3] == "model"


class SlowModel(FakeModel):
    """A forward slow enough that a buffered stream is measurable."""

    def __init__(self, sequence: list[int], delay: float) -> None:
        super().__init__(sequence)
        self.delay = delay

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        time.sleep(self.delay)
        return super().__call__(batch)


def _timed_stream(host: str, port: int, payload: dict[str, Any]) -> tuple[float, float, bytes]:
    """Stream over a raw socket; return (first body byte, last, whole body)."""
    body = json.dumps({**payload, "stream": True}).encode()
    head = (
        "POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode()
    first: float | None = None
    chunks: list[bytes] = []
    with socket.create_connection((host, port), timeout=10) as sock:
        sock.sendall(head + body)
        buffer = b""
        reading_body = False
        while True:
            data = sock.recv(4096)
            arrived = time.monotonic()
            if not data:
                break
            if not reading_body:
                buffer += data
                split = buffer.find(b"\r\n\r\n")
                if split < 0:
                    continue
                reading_body = True
                data = buffer[split + 4 :]
                if not data:
                    continue
            if first is None:
                first = arrived
            chunks.append(data)
    assert first is not None
    return first, time.monotonic(), b"".join(chunks)


def _reply_and_stream(
    pieces: list[str], payload: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The same script through both paths; the streamed content must reassemble."""
    with _running(_script_engine(pieces)) as (host, port):
        status, body = _post(host, port, payload)
    assert status == 200
    with _running(_script_engine(pieces)) as (host, port):
        chunks, final = _post_stream(host, port, payload)
    assert _streamed_content(chunks) == body["choices"][0]["message"]["content"]
    return body, final


def test_a_delta_reaches_the_client_while_generation_still_runs() -> None:
    """Buffered deltas made the TUI a frozen pane: the first frame arrived last."""
    pieces = ["A", "B", "C", "D"]
    engine = _script_engine(pieces)
    engine.model = SlowModel(list(range(len(pieces))), 0.1)
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    started = time.monotonic()
    with _running(engine) as (host, port):
        first, end, body = _timed_stream(host, port, payload)
    elapsed = end - started
    assert elapsed >= 0.35, "the slow forwards really ran"
    assert first - started <= elapsed / 2, (first - started, elapsed)
    assert b"data: [DONE]" in body


def test_a_marker_cut_is_reported_not_silent() -> None:
    """`42<|tool|>junk<|end|>` read as a clean stop with the tail gone."""
    pieces = ["the answer is 42", "<|tool|>junk", "<|end|>"]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}
    body, final = _reply_and_stream(pieces, payload)
    assert body["choices"][0]["message"]["content"] == "the answer is 42"
    assert body["dormouse"]["stopped_by"] == "model"
    assert body["dormouse"]["cut"] == "marker"
    assert body["dormouse"]["dropped_chars"] == 4
    assert final["dormouse"]["cut"] == "marker"
    assert final["dormouse"]["dropped_chars"] == 4


def test_a_malformed_tool_call_reports_the_dropped_tail() -> None:
    pieces = ["hello", "<tool_call>junk no close"]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
    body, final = _reply_and_stream(pieces, payload)
    message = body["choices"][0]["message"]
    assert message["content"] == "hello"
    assert message.get("tool_calls") is None
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["dormouse"]["cut"] == "malformed_tool_call"
    assert body["dormouse"]["dropped_chars"] == 13
    assert final["dormouse"]["cut"] == "malformed_tool_call"


def test_prose_after_a_tool_call_is_counted_not_silently_dropped() -> None:
    call = '<tool_call>{"name":"shell","arguments":{"command":"ls"}}</tool_call>'
    pieces = ["Hey", " ", call, " and then prose after"]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    body, final = _reply_and_stream(pieces, payload)
    message = body["choices"][0]["message"]
    assert message["content"] == "Hey"
    assert message["tool_calls"][0]["function"]["name"] == "shell"
    assert body["dormouse"]["cut"] == "tool_call_prose"
    assert body["dormouse"]["dropped_chars"] == 22
    assert final["dormouse"]["cut"] == "tool_call_prose"


def test_a_leading_newline_before_a_tool_call_streams_like_the_non_stream_reply() -> None:
    """The non-stream side stripped the lead while the stream only rstripped."""
    call = '<tool_call>{"name":"shell","arguments":{"command":"ls"}}</tool_call>'
    pieces = ["\n", "Hey", " ", call]
    payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    body, _ = _reply_and_stream(pieces, payload)
    assert body["choices"][0]["message"]["content"] == "\nHey"
