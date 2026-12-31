"""OpenAI-compatible endpoint for the dormouse checkpoint, with the agent protocol.

The harness is OpenCode; it speaks `/v1/chat/completions` and owns the filesystem, the
shell and the permissions. This server renders OpenCode's `messages` through the same
`render_chat` template the SFT bin uses, generates greedily, and turns a literal
`<tool_call>{...}</tool_call>` block into an OpenAI `tool_calls` message. A text reply
without a block is a text reply, never a fabricated call.

A tool message may carry an `exit_code` integer; without one the result is refused by
`render_messages`, so a live turn 2 is the same text the corpus trained on.

    DORMOUSE_KDA_FLA=0 python tools/serve_openai.py \
        --checkpoint runs/train138m/ckpt.pt --device cpu --port 8124

The checkpoint carries the config it was trained with. `--config` is optional: when it
is given, the model table is compared with that payload and a contradiction is refused
by field before any weight is read; serving never opens the corpus.

Streaming is served because OpenCode asks for it: each content delta reaches the socket
as soon as its token is decoded, then at most one tool-call delta, a finish chunk and
`[DONE]`. Nothing else is invented.

A reply also reports what it did not deliver: `cut` names why text was discarded and
`dropped_chars` counts it. A marker cut, a malformed `<tool_call>` tail, and prose after
a parsed call all leave a trace. Prose after a call is not sent as content because the
harness reads only `tool_calls` from that message; it is counted, not silently swallowed.

Context is exact: a prompt that does not fit the window is a 400, never a silent
left-truncation. Client `stop` sequences are honoured, `max_tokens` is accepted as
well as `max_completion_tokens`, and every reply names the checkpoint it came from.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "agentic"))

from dormouse_core.errors import LoudError
from evaluate import AgentSession
from protocol import SYSTEM, parse_tool_call, render_messages

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.data.sft import render_chat
from dormouse_train.model.decode import PrefixCache
from dormouse_train.model.model import DormouseModel

__all__ = ["Engine", "PromptTooLong", "serve"]

#: Refusing before parsing is the point: a body over this never reaches `json.loads`.
#: ponytail: one flat 8 MiB cap, raise it only for a harness that really sends more.
MAX_BODY = 8 * 1024 * 1024


def _sidecar_step(checkpoint: Path) -> int:
    """Read `ckpt.step` for checkpoints written before the step entered the file."""
    try:
        return int(checkpoint.with_suffix(".step").read_text().strip())
    except (OSError, ValueError):
        return 0


#: Markers that are protocol, not prose: no client may receive any of them.
#: `<tool_call>` is cut after parsing, so a well-formed call still reaches `tool_calls`.
CONTROL_MARKERS = ("<|end|>", "<|user|>", "<|tool|>", "<|result|>", "<tool_call>")


def _cut(text: str, markers: Sequence[str]) -> str:
    """`text` up to the first marker in `markers`."""
    cut = len(text)
    for marker in markers:
        if not marker:
            continue
        index = text.find(marker)
        if 0 <= index < cut:
            cut = index
    return text[:cut]


def _visible_text(text: str, markers: Sequence[str] = CONTROL_MARKERS) -> str:
    """The prefix of a reply that cannot be part of a control marker.

    A marker is markup, not prose. Cut at the earliest full marker, then hold back a
    suffix that is a proper prefix of one, so a streamed frame can show neither half a
    marker nor the marker itself. The final chunk flushes the exact remainder.
    """
    safe = _cut(text, markers)
    prefixes = {marker[:size] for marker in markers if marker for size in range(1, len(marker))}
    longest = max((len(prefix) for prefix in prefixes), default=0)
    for size in range(min(len(safe), longest), 0, -1):
        if safe[-size:] in prefixes:
            return safe[:-size]
    return safe


def _dropped(
    raw: str,
    delivered: str,
    markers: Sequence[str] = CONTROL_MARKERS,
    block: str | None = None,
) -> int:
    """Characters the model produced that the reply does not deliver.

    Markup is not text: every control marker and the tool-call block itself are removed
    before the comparison, so a normal model stop (`<|end|>`) reports zero. What remains
    is prose the client never saw, and it is never silent.
    """
    rest = raw.replace(block, "", 1) if block else raw
    for marker in (*CONTROL_MARKERS, *markers, "</tool_call>"):
        rest = rest.replace(marker, "")
    return max(0, len(rest.strip()) - len(delivered.strip()))


def _call_block(text: str) -> str | None:
    """The first complete `<tool_call>...` block, without its closing tag."""
    start = text.find("<tool_call>")
    if start < 0:
        return None
    end = text.find("</tool_call>", start)
    if end < 0:
        return None
    return text[start:end]


def _embedded_model_config(table: dict[str, Any]) -> ModelConfig:
    """Rebuild the model config a checkpoint carries, naming what this code cannot read."""
    known = {item.name for item in dataclasses.fields(ModelConfig)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise LoudError(
            f"checkpoint config names model.{unknown[0]}, which this server does not know",
            "the checkpoint was written by a newer trainer: serve it with that version, "
            "or rebuild it from a config this server understands",
        )
    required = [
        item.name
        for item in dataclasses.fields(ModelConfig)
        if item.default is dataclasses.MISSING and item.default_factory is dataclasses.MISSING
    ]
    missing = [name for name in required if name not in table]
    if missing:
        raise LoudError(
            f"checkpoint config is missing model.{missing[0]}",
            "the checkpoint cannot describe the model it holds; retrain or migrate it",
        )
    return ModelConfig(**table)


def _same_value(left: Any, right: Any) -> bool:
    """Compare config values, so a JSON list and the TOML tuple count as one answer."""
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _same_value(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def _refuse_conflict(path: Path, embedded: ModelConfig, given: ModelConfig) -> None:
    """Refuse an explicit config that does not describe the checkpoint, by field."""
    for item in dataclasses.fields(ModelConfig):
        checkpoint_value = getattr(embedded, item.name)
        config_value = getattr(given, item.name)
        if _same_value(checkpoint_value, config_value):
            continue
        raise LoudError(
            f"config {path} contradicts the checkpoint: model.{item.name} is "
            f"{config_value!r} in the config, {checkpoint_value!r} in the checkpoint",
            f"drop --config to serve the checkpoint's own config, or set model.{item.name} "
            f"= {checkpoint_value!r}",
        )


def _load_tokenizer(source: Any, vocabulary: int) -> tuple[Any, str | None]:
    """Load the tokenizer, keeping only ids the model's embedding can index.

    A checkpoint written when the tokenizer had 32768 ids stays servable after that
    same file grew five added tokens: ids at or above `model.vocab` cannot be embedded,
    and dropping exactly those keeps the base BPE byte-for-byte. The note says so; the
    path is never silently truncated at request time.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(source))
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        return tokenizer, None
    highest = max(get_vocab().values(), default=-1)
    if highest < vocabulary:
        return tokenizer, None
    payload = json.loads(Path(source).read_text(encoding="utf-8"))
    added = payload.get("added_tokens")
    if not isinstance(added, list):
        raise LoudError(
            f"tokenizer {source} emits ids up to {highest} but model.vocab is {vocabulary}",
            "use a tokenizer whose ids fit the model, or serve the checkpoint the "
            "tokenizer was built for",
        )
    kept = [token for token in added if int(token.get("id", -1)) < vocabulary]
    dropped = [
        str(token.get("content", "?")) for token in added if int(token.get("id", -1)) >= vocabulary
    ]
    payload["added_tokens"] = kept
    reduced = Tokenizer.from_str(json.dumps(payload))
    note = (
        f"tokenizer {source} declares ids up to {highest}; model.vocab is {vocabulary}. "
        f"Dropped {len(dropped)} added token(s) ({', '.join(dropped)}): they encode as "
        "their ordinary text, which is what the model was trained on"
    )
    return reduced, note


class PromptTooLong(ValueError):
    """The rendered prompt does not fit the model window."""

    def __init__(self, prompt_tokens: int, window: int, max_new: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.window = window
        self.max_new = max_new
        super().__init__(
            f"prompt is {prompt_tokens} tokens; window is {window} and "
            f"{max_new} completion tokens must also fit"
        )


class Engine:
    """The model plus one lock: one forward at a time, no request interleaving."""

    def __init__(
        self,
        config_path: Path | None,
        checkpoint: Path,
        max_tokens: int,
        *,
        device: str = "cuda",
        dtype: str = "fp32",
        prefix_cache_mb: float = 0.0,
    ) -> None:
        #: `weights_only=False` executes whatever the file pickles: a published model file
        #: becomes remote code execution the moment someone loads it.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        #: The config the trainer wrote beside the weights is the one the shape came from.
        #: An explicit TOML is only a cross-check; it must not contradict the payload.
        embedded = state.get("config")
        if config_path is None:
            if not isinstance(embedded, dict) or not isinstance(embedded.get("model"), dict):
                raise LoudError(
                    f"checkpoint {checkpoint} carries no config",
                    "pass --config with the TOML the run was trained with; a checkpoint "
                    "without its config cannot describe its own model",
                )
            model_config = _embedded_model_config(embedded["model"])
            data = embedded.get("data")
            source = data.get("tokenizer") if isinstance(data, dict) else None
            if not isinstance(source, str) or not source:
                raise LoudError(
                    f"checkpoint {checkpoint} carries no data.tokenizer",
                    "pass --config with the tokenizer path the run was trained against",
                )
        else:
            config = load_config(config_path)
            model_config = config.model
            source = config.data.tokenizer
            if isinstance(embedded, dict) and isinstance(embedded.get("model"), dict):
                _refuse_conflict(
                    config_path, _embedded_model_config(embedded["model"]), model_config
                )
        self.model = DormouseModel(model_config)
        #: Strict: a key the payload has and the config does not build is a shape the
        #: server would otherwise serve with the wrong weights quietly.
        self.model.load_state_dict(state["model"])
        #: The trainer records the step in the checkpoint; old files only have a sidecar.
        step = state.get("step")
        del state
        if dtype == "bf16":
            self.model = self.model.to(torch.bfloat16)
        self.model.to(device)
        self.model.eval()
        from importlib.metadata import PackageNotFoundError, version

        try:
            package_version = version("dormouse-train")
        except PackageNotFoundError:
            package_version = "0.0.0"
        stat = checkpoint.stat()
        digest = hashlib.sha256(f"{checkpoint.resolve()}:{stat.st_size}".encode()).hexdigest()[:8]
        self.version = package_version
        self.fingerprint = f"dormouse-train-{package_version}-{digest}"
        self.model_id = f"dormouse-{digest}"
        self.checkpoint_name = checkpoint.name
        self.checkpoint_path = checkpoint
        self.tokenizer_name = str(source)
        self.created = int(stat.st_mtime)
        self.tokenizer, self.tokenizer_note = _load_tokenizer(source, int(model_config.vocab))
        self.seq_len = int(model_config.seq_len)
        self.max_tokens = max_tokens
        self.device = device
        self.lock = threading.Lock()
        self.stop_text = "<|end|>"
        #: Built on the first generation: one carried state per block, so each token
        #: costs one forward instead of a full sweep over the growing window.
        self.session: AgentSession | None = None
        #: Exact-prefix state cache across requests (system prompt and shared
        #: history blocks); off unless `--prefix-cache-mb` says otherwise.
        self.prefix_cache = (
            PrefixCache(int(prefix_cache_mb * 1024 * 1024)) if prefix_cache_mb > 0 else None
        )
        self.step = int(step) if isinstance(step, int) else _sidecar_step(checkpoint)
        self.parameters = sum(int(parameter.numel()) for parameter in self.model.parameters())
        self.dtype = dtype

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path,
        max_tokens: int,
        *,
        device: str = "cuda",
        dtype: str = "fp32",
        prefix_cache_mb: float = 0.0,
    ) -> Engine:
        """Build from the config the checkpoint carries; no TOML, no corpus."""
        return cls(
            None,
            checkpoint,
            max_tokens,
            device=device,
            dtype=dtype,
            prefix_cache_mb=prefix_cache_mb,
        )

    def prompt_ids(self, messages: list[dict[str, Any]]) -> list[int]:
        """Render the conversation and append the open assistant marker."""
        converted = render_messages(messages)
        if not any(message["role"] == "system" for message in converted):
            converted.insert(0, {"role": "system", "content": SYSTEM})
        prompt = render_chat([*converted, {"role": "assistant", "content": ""}])
        return self.tokenizer.encode(prompt).ids

    def _forward(self, call: Callable[[], Any]) -> Any:
        """One model touch under the engine lock; a bare test Engine runs it unwrapped."""
        lock = getattr(self, "lock", None)
        if lock is None:
            return call()
        with lock:
            return call()

    def generate(
        self,
        prompt: list[int],
        limit: int,
        stop: Sequence[str] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> tuple[str, str, int, str]:
        """Greedy continuation; returns (text, finish_reason, produced, stopped_by).

        `limit` is already clamped so `prompt + limit <= seq_len`; the window is
        never slid, because sliding resets absolute position and changes the answer.

        `stopped_by` is `model` only when the model emitted its own end token. A client
        `stop`, the `<|user|>` boundary or the token budget is `harness`/`budget`: the
        turn ended because the harness ended it, and the demo shows that as a number.

        The lock is taken per forward, never around `on_text`, so a caller may write a
        delta to its socket without holding the engine. Each turn builds its own session,
        so two turns cannot carry each other's state between forwards.
        """
        if len(prompt) > self.seq_len:
            raise PromptTooLong(len(prompt), self.seq_len, limit)
        client_stops = [text for text in stop if isinstance(text, str) and text]
        markers = [self.stop_text, "<|user|>", *client_stops]
        window = list(prompt)
        produced: list[int] = []
        hit_marker: str | None = None
        if limit <= 0:
            return "", "length", 0, "budget"
        session: AgentSession | None = None
        if hasattr(self.model, "config"):
            session = AgentSession(self.model, max_seq=self.seq_len, batch=1)
            self.session = session
        logits = None
        if session is not None:
            cache = getattr(self, "prefix_cache", None)
            prompt = torch.tensor([window], device=self.device)
            if cache is not None:
                logits = self._forward(lambda: session.prefill_cached(prompt, cache))[0][0, -1]
            else:
                logits = self._forward(lambda: session.prefill(prompt))[0, -1]
        for _ in range(max(0, limit)):
            if logits is None:
                padded = window + [0] * ((-len(window)) % 64)
                batch = torch.tensor([padded], device=self.device)

                def forward(batch: torch.Tensor = batch) -> Any:
                    with torch.no_grad():
                        return self.model(batch)

                out = self._forward(forward)
                if not torch.is_tensor(out):
                    out = out[0]
                logits = out[0, len(window) - 1]
            nxt = int(logits.argmax())
            produced.append(nxt)
            window.append(nxt)
            text_so_far = self.tokenizer.decode(produced, skip_special_tokens=False)
            if on_text is not None:
                on_text(text_so_far)
            found = [(text_so_far.find(marker), marker) for marker in markers]
            found = [(index, marker) for index, marker in found if index >= 0]
            if found:
                #: Prefer the longest match at one index: a client stop like `<|end` is a
                #: prefix of the model's marker and must not relabel the stop `harness`.
                hit_marker = min(found, key=lambda pair: (pair[0], -len(pair[1])))[1]
                break
            if len(produced) >= max(0, limit):
                break
            logits = self._forward(session.step)[0, -1] if session is not None else None
        text = self.tokenizer.decode(produced, skip_special_tokens=False)
        #: `<tool_call>` stays for `parse_tool_call`; every other control marker is markup
        #: and is cut here so the non-stream content matches the stream byte for byte.
        text = _cut(text, (*markers, "<|tool|>", "<|result|>"))
        reason = "stop" if hit_marker is not None else "length"
        if hit_marker == self.stop_text:
            stopped_by = "model"
        elif hit_marker is not None:
            stopped_by = "harness"
        else:
            stopped_by = "budget"
        return text, reason, len(produced), stopped_by

    def reply(
        self,
        messages: list[dict[str, Any]],
        limit: int | None = None,
        stop: Sequence[str] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """One completion: text or exactly one parsed tool call, plus what was cut.

        `cut` names the reason text was discarded (`marker`, `malformed_tool_call`,
        `tool_call_prose`) and `dropped_chars` counts the characters. Both are always
        present: a short answer never passes for a complete one.
        """
        ids = self.prompt_ids(messages)
        if len(ids) >= self.seq_len:
            raise PromptTooLong(len(ids), self.seq_len, 0)
        budget = self.max_tokens if limit is None else max(0, min(limit, self.max_tokens))
        budget = min(budget, self.seq_len - len(ids))
        #: The last full decode, kept for the cut report; one slot is enough because
        #: `on_text` receives the whole text so far on every step.
        raw = [""]

        def capture(text_so_far: str) -> None:
            raw[0] = text_so_far
            if on_text is not None:
                on_text(text_so_far)

        text, reason, produced, stopped_by = self.generate(ids, budget, stop, capture)
        markers = (
            getattr(self, "stop_text", ""),
            *(value for value in stop if isinstance(value, str) and value),
        )
        dropped = _dropped(raw[0], text, markers)
        cut = "marker" if dropped else None
        call = parse_tool_call(text)
        if call is None:
            content = _cut(text, ("<tool_call>",))
            extra = _dropped(text, content, markers)
            if extra:
                dropped += extra
                cut = cut or "malformed_tool_call"
            return {
                "content": content,
                "tool_call": None,
                "finish_reason": reason,
                "stopped_by": stopped_by,
                "cut": cut,
                "dropped_chars": dropped,
                "prompt_tokens": len(ids),
                "completion_tokens": produced,
            }
        name, arguments = call
        #: `rstrip`, not `strip`: the stream only holds back trailing whitespace, so a
        #: leading newline must survive here or the two paths disagree byte for byte.
        before = text.split("<tool_call>", 1)[0].rstrip()
        extra = _dropped(text, before, markers, _call_block(text))
        if extra:
            dropped += extra
            cut = cut or "tool_call_prose"
        return {
            "content": before,
            "tool_call": {
                "id": f"call_{int(time.time() * 1000)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            },
            "finish_reason": "tool_calls",
            "stopped_by": stopped_by,
            "cut": cut,
            "dropped_chars": dropped,
            "prompt_tokens": len(ids),
            "completion_tokens": produced,
        }


class _ClientGone(Exception):
    """The client stopped reading; this stream ends, the server does not."""


class _Handler(BaseHTTPRequestHandler):
    """`/v1/models` and `/v1/chat/completions`; everything else is 404."""

    engine: Engine

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(
        self,
        status: int,
        message: str,
        *,
        type_: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        error: dict[str, Any] = {"message": message, "type": type_}
        if code is not None:
            error["code"] = code
        self._json(status, {"error": error})

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            engine = self.engine
            self._json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": engine.model_id,
                            "object": "model",
                            "created": engine.created,
                            "owned_by": "dormouse",
                            "version": engine.version,
                            "checkpoint": engine.checkpoint_name,
                            "system_fingerprint": engine.fingerprint,
                            "step": engine.step,
                            "context_window": engine.seq_len,
                            "parameters": engine.parameters,
                            "device": engine.device,
                            "dtype": engine.dtype,
                            "max_tokens": engine.max_tokens,
                            "tokenizer": getattr(engine, "tokenizer_name", None),
                            "tokenizer_note": getattr(engine, "tokenizer_note", None),
                        }
                    ],
                },
            )
            return
        self.send_error(404)

    def _body(self) -> dict[str, Any] | None:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            self._error(400, f"invalid Content-Length: {raw_length!r}")
            return None
        if length < 0 or length > MAX_BODY:
            self._error(413, f"request body must be 0..{MAX_BODY} bytes")
            return None
        payload = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(payload)
        except RecursionError:
            #: `json.loads` is recursive; a deeply nested body escaped the handler and
            #: the client saw `RemoteDisconnected`. It is bad input, not a server fault.
            self._error(400, "request body is nested too deeply")
            return None
        except (ValueError, UnicodeDecodeError) as exc:
            self._error(400, f"invalid JSON body: {exc}")
            return None
        if not isinstance(request, dict):
            self._error(400, "request body must be a JSON object")
            return None
        return request

    def do_POST(self) -> None:
        """Answer one completion request, streaming when the client asks for it.

        ponytail: no auth and one global generation lock, bound to 127.0.0.1 only.
        Every client waits behind the current forward pass, so one slow request
        stalls all of them. Add a bearer token and a bounded worker queue before
        this ever listens on a non-loopback address.
        """
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404, "only /v1/chat/completions")
            return
        request = self._body()
        if request is None:
            return
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(400, "messages must be a non-empty list")
            return
        if not all(isinstance(message, dict) for message in messages):
            self._error(400, "every message must be a JSON object")
            return
        raw_limit = request.get("max_completion_tokens")
        if raw_limit is None:
            raw_limit = request.get("max_tokens")
        limit: int | None = None
        if raw_limit is not None:
            #: JSON numbers are not integers: `Infinity` and `1e400` parse to `inf`, and
            #: `int(inf)` raised `OverflowError` past the handler, so the client saw a
            #: dropped connection instead of a 400.
            if isinstance(raw_limit, float) and not math.isfinite(raw_limit):
                self._error(400, "max_tokens must be a finite integer")
                return
            try:
                limit = int(raw_limit)
            except (TypeError, ValueError, OverflowError):
                self._error(400, "max_tokens must be an integer")
                return
            if limit < 0:
                self._error(400, "max_tokens must be non-negative")
                return
        stop = request.get("stop")
        if isinstance(stop, str):
            stops: list[str] = [stop]
        elif isinstance(stop, list) and all(isinstance(item, str) for item in stop):
            stops = stop
        elif stop is None:
            stops = []
        else:
            self._error(400, "stop must be a string or a list of strings")
            return
        started = time.time()
        if request.get("stream"):
            self._stream_reply(messages, limit, stops, started)
            return
        try:
            result = self.engine.reply(messages, limit, stops)
        except PromptTooLong as exc:
            self._error(
                400, str(exc), type_="context_length_exceeded", code="context_length_exceeded"
            )
            return
        except Exception as exc:
            #: The traceback goes to the server's stderr; the client gets a stable name.
            #: Echoing the exception leaked absolute paths, and one probe read
            #: `/home/sehaxe/.ssh/id_ed25519` out of a permission error.
            traceback.print_exc()
            print(f"reply failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            self._error(500, "the model failed to answer", type_="server_error")
            return
        model = self.engine.model_id
        usage = {
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
        }
        if not request.get("stream"):
            message: dict[str, Any] = {"role": "assistant", "content": result["content"]}
            if result["tool_call"] is not None:
                message["tool_calls"] = [result["tool_call"]]
            self._json(
                200,
                {
                    "id": f"chatcmpl-{int(started)}",
                    "object": "chat.completion",
                    "created": int(started),
                    "model": model,
                    "system_fingerprint": self.engine.fingerprint,
                    "dormouse": {
                        "stopped_by": result["stopped_by"],
                        "cut": result["cut"],
                        "dropped_chars": result["dropped_chars"],
                    },
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": result["finish_reason"],
                        }
                    ],
                    "usage": usage,
                },
            )
            return

    def _chunk(self, payload: dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
        self.wfile.flush()

    def _stream_reply(
        self,
        messages: list[dict[str, Any]],
        limit: int | None,
        stops: list[str],
        started: float,
    ) -> None:
        """Stream one reply; every delta is written as the token that produced it lands.

        ponytail: the turn writes its own deltas, so a client that stops reading stalls
        only its own token loop; memory stays O(1) and no queue can grow. `Engine.generate`
        takes the model lock per forward, so a write is never inside it and the next
        request keeps generating while this client is slow. Add a writer thread with a
        bounded queue only if one client's stall must not slow its own stream; add a
        bearer token and a bounded worker queue before any non-loopback bind.
        """
        engine = self.engine
        ids = engine.prompt_ids(messages)
        if len(ids) >= engine.seq_len:
            self._error(
                400,
                f"prompt is {len(ids)} tokens; window is {engine.seq_len}",
                type_="context_length_exceeded",
                code="context_length_exceeded",
            )
            return
        created = int(started)
        base = {
            "id": f"chatcmpl-{created}",
            "object": "chat.completion.chunk",
            "created": created,
            "model": engine.model_id,
            "system_fingerprint": engine.fingerprint,
        }
        markers = (*CONTROL_MARKERS, engine.stop_text, *[text for text in stops if text])
        sent = ""

        def on_text(raw: str) -> None:
            nonlocal sent
            #: Trailing whitespace is held too: a tool-call turn strips it from the
            #: non-stream content, so emitting it would break byte equality.
            visible = _visible_text(raw, markers).rstrip()
            if visible.startswith(sent) and len(visible) > len(sent):
                frame = {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": visible[len(sent) :]},
                            "finish_reason": None,
                        }
                    ],
                }
                try:
                    self._chunk(frame)
                except OSError as exc:
                    raise _ClientGone from exc
                sent = visible

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        except OSError:
            return
        try:
            result = engine.reply(messages, limit, stops, on_text)
        except _ClientGone:
            return
        except Exception as exc:
            traceback.print_exc()
            print(f"reply failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            try:
                self._chunk(
                    {"error": {"message": "the model failed to answer", "type": "server_error"}}
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass
            return
        content = result["content"]
        delta: dict[str, Any] = {}
        if result["tool_call"] is not None:
            delta["tool_calls"] = [{**result["tool_call"], "index": 0}]
        usage = {
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
        }
        #: Both sides rstrip, so `content` is a prefix of what was sent and this only
        #: adds the trailing whitespace the stream held back.
        tail: list[dict[str, Any]] = []
        if content.startswith(sent) and len(content) > len(sent):
            tail.append(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": content[len(sent) :]},
                            "finish_reason": None,
                        }
                    ],
                }
            )
        tail.append(
            {
                **base,
                "choices": [{"index": 0, "delta": delta, "finish_reason": result["finish_reason"]}],
                "dormouse": {
                    "stopped_by": result["stopped_by"],
                    "stop_text": engine.stop_text,
                    "cut": result["cut"],
                    "dropped_chars": result["dropped_chars"],
                },
            }
        )
        tail.append({**base, "choices": [], "usage": usage})
        #: One catch for the whole write: a disconnect ends this stream and nothing else.
        try:
            for payload in tail:
                self._chunk(payload)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            return


class _Server(ThreadingHTTPServer):
    """Accept a burst of concurrent clients; the default listen backlog is 5."""

    request_queue_size = 64
    daemon_threads = True


def serve(engine: Engine, port: int) -> None:
    """Serve until interrupted."""
    _Handler.engine = engine
    _Server(("127.0.0.1", port), _Handler).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="optional TOML to cross-check against the checkpoint; omitted means the "
        "checkpoint's own config is used",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/sft2/ckpt.pt"))
    parser.add_argument("--port", type=int, default=8124)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument(
        "--prefix-cache-mb",
        type=float,
        default=0.0,
        help="exact-prefix decode-state cache budget in MiB (0 = off)",
    )
    args = parser.parse_args()
    if args.config is None:
        print(f"no --config: using the config stored in {args.checkpoint}", flush=True)
        engine = Engine.from_checkpoint(
            args.checkpoint,
            args.max_tokens,
            device=args.device,
            dtype=args.dtype,
            prefix_cache_mb=args.prefix_cache_mb,
        )
    else:
        engine = Engine(
            args.config,
            args.checkpoint,
            args.max_tokens,
            device=args.device,
            dtype=args.dtype,
            prefix_cache_mb=args.prefix_cache_mb,
        )
    if engine.tokenizer_note:
        print(f"tokenizer: {engine.tokenizer_note}", flush=True)
    print(
        f"dormouse serving {args.checkpoint} as {engine.model_id} "
        f"({engine.fingerprint}) on {args.device} {args.dtype}, port {args.port}",
        flush=True,
    )
    serve(engine, args.port)


if __name__ == "__main__":
    main()
