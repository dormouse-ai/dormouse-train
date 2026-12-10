"""OpenAI-compatible endpoint for the dormouse checkpoint, with the agent protocol.

The harness is OpenCode; it speaks `/v1/chat/completions` and owns the filesystem, the
shell and the permissions. This server renders OpenCode's `messages` through the same
`render_chat` template the SFT bin uses, generates greedily, and turns a literal
`<tool_call>{...}</tool_call>` block into an OpenAI `tool_calls` message. A text reply
without a block is a text reply, never a fabricated call.

    DORMOUSE_KDA_FLA=0 python tools/serve_openai.py \
        --config configs/sft2.toml --checkpoint runs/sft2/ckpt.pt --port 8124

Streaming is served because OpenCode asks for it: one content delta, at most one
tool-call delta, a finish chunk and `[DONE]`. Nothing else is invented.

Context is exact: a prompt that does not fit the window is a 400, never a silent
left-truncation. Client `stop` sequences are honoured, `max_tokens` is accepted as
well as `max_completion_tokens`, and every reply names the checkpoint it came from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import traceback
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "agentic"))

from evaluate import AgentSession
from protocol import SYSTEM, parse_tool_call, render_messages

from dormouse_train.config_load import load_config
from dormouse_train.data.sft import render_chat
from dormouse_train.model.model import DormouseModel

__all__ = ["Engine", "PromptTooLong", "serve"]

MAX_BODY = 8 * 1024 * 1024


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
        config_path: Path,
        checkpoint: Path,
        max_tokens: int,
        *,
        device: str = "cuda",
        dtype: str = "fp32",
    ) -> None:
        config = load_config(str(config_path))
        #: `weights_only=False` executes whatever the file pickles: a published model file
        #: becomes remote code execution the moment someone loads it.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = DormouseModel(config.model)
        self.model.load_state_dict(state["model"])
        del state
        if dtype == "bf16":
            self.model = self.model.to(torch.bfloat16)
        self.model.to(device)
        self.model.eval()
        from importlib.metadata import PackageNotFoundError, version

        from tokenizers import Tokenizer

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
        self.created = int(stat.st_mtime)
        self.tokenizer = Tokenizer.from_file(str(config.data.tokenizer))
        self.seq_len = int(config.model.seq_len)
        self.max_tokens = max_tokens
        self.device = device
        self.lock = threading.Lock()
        self.stop_text = "<|end|>"
        #: Built on the first generation: one carried state per block, so each token
        #: costs one forward instead of a full sweep over the growing window.
        self.session: AgentSession | None = None

    def prompt_ids(self, messages: list[dict[str, Any]]) -> list[int]:
        """Render the conversation and append the open assistant marker."""
        converted = render_messages(messages)
        if not any(message["role"] == "system" for message in converted):
            converted.insert(0, {"role": "system", "content": SYSTEM})
        prompt = render_chat([*converted, {"role": "assistant", "content": ""}])
        return self.tokenizer.encode(prompt).ids

    def generate(
        self, prompt: list[int], limit: int, stop: Sequence[str] = ()
    ) -> tuple[str, str, int]:
        """Greedy continuation; returns (text, finish_reason, produced_tokens).

        `limit` is already clamped so `prompt + limit <= seq_len`; the window is
        never slid, because sliding resets absolute position and changes the answer.
        """
        if len(prompt) > self.seq_len:
            raise PromptTooLong(len(prompt), self.seq_len, limit)
        stops = [text for text in stop if isinstance(text, str) and text]
        stops.extend([self.stop_text, "<|user|>"])
        window = list(prompt)
        produced: list[int] = []
        hit_stop = False
        if limit <= 0:
            return "", "length", 0
        session = getattr(self, "session", None)
        fake_model = not hasattr(self.model, "config")
        if not fake_model and session is None:
            session = AgentSession(self.model, max_seq=self.seq_len, batch=1)
            self.session = session
        logits = None
        if session is not None:
            logits = session.prefill(torch.tensor([window], device=self.device))[0, -1]
        for _ in range(max(0, limit)):
            if logits is None:
                padded = window + [0] * ((-len(window)) % 64)
                batch = torch.tensor([padded], device=self.device)
                with torch.no_grad():
                    out = self.model(batch)
                if not torch.is_tensor(out):
                    out = out[0]
                logits = out[0, len(window) - 1]
            nxt = int(logits.argmax())
            produced.append(nxt)
            window.append(nxt)
            text_so_far = self.tokenizer.decode(produced, skip_special_tokens=False)
            if any(marker in text_so_far for marker in stops):
                hit_stop = True
                break
            if len(produced) >= max(0, limit):
                break
            logits = session.step()[0, -1] if session is not None else None
        text = self.tokenizer.decode(produced, skip_special_tokens=False)
        cut = len(text)
        for marker in stops:
            index = text.find(marker)
            if index >= 0:
                cut = min(cut, index)
        text = text[:cut]
        reason = "stop" if hit_stop or len(produced) < max(0, limit) else "length"
        return text, reason, len(produced)

    def reply(
        self,
        messages: list[dict[str, Any]],
        limit: int | None = None,
        stop: Sequence[str] = (),
    ) -> dict[str, Any]:
        """One completion: text or exactly one parsed tool call."""
        ids = self.prompt_ids(messages)
        if len(ids) >= self.seq_len:
            raise PromptTooLong(len(ids), self.seq_len, 0)
        budget = self.max_tokens if limit is None else max(0, min(limit, self.max_tokens))
        budget = min(budget, self.seq_len - len(ids))
        with self.lock:
            text, reason, produced = self.generate(ids, budget, stop)
        call = parse_tool_call(text)
        if call is None:
            return {
                "content": text,
                "tool_call": None,
                "finish_reason": reason,
                "prompt_tokens": len(ids),
                "completion_tokens": produced,
            }
        name, arguments = call
        before = text.split("<tool_call>", 1)[0].strip()
        return {
            "content": before,
            "tool_call": {
                "id": f"call_{int(time.time() * 1000)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            },
            "finish_reason": "tool_calls",
            "prompt_tokens": len(ids),
            "completion_tokens": produced,
        }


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
        except (ValueError, UnicodeDecodeError) as exc:
            self._error(400, f"invalid JSON body: {exc}")
            return None
        if not isinstance(request, dict):
            self._error(400, "request body must be a JSON object")
            return None
        return request

    def do_POST(self) -> None:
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
            try:
                limit = int(raw_limit)
            except (TypeError, ValueError):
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
        self._stream(result, model, int(started), usage)

    def _chunk(self, payload: dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
        self.wfile.flush()

    def _stream(
        self, result: dict[str, Any], model: str, created: int, usage: dict[str, int]
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        base = {
            "id": f"chatcmpl-{created}",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": self.engine.fingerprint,
        }
        delta: dict[str, Any] = {"role": "assistant", "content": result["content"]}
        if result["tool_call"] is not None:
            delta["tool_calls"] = [{**result["tool_call"], "index": 0}]
        self._chunk({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        self._chunk(
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": result["finish_reason"],
                    }
                ],
            }
        )
        self._chunk({**base, "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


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
    parser.add_argument("--config", type=Path, default=Path("configs/sft2.toml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/sft2/ckpt.pt"))
    parser.add_argument("--port", type=int, default=8124)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    args = parser.parse_args()
    engine = Engine(
        args.config,
        args.checkpoint,
        args.max_tokens,
        device=args.device,
        dtype=args.dtype,
    )
    print(
        f"dormouse serving {args.checkpoint} as {engine.model_id} "
        f"({engine.fingerprint}) on {args.device} {args.dtype}, port {args.port}",
        flush=True,
    )
    serve(engine, args.port)


if __name__ == "__main__":
    main()
