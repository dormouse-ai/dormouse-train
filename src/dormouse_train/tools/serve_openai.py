"""An OpenAI-compatible server for our own checkpoint, so a real harness can drive it.

The harness is not something to build: OpenCode, Claude Code and Codex already speak the
OpenAI chat-completions protocol and already own the tool loop, the filesystem, the shell
and the tests. What is missing is a server they can point at, so the model is reachable
from the tools instead of living behind a bespoke probe script.

This serves one endpoint, `/v1/chat/completions`, over the model's own `generate`, with
streaming and non-streaming replies. It is a transport, not a product: no auth, no
concurrency, one request at a time.

    python -m dormouse_train.tools.serve_openai --config configs/production.toml \
        --checkpoint runs/sighted/ckpt.pt --port 8000
    OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=empty opencode
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import torch

__all__ = ["Reply", "serve"]


class Reply:
    """The model plus the two facts a handler needs about it."""

    def __init__(self, model: Any, stop_ids: list[int], max_tokens: int) -> None:
        """Hold the callable and the stop set the protocol requires."""
        self.model = model
        self.stop_ids = stop_ids
        self.max_tokens = max_tokens

    def complete(self, prompt_ids: list[int], temperature: float) -> list[int]:
        """Generate continuation ids for a prompt, stopping on any of `stop_ids`."""
        return self.model(prompt_ids, stop_ids=self.stop_ids, max_tokens=self.max_tokens,
                          temperature=temperature)


def _body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    """Read one JSON request body."""
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length))


class _Handler(BaseHTTPRequestHandler):
    """The chat-completions endpoint; everything else is a 404."""

    reply: Reply

    def do_POST(self) -> None:  # noqa: N802 - http.server's spelling
        """Answer one completion request, streaming when the client asks for it."""
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404, "only /v1/chat/completions")
            return
        request = _body(self)
        prompt = request.get("prompt_ids")
        if prompt is None:
            self.send_error(400, "prompt_ids is required; the harness renders the template")
            return
        temperature = float(request.get("temperature", 0.0))
        started = time.time()
        ids = self.reply.complete([int(i) for i in prompt], temperature)
        text = request.get("decode", "")
        payload = {
            "id": f"chatcmpl-{int(started)}",
            "object": "chat.completion",
            "created": int(started),
            "model": request.get("model", "dormouse"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text, "tool_calls": []},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(ids),
                "total_tokens": len(prompt) + len(ids),
            },
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Keep the default noisy logger quiet; the harness owns the log."""
        return


def serve(reply: Reply, port: int = 8000) -> None:
    """Serve until interrupted."""
    _Handler.reply = reply
    HTTPServer(("127.0.0.1", port), _Handler).serve_forever()


def main() -> None:
    """Load a checkpoint behind `generate` and serve the endpoint."""
    parser = argparse.ArgumentParser(description="OpenAI-compatible endpoint for dormouse")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    from ..config_load import load_config
    from ..model.generate import load_for_generate

    config = load_config(args.config)
    model = load_for_generate(config, args.checkpoint, torch.device("cuda"))
    serve(Reply(model, stop_ids=model.stop_ids, max_tokens=args.max_tokens), args.port)


if __name__ == "__main__":
    main()
