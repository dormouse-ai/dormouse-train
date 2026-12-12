"""OpenAI-shaped chat-completions handler core: request dict in, response dict out.

# No lifecycle here (no socket/argparse/checkpoint load): the caller owns
# transport, renders `messages` to `prompt_ids`, maps LoudError to HTTP codes."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from dormouse_core.errors import LoudError

__all__ = ["Reply", "chat_completion"]


class Reply:
    def __init__(
        self, model: Callable[..., list[int]], stop_ids: list[int], max_tokens: int
    ) -> None:
        self.model = model
        self.stop_ids = stop_ids
        self.max_tokens = max_tokens

    def complete(self, prompt_ids: list[int], temperature: float) -> list[int]:
        return self.model(
            prompt_ids, stop_ids=self.stop_ids, max_tokens=self.max_tokens, temperature=temperature
        )


def chat_completion(
    request: dict[str, Any], reply: Reply, *, created: int | None = None
) -> dict[str, Any]:
    # Covered: prompt_ids (required), model, temperature, max_tokens /
    # max_completion_tokens (cap; truncation -> finish_reason=length), legacy
    # `decode` text passthrough. `stream` ignored (transport owns SSE).
    prompt = request.get("prompt_ids")
    if prompt is None:
        raise LoudError(
            "prompt_ids is required; the harness renders the template",
            "pass rendered token ids in `prompt_ids`",
        )
    started = int(created if created is not None else time.time())
    ids = reply.complete([int(i) for i in prompt], float(request.get("temperature", 0.0)))
    cap = request.get("max_completion_tokens", request.get("max_tokens"))
    finish = "stop"
    if cap is not None and len(ids) > int(cap):
        ids = ids[: int(cap)]
        finish = "length"
    return {
        "id": f"chatcmpl-{started}",
        "object": "chat.completion",
        "created": started,
        "model": request.get("model", "dormouse"),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": request.get("decode", ""),
                    "tool_calls": [],
                },
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(ids),
            "total_tokens": len(prompt) + len(ids),
        },
    }
