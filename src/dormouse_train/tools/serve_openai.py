"""OpenAI-shaped chat-completions handler core: request dict in, response dict out.

# No lifecycle here (no socket/argparse/checkpoint load): the caller owns
# transport, renders `messages` to `prompt_ids`, maps LoudError to HTTP codes."""

from __future__ import annotations

import math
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


def _loud(message: str, remedy: str) -> LoudError:
    return LoudError(message, remedy)


def _validate_prompt_ids(prompt: Any) -> list[int]:
    if prompt is None:
        raise _loud(
            "prompt_ids is required; the harness renders the template",
            "pass rendered token ids in `prompt_ids`",
        )
    if isinstance(prompt, str) or not isinstance(prompt, (list, tuple)):
        raise _loud(
            "prompt_ids must be a list of token ids",
            "pass rendered token ids in `prompt_ids`",
        )
    if not prompt:
        raise _loud(
            "prompt_ids is empty; a prompt needs at least one token",
            "pass rendered token ids in `prompt_ids`",
        )
    ids: list[int] = []
    for token in prompt:
        if isinstance(token, bool) or not isinstance(token, int):
            raise _loud(
                "prompt_ids must contain only integer token ids",
                "pass rendered token ids in `prompt_ids`",
            )
        if token < 0:  # ints are finite by construction; floats/bools refused above
            raise _loud(
                "prompt_ids must be finite, non-negative token ids",
                "pass rendered token ids in `prompt_ids`",
            )
        ids.append(token)
    return ids


def _validate_cap(cap: Any) -> int | None:
    if cap is None:
        return None
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
        raise _loud(
            "max_tokens must be a non-negative integer",
            "pass a finite integer cap or omit it",
        )
    return cap


def _validate_temperature(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _loud(
            "temperature must be a finite number",
            "pass a numeric temperature or omit it",
        )
    temperature = float(value)
    if not math.isfinite(temperature):
        raise _loud(
            "temperature must be a finite number",
            "pass a numeric temperature or omit it",
        )
    return temperature


def chat_completion(
    request: dict[str, Any], reply: Reply, *, created: int | None = None
) -> dict[str, Any]:
    # Covered: prompt_ids (required), model, temperature, max_tokens /
    # max_completion_tokens (cap; truncation -> finish_reason=length), legacy
    # `decode` text passthrough. `stream` ignored (transport owns SSE).
    # Every request field is validated BEFORE generation runs: malformed
    # input raises LoudError here, never a bare ValueError/TypeError downstream.
    if not isinstance(request, dict):
        raise _loud(
            "request must be a JSON object",
            "pass a chat-completion request dict",
        )
    prompt_ids = _validate_prompt_ids(request.get("prompt_ids"))
    cap = _validate_cap(request.get("max_completion_tokens", request.get("max_tokens")))
    temperature = _validate_temperature(request.get("temperature", 0.0))
    started = int(created if created is not None else time.time())
    ids = reply.complete(prompt_ids, temperature)
    finish = "stop"
    if cap is not None and len(ids) > cap:
        ids = ids[:cap]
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
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(ids),
            "total_tokens": len(prompt_ids) + len(ids),
        },
    }
