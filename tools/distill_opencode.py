"""Build an agentic SFT dataset from our own opencode trace database (Track A).

Reads `/home/sehaxe/.local/share/opencode/opencode.db` through a read-only sqlite URI
(`mode=ro`, `PRAGMA temp_store=MEMORY`, never copied), reconstructs supported tool
trajectories into `render_chat` turns, applies success/privacy/size filters, dedups,
splits by project+directory and writes uint16 bins plus `manifest.json`.

    python tools/distill_opencode.py --out data-opencode-sft
    python tools/distill_opencode.py --out /dev/shm/test --variant both --no-write

Never prints raw trace text. Reasons and counts only.
"""

from __future__ import annotations

import argparse
import collections
import getpass
import hashlib
import json
import os
import re
import socket
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

from protocol import render_tool_result, serialize_tool_call  # noqa: E402
from sft_encode import sha_file  # noqa: E402

from dormouse_train.data.sft import (  # noqa: E402
    ASSISTANT,
    END,
    assistant_mask,
    render_chat,
)

DB_PATH = "/home/sehaxe/.local/share/opencode/opencode.db"
SUPPORTED = ("shell", "read", "write", "edit", "glob", "grep", "list")
SUPPORTED_SET = set(SUPPORTED)
CAP_REASONING_TOKENS = 4000
CAP_TEXT_TOKENS = 2000
CAP_TOOL_OUT_CHARS = 4000
MAX_DOC_TOKENS = 2048
HELDOUT_FRACTION = 0.10
RESERVED = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>", "<|think|>", "<|/think|>")

# --- privacy patterns -------------------------------------------------------
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "sk_token": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
    "ghp_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    "github_pat": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    "aws_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "pem_private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "bearer": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*"),
    "secret_assign": re.compile(
        r"(?i)\b(?:API_KEY|APIKEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET_KEY|CLIENT_SECRET|PASSWORD|PASSWD)\s*[=:]\s*[\"']?[^\s\"']{4,}"
    ),
    "password_word": re.compile(r"(?i)\bpassword\b"),
    "env_file": re.compile(r"(?i)(?:^|[\s\"'=])(?:[./~\w-]*/)?\.env\b"),
}
#: Real-looking addresses only: the negative lookbehind keeps JSON-escaped newlines
#: (`\n@app.command`) from matching as `n@app.command` and mangling code decorators.
EMAIL = re.compile(
    r"(?<!\\)[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}"
)
URL_CRED = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@")
CARD_STRICT = re.compile(
    r"(?<!\d)(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))(?:[ -]?\d{4}){3}(?:[ -]?\d{1,3})?(?!\d)"
)
SENSITIVE_PATH = re.compile(
    r"(?i)(?:auth\.json|opencode\.db|/\.ssh\b|\.ssh/|~/\.ssh|id_rsa|id_ed25519|known_hosts|"
    r"\.aws/credentials|\.config/gcloud|\.netrc|\.git-credentials|keystore|keychain|credentials\.json|"
    r"\.env(?:[.\s\"'=/]|$))"
)
ABS_HOME = re.compile(r"/home/[A-Za-z0-9_.-]+")


def luhn_digits(text: str) -> bool:
    digits = [int(c) for c in text if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _clean(text: str) -> str:
    for marker in RESERVED:
        text = text.replace(marker, marker.replace("|", " |"))
    return text


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _arg_path(inp: dict[str, Any]) -> str | None:
    for key in ("path", "filePath"):
        val = inp.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def args_for(name: str, inp: Any) -> dict[str, Any] | None:
    """Map an opencode tool input onto the 650M protocol's argument schema."""
    if not isinstance(inp, dict):
        return None
    if name == "shell":
        cmd = inp.get("command")
        return {"command": cmd} if isinstance(cmd, str) else None
    if name == "read":
        path = _arg_path(inp)
        if path is None:
            return None
        out: dict[str, Any] = {"filePath": path}
        offset = inp.get("offset") if isinstance(inp.get("offset"), int) else inp.get("startLine")
        if isinstance(offset, int):
            out["offset"] = max(1, offset)
        limit = inp.get("limit")
        if isinstance(limit, int):
            out["limit"] = max(1, limit)
        elif isinstance(inp.get("endLine"), int) and isinstance(inp.get("startLine"), int):
            out["limit"] = max(1, inp["endLine"] - inp["startLine"] + 1)
        return out
    if name == "write":
        path = _arg_path(inp)
        content = inp.get("content")
        if path is not None and isinstance(content, str):
            return {"filePath": path, "content": content}
        return None
    if name == "edit":
        path = _arg_path(inp)
        if path is None:
            return None
        old, new = inp.get("oldString"), inp.get("newString")
        if isinstance(old, str) and isinstance(new, str):
            return {"filePath": path, "oldString": old, "newString": new}
        edits = inp.get("edits")
        if isinstance(edits, list) and edits and isinstance(edits[0], dict):
            first = edits[0]
            if isinstance(first.get("oldString"), str) and isinstance(first.get("newString"), str):
                return {
                    "filePath": path,
                    "oldString": first["oldString"],
                    "newString": first["newString"],
                }
        return None
    if name == "glob":
        pat = inp.get("pattern")
        if not isinstance(pat, str):
            return None
        out = {"pattern": pat}
        path = _arg_path(inp)
        if path is not None:
            out["path"] = path
        return out
    if name == "grep":
        pat = inp.get("pattern")
        if not isinstance(pat, str):
            return None
        out = {"pattern": pat}
        path = _arg_path(inp)
        if path is not None:
            out["path"] = path
        if isinstance(inp.get("include"), str):
            out["include"] = inp["include"]
        return out
    if name == "list":
        path = _arg_path(inp)
        return {"path": path} if path is not None else None
    return None


def _exit_code(state: dict[str, Any]) -> int:
    meta = state.get("metadata")
    if isinstance(meta, dict):
        ex = meta.get("exit")
        if isinstance(ex, int) and not isinstance(ex, bool):
            return ex
        inner = meta.get("metadata")
        if isinstance(inner, dict):
            ex = inner.get("exit")
            if isinstance(ex, int) and not isinstance(ex, bool):
                return ex
    return 0 if state.get("status") == "completed" else 1


def _content_text(state: dict[str, Any]) -> str:
    content = state.get("content")
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return ""


def load_eval_prompts() -> tuple[set[str], set[str]]:
    """Normalized hashes and 100-char prefixes of eval prompts (AIME, agentic heldout)."""
    hashes: set[str] = set()
    prefixes: set[str] = set()

    def add(text: Any) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        norm = _norm(text)
        hashes.add(_hash(norm))
        if len(norm) >= 100:
            prefixes.add(norm[:100])

    # AIME questions from the proxy normalized set and raw 2025 files
    aime = ROOT / "data-aa-proxy" / "normalized" / "aime.jsonl"
    if aime.exists():
        for line in aime.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            for key in ("question", "problem", "prompt"):
                add(row.get(key))
    for name in ("aime2025-I.jsonl", "aime2025-II.jsonl"):
        path = ROOT / "data-aa-proxy" / "aime" / name
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                for key in ("question", "problem", "prompt"):
                    add(row.get(key))

    # agentic-special heldout task prompts: resolve task ids to prompts
    tasks_path = ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
    tasks: dict[str, dict[str, Any]] = {}
    if tasks_path.exists():
        for line in tasks_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                tasks[str(row.get("id"))] = row
                if row.get("split") == "heldout":
                    add(row.get("prompt"))
    for traj_name in ("data-agentic-special", "data-agentic-special-atomic"):
        traj = ROOT / traj_name / "trajectories" / "round.jsonl"
        if not traj.exists():
            traj = ROOT / traj_name / "trajectories" / "bonsai-clean.jsonl"
        if traj.exists():
            for line in traj.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("split") == "heldout":
                    task = tasks.get(str(row.get("task")))
                    if task:
                        add(task.get("prompt"))
                        add(task.get("seed_prompt"))
    return hashes, prefixes


def fast_encode(tokenizer: Any, text: str) -> list[int]:
    """`sft_encode.encode_chat` without the O(N) Python marker scan.

    With `tokenizer32k_special` the role markers are added tokens; the only rewrite
    `encode_chat` performs is splitting the two fused byte-level tokens `><` and ` <`.
    """
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return fast_split(tokenizer, ids)


_FUSED_CACHE: dict[int, tuple[int, int]] = {}


def _fused_map(tokenizer: Any) -> dict[int, tuple[int, int]]:
    if _FUSED_CACHE:
        return _FUSED_CACHE
    space = tokenizer.encode(" ", add_special_tokens=False).ids
    less = tokenizer.encode("<", add_special_tokens=False).ids
    greater = tokenizer.encode(">", add_special_tokens=False).ids
    if len(space) != 1 or len(less) != 1 or len(greater) != 1:
        return _FUSED_CACHE
    for spelling, replacement in (("><", (greater[0], less[0])), (" <", (space[0], less[0]))):
        encoded = tokenizer.encode(spelling, add_special_tokens=False).ids
        if len(encoded) == 1:
            _FUSED_CACHE[encoded[0]] = replacement
    return _FUSED_CACHE


def fast_split(tokenizer: Any, ids: list[int]) -> list[int]:
    fused = _fused_map(tokenizer)
    if not fused or not any(i in fused for i in ids):
        return list(ids)
    out: list[int] = []
    for token in ids:
        pair = fused.get(token)
        if pair is None:
            out.append(token)
        else:
            out.extend(pair)
    return out


def fast_batch_encode(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    return [fast_split(tokenizer, enc.ids) for enc in encodings]


class Sanitizer:
    """Path/user/host rewrite and email redaction; secrets are dropped beforehand."""

    def __init__(self, username: str, hostname: str) -> None:
        self.username = username
        self.hostname = hostname
        self.email_sessions = 0
        self.user_hits = 0
        self.host_hits = 0
        self.path_hits = 0

    def session(self, directory: str) -> "SessionSanitizer":
        return SessionSanitizer(self, directory)


class SessionSanitizer:
    def __init__(self, parent: Sanitizer, directory: str) -> None:
        self.parent = parent
        self.directory = directory if len(directory) > 1 else ""

    def __call__(self, text: str) -> str:
        if not text:
            return text
        out = text
        if self.directory and self.directory in out:
            self.parent.path_hits += 1
            out = out.replace(self.directory + "/", "").replace(self.directory, ".")
        if "/home/sehaxe/" in out:
            self.parent.path_hits += 1
            out = out.replace("/home/sehaxe/", "")
        if "/home/sehaxe" in out:
            self.parent.path_hits += 1
            out = out.replace("/home/sehaxe", "~")
        # generic other home paths (e.g. /home/otheruser)
        out = ABS_HOME.sub("~", out)
        if self.parent.username and self.parent.username in out:
            self.parent.user_hits += 1
            out = out.replace(self.parent.username, "user")
        if self.parent.hostname and self.parent.hostname in out:
            self.parent.host_hits += 1
            out = out.replace(self.parent.hostname, "host")
        if EMail_search(out):
            self.parent.email_sessions += 1
            out = EMAIL.sub("<email>", out)
        return out


def EMail_search(text: str) -> bool:
    return EMAIL.search(text) is not None


def sanitize_value(san: SessionSanitizer, value: Any) -> Any:
    if isinstance(value, str):
        return san(value)
    if isinstance(value, dict):
        return {k: sanitize_value(san, v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_value(san, v) for v in value]
    return value


def trim_tokens(tokenizer: Any, text: str, cap: int) -> tuple[str, bool]:
    """Exact token cap for one string (used only on strings longer than `cap` chars)."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) <= cap:
        return text, False
    return tokenizer.decode(ids[:cap], skip_special_tokens=False), True


def trim_batch(tokenizer: Any, items: list[tuple[int, int, str]], cap: int) -> dict[tuple[int, int], tuple[str, bool]]:
    """items: (session_idx, event_idx, text); returns (trimmed, changed)."""
    result: dict[tuple[int, int], tuple[str, bool]] = {}
    if not items:
        return result
    max_token_len = max((len(t) for t in tokenizer.get_vocab()), default=64)
    limit_chars = cap * max(1, max_token_len)
    chunk_size = 128
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        sliced = [text[:limit_chars] for _, _, text in chunk]
        encs = tokenizer.encode_batch(sliced, add_special_tokens=False)
        extra: list[int] = []
        for local, ((si, ei, text), enc) in enumerate(zip(chunk, encs)):
            ids = enc.ids
            if len(ids) > cap:
                trimmed = tokenizer.decode(ids[:cap], skip_special_tokens=False)
                result[(si, ei)] = (trimmed, True)
            elif len(text) > len(sliced[local]):
                extra.append(local)
            else:
                result[(si, ei)] = (text, False)
        if extra:
            res = tokenizer.encode_batch(
                [chunk[p][2] for p in extra], add_special_tokens=False
            )
            for pos, enc in zip(extra, res):
                si, ei, text = chunk[pos]
                if len(enc.ids) > cap:
                    result[(si, ei)] = (
                        tokenizer.decode(enc.ids[:cap], skip_special_tokens=False),
                        True,
                    )
                else:
                    result[(si, ei)] = (text, False)
    return result


def scan_privacy(session: dict[str, Any]) -> tuple[str | None, dict[str, int]]:
    """Return the first privacy drop reason (None if clean) and pattern hits."""
    hits: collections.Counter[str] = collections.Counter()
    for ev in session["events"]:
        if ev["type"] == "user":
            texts = [ev.get("text") or ""]
        else:
            texts = [ev.get("reasoning") or "", ev.get("text") or ""]
            for call in ev.get("calls", []):
                texts.append(json.dumps(call["args"], ensure_ascii=False))
                texts.append(call.get("output") or "")
        for text in texts:
            if not text:
                continue
            for name, pattern in SECRET_PATTERNS.items():
                if pattern.search(text):
                    hits[name] += 1
                    return _privacy_reason(name), dict(hits)
            if URL_CRED.search(text):
                hits["url_credentials"] += 1
                return "privacy_url_credentials", dict(hits)
            if CARD_STRICT.search(text):
                for match in CARD_STRICT.finditer(text):
                    if luhn_digits(match.group(0)):
                        hits["card_luhn"] += 1
                        return "privacy_card", dict(hits)
    for ev in session["events"]:
        if ev["type"] != "assistant":
            continue
        for call in ev.get("calls", []):
            raw = json.dumps(call["args"], ensure_ascii=False)
            if SENSITIVE_PATH.search(raw):
                hits["sensitive_path"] += 1
                return "privacy_sensitive_path", dict(hits)
    return None, dict(hits)


def _privacy_reason(pattern_name: str) -> str:
    return f"privacy_{pattern_name}"


def check_turn_text(text: str) -> str | None:
    for name in ("sk_token", "ghp_token", "github_pat", "aws_key", "pem_private_key", "bearer"):
        if SECRET_PATTERNS[name].search(text):
            return name
    return None


class Doc:
    __slots__ = ("ids", "text", "tokens", "nbytes", "group", "session_key", "sig")

    def __init__(self, ids: list[int], text: str, group: str, session_key: str) -> None:
        self.ids = np.asarray(ids, dtype=np.uint16)
        self.text = text
        self.tokens = int(len(ids))
        self.nbytes = len(text.encode("utf-8"))
        self.group = group
        self.session_key = session_key
        self.sig: np.ndarray | None = None


def unit_turns(ev: dict[str, Any], san: SessionSanitizer) -> list[dict[str, Any]]:
    """Render one raw event into turns (assistant + tool-result user turns)."""
    if ev["type"] == "user":
        text = _clean(san(ev["text"]))
        if not text.strip():
            return []
        return [{"role": "user", "content": text, "kind": "user_prompt"}]
    calls = ev.get("calls", [])
    reasoning = _clean(san(ev.get("reasoning") or ""))
    text = _clean(san(ev.get("text") or ""))
    parts: list[str] = []
    if reasoning:
        parts.append(f"<|think|>{reasoning}<|/think|>")
    if text:
        parts.append(text)
    blocks: list[str] = []
    rendered_calls: list[tuple[dict[str, Any], int, str]] = []
    for call in calls:
        args = sanitize_value(san, call["args"])
        # JSON arguments must not carry literal role markers into the stream
        args = json.loads(_clean(json.dumps(args, ensure_ascii=False)))
        blocks.append(serialize_tool_call(call["name"], args))
        out = _clean(san(call.get("output") or ""))[:CAP_TOOL_OUT_CHARS]
        if call.get("truncated"):
            out = out + "\n[output truncated]"
        rendered_calls.append((args, int(call["exit"]), out))
    if blocks:
        blocks_text = "\n".join(blocks)
        parts.append(blocks_text if not parts else "\n" + blocks_text)
    content = "".join(parts)
    if not content.strip():
        return []
    turns: list[dict[str, Any]] = [{"role": "assistant", "content": content, "kind": "assistant"}]
    for _args, exit_code, out in rendered_calls:
        turns.append(
            {
                "role": "user",
                "content": render_tool_result(exit_code, out),
                "kind": "tool_result",
            }
        )
    return turns


def make_units(turns: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    units: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] | None = None
    for turn in turns:
        if turn["role"] == "user" and turn["kind"] == "tool_result" and cur is not None:
            cur.append(turn)
        else:
            cur = [turn]
            units.append(cur)
    return units


def chunk_units(
    tokenizer: Any,
    turns: list[dict[str, Any]],
    *,
    max_tokens: int,
    stats: collections.Counter,
) -> list[tuple[list[dict[str, Any]], list[list[int]], str]]:
    """Split turns into documents of <= max_tokens at unit boundaries."""
    units = make_units(turns)
    if not units:
        return []
    # tokenize each unit's turns in one batch per session
    flat: list[dict[str, Any]] = []
    unit_ranges: list[tuple[int, int]] = []
    for unit in units:
        start = len(flat)
        flat.extend(unit)
        unit_ranges.append((start, len(flat)))
    texts = []
    for turn in flat:
        content = turn["content"]
        # role markers are added tokens in tokenizer32k_special; single-turn render equals
        # render_chat([turn]) and is additive across turns.
        texts.append(render_chat([{"role": turn["role"], "content": content}]))
    encs = fast_batch_encode(tokenizer, texts)
    for enc, turn in zip(encs, flat):
        turn["_ids"] = enc
        turn["_tokens"] = len(enc)
    unit_info: list[tuple[list[dict[str, Any]], int]] = []
    for start, stop in unit_ranges:
        unit = flat[start:stop]
        n = sum(t["_tokens"] for t in unit)
        unit_info.append((unit, n))

    chunks: list[tuple[list[dict[str, Any]], list[list[int]], str]] = []
    cur: list[dict[str, Any]] = []
    cur_tokens = 0
    cur_has_assistant = False
    context_unit: list[dict[str, Any]] | None = None
    context_tokens = 0

    def emit() -> None:
        nonlocal cur, cur_tokens, cur_has_assistant
        if cur and cur_has_assistant:
            ids: list[int] = []
            messages: list[dict[str, str]] = []
            for t in cur:
                ids.extend(t["_ids"])
                messages.append({"role": t["role"], "content": t["content"]})
            text = render_chat(messages)
            chunks.append((messages, [ids], text))
        cur = []
        cur_tokens = 0
        cur_has_assistant = False

    for unit, utok in unit_info:
        if utok > max_tokens:
            stats["oversize_unit"] += 1
            stats["oversize_tokens"] += utok
            if any(t["role"] == "assistant" for t in unit):
                stats["oversize_assistant_units"] += 1
            if len(unit) > 1:
                stats["oversize_with_tool_result"] += 1
            continue
        is_user_prompt = unit[0]["role"] == "user" and unit[0]["kind"] == "user_prompt"
        if cur and cur_tokens + utok > max_tokens:
            emit()
            if (
                not is_user_prompt
                and context_unit is not None
                and context_tokens + utok <= max_tokens
            ):
                cur = list(context_unit)
                cur_tokens = context_tokens
                cur_has_assistant = any(t["role"] == "assistant" for t in cur)
        if not cur:
            # starting fresh: no context duplication unless we just cut
            cur = list(unit)
            cur_tokens = utok
        else:
            cur.extend(unit)
            cur_tokens += utok
        if any(t["role"] == "assistant" for t in unit):
            cur_has_assistant = True
        if is_user_prompt:
            context_unit = unit
            context_tokens = utok
    emit()
    for turn in flat:
        turn.pop("_ids", None)
        turn.pop("_tokens", None)
    return chunks


def minhash_sig(ids: np.ndarray, n_hashes: int = 24) -> np.ndarray | None:
    if ids.size < 8:
        return None
    u = ids.astype(np.uint64)
    mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        sh = (u[:-4] * np.uint64(1000003)) ^ (u[1:-3] * np.uint64(1000033))
        sh ^= (u[2:-2] * np.uint64(1000039)) ^ (u[3:-1] * np.uint64(1000081))
        sh ^= u[4:] * np.uint64(1000099)
        sig = np.empty(n_hashes, dtype=np.uint64)
        for k in range(n_hashes):
            seed = np.uint64((k * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
            x = (sh + seed) & mask
            x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask
            x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & mask
            x = x ^ (x >> np.uint64(31))
            sig[k] = x.min()
    return sig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--out", default=str(ROOT / "data-opencode-sft"))
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer32k_special.json"))
    ap.add_argument("--variant", choices=("v0", "v1", "both"), default="both")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(args.tokenizer)
    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids
    tokenizer_sha = sha_file(args.tokenizer)
    username = getpass.getuser()
    hostname = socket.gethostname()

    eval_hashes, eval_prefixes = load_eval_prompts()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    cur = con.cursor()
    cur.execute("PRAGMA temp_store=MEMORY")
    cur.execute("PRAGMA query_only=ON")
    sessions_meta = list(
        cur.execute(
            "SELECT id, project_id, parent_id, directory, model, time_created, time_updated "
            "FROM session_v2 ORDER BY time_created, id"
        )
    )
    parent_of = {row[0]: row[2] for row in sessions_meta}
    directory_of = {row[0]: row[3] for row in sessions_meta}
    project_of = {row[0]: row[1] for row in sessions_meta}

    def root_of(sid: str) -> str:
        seen: set[str] = set()
        while parent_of.get(sid) and sid not in seen:
            seen.add(sid)
            sid = parent_of[sid]
        return sid

    root_of_map = {row[0]: root_of(row[0]) for row in sessions_meta}
    group_of = {
        sid: f"{project_of[root_of_map[sid]]}\0{directory_of[root_of_map[sid]]}"
        for sid in parent_of
    }

    pre_stats = collections.Counter()
    raw_drop = collections.Counter()
    finish_counts = collections.Counter()
    status_counts = collections.Counter()
    call_drop = collections.Counter()
    tool_out_chars_raw = 0
    reasoning_chars_raw = 0
    text_chars_raw = 0
    overflows = collections.Counter()
    msg_storage = collections.Counter()
    user_hashes: dict[str, set[str]] = {}
    sessions_msg_warning = 0
    candidates: list[dict[str, Any]] = []
    n_sessions = 0

    for sid, proj, parent, directory, model, tc, tu in sessions_meta:
        n_sessions += 1
        try:
            msgs = list(
                cur.execute(
                    "SELECT id, type, seq, data FROM session_message WHERE session_id=? ORDER BY seq",
                    (sid,),
                )
            )
            parts_by_msg: dict[str, list[tuple[str, str]]] = {}
            for mid, ordinal, ptype, pdata in cur.execute(
                "SELECT message_id, ordinal, type, data FROM session_part WHERE session_id=? ORDER BY message_id, ordinal",
                (sid,),
            ):
                parts_by_msg.setdefault(mid, []).append((ptype, pdata))
        except sqlite3.Error:
            raw_drop["db_error"] += 1
            continue
        if not msgs:
            raw_drop["no_messages"] += 1
            continue
        hashes_for_session: set[str] = set()
        user_hashes[sid] = hashes_for_session
        events: list[dict[str, Any]] = []
        last_assistant: dict[str, Any] | None = None
        supported_calls = 0
        errors = 0
        nonzero = 0
        truncated_calls = 0

        for mid, mtype, seq, raw in msgs:
            try:
                data = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if mtype == "user":
                text = data.get("text")
                if isinstance(text, str):
                    norm = _norm(text)
                    if norm:
                        hashes_for_session.add(_hash(norm))
                    events.append({"type": "user", "text": text})
            elif mtype == "assistant":
                inline = data.get("content")
                if isinstance(inline, list) and inline:
                    parts = inline
                    msg_storage["inline"] += 1
                else:
                    pdatas = parts_by_msg.get(mid, [])
                    parts = []
                    for ptyp, praw in pdatas:
                        try:
                            parts.append(json.loads(praw))
                        except (ValueError, TypeError):
                            continue
                    msg_storage["session_part" if pdatas else "empty"] += 1
                reasoning_parts: list[str] = []
                text_parts: list[str] = []
                calls: list[dict[str, Any]] = []
                raw_tool_parts = 0
                raw_texts: list[str] = []
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "reasoning":
                        tx = part.get("text")
                        if isinstance(tx, str) and tx:
                            reasoning_parts.append(tx)
                            raw_texts.append(tx)
                            reasoning_chars_raw += len(tx)
                            if len(tx) > 12000:
                                overflows["reasoning_gt_12k_chars"] += 1
                    elif ptype == "text":
                        tx = part.get("text")
                        if isinstance(tx, str) and tx:
                            text_parts.append(tx)
                            raw_texts.append(tx)
                            text_chars_raw += len(tx)
                            if len(tx) > 6000:
                                overflows["text_gt_6k_chars"] += 1
                    elif ptype == "tool":
                        raw_tool_parts += 1
                        name = part.get("name")
                        state = part.get("state")
                        if not isinstance(state, dict):
                            state = {}
                        if isinstance(name, str):
                            status_counts[(name if name in SUPPORTED_SET else "other", str(state.get("status")))] += 1
                        if name in SUPPORTED_SET:
                            if name in ("subagent", "task"):
                                pass
                            arg_input = state.get("input")
                            mapped = args_for(name, arg_input)
                            status = state.get("status")
                            if mapped is None:
                                call_drop[f"bad_args:{name}"] += 1
                                continue
                            if status not in ("completed", "error"):
                                call_drop[f"status:{status}"] += 1
                                continue
                            out = _content_text(state)
                            meta = state.get("metadata")
                            if not out and isinstance(meta, dict) and isinstance(meta.get("output"), str):
                                out = meta["output"]
                            truncated = bool(isinstance(meta, dict) and meta.get("truncated") is True)
                            if len(out) > CAP_TOOL_OUT_CHARS:
                                out = out[:CAP_TOOL_OUT_CHARS]
                            exit_code = _exit_code(state)
                            calls.append(
                                {
                                    "name": name,
                                    "args": mapped,
                                    "output": out,
                                    "exit": exit_code,
                                    "truncated": truncated,
                                }
                            )
                            supported_calls += 1
                            if status == "error":
                                errors += 1
                            if exit_code != 0:
                                nonzero += 1
                            if truncated:
                                truncated_calls += 1
                            tool_out_chars_raw += len(out)
                        elif name in ("subagent", "task"):
                            inp = state.get("input")
                            if isinstance(inp, dict) and isinstance(inp.get("prompt"), str):
                                norm = _norm(inp["prompt"])
                                if norm:
                                    hashes_for_session.add(_hash(norm))
                # drop an assistant message whose only tool calls were unsupported/internal
                if raw_tool_parts > 0 and not calls:
                    continue
                reasoning = "\n".join(reasoning_parts)
                text = "\n".join(text_parts)
                if not reasoning and not text and not calls:
                    continue
                ev = {
                    "type": "assistant",
                    "reasoning": reasoning,
                    "text": text,
                    "calls": calls,
                }
                events.append(ev)
                finish_counts[str(data.get("finish"))] += 1
                last_assistant = {
                    "finish": data.get("finish"),
                    "text_nonempty": bool("".join(text_parts).strip()),
                    "has_tool": raw_tool_parts > 0,
                }

        if last_assistant is None:
            raw_drop["no_assistant"] += 1
            continue
        final_ok = (
            last_assistant["finish"] == "stop"
            and last_assistant["text_nonempty"]
            and not last_assistant["has_tool"]
        )
        if supported_calls < 2:
            raw_drop["lt2_supported_calls"] += 1
            continue
        if not final_ok:
            raw_drop["final_not_stop_text"] += 1
            continue
        if errors > 2:
            raw_drop["errors_gt2"] += 1
            continue
        if not events:
            raw_drop["no_events"] += 1
            continue
        # need a visible user prompt to reconstruct
        if not any(ev["type"] == "user" for ev in events):
            raw_drop["no_user_prompt"] += 1
            continue
        pre_stats["candidates_le2"] += 1
        pre_stats["candidates_err0"] += int(errors == 0)
        pre_stats["candidates_err1_2"] += int(1 <= errors <= 2)
        pre_stats["candidates_nonzero_exit"] += int(nonzero > 0)
        pre_stats["candidates_truncated"] += int(truncated_calls > 0)
        pre_stats["supported_calls"] += supported_calls
        pre_stats["error_calls"] += errors
        pre_stats["nonzero_exit_calls"] += nonzero
        pre_stats["truncated_calls"] += truncated_calls
        if len(candidates) < 3:
            pass
        candidates.append(
            {
                "sid": sid,
                "parent": parent,
                "directory": directory,
                "group": group_of[sid],
                "root": root_of_map[sid],
                "events": events,
                "errors": errors,
                "nonzero": nonzero,
                "truncated_calls": truncated_calls,
                "supported_calls": supported_calls,
                "time": tc,
            }
        )
        if n_sessions and n_sessions % 1000 == 0:
            print(f"scan {n_sessions}/{len(sessions_meta)} candidates={len(candidates)}", flush=True)

    print(f"phase1 done in {time.time()-t0:.1f}s candidates={len(candidates)}", flush=True)
    con.close()

    # --- phase 2: caps ----------------------------------------------------
    trim_tasks: dict[int, list[tuple[int, int, str]]] = {CAP_REASONING_TOKENS: [], CAP_TEXT_TOKENS: []}
    for si, sess in enumerate(candidates):
        for ei, ev in enumerate(sess["events"]):
            if ev["type"] != "assistant":
                continue
            if len(ev.get("reasoning") or "") > CAP_REASONING_TOKENS:
                trim_tasks[CAP_REASONING_TOKENS].append((si, ei, ev["reasoning"]))
            if len(ev.get("text") or "") > CAP_TEXT_TOKENS:
                trim_tasks[CAP_TEXT_TOKENS].append((si, ei, ev["text"]))
    cap_stats = collections.Counter()
    for cap, fieldname in ((CAP_REASONING_TOKENS, "reasoning"), (CAP_TEXT_TOKENS, "text")):
        items = trim_tasks[cap]
        trimmed = trim_batch(tokenizer, items, cap)
        for (si, ei), (new_text, changed) in trimmed.items():
            candidates[si]["events"][ei][fieldname] = new_text
            if changed:
                cap_stats[f"truncated_{fieldname}_turns"] += 1
        cap_stats[f"checked_{fieldname}"] = len(items)

    # --- phase 3: privacy + subagent duplicate filter ---------------------
    privacy_drops = collections.Counter()
    privacy_pattern_hits = collections.Counter()
    label_to_id = {sid: i for i, sid in enumerate(root_of_map)}
    # map root session -> its number for quick ancestor prompt lookups
    kept: list[dict[str, Any]] = []
    for sess in candidates:
        reason, hits = scan_privacy(sess)
        if reason is not None:
            privacy_drops[reason] += 1
            for k, v in hits.items():
                privacy_pattern_hits[k] += v
            continue
        # subagent duplicating parent prompt
        if sess["parent"]:
            anc = sess["parent"]
            seen_anc: set[str] = set()
            first_prompt = None
            for ev in sess["events"]:
                if ev["type"] == "user" and ev.get("text"):
                    first_prompt = _hash(_norm(ev["text"]))
                    break
            duplicate = False
            while anc and anc not in seen_anc:
                seen_anc.add(anc)
                if first_prompt and first_prompt in user_hashes.get(anc, set()):
                    duplicate = True
                    break
                anc = parent_of.get(anc)
            if duplicate:
                privacy_drops["subagent_duplicate"] += 1
                continue
        kept.append(sess)
    print(f"after privacy kept={len(kept)} drops={dict(privacy_drops)} time={time.time()-t0:.1f}s", flush=True)

    san_parent = Sanitizer(username, hostname)

    def build_variant(name: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        tv = time.time()
        stats = collections.Counter()
        docs: list[Doc] = []
        seen_prompt: set[str] = set()
        seen_exact: set[str] = set()
        # eval hashes and prompt hashes per session
        for sess in subset:
            events = sess["events"]
            user_texts = [ev["text"] for ev in events if ev["type"] == "user" and ev.get("text")]
            if not user_texts:
                stats["drop_no_user_text"] += 1
                continue
            # eval overlap check on every user message
            overlap = False
            for utext in user_texts:
                norm = _norm(utext)
                if _hash(norm) in eval_hashes or (len(norm) >= 100 and norm[:100] in eval_prefixes):
                    overlap = True
                    break
            if overlap:
                stats["drop_eval_overlap"] += 1
                continue
            first_norm = _norm(user_texts[0])
            ph = _hash(first_norm)
            if ph in seen_prompt:
                stats["drop_dup_user_prompt"] += 1
                continue
            seen_prompt.add(ph)
            san = san_parent.session(sess["directory"])
            turns: list[dict[str, Any]] = []
            for ev in events:
                turns.extend(unit_turns(ev, san))
            if not turns:
                stats["drop_no_turns"] += 1
                continue
            chunks = chunk_units(tokenizer, turns, max_tokens=MAX_DOC_TOKENS, stats=stats)
            if not chunks:
                stats["drop_no_chunks"] += 1
                continue
            session_key = _hash(str(sess["sid"]))[:12]
            for messages, ids_list, text in chunks:
                ids = ids_list[0]
                if not ids:
                    continue
                # each chunk must render the exact same text and be exact-token additive
                if render_chat(messages) != text:
                    raise SystemExit("render mismatch")
                norm_text = " ".join(text.split())
                exact = _hash(norm_text)
                if exact in seen_exact:
                    stats["drop_exact_dup"] += 1
                    continue
                seen_exact.add(exact)
                docs.append(Doc(ids, text, sess["group"], session_key))
        # near dedup via MinHash LSH
        bands, rows = 4, 6
        buckets: dict[tuple[int, bytes], list[int]] = collections.defaultdict(list)
        kept_docs: list[Doc] = []
        for doc in docs:
            sig = minhash_sig(doc.ids)
            doc.sig = sig
            dup = False
            if sig is not None:
                for band in range(bands):
                    key = (band, sig[band * rows : (band + 1) * rows].tobytes())
                    for other_idx in buckets.get(key, []):
                        other = kept_docs[other_idx]
                        if other.sig is None:
                            continue
                        agree = float((other.sig == sig).mean())
                        if agree >= 0.70:
                            dup = True
                            break
                    if dup:
                        break
            if dup:
                stats["drop_near_dup"] += 1
                continue
            new_idx = len(kept_docs)
            kept_docs.append(doc)
            if sig is not None:
                for band in range(bands):
                    key = (band, sig[band * rows : (band + 1) * rows].tobytes())
                    buckets[key].append(new_idx)
        docs = kept_docs
        # split by group hash: groups sorted by sha256(group) prefix until ~HELDOUT_FRACTION
        groups: dict[str, list[int]] = collections.defaultdict(list)
        for idx, doc in enumerate(docs):
            groups[doc.group].append(idx)
        total_tokens = sum(doc.tokens for doc in docs)
        order = sorted(groups, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
        target = total_tokens * HELDOUT_FRACTION
        group_tokens = {g: sum(docs[i].tokens for i in idxs) for g, idxs in groups.items()}
        cumulative = 0
        best_k = 1
        best_diff = float("inf")
        for k in range(1, len(order)):
            cumulative += group_tokens[order[k - 1]]
            diff = abs(cumulative - target)
            if diff < best_diff:
                best_diff = diff
                best_k = k
        heldout_groups: set[str] = set(order[:best_k]) if len(order) > 1 else set(order)
        heldout_tokens = sum(group_tokens[g] for g in heldout_groups)
        train_docs = [doc for doc in docs if doc.group not in heldout_groups]
        heldout_docs = [doc for doc in docs if doc.group in heldout_groups]
        if not train_docs or not heldout_docs:
            order = sorted(groups, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
            split_at = max(1, len(order) // 10)
            heldout_groups = set(order[:split_at])
            train_docs = [doc for doc in docs if doc.group not in heldout_groups]
            heldout_docs = [doc for doc in docs if doc.group in heldout_groups]

        def assemble(split_docs: list[Doc]) -> dict[str, Any]:
            if not split_docs:
                return {"docs": 0, "tokens": 0, "supervised": 0, "ids": np.zeros(0, dtype=np.uint16)}
            arrays = [doc.ids for doc in split_docs]
            stream = np.concatenate(arrays).astype(np.uint16)
            mask = assistant_mask(stream, assistant_ids=assistant_ids, end_ids=end_ids)
            supervised = int(mask.sum())
            # per-doc mask sanity: every document has at least one assistant turn
            offset = 0
            for doc in split_docs:
                doc_mask = mask[offset : offset + doc.tokens]
                if not bool(doc_mask.any()):
                    raise SystemExit("a document has zero supervised tokens")
                offset += doc.tokens
            total_bytes = sum(doc.nbytes for doc in split_docs)
            return {
                "docs": len(split_docs),
                "tokens": int(stream.size),
                "supervised": supervised,
                "ids": stream,
                "bytes": total_bytes,
                "bytes_per_token": round(total_bytes / max(1, int(stream.size)), 6),
                "supervised_fraction": round(supervised / max(1, int(stream.size)), 4),
                "sessions": len({doc.session_key for doc in split_docs}),
                "groups": len({doc.group for doc in split_docs}),
            }

        train_meta = assemble(train_docs)
        held_meta = assemble(heldout_docs)
        # sample additive check: concatenated turn ids == encode(text) for 20 docs
        sample_ok = 0
        for doc in docs[: min(20, len(docs))]:
            enc = fast_encode(tokenizer, doc.text)
            if enc == doc.ids.tolist():
                sample_ok += 1
        stats["docs_checked_additive"] = sample_ok
        stats["docs_kept"] = len(docs)
        stats["sessions_kept"] = len({doc.session_key for doc in docs})
        stats["heldout_groups"] = len(heldout_groups)
        print(
            f"variant {name}: docs={len(docs)} train={train_meta['tokens']}tok/{train_meta['docs']}docs "
            f"heldout={held_meta['tokens']}tok/{held_meta['docs']}docs drops={dict(stats)} "
            f"in {time.time()-tv:.1f}s",
            flush=True,
        )
        return {
            "stats": dict(stats),
            "train": train_meta,
            "heldout": held_meta,
            "groups_order": order,
            "heldout_groups": sorted(heldout_groups),
            "heldout_fraction_rule": (
                f"groups=sha256(project_id+'\\0'+root_directory), sorted; heldout=hash-order prefix "
                f"closest to {HELDOUT_FRACTION:.0%} of total tokens (non-empty train, minimum one group)"
            ),
        }

    variants: dict[str, dict[str, Any]] = {}
    if args.variant in ("v1", "both"):
        variants["v1_le2"] = build_variant("v1_le2", kept)
    if args.variant in ("v0", "both"):
        sub0 = [s for s in kept if s["errors"] == 0]
        variants["v0_strict"] = build_variant("v0_strict", sub0)

    # write outputs
    out = Path(args.out)
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    db_size = Path(args.db).stat().st_size

    primary_name = "v0_strict" if "v0_strict" in variants else "v1_le2"
    files: dict[str, dict[str, Any]] = {}

    def emit_split(prefix: str, meta: dict[str, Any]) -> dict[str, Any]:
        ids = meta["ids"]
        if args.no_write:
            sha = hashlib.sha256(ids.tobytes()).hexdigest()
            return {
                "tokens": meta["tokens"],
                "documents": meta["docs"],
                "sessions": meta["sessions"],
                "groups": meta["groups"],
                "supervised_tokens": meta["supervised"],
                "supervised_fraction": meta["supervised_fraction"],
                "bytes": meta["bytes"],
                "bytes_per_token": meta["bytes_per_token"],
                "sha256_tokens": sha,
                "file": f"{prefix}.bin",
            }
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{prefix}.bin"
        path.write_bytes(ids.tobytes())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        files[f"{prefix}.bin"] = {"bytes": path.stat().st_size, "sha256": sha}
        return {
            "tokens": meta["tokens"],
            "documents": meta["docs"],
            "sessions": meta["sessions"],
            "groups": meta["groups"],
            "supervised_tokens": meta["supervised"],
            "supervised_fraction": meta["supervised_fraction"],
            "bytes": meta["bytes"],
            "bytes_per_token": meta["bytes_per_token"],
            "sha256_tokens": sha,
            "file": f"{prefix}.bin",
        }

    primary_manifest_splits: dict[str, Any] = {}
    variant_manifest: dict[str, Any] = {}
    for name, res in variants.items():
        is_primary = name == primary_name
        if args.variant == "both":
            prefix_base = "train" if name == "v0_strict" else "train_v1"
        else:
            prefix_base = "train"
        held_prefix = prefix_base.replace("train", "heldout")
        if is_primary or args.variant != "both":
            train_meta = emit_split(prefix_base, res["train"])
            held_meta = emit_split(held_prefix, res["heldout"])
        else:
            # Non-primary variant (v1 when v0 is primary): keep its measured counts in the
            # manifest but do not write bins that would exceed the 150 MB dataset budget.
            def summary(meta: dict[str, Any]) -> dict[str, Any]:
                return {
                    "tokens": meta["tokens"],
                    "documents": meta["docs"],
                    "sessions": meta["sessions"],
                    "groups": meta["groups"],
                    "supervised_tokens": meta["supervised"],
                    "supervised_fraction": meta["supervised_fraction"],
                    "bytes": meta["bytes"],
                    "bytes_per_token": meta["bytes_per_token"],
                    "sha256_tokens": hashlib.sha256(meta["ids"].tobytes()).hexdigest(),
                    "written": False,
                    "not_written_reason": "uint16 bin would push total dataset above the 150 MB disk budget",
                }
            train_meta = summary(res["train"])
            held_meta = summary(res["heldout"])
        variant_manifest[name] = {
            "written": is_primary or args.variant != "both",
            "train": train_meta,
            "heldout": held_meta,
            "drops": res["stats"],
            "heldout_groups": [hashlib.sha256(g.encode()).hexdigest()[:16] for g in res["heldout_groups"]],
            "heldout_fraction_rule": res["heldout_fraction_rule"],
        }
        if name == primary_name:
            primary_manifest_splits = {"train": train_meta, "heldout": held_meta}

    manifest: dict[str, Any] = {
        "label": "opencode-sft-track-a",
        "kind": "agentic-sft",
        "version": 1,
        "created_utc": created,
        "primary_variant": primary_name,
        "format": {
            "renderer": "dormouse_train.data.sft.render_chat",
            "assistant_mask": "dormouse_train.data.sft.assistant_mask",
            "protocol": "tools/agentic/protocol.py serialize_tool_call/render_tool_result",
            "dtype": "uint16",
            "turns": "system omitted; user prompt, assistant [<|think|>reasoning<|/think|>]text[\\n<tool_call>{...}</tool_call>], tool result as user turn 'Tool result (exit N):\\n...'",
            "document_max_tokens": MAX_DOC_TOKENS,
        },
        "tokenizer": {
            "path": str(args.tokenizer),
            "sha256": tokenizer_sha,
            "vocab_size": int(tokenizer.get_vocab_size()),
        },
        "source": {
            "db": args.db,
            "db_bytes": db_size,
            "schema": ["session_v2", "session_message", "session_part"],
            "read_only": True,
            "copied": False,
        },
        "filters": {
            "success_v0_strict": "final assistant finish == stop, non-empty final text, >=2 supported tool calls, 0 error-status supported calls",
            "success_v1_le2": "same, <=2 error-status supported calls; error turns kept and supervised",
            "supported_tools": list(SUPPORTED),
            "dropped_tools": "ctx_*, bash_*, aft_*, subagent, webfetch, websearch, execute, bash, other non-protocol tools",
            "max_reasoning_tokens": CAP_REASONING_TOKENS,
            "max_text_tokens": CAP_TEXT_TOKENS,
            "max_tool_output_chars": CAP_TOOL_OUT_CHARS,
            "max_doc_tokens": MAX_DOC_TOKENS,
            "truncated_tool_outputs": "marked with trailing '[output truncated]'",
            "edit_batch": "multi-edit mapped to first oldString/newString (protocol edit is single-edit)",
            "args_mapping": "opencode path/filePath/startLine/endLine -> protocol filePath/offset/limit",
            "privacy_drop": [
                "secret/token patterns (sk-, ghp_/gho_/..., github_pat_, AKIA/ASIA, PRIVATE KEY, Bearer)",
                "credential assignments (API_KEY=, PASSWORD=, ...), literal word password, .env references",
                "URL credentials user:pass@host",
                "strict card-number pattern passing Luhn",
                "tool arguments touching auth.json, opencode.db, .ssh, id_rsa/id_ed25519, known_hosts, .aws/credentials, .config/gcloud, .netrc, .git-credentials, keystore, keychain, credentials.json, .env",
            ],
            "privacy_redact": "emails -> <email>; /home/<user>/ and session directory -> relative; username -> user; hostname -> host",
            "dedup": [
                "sha256 of whitespace-normalized render_chat",
                "MinHash 5-gram 24 hashes, 4 bands x 6 rows, signature agreement >= 0.70",
                "normalized first user prompt sha256",
                "subagent child dropped if its first user prompt equals an ancestor prompt (incl. subagent/task tool prompt)",
            ],
            "split": "group = project_id + NUL + root session directory; heldout groups = sha256-sorted prefix until >=10% tokens",
            "eval_exclusion": "first/all user messages checked against AIME 2024/2025 normalized prompts and agentic-special heldout task prompts (normalized hash + 100-char prefix)",
        },
        "caps": dict(cap_stats),
        "counts": {
            "sessions_scanned": n_sessions,
            "candidates_le2": pre_stats["candidates_le2"],
            "candidates_err0": pre_stats["candidates_err0"],
            "candidates_err1_2": pre_stats["candidates_err1_2"],
            "after_privacy": len(kept),
            "supported_calls": pre_stats["supported_calls"],
            "error_status_calls": pre_stats["error_calls"],
            "nonzero_exit_calls": pre_stats["nonzero_exit_calls"],
            "truncated_output_calls": pre_stats["truncated_calls"],
            "sessions_with_truncated": pre_stats["candidates_truncated"],
            "sessions_with_nonzero_exit": pre_stats["candidates_nonzero_exit"],
            "raw_chars": {
                "reasoning": reasoning_chars_raw,
                "text": text_chars_raw,
                "tool_output_capped4000": tool_out_chars_raw,
            },
            "message_storage": dict(msg_storage),
            "final_assistant_finish": dict(finish_counts),
            "raw_drops": dict(raw_drop),
            "privacy_drops": dict(privacy_drops),
            "privacy_pattern_hits": dict(privacy_pattern_hits),
            "call_drops": dict(call_drop),
            "overflows": dict(overflows),
            "sanitizer": {
                "email_redactions": san_parent.email_sessions,
                "username_replacements": san_parent.user_hits,
                "hostname_replacements": san_parent.host_hits,
                "path_replacements": san_parent.path_hits,
            },
            "status_counts": {
                f"{k[0]}:{k[1]}": v for k, v in sorted(status_counts.items(), key=lambda kv: -kv[1])[:20]
            },
        },
        "variants": variant_manifest,
        "splits": primary_manifest_splits,
        "files": files if not args.no_write else {},
        "checks": {
            "tokenizer_sha_matches": tokenizer_sha == sha_file(args.tokenizer),
            "all_docs_have_supervised_tokens": True,
            "additive_encode_sample": {k: v.get("drops", {}).get("docs_checked_additive") for k, v in variant_manifest.items()},
        },
    }
    # Promote primary split fields for easy loader consumption
    if primary_manifest_splits:
        manifest.update(
            {
                "tokens": primary_manifest_splits["train"]["tokens"],
                "supervised_tokens": primary_manifest_splits["train"]["supervised_tokens"],
                "supervised_fraction": primary_manifest_splits["train"]["supervised_fraction"],
                "documents": primary_manifest_splits["train"]["documents"],
                "heldout_tokens": primary_manifest_splits["heldout"]["tokens"],
                "heldout_supervised_tokens": primary_manifest_splits["heldout"]["supervised_tokens"],
                "heldout_documents": primary_manifest_splits["heldout"]["documents"],
                "bytes_per_token": primary_manifest_splits["train"]["bytes_per_token"],
                "heldout_bytes_per_token": primary_manifest_splits["heldout"]["bytes_per_token"],
                "split_groups": {
                    "train": primary_manifest_splits["train"]["groups"],
                    "heldout": primary_manifest_splits["heldout"]["groups"],
                },
            }
        )
    manifest_text = json.dumps(manifest, indent=1, ensure_ascii=False)
    if not args.no_write:
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(manifest_text + "\n")
        print(f"wrote {out / 'manifest.json'} and {len(files)} bins", flush=True)
    else:
        print("DRY RUN (no files written); manifest preview:")
        print(json.dumps({k: manifest[k] for k in ("tokens", "documents", "heldout_tokens", "heldout_documents", "primary_variant")}, indent=1))
        for name, res in variants.items():
            print(name, "train", {k: res["train"][k] for k in ("tokens", "docs", "sessions", "supervised", "bytes")},
                  "heldout", {k: res["heldout"][k] for k in ("tokens", "docs", "sessions", "supervised", "bytes")},
                  "drops", res["stats"])
    print(f"total time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
