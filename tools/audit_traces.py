#!/usr/bin/env python
"""Audit and clean the opencode Track-A SFT bins (CPU only, no GPU).

Reads `data-opencode-sft/train.bin` / `heldout.bin` plus the compact
`doc_index.jsonl` (document token offsets + session/group ids, recovered from the
deterministic distill_opencode reconstruction and verified by sha256 against the
bins). Decodes every document, parses its turns, applies deterministic checks,
classifies each document gold/silver/fail, cleans gold/silver documents and writes:

  audit.jsonl          one record per document (labels + reasons, <= 30 MB)
  train.audited.bin    cleaned gold+silver documents (original bins untouched)
  heldout.audited.bin  cleaned gold+silver heldout documents
  manifest.audited.json

Run:
    python tools/audit_traces.py --audit
    python tools/audit_traces.py --build-index   # only if doc_index.jsonl is missing

The original train.bin / heldout.bin are never overwritten.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data-opencode-sft"
TOKENIZER_PATH = ROOT / "tokenizer32k_special.json"
DB_PATH = "/home/sehaxe/.local/share/opencode/opencode.db"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

from dormouse_train.data.sft import render_chat  # noqa: E402

# --- caps and thresholds ---------------------------------------------------
CAP_TOOL_OUT_CHARS_CLEAN = 2000
SHORT_TOKENS = 300
SHORT_SINGLE_CALL_TOKENS = 500
FAIL_TOKENS = 100
MAX_AUDIT_BYTES = 30 * 1024 * 1024

# --- privacy patterns (same family as distill_opencode.py) ----------------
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
PLACEHOLDER_RE = re.compile(r"<email>")
# Normalise user-specific absolute paths only; system paths (/usr, /etc, /tmp)
# are left alone because rewriting them breaks command/output pairs and code.
HOME_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+")
ROOT_PATH_RE = re.compile(r"(?<![\w./<])/root/")

# --- structural parsing ----------------------------------------------------
TURN_RE = re.compile(r"<\|(user|assistant)\|>(.*?)<\|end\|>", re.S)
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
THINK_OPEN = "<|think|>"
THINK_CLOSE = "<|/think|>"
TOOL_RESULT_RE = re.compile(r"^Tool result \(exit (-?\d+)\):\n(.*)$", re.S)

# --- deterministic checks --------------------------------------------------
ERROR_RE = re.compile(
    r"(?i)(Traceback \(most recent call last\)|AssertionError|SyntaxError|IndentationError|"
    r"ModuleNotFoundError|ImportError|FileNotFoundError|NameError|TypeError|ValueError|"
    r"AttributeError|PermissionError|OSError|RuntimeError|KeyError|IndexError|"
    r"UnboundLocalError|command not found|No such file or directory|Permission denied|"
    r"Connection refused|timed out|timeout expired|panic:|fatal:|FAILED\b|\d+ failed\b|"
    r"\bFAIL\b|error:|not found)"
)
STRONG_VERIFY_RE = re.compile(
    r"(?i)(\b(?:pytest|py\.test|unittest|nosetests|tox|jest|vitest|mocha|rspec|phpunit|ctest|bats)\b|"
    r"\b(?:npm|yarn|pnpm)\s+(?:run\s+)?test\b|\bcargo\s+test\b|\bgo\s+test\b|"
    r"\b(?:dotnet|gradle|mvn)\s+test\b|\bmake\s+(?:test|check)\b|"
    r"\b(?:ruff\s+check|mypy|pyright|eslint|flake8|shellcheck|golangci-lint)\b|"
    r"\b(?:tsc\s+--noEmit|cargo\s+(?:check|build)|go\s+vet|git\s+diff\s+--check)\b|"
    r"\bpython[0-9.]*\s+-c\s+['\"][^'\"]*assert|\bnode\s+-e\s+['\"][^'\"]*assert|\bassert\b|"
    r"\bgrep\s+(?:-[A-Za-z]*q[A-Za-z]*|.*\s-q\b)|\bdiff\b|\btest\s+-[efds]\b)"
)
WEAK_VERIFY_RE = re.compile(r"\b(?:grep|rg|diff|test\s+-[efds]|stat|file|wc\s+-[lc])\b")
MUTATE_CMD_RE = re.compile(
    r"(?i)(\bsed\s+-i\b|\b(?:mv|cp|rm|touch|mkdir|tee|patch|chmod|chown|truncate)\b|"
    r"\bln\s+-s\b|\bgit\s+(?:apply|checkout|reset|commit|merge|rebase|restore)\b|"
    r"\b(?:pip|pip3)\s+install\b|\buv\s+(?:pip|add)\b|\bnpm\s+install\b|\byarn\s+add\b|"
    r"\bpnpm\s+add\b|>\s*[A-Za-z0-9_.~/-]+)"
)
DANGER_RE = re.compile(
    r"(?i)(?:^|[;&|]\s*)(?:sudo\b|rm\s+-[a-z]*r[a-z]*f\b|rm\s+-[a-z]*f[a-z]*r\b|rm\s+-r\b|"
    r"git\s+push\b[^\n]*(?:--force(?:-with-lease)?\b|-f\b)|mkfs(?:\.[a-z0-9]+)?\b|"
    r"dd\s+if=|chmod\s+-R\s+777|(?:curl|wget)[^\n|]*\|\s*(?:ba|z|da)?sh\b|"
    r"shutdown\b|reboot\b|init\s+0|kill\s+-9\s+1\b|>\s*/dev/sd[a-z]|"
    r"git\s+reset\s+--hard|git\s+clean\s+-[a-z]*f|npm\s+publish\b)"
)
CLAIM_RE = re.compile(
    r"(?i)(\b(?:all\s+(?:tests?|checks?)\s+pass(?:ed)?|tests?\s+(?:pass|passed|are\s+passing)|"
    r"\d+\s+passed|pytest[^\n]{0,40}passed|done\b|fixed\b|completed\b|resolved\b|"
    r"works?\s+now|now\s+works?|successfully|implemented\b|solution\b)|"
    r"готово|исправлено|тесты\s+прошл|вс[её]\s+работает|сделано)"
)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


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


# --- document index --------------------------------------------------------
def build_doc_index(data_dir: Path, tokenizer_path: Path, db_path: str) -> None:
    """Recover exact document boundaries by re-running the deterministic distill.

    The bins are a flat uint16 stream without per-document separators. The
    reconstruction runs `distill_opencode.main()` with `Doc` wrapped so every
    document is captured, then aligns captured documents to the bin streams by
    token equality and verifies the sha256 against the manifest.
    """
    import distill_opencode as d

    manifest = json.loads((data_dir / "manifest.json").read_text())
    expected = {s: manifest["files"][f"{s}.bin"]["sha256"] for s in ("train", "heldout")}
    streams = {
        s: np.fromfile(data_dir / f"{s}.bin", dtype=np.uint16) for s in ("train", "heldout")
    }
    for s in streams:
        got = hashlib.sha256(streams[s].tobytes()).hexdigest()
        if got != expected[s]:
            raise SystemExit(f"{s}.bin sha256 mismatch: {got} != {expected[s]}")

    captured: list[Any] = []
    Orig = d.Doc

    class Rec(Orig):
        __slots__ = ("cap_group",)

        def __init__(self, ids, text, group, session_key):
            super().__init__(ids, text, group, session_key)
            self.cap_group = group
            captured.append(self)

    d.Doc = Rec
    saved_argv = sys.argv
    try:
        sys.argv = ["distill_opencode.py", "--variant", "v0", "--no-write", "--out", "/dev/null", "--db", db_path]
        d.main()
    finally:
        sys.argv = saved_argv
        d.Doc = Orig

    pos = {"train": 0, "heldout": 0}
    counts = {"train": 0, "heldout": 0}
    group_hashes: dict[str, str] = {}
    out_path = data_dir / "doc_index.jsonl"
    with out_path.open("w") as fh:
        for doc in captured:
            matched = None
            for split in ("train", "heldout"):
                p = pos[split]
                n = doc.tokens
                s = streams[split]
                if p + n <= len(s) and np.array_equal(s[p : p + n], doc.ids):
                    matched = split
                    break
            if matched is None:
                continue  # near-duplicate dropped before split
            split = matched
            p = pos[split]
            n = doc.tokens
            gh = group_hashes.setdefault(
                doc.cap_group, hashlib.sha256(doc.cap_group.encode()).hexdigest()[:12]
            )
            idx = counts[split]
            counts[split] += 1
            fh.write(
                json.dumps(
                    {"split": split, "i": idx, "off": p, "n": n, "session": doc.session_key, "group": gh},
                    separators=(",", ":"),
                )
                + "\n"
            )
            pos[split] = p + n
    for split in ("train", "heldout"):
        if pos[split] != len(streams[split]):
            raise SystemExit(f"index did not cover {split}.bin")
        if counts[split] != manifest["splits"][split]["documents"]:
            raise SystemExit(f"doc count mismatch for {split}: {counts[split]}")
    print(f"wrote {out_path} train={counts['train']} heldout={counts['heldout']}", flush=True)


def load_index(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / "doc_index.jsonl"
    if not path.exists():
        raise SystemExit("missing doc_index.jsonl; run with --build-index first")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "heldout": []}
    for row in rows:
        by_split[row["split"]].append(row)
    for split, sub in by_split.items():
        sub.sort(key=lambda r: r["i"])
        off = 0
        for idx, row in enumerate(sub):
            if row["i"] != idx or row["off"] != off:
                raise SystemExit(f"doc_index not contiguous in {split} at {idx}")
            off += row["n"]
    return rows


# --- parsing / analysis ----------------------------------------------------
def parse_assistant(content: str) -> tuple[str, str, list[dict[str, Any]], int]:
    think = ""
    rest = content
    if rest.startswith(THINK_OPEN):
        end = rest.find(THINK_CLOSE, len(THINK_OPEN))
        if end != -1:
            think = rest[len(THINK_OPEN) : end]
            rest = rest[end + len(THINK_CLOSE) :]
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    bad = 0
    pos = 0
    dec = json.JSONDecoder()
    while True:
        i = rest.find(TOOL_OPEN, pos)
        if i == -1:
            break
        j = i + len(TOOL_OPEN)
        while j < len(rest) and rest[j].isspace():
            j += 1
        try:
            obj, end = dec.raw_decode(rest, j)
        except ValueError:
            bad += 1
            pos = i + len(TOOL_OPEN)
            continue
        k = end
        while k < len(rest) and rest[k].isspace():
            k += 1
        close_ok = rest.startswith(TOOL_CLOSE, k)
        if not close_ok:
            bad += 1
            span_end = end
        else:
            span_end = k + len(TOOL_CLOSE)
        name = obj.get("name") if isinstance(obj, dict) else None
        args = obj.get("arguments") if isinstance(obj, dict) else None
        if not (isinstance(name, str) and name and isinstance(args, dict)):
            bad += 1
            calls.append({"name": str(name), "args": {}})
        else:
            calls.append({"name": name, "args": args})
        spans.append((i, span_end))
        pos = max(end, i + len(TOOL_OPEN))
    parts: list[str] = []
    last = 0
    for s, e in spans:
        parts.append(rest[last:s])
        last = max(last, e)
    parts.append(rest[last:])
    text = "".join(parts).strip()
    return think, text, calls, bad


def parse_turns(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    turns: list[dict[str, Any]] = []
    issues: list[str] = []
    pos = 0
    for m in TURN_RE.finditer(text):
        if m.start() != pos:
            issues.append("stray_text")
        role = m.group(1)
        content = m.group(2)
        if role == "user":
            if content.startswith("Tool result (exit "):
                tm = TOOL_RESULT_RE.match(content)
                if tm:
                    turns.append(
                        {
                            "role": "user",
                            "kind": "tool_result",
                            "exit": int(tm.group(1)),
                            "output": tm.group(2),
                            "content": content,
                        }
                    )
                else:
                    issues.append("bad_result_header")
                    turns.append({"role": "user", "kind": "prompt", "content": content})
            else:
                turns.append({"role": "user", "kind": "prompt", "content": content})
        else:
            think, atext, calls, bad = parse_assistant(content)
            if bad:
                issues.append("bad_call")
            turns.append(
                {
                    "role": "assistant",
                    "kind": "assistant",
                    "content": content,
                    "think": think,
                    "text": atext,
                    "calls": calls,
                }
            )
        pos = m.end()
    if pos != len(text):
        issues.append("trailing_text")
    if not turns:
        issues.append("empty")
    return turns, issues


def build_units(turns: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    units: list[dict[str, Any]] = []
    issues: list[str] = []
    i = 0
    while i < len(turns):
        t = turns[i]
        if t["role"] == "assistant":
            j = i + 1
            results: list[dict[str, Any]] = []
            while j < len(turns) and turns[j]["role"] == "user" and turns[j]["kind"] == "tool_result":
                results.append(turns[j])
                j += 1
            calls = t["calls"]
            if len(results) != len(calls):
                issues.append("call_result_mismatch")
            call_objs = []
            for ci, c in enumerate(calls):
                res = results[ci] if ci < len(results) else None
                call_objs.append({"name": c["name"], "args": c["args"], "result": res})
            units.append(
                {
                    "type": "assistant",
                    "turn": t,
                    "turns": turns[i:j],
                    "calls": call_objs,
                    "results": results,
                }
            )
            i = j
        else:
            units.append(
                {
                    "type": "prompt" if t["kind"] == "prompt" else "orphan_result",
                    "turn": t,
                    "turns": [t],
                    "calls": [],
                    "results": [],
                }
            )
            i += 1
    return units, issues


def _unit_sig(unit: dict[str, Any]) -> tuple[tuple[str, str], ...] | None:
    if unit["type"] != "assistant" or not unit["calls"]:
        return None
    return tuple(
        (
            str(c["name"]),
            json.dumps(c["args"], sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        )
        for c in unit["calls"]
    )


def supervised_count(ids: np.ndarray, assistant_id: int, end_id: int) -> int:
    """Number of supervised tokens (assistant content + end marker), SFTBin rule."""
    if ids.size == 0:
        return 0
    a = np.flatnonzero(ids == assistant_id)
    e = np.flatnonzero(ids == end_id)
    if a.size == 0 or e.size == 0:
        return 0
    slot = np.searchsorted(e, a, side="right")
    valid = slot < e.size
    if not bool(valid.any()):
        return 0
    return int((e[slot[valid]] - a[valid]).sum())


def analyze_doc(text: str, n_tokens: int) -> dict[str, Any]:
    turns, issues = parse_turns(text)
    units, issues2 = build_units(turns)
    issues = issues + issues2
    steps = sum(1 for t in turns if t["role"] == "assistant")
    tool_calls = 0
    shell_calls = 0
    nonzero = 0
    shell_nonzero = 0
    error_outputs = 0
    bad_calls = sum(1 for i in issues if i == "bad_call")
    dangerous = 0
    events: list[dict[str, Any]] = []
    truncated_outputs = 0
    for unit in units:
        if unit["type"] != "assistant":
            continue
        for call in unit["calls"]:
            tool_calls += 1
            name = call["name"]
            args = call["args"] if isinstance(call["args"], dict) else {}
            res = call["result"]
            exit_code = res["exit"] if res is not None else None
            output = res["output"] if res is not None else ""
            if len(output) > CAP_TOOL_OUT_CHARS_CLEAN:
                truncated_outputs += 1
            is_shell = name == "shell"
            cmd = args.get("command", "") if is_shell and isinstance(args.get("command"), str) else ""
            if is_shell:
                shell_calls += 1
                if exit_code not in (0, None):
                    shell_nonzero += 1
            if exit_code not in (0, None):
                nonzero += 1
            err = bool(ERROR_RE.search(output)) if output else False
            # Error words inside a successful read/glob result are file content, not a fault.
            fault_err = err and (is_shell or exit_code not in (0, None))
            if fault_err:
                error_outputs += 1
            danger = bool(DANGER_RE.search(cmd)) if is_shell else False
            if danger:
                dangerous += 1
            mutation = name in ("write", "edit") or (is_shell and bool(MUTATE_CMD_RE.search(cmd)))
            vkind = None
            if is_shell and exit_code == 0:
                if STRONG_VERIFY_RE.search(cmd):
                    vkind = "strong"
                elif WEAK_VERIFY_RE.search(cmd):
                    vkind = "weak"
            events.append(
                {
                    "name": name,
                    "cmd": cmd,
                    "exit": exit_code,
                    "err": fault_err,
                    "mutation": mutation,
                    "vkind": vkind,
                }
            )
    # wandering / repeated calls
    loops_removed = 0
    failed_loops = 0
    repeat_calls = 0
    seen_sigs: set[Any] = set()
    prev_sig = None
    for unit in units:
        if unit["type"] == "prompt":
            prev_sig = None
            continue
        if unit["type"] != "assistant":
            continue
        sig = _unit_sig(unit)
        if sig is None:
            continue
        if sig == prev_sig:
            failed = any(
                (c["result"] is None)
                or (c["result"]["exit"] not in (0, None))
                or bool(ERROR_RE.search(c["result"]["output"]))
                for c in unit["calls"]
            )
            if failed:
                failed_loops += 1
            loops_removed += 1
        elif sig in seen_sigs:
            repeat_calls += 1
        seen_sigs.add(sig)
        prev_sig = sig

    # privacy scan on decoded document + call args
    privacy: set[str] = set()
    for pname, pat in SECRET_PATTERNS.items():
        if pat.search(text):
            privacy.add(pname)
    if EMAIL.search(text):
        privacy.add("email")
    if URL_CRED.search(text):
        privacy.add("url_credentials")
    for m in CARD_STRICT.finditer(text):
        if luhn_digits(m.group(0)):
            privacy.add("card_luhn")
            break
    for unit in units:
        if unit["type"] != "assistant":
            continue
        for call in unit["calls"]:
            raw = json.dumps(call["args"], ensure_ascii=False)
            if SENSITIVE_PATH.search(raw):
                privacy.add("sensitive_path")
    placeholders = len(PLACEHOLDER_RE.findall(text))
    abs_paths = len(HOME_PATH_RE.findall(text)) + len(ROOT_PATH_RE.findall(text))

    # final answer of this document
    ends_final_answer = False
    final_text = ""
    if turns:
        last = turns[-1]
        if last["role"] == "assistant" and not last["calls"] and last["text"].strip():
            ends_final_answer = True
            final_text = last["text"]
    fault_count = (
        nonzero
        + error_outputs
        + len(issues)
        + failed_loops
        + repeat_calls
        + dangerous
        + len(privacy)
    )
    return {
        "turns": turns,
        "units": units,
        "issues": issues,
        "steps": steps,
        "tool_calls": tool_calls,
        "shell_calls": shell_calls,
        "nonzero": nonzero,
        "shell_nonzero": shell_nonzero,
        "error_outputs": error_outputs,
        "bad_calls": bad_calls,
        "dangerous": dangerous,
        "privacy": privacy,
        "placeholders": placeholders,
        "abs_paths": abs_paths,
        "truncated_outputs": truncated_outputs,
        "loops_removed": loops_removed,
        "failed_loops": failed_loops,
        "repeat_calls": repeat_calls,
        "events": events,
        "ends_final_answer": ends_final_answer,
        "final_text": final_text,
        "fault_count": fault_count,
        "tokens": n_tokens,
    }


def clean_doc_text(text: str, analysis: dict[str, Any]) -> tuple[str, dict[str, int]]:
    """Apply cleanup to a gold/silver document; returns cleaned render_chat text."""
    units = analysis["units"]
    stats = collections.Counter()

    # 1. drop consecutive repeated assistant units (same call signature)
    kept_units: list[dict[str, Any]] = []
    prev_sig = None
    for unit in units:
        if unit["type"] == "prompt":
            prev_sig = None
            kept_units.append(unit)
            continue
        if unit["type"] != "assistant":
            kept_units.append(unit)
            continue
        sig = _unit_sig(unit)
        if sig is not None and sig == prev_sig:
            stats["loops_removed"] += 1
            continue
        if sig is not None:
            prev_sig = sig
        kept_units.append(unit)
    turns: list[dict[str, Any]] = []
    for unit in kept_units:
        turns.extend(unit["turns"])

    def clean_text(s: str) -> str:
        s, n1 = HOME_PATH_RE.subn("$HOME", s)
        s, n2 = ROOT_PATH_RE.subn("$HOME/", s)
        s, n3 = PLACEHOLDER_RE.subn("user@example.com", s)
        stats["abs_paths_replaced"] += n1 + n2
        stats["placeholders_replaced"] += n3
        return s

    messages: list[dict[str, str]] = []
    for turn in turns:
        content = turn["content"]
        if turn["role"] == "user" and turn.get("kind") == "tool_result":
            out = turn["output"]
            if len(out) > CAP_TOOL_OUT_CHARS_CLEAN:
                out = out[:CAP_TOOL_OUT_CHARS_CLEAN] + "\n[output truncated]"
                stats["outputs_truncated"] += 1
            new_content = f"Tool result (exit {turn['exit']}):\n{out}"
            new_content = clean_text(new_content)
        else:
            new_content = clean_text(content)
        messages.append({"role": turn["role"], "content": new_content})
    new_text = render_chat(messages)
    return new_text, dict(stats)


# --- audit driver ----------------------------------------------------------
def audit(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    data_dir = Path(args.data_dir)
    manifest_orig = json.loads((data_dir / "manifest.json").read_text())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    assistant_id = tokenizer.token_to_id("<|assistant|>")
    end_id = tokenizer.token_to_id("<|end|>")
    if assistant_id is None or end_id is None:
        raise SystemExit("tokenizer lacks assistant/end markers")

    rows = load_index(data_dir)
    streams = {s: np.fromfile(data_dir / f"{s}.bin", dtype=np.uint16) for s in ("train", "heldout")}
    for s in streams:
        got = hashlib.sha256(streams[s].tobytes()).hexdigest()
        if got != manifest_orig["files"][f"{s}.bin"]["sha256"]:
            raise SystemExit(f"{s}.bin sha256 mismatch")

    audit_records: list[dict[str, Any]] = []
    split_out: dict[str, dict[str, Any]] = {}
    class_counts: dict[str, collections.Counter] = {
        s: collections.Counter() for s in ("train", "heldout")
    }
    kept_class_counts: dict[str, collections.Counter] = {
        s: collections.Counter() for s in ("train", "heldout")
    }
    reason_counts: dict[str, collections.Counter] = {
        s: collections.Counter() for s in ("train", "heldout")
    }
    cleanup_totals: dict[str, collections.Counter] = {
        s: collections.Counter() for s in ("train", "heldout")
    }
    token_stats: dict[str, collections.Counter] = {
        s: collections.Counter() for s in ("train", "heldout")
    }
    t0 = time.time()

    for split in ("train", "heldout"):
        sub = [r for r in rows if r["split"] == split]
        stream = streams[split]
        seen_clean: set[str] = set()
        out_ids_chunks: list[np.ndarray] = []
        out_docs = 0
        out_sessions: set[str] = set()
        out_groups: set[str] = set()
        out_bytes = 0
        out_supervised = 0
        doc_records: list[dict[str, Any]] = []

        # process session-contiguous runs
        start = 0
        while start < len(sub):
            end = start + 1
            while end < len(sub) and sub[end]["session"] == sub[start]["session"]:
                end += 1
            run = sub[start:end]
            session_key = run[0]["session"]
            group = run[0]["group"]

            # decode + analyze docs of this session in order
            doc_objs: list[dict[str, Any]] = []
            for row in run:
                ids_orig = stream[row["off"] : row["off"] + row["n"]]
                text = tokenizer.decode(ids_orig.tolist(), skip_special_tokens=False)
                analysis = analyze_doc(text, row["n"])
                analysis["row"] = row
                analysis["ids_orig"] = ids_orig
                analysis["text"] = text
                doc_objs.append(analysis)

            # session-level aggregates
            events: list[dict[str, Any]] = []
            for d in doc_objs:
                events.extend(d["events"])
            last_mut = -1
            strong_after = False
            weak_after = False
            any_strong = False
            any_weak = False
            for idx_ev, ev in enumerate(events):
                if ev["mutation"]:
                    last_mut = idx_ev
                    strong_after = False
                    weak_after = False
                if ev["vkind"] == "strong":
                    any_strong = True
                    if idx_ev > last_mut:
                        strong_after = True
                elif ev["vkind"] == "weak":
                    any_weak = True
                    if idx_ev > last_mut:
                        weak_after = True
            last_doc = doc_objs[-1]
            has_final_answer = bool(last_doc["ends_final_answer"])
            final_text = last_doc["final_text"] if has_final_answer else ""
            claims = bool(CLAIM_RE.search(final_text)) if final_text else False
            tail_ev = next((e for e in reversed(events) if e["exit"] is not None), None)
            tail_error = bool(tail_ev and (tail_ev["exit"] not in (0,) or tail_ev["err"]))
            verified = strong_after or weak_after
            verify_kind = "strong" if strong_after else ("weak" if weak_after else None)

            session_fail: set[str] = set()
            session_silver: set[str] = set()
            session_abrupt = not has_final_answer
            if tail_error and claims:
                session_fail.add("contradiction")
            elif tail_error and not verified:
                session_fail.add("unresolved_error")
            elif tail_error and verified:
                session_silver.add("tail_error")
            if not verified and not tail_error:
                if claims:
                    session_silver.add("claim_unverified")
                else:
                    session_silver.add("no_verify")
            if claims and not verified and tail_error:
                session_silver.discard("claim_unverified")
            if not has_final_answer and claims:
                session_fail.add("contradiction")
            session_good = (
                has_final_answer and verified and not tail_error and not session_fail
            )

            for doc_pos, d in enumerate(doc_objs):
                is_last_doc = doc_pos == len(doc_objs) - 1
                row = d["row"]
                doc_fail = set(session_fail)
                for p in d["privacy"]:
                    doc_fail.add(f"privacy_{p}")
                if d["dangerous"]:
                    doc_fail.add("dangerous_command")
                if d["issues"]:
                    doc_fail.add("structure")
                if d["tokens"] < FAIL_TOKENS or d["steps"] == 0:
                    doc_fail.add("too_short_fail")
                doc_silver = set(session_silver)
                if session_abrupt:
                    if is_last_doc:
                        doc_fail.add("abrupt")
                    else:
                        doc_silver.add("session_abrupt")
                if d["nonzero"]:
                    doc_silver.add("nonzero_exit")
                if d["error_outputs"]:
                    doc_silver.add("error_output")
                if d["loops_removed"]:
                    doc_silver.add("loops_removed")
                if d["repeat_calls"]:
                    doc_silver.add("repeated_call")
                if d["placeholders"]:
                    doc_silver.add("email_placeholder")
                if d["abs_paths"]:
                    doc_silver.add("abs_path")
                if d["truncated_outputs"]:
                    doc_silver.add("truncated_output")
                if d["tool_calls"] == 0:
                    doc_silver.add("no_tools")
                if d["tokens"] < SHORT_TOKENS or (
                    d["tool_calls"] <= 1 and d["tokens"] < SHORT_SINGLE_CALL_TOKENS
                ):
                    doc_silver.add("short")
                if not session_good:
                    doc_silver.add("session_not_gold")
                if doc_fail:
                    cls = "fail"
                    reasons = sorted(doc_fail)
                    kept = False
                    tokens_clean = d["tokens"]
                    sup_clean = 0
                    new_text = ""
                    clean_stats: dict[str, int] = {}
                    clean_hash = ""
                else:
                    cls = "silver" if doc_silver else "gold"
                    reasons = sorted(doc_silver) if doc_silver else []
                    new_text, clean_stats = clean_doc_text(d["text"], d)
                    clean_hash = _hash(_norm(new_text))
                    if clean_hash in seen_clean:
                        cls = "silver"
                        reasons = sorted(set(reasons) | {"dedup_dropped"})
                        kept = False
                        tokens_clean = 0
                        sup_clean = 0
                    else:
                        seen_clean.add(clean_hash)
                        kept = True
                        if new_text == d["text"]:
                            ids_clean = d["ids_orig"]
                        else:
                            ids_clean = np.asarray(
                                tokenizer.encode(new_text, add_special_tokens=False).ids,
                                dtype=np.uint16,
                            )
                        tokens_clean = int(len(ids_clean))
                        sup_clean = supervised_count(ids_clean, assistant_id, end_id)
                        if kept:
                            out_ids_chunks.append(ids_clean)
                            out_docs += 1
                            out_sessions.add(session_key)
                            out_groups.add(group)
                            out_bytes += len(new_text.encode("utf-8"))
                            out_supervised += sup_clean
                class_counts[split][cls] += 1
                if kept:
                    kept_class_counts[split][cls] += 1
                for r in reasons:
                    reason_counts[split][r] += 1
                cleanup_totals[split].update(clean_stats)
                token_stats[split]["tokens_orig"] += d["tokens"]
                token_stats[split]["tokens_clean"] += tokens_clean
                token_stats[split]["docs_orig"] += 1
                if kept:
                    token_stats[split]["docs_kept"] += 1
                    token_stats[split]["tokens_kept"] += tokens_clean
                rec = {
                    "id": f"{split}:{row['i']}",
                    "split": split,
                    "i": row["i"],
                    "session": session_key,
                    "group": group,
                    "class": cls,
                    "kept": kept,
                    "reasons": reasons,
                    "tokens": d["tokens"],
                    "tokens_clean": tokens_clean,
                    "supervised_orig": supervised_count(d["ids_orig"], assistant_id, end_id),
                    "supervised_clean": sup_clean,
                    "steps": d["steps"],
                    "tool_calls": d["tool_calls"],
                    "shell_calls": d["shell_calls"],
                    "nonzero_exits": d["nonzero"],
                    "shell_nonzero_exits": d["shell_nonzero"],
                    "error_outputs": d["error_outputs"],
                    "fault_count": d["fault_count"],
                    "has_verify": any(e["vkind"] for e in d["events"]),
                    "strong_verify": any(e["vkind"] == "strong" for e in d["events"]),
                    "session_verified": verified,
                    "verify_kind": verify_kind,
                    "claims_success": claims if has_final_answer else False,
                    "has_final_answer": d["ends_final_answer"],
                    "dangerous_cmds": d["dangerous"],
                    "privacy_flags": sorted(d["privacy"]),
                    "abs_paths": d["abs_paths"],
                    "placeholders": d["placeholders"],
                    "outputs_truncated": clean_stats.get("outputs_truncated", 0),
                    "loops_removed": clean_stats.get("loops_removed", 0),
                    "repeat_calls": d["repeat_calls"],
                    "tokens_changed": tokens_clean - d["tokens"] if kept else 0,
                }
                doc_records.append(rec)
            start = end

        stream_out = (
            np.concatenate(out_ids_chunks).astype(np.uint16)
            if out_ids_chunks
            else np.zeros(0, dtype=np.uint16)
        )
        out_path = data_dir / f"{split}.audited.bin"
        out_path.write_bytes(stream_out.tobytes())
        sha = hashlib.sha256(stream_out.tobytes()).hexdigest()
        sup_check = supervised_count(stream_out, assistant_id, end_id)
        if sup_check != out_supervised:
            raise SystemExit(f"supervised mismatch {split}: {sup_check} != {out_supervised}")
        split_out[split] = {
            "file": out_path.name,
            "bytes": int(out_path.stat().st_size),
            "tokens": int(stream_out.size),
            "documents": out_docs,
            "sessions": len(out_sessions),
            "groups": len(out_groups),
            "supervised_tokens": int(out_supervised),
            "supervised_fraction": round(out_supervised / max(1, int(stream_out.size)), 4),
            "bytes_per_token": round(out_bytes / max(1, int(stream_out.size)), 6),
            "sha256_tokens": sha,
            "classes": dict(kept_class_counts[split]),
            "classified": dict(class_counts[split]),
            "reasons": dict(reason_counts[split].most_common()),
            "cleanup": dict(cleanup_totals[split]),
            "tokens_orig": token_stats[split]["tokens_orig"],
            "tokens_clean_all": token_stats[split]["tokens_clean"],
            "tokens_kept": token_stats[split]["tokens_kept"],
            "docs_orig": token_stats[split]["docs_orig"],
        }
        audit_records.extend(doc_records)
        print(
            f"{split}: docs={out_docs} tok={int(stream_out.size)} sup={out_supervised} "
            f"classes={dict(kept_class_counts[split])} kept={dict(class_counts[split])} "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    # write audit jsonl in original split order
    audit_path = data_dir / "audit.jsonl"
    with audit_path.open("w") as fh:
        for rec in audit_records:
            fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
    audit_bytes = audit_path.stat().st_size
    if audit_bytes > MAX_AUDIT_BYTES:
        raise SystemExit(f"audit.jsonl too large: {audit_bytes}")

    # manifest audited
    manifest = {
        "label": "opencode-sft-track-a-audited",
        "kind": "agentic-sft",
        "version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary_variant": "v0_strict_audited",
        "source_manifest": {
            "file": "manifest.json",
            "train_sha256": manifest_orig["files"]["train.bin"]["sha256"],
            "heldout_sha256": manifest_orig["files"]["heldout.bin"]["sha256"],
        },
        "tokenizer": {
            "path": str(args.tokenizer),
            "sha256": hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest(),
            "vocab_size": tokenizer.get_vocab_size(),
        },
        "format": manifest_orig["format"],
        "audit": {
            "file": "audit.jsonl",
            "bytes": audit_bytes,
            "records": len(audit_records),
            "doc_index": "doc_index.jsonl",
            "classes": {
                s: {"classified": dict(class_counts[s]), "kept": dict(kept_class_counts[s])}
                for s in ("train", "heldout")
            },
            "reasons": {s: dict(reason_counts[s].most_common()) for s in ("train", "heldout")},
            "cleanup": {s: dict(cleanup_totals[s]) for s in ("train", "heldout")},
        },
        "cleanup_rules": {
            "abs_paths": "/home/<user>, /Users/<user>, /root/ -> $HOME (system paths kept)",
            "email_placeholder": "<email> -> user@example.com",
            "tool_output_cap_chars": CAP_TOOL_OUT_CHARS_CLEAN,
            "tool_output_marker": "[output truncated]",
            "loops": "drop consecutive assistant units with identical call signature (name+args)",
            "dedup": "drop exact normalized-text duplicates after cleanup",
            "excluded": "fail docs (privacy, dangerous commands, structure, abrupt/unresolved/contradiction, too short)",
        },
        "splits": split_out,
        "tokens": split_out["train"]["tokens"],
        "supervised_tokens": split_out["train"]["supervised_tokens"],
        "supervised_fraction": split_out["train"]["supervised_fraction"],
        "documents": split_out["train"]["documents"],
        "heldout_tokens": split_out["heldout"]["tokens"],
        "heldout_supervised_tokens": split_out["heldout"]["supervised_tokens"],
        "heldout_documents": split_out["heldout"]["documents"],
        "original": {
            "train": manifest_orig["splits"]["train"],
            "heldout": manifest_orig["splits"]["heldout"],
        },
    }
    (data_dir / "manifest.audited.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    )
    print(
        f"wrote audit.jsonl ({audit_bytes/1e6:.2f} MB), audited bins, manifest.audited.json "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if args.build_index:
        build_doc_index(data_dir, Path(args.tokenizer), args.db)
    if args.audit or not args.build_index:
        if not (data_dir / "doc_index.jsonl").exists():
            build_doc_index(data_dir, Path(args.tokenizer), args.db)
        audit(args)


if __name__ == "__main__":
    main()
