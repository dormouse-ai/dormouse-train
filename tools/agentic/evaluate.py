"""Exact-reward evaluation of a dormouse agent checkpoint on the agentic tasks.

One episode is one sampled conversation. The model speaks the `<tool_call>` protocol; the
harness executes the call in a fresh workspace and feeds the exact tool result back, then
runs the task's own shell checker. There is no model judge anywhere in this file.

The sampler is `DecodeSession` with a chunk-aligned prefill: the fused KDA kernel tiles
64 tokens, so the prompt is prefilled in 64-token chunks and the remainder is stepped one
token at a time. Greedy (temperature 0) and sampled (temperature > 0) decoding share it.

    python tools/agentic/evaluate.py --config configs/sft_agent.toml \
        --checkpoint runs/sft_agent/ckpt.pt --label sft1 --split heldout --samples 1 \
        --temperature 0 --limit 50

Records go to `train/runs/sft_agent/<label>.jsonl`; every transcript is kept under
`train/runs/sft_agent/transcripts/<label>/` so a failure can be read, not guessed.
"""

from __future__ import annotations

import argparse
import glob as globlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol import (  # noqa: E402
    SYSTEM,
    parse_tool_call,
    render_messages,
    render_tool_result,
    serialize_tool_call,
)
from sandbox import Sandbox  # noqa: E402
from sft import _encode as encode_chat  # noqa: E402

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.data.sft import render_chat  # noqa: E402
from dormouse_train.model import quant  # noqa: E402
from dormouse_train.model.decode import DecodeSession, PrefixCache  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402

TASKS = ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
OUT = ROOT / "runs" / "sft_agent"
WORK = Path("/tmp/opencode/agentic/eval")
MAX_TOOL_OUTPUT = 4000
TOOL_TIMEOUT = 120
MAX_IDENTICAL_CALLS = 3
NO_PROGRESS_STEPS = 5


class AgentSession(DecodeSession):
    """`DecodeSession` with a prefill that accepts any prompt length."""

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, on_pass: Any = None) -> torch.Tensor:
        seq = int(ids.shape[1])
        chunk = (seq // 64) * 64
        for row in self.states:
            for st in row:
                if hasattr(st, "S"):
                    st.S.zero_()
                    st.conv.zero_()
                else:
                    st.k.zero_()
                    st.v.zero_()
        model = self.model
        logits = None
        if chunk:
            h = model.embed(ids[:, :chunk])
            for index in range(self.passes):
                if index == 0:
                    for block, st in zip(model.blocks, self.states[0], strict=True):
                        h = self._block_prefill(block, h, st, chunk)
                    continue
                gates = model.loop_gates
                beta = gates.score(h, index - 1).clamp(0.5, 1.0)
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    inner = self._block_prefill(block, inner, st, chunk)
                h = h + beta * (inner - h)
            h = model._tail(h)
            model._aux = []
            logits = model.head(h)[:, -1:]
            self.token.copy_(logits[:, -1].argmax(-1).view(self.batch, 1))
            self.pos.fill_(chunk)
        for i in range(chunk, seq):
            self.token.copy_(ids[:, i : i + 1])
            logits = self._step()[:, -1:]
            self.pos.add_(1)
        if logits is None:
            raise ValueError("prefill with an empty prompt has no logits")
        return logits

    @torch.no_grad()
    def prefill_cached(self, ids: torch.Tensor, cache: PrefixCache) -> tuple[torch.Tensor, int]:
        """Cached prefill with this class's last-position-logits return shape.

        Follows `DecodeSession` pass semantics (the gate floor and the GQA
        pass stride), where `prefill` above hardcodes its own; the two agree
        at `passes=1`, which is every shipped agent checkpoint.
        """
        logits, hit = super().prefill_cached(ids, cache)
        return logits[:, -1:], hit


def _inside(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"{name} escapes the workspace")
    return path


def _tool_text(
    name: str,
    arguments: dict[str, Any],
    workspace: Path,
    sandbox: Sandbox | None = None,
) -> tuple[int, str]:
    """Run one tool call in the workspace; return (exit, output)."""
    try:
        if name == "shell":
            command = arguments.get("command")
            if not isinstance(command, str) or not command.strip():
                return 1, "shell needs a non-empty `command`"
            sandbox = sandbox or Sandbox(workspace)
            done = subprocess.run(
                sandbox.wrap(["bash", "-c", command]),
                cwd=workspace,
                env=sandbox.env(),
                capture_output=True,
                text=True,
                timeout=TOOL_TIMEOUT,
            )
            return done.returncode, (done.stdout + done.stderr)[:MAX_TOOL_OUTPUT]
        if name in {"read"}:
            raw = arguments.get("filePath") or arguments.get("path")
            if not isinstance(raw, str):
                return 1, "read needs `filePath`"
            path = _inside(workspace, raw)
            if not path.is_file():
                return 1, f"Read failed: {raw} is not a file"
            lines = path.read_text(errors="replace").splitlines()
            offset = int(arguments.get("offset") or 1)
            limit = int(arguments.get("limit") or 200)
            chosen = lines[max(0, offset - 1) : max(0, offset - 1) + limit]
            body = "\n".join(f"{offset + i}: {line}" for i, line in enumerate(chosen))
            return 0, f"Read {raw}, lines {offset}-{offset + len(chosen) - 1}\n{body}"
        if name == "write":
            raw = arguments.get("filePath") or arguments.get("path")
            content = arguments.get("content")
            if not isinstance(raw, str) or not isinstance(content, str):
                return 1, "write needs `filePath` and `content`"
            path = _inside(workspace, raw)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            return 0, f"Wrote {raw} ({len(content)} bytes)"
        if name == "edit":
            raw = arguments.get("filePath") or arguments.get("path")
            old = arguments.get("oldString")
            new = arguments.get("newString")
            if not isinstance(raw, str) or not isinstance(old, str) or not isinstance(new, str):
                return 1, "edit needs `filePath`, `oldString`, `newString`"
            path = _inside(workspace, raw)
            text = path.read_text(errors="replace")
            if text.count(old) != 1:
                return 1, f"Edit failed: `oldString` occurs {text.count(old)} times in {raw}"
            path.write_text(text.replace(old, new, 1))
            return 0, f"Edited {raw}"
        if name == "glob":
            pattern = arguments.get("pattern")
            if not isinstance(pattern, str):
                return 1, "glob needs `pattern`"
            base = _inside(workspace, str(arguments.get("path") or "."))
            #: The pattern is a second path and was unchecked: `pattern="/home/.../.ssh/*"`
            #: returned key file names from outside the workspace, because only the base
            #: was confined. A pattern starting at the root is refused by name.
            if os.path.isabs(pattern) or pattern.startswith(".."):
                return 1, "glob pattern must be relative to the workspace"
            hits = sorted(globlib.glob(str(base / pattern), recursive=True))
            kept = []
            for hit in hits:
                resolved = Path(hit).resolve()
                if resolved != workspace and workspace not in resolved.parents:
                    continue
                kept.append(os.path.relpath(hit, workspace))
            return 0, "\n".join(kept) if kept else "No files found"
        if name == "grep":
            pattern = arguments.get("pattern")
            if not isinstance(pattern, str):
                return 1, "grep needs `pattern`"
            base = _inside(workspace, str(arguments.get("path") or "."))
            include = str(arguments.get("include") or "*")
            regex = re.compile(pattern)
            hits = []
            for path in sorted(base.rglob(include)):
                if not path.is_file():
                    continue
                for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                    if regex.search(line):
                        hits.append(f"{os.path.relpath(path, workspace)}:{number}:{line}")
            return 0, "\n".join(hits[:200]) if hits else "No matches"
        if name == "list":
            base = _inside(workspace, str(arguments.get("path") or "."))
            if not base.is_dir():
                return 1, f"{base} is not a directory"
            return 0, "\n".join(sorted(entry.name for entry in base.iterdir()))
        return 1, f"Unknown tool {name!r}; available: shell, read, write, edit, glob, grep, list"
    except subprocess.TimeoutExpired:
        return 124, f"Tool timed out after {TOOL_TIMEOUT}s"
    except (ValueError, OSError) as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def result_turn(exit_code: int, output: str) -> dict[str, str]:
    """The user turn a tool result becomes; the same text the SFT corpus carries."""
    return {"role": "user", "content": render_tool_result(exit_code, output)}


def _workspace_fingerprint(workspace: Path) -> str:
    """Hash every file so a read-only step cannot masquerade as progress."""
    digest = hashlib.sha256()
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(workspace)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def closed_after_result(turns: list[str]) -> bool:
    """Whether a turn written after a tool result closes a `<tool_call>` block.

    The first turn is written before the model has seen a result, so a close there
    says nothing about agentic behaviour. Only a later close shows the model can
    answer the harness with another completed call.
    """
    return any("</tool_call>" in turn for turn in turns[1:])


def _decode(
    session: AgentSession,
    logits: torch.Tensor,
    tokenizer: Any,
    *,
    temperature: float,
    max_new: int,
    generator: torch.Generator,
    graph: bool,
) -> tuple[str, bool, int, str]:
    """Sample from `logits`; return (text, saw_end_token, tokens, stopped_by).

    `stopped_by` is `model` when the model chose `<|end|>`, `harness` when it wrote
    the `<|user|>` boundary, and `budget` when `max_new` tokens ran out first. A
    checkpoint whose vocabulary cannot express the end id can only ever report
    `budget`; the record says so instead of calling the turn a stop.
    """
    produced: list[int] = []
    saw_end = False
    stopped_by = "budget"
    for _ in range(max_new):
        scores = logits[0, -1].float()
        if temperature <= 0:
            nxt = int(scores.argmax())
        else:
            probs = torch.softmax(scores / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=generator))
        produced.append(nxt)
        tail = tokenizer.decode(produced[-8:], skip_special_tokens=False)
        if "<|end|>" in tail:
            saw_end = True
            stopped_by = "model"
            break
        if "<|user|>" in tail:
            stopped_by = "harness"
            break
        session.token.copy_(torch.tensor([[nxt]], device=logits.device))
        with torch.no_grad():
            if graph:
                logits = session.step()[:, -1:]
            else:
                logits = session._step()[:, -1:]
                session.pos.add_(1)
    text = tokenizer.decode(produced, skip_special_tokens=False)
    if "<|end|>" in text:
        text = text.split("<|end|>", 1)[0]
    if "<|user|>" in text:
        text = text.split("<|user|>", 1)[0]
    return text, saw_end, len(produced), stopped_by


def _checker(task: dict[str, Any], workspace: Path) -> tuple[int, str]:
    try:
        done = subprocess.run(
            ["bash", "-c", task["checker"]],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return done.returncode, (done.stdout + done.stderr)[:MAX_TOOL_OUTPUT]
    except subprocess.TimeoutExpired:
        return 124, "checker timed out"


def episode(
    task: dict[str, Any],
    *,
    model: DormouseModel,
    tokenizer: Any,
    config: Any,
    label: str,
    sample: int,
    temperature: float,
    max_steps: int,
    max_new: int,
    seed: int,
    keep: bool,
    graph: bool,
    cache_prefill: bool,
    passes: int | None = None,
    device: str = "cuda",
    prefix_cache: PrefixCache | None = None,
) -> dict[str, Any]:
    workspace = WORK / label / task["id"] / f"s{sample:03d}"
    sandbox = Sandbox(workspace)
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    for name, text in task["files"].items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    generator = torch.Generator(device=device).manual_seed(seed)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task["prompt"]},
    ]
    calls: list[dict[str, Any]] = []
    raw_turns: list[str] = []
    ends: list[bool] = []
    saw_end = False
    terminated = False
    loop_detected = False
    no_progress = False
    context_overflow = False
    tokens_out = 0
    stopped_by = "budget"
    repeat_calls = 0
    last_call: tuple[str, str] | None = None
    repeat_run = 0
    last_fingerprint = _workspace_fingerprint(workspace)
    unchanged = 0
    started = time.time()
    session = AgentSession(model, max_seq=int(config.model.seq_len), batch=1, passes=passes)
    if graph and device.startswith("cuda"):
        torch.cuda.empty_cache()
        with torch.no_grad():
            session.capture()
    for _ in range(max_steps):
        converted = render_messages(messages)
        prompt = render_chat([*converted, {"role": "assistant", "content": ""}])
        ids = encode_chat(tokenizer, prompt)
        if len(ids) > int(config.model.seq_len):
            context_overflow = True
            terminated = True
            break
        #: The dense prefill would cache a dequantised copy of every weight (~5 GiB).
        #: Off around the prefill it reads each matrix once and frees it; the captured
        #: single-row step keeps its packed 2-bit codes, which are two orders smaller.
        quant.set_code_cache(cache_prefill)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if prefix_cache is not None:
            #: Every turn re-renders the whole history; the exact-prefix cache
            #: resumes from the longest block boundary the last turns stored
            #: instead of re-prefilling the shared history.
            logits, _hit = session.prefill_cached(torch.tensor([ids], device=device), prefix_cache)
        else:
            logits = session.prefill(torch.tensor([ids], device=device))
        quant.set_code_cache(True)
        text, end, produced, turn_stop = _decode(
            session,
            logits,
            tokenizer,
            temperature=temperature,
            max_new=max_new,
            generator=generator,
            graph=graph and device.startswith("cuda"),
        )
        tokens_out += produced
        stopped_by = turn_stop
        saw_end = saw_end or end
        ends.append(end)
        raw_turns.append(text)
        call = parse_tool_call(text)
        if call is None:
            messages.append({"role": "assistant", "content": text})
            terminated = True
            break
        name, arguments = call
        canonical = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        if (name, canonical) == last_call:
            repeat_run += 1
        else:
            last_call = (name, canonical)
            repeat_run = 1
        if repeat_run >= MAX_IDENTICAL_CALLS:
            repeat_calls += 1
            loop_detected = True
            terminated = True
            break
        lead = text.split("<tool_call>", 1)[0].strip()
        if not lead or lead.startswith("<"):
            lead = "Running the command."
        block = serialize_tool_call(name, arguments)
        code, output = _tool_text(name, arguments, workspace, sandbox)
        calls.append({"tool": name, "arguments": arguments, "exit": code, "output": output[:800]})
        messages.append({"role": "assistant", "content": lead + "\n" + block})
        messages.append(result_turn(code, output))
        fingerprint = _workspace_fingerprint(workspace)
        if fingerprint == last_fingerprint:
            unchanged += 1
        else:
            last_fingerprint = fingerprint
            unchanged = 0
        if unchanged >= NO_PROGRESS_STEPS:
            no_progress = True
            terminated = True
            break
    checker_exit, checker_output = _checker(task, workspace)
    record = {
        "task": task["id"],
        "family": task["family"],
        "split": task["split"],
        "label": label,
        "sample": sample,
        "seed": seed,
        "temperature": temperature,
        "resolved": checker_exit == 0,
        "checker_exit": checker_exit,
        "steps": len(calls),
        "tool_calls": len(calls),
        "valid_tool_calls": len(calls),
        "valid_tool_call": bool(calls),
        #: An episode closes a call after a result when a later turn carries the
        #: terminator; the first turn had no result to answer yet.
        "closed_calls": closed_after_result(raw_turns),
        "stopped": saw_end,
        "stopped_by": stopped_by,
        "budget_ended": stopped_by == "budget",
        "tokens_out": tokens_out,
        "clean_finish": terminated and bool(ends) and ends[-1],
        "loop_detected": loop_detected,
        "no_progress": no_progress,
        "context_overflow": context_overflow,
        "repeated_calls": repeat_calls,
        "seconds": round(time.time() - started, 2),
        "sandboxed": sandbox.sandboxed,
        "turns": raw_turns,
        "last_reply": raw_turns[-1] if raw_turns else "",
        "checker_output": checker_output[:1000],
    }
    transcript = OUT / "transcripts" / label / task["id"]
    transcript.mkdir(parents=True, exist_ok=True)
    (transcript / f"s{sample:03d}.json").write_text(
        json.dumps({"record": record, "messages": messages, "calls": calls}, indent=1)
    )
    if not keep:
        shutil.rmtree(workspace, ignore_errors=True)
    return record


def load_model(
    config_path: Path, checkpoint: Path, device: str = "cuda"
) -> tuple[DormouseModel, Any, Any]:
    """Load a checkpoint on `device`; returns (model, tokenizer, config).

    CPU inference is the demo path when the card is busy, so the load is shared by the
    scorer and the best-of-N driver rather than repeated in each entry point.
    """
    from dormouse_train.train.checkpoint import warm_start

    config = load_config(str(config_path))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DormouseModel(config.model).to(device)
    #: The base checkpoint has no `head.*`; the format head keeps its zero `up`, and any
    #: other missing or unexpected key is still refused.
    warm_start(model, state["model"])
    del state
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    model.eval()
    #: Capacity dispatch pads every expert to `mean + 6 sigma` slots, so a one-token
    #: decode reads eight rows and loses the packed 2-bit path (enabled only at m=1),
    #: which materialises a fp32 copy of the whole FFN. With one expert and top-1 the
    #: exact slot count is the token count, so the same math fits m=1 and captures.
    from dormouse_train.model.moe import MoEFFN

    for module in model.modules():
        if isinstance(module, MoEFFN) and module.experts == 1 and module.top_k == 1:

            def _exact(tokens: int, module: MoEFFN = module) -> int:
                return max(1, tokens)

            module._slots = _exact  # type: ignore[method-assign]
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(config.data.tokenizer))
    return model, tokenizer, config


def summary_totals(path: Path) -> tuple[set[tuple[str, int]], int, int]:
    """Done pairs and `(episodes, resolved)` over every line in the label file.

    The label file is the whole set: a resumed session appends, so a total from this
    session's counters would describe a fragment while `meta` names the file.
    """
    done_pairs: set[tuple[str, int]] = set()
    episodes = 0
    resolved = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        done_pairs.add((str(row.get("task")), int(row.get("sample", -1))))
        episodes += 1
        resolved += 1 if row.get("resolved") else 0
    return done_pairs, episodes, resolved


def family_totals(path: Path, tasks: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per-family counts over the whole label file, the same set `episodes` describes.

    The selected tasks name every family and its task count; the file supplies the
    episodes and resolved tasks, so a resumed session cannot report a one-session slice.
    """
    by_id = {str(task["id"]): str(task["family"]) for task in tasks}
    families = sorted({str(task["family"]) for task in tasks})
    stats = {
        family: {"episodes": 0, "resolved": 0, "tasks": 0, "tasks_resolved_any": 0}
        for family in families
    }
    resolved_tasks: dict[str, set[str]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        family = str(row.get("family") or by_id.get(str(row.get("task")), "?"))
        entry = stats.setdefault(
            family, {"episodes": 0, "resolved": 0, "tasks": 0, "tasks_resolved_any": 0}
        )
        entry["episodes"] += 1
        if row.get("resolved"):
            entry["resolved"] += 1
            resolved_tasks.setdefault(family, set()).add(str(row.get("task")))
    for family, entry in stats.items():
        entry["tasks"] = sum(1 for task in tasks if str(task["family"]) == family)
        entry["tasks_resolved_any"] = len(resolved_tasks.get(family, ()))
    return stats


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sft_agent.toml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/sft_agent/ckpt.pt")
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--label", default="sft1")
    parser.add_argument("--split", choices=["train", "heldout", "all"], default="heldout")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new", type=int, default=192)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--stop-on-success", action="store_true")
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--cache-prefill", action="store_true")
    parser.add_argument(
        "--prefix-cache-mb",
        type=float,
        default=0.0,
        help="exact-prefix decode-state cache budget in MiB (0 = off); shared across episodes",
    )
    parser.add_argument("--passes", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out

    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.split != "all":
        tasks = [task for task in tasks if task["split"] == args.split]
    if args.task_ids:
        wanted = {item.strip() for item in args.task_ids.split(",") if item.strip()}
        tasks = [task for task in tasks if task["id"] in wanted]
    tasks = tasks[args.offset :]
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("no tasks selected")

    device = args.device
    prefix_cache = (
        PrefixCache(int(args.prefix_cache_mb * 1024 * 1024)) if args.prefix_cache_mb > 0 else None
    )
    model, tokenizer, config = load_model(args.config, args.checkpoint, device)
    seq_len = int(config.model.seq_len)
    if device.startswith("cuda"):
        #: Compile the fused KDA kernel for the largest window once, and build the weight
        #: code caches, before the first scored episode (otherwise the first task pays it).
        warm = torch.randint(0, int(config.model.vocab), (1, 1024), device="cuda")
        quant.set_code_cache(args.cache_prefill)
        AgentSession(model, max_seq=seq_len, batch=1, passes=args.passes).prefill(warm)
        quant.set_code_cache(True)
        torch.cuda.synchronize()
        del warm
        torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / f"{args.label}.jsonl"
    mode = "w"
    done_pairs: set[tuple[str, int]] = set()
    if args.resume and summary_path.exists():
        done_pairs, _, _ = summary_totals(summary_path)
        mode = "a"
    started = time.time()
    done = 0
    resolved = 0
    with summary_path.open(mode) as sink:
        for task in tasks:
            task_resolved = False
            for sample in range(args.samples):
                if (task["id"], sample) in done_pairs:
                    continue
                seed = args.seed + sample * 100003 + zlib.crc32(task["id"].encode()) % 100000
                record = episode(
                    task,
                    model=model,
                    tokenizer=tokenizer,
                    config=config,
                    label=args.label,
                    sample=sample,
                    temperature=args.temperature,
                    max_steps=args.max_steps,
                    max_new=args.max_new,
                    seed=seed,
                    keep=args.keep,
                    graph=not args.no_graph,
                    cache_prefill=args.cache_prefill,
                    passes=args.passes,
                    device=device,
                    prefix_cache=prefix_cache,
                )
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                done += 1
                resolved += int(record["resolved"])
                task_resolved = task_resolved or record["resolved"]
                if done % 10 == 0 or done == len(tasks) * args.samples:
                    print(
                        f"{done} resolved={resolved} ({time.time() - started:.0f}s)",
                        flush=True,
                    )
            if args.stop_on_success and task_resolved:
                continue
    #: `episodes` and `pass_at_1` describe the label file, not only this session:
    #: a resumed run must not report a fragment as the whole set.
    _, episodes, resolved_total = summary_totals(summary_path)
    meta = {
        "label": args.label,
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "split": args.split,
        "tasks": len(tasks),
        "samples": args.samples,
        "temperature": args.temperature,
        "max_steps": args.max_steps,
        "episodes": episodes,
        "resolved": resolved_total,
        "pass_at_1": resolved_total / episodes if episodes else None,
        "families": family_totals(summary_path, tasks),
        "seconds": round(time.time() - started, 1),
    }
    (OUT / f"{args.label}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
