"""Build data-posttrain-fix2: the posttrain stream plus oracle synthetic trajectories.

Base stream is `data-posttrain/train.bin` byte for byte (1,012 docs). Appended are
320 oracle-generated trajectories executed in a real workspace through the eval
harness's own `_tool_text`, rendered exactly as `tools/agentic/sft.py` renders a
rollout (`Running the command.` lead-in, `serialize_tool_call`, `render_tool_result`,
final `DONE`, `render_chat`, `sft_encode.encode_chat`):

- 160 descending-sort docs: values drawn with the sort family's own ranges
  (`tasks.sort_tasks`: `randint(-40, 60)`, widened for part of the set), prompt
  phrasings in the sort family's template family (canonical template dominant),
  read -> `sort -nr` / `sort -n -r` / `sort -r -n` -> result -> DONE.
- 160 edit-completion docs: json-family-shaped configs with fresh values,
  read -> single-line `edit` (port/timeout/host/tls/name, exactly one occurrence)
  -> read/verify -> DONE.

Every synthetic task is checked with the task family's own checker in its workspace
before it enters the stream, and its prompt+files identity must collide with no
task in `data-agentic/tasks/tasks.jsonl` (heldout identities excluded by that same
check, asserted separately). Heldout is copied byte-identical from
`data-agentic-special/` (the same bytes `data-posttrain-fix` carries). The manifest
is recomputed from the written stream and proven with `check_manifest` +
`SFTBin.from_tokenizer`, the gates the original builders run.

    python tools/build_sft_posttrain_fix2.py
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

from protocol import SYSTEM, render_tool_result, serialize_tool_call  # noqa: E402
from sft import _ABSOLUTE, _clean, _relative, _task_identity  # noqa: E402
from sft_encode import encode_chat  # noqa: E402

from evaluate import _tool_text  # noqa: E402
from tasks import _check_bytes  # noqa: E402

from dormouse_train.data.manifest import check_manifest  # noqa: E402
from dormouse_train.data.sft import ASSISTANT, END, SFTBin, assistant_mask, render_chat, token_bytes  # noqa: E402

SORT_N = 160
EDIT_N = 160
SORT_SEED = 99173
EDIT_SEED = 55111


def _heldout_identities() -> tuple[set[str], set[str]]:
    rows = [json.loads(line) for line in (ROOT / "data-agentic/tasks/tasks.jsonl").read_text().splitlines() if line.strip()]
    heldout = {_task_identity(t) for t in rows if t["split"] == "heldout"}
    everything = {_task_identity(t) for t in rows}
    return heldout, everything


def _json_checker(filename: str, expected: dict) -> str:
    return (
        "python3 - <<'PY'\n"
        "import json, pathlib, sys\n"
        f"want = {expected!r}\n"
        "try:\n"
        f"    got = json.loads(pathlib.Path({filename!r}).read_text())\n"
        "except Exception:\n"
        "    sys.exit(1)\n"
        "sys.exit(0 if got == want else 1)\n"
        "PY"
    )


def sort_tasks(rng: random.Random, forbidden: set[str]) -> list[dict]:
    """Descending-sort tasks in the sort family's phrasing family, fresh values."""
    templates = [
        "The file {inp} in the current directory has one value per line. Create {out} with the same values in descending numeric order, one value per line, and a newline after every line. Do not print anything else.",
        "The file {inp} in the current directory has one value per line. Create {out} with the same values in descending numeric order, one value per line, and a newline after every line. Do not print anything else.",
        "The file {inp} in the current directory has one value per line. Create {out} with the same values in descending numeric order (largest first), one value per line, and a newline after every line. Do not print anything else.",
        "Sort the values in {inp} into descending numeric order and write them to {out}, one value per line, each ending with a newline.",
        "Create {out} containing the values from {inp} sorted from largest to smallest, one per line, with a newline after every line.",
    ]
    flags = ["sort -nr {inp} > {out}", "sort -n -r {inp} > {out}", "sort -r -n {inp} > {out}"]
    tasks: list[dict] = []
    seen: set[str] = set()
    while len(tasks) < SORT_N:
        wide = rng.random() < 0.4
        count = rng.randint(8, 24)
        values = [rng.randint(-500, 500) if wide else rng.randint(-40, 60) for _ in range(count)]
        inp, out = ("numbers.txt", "sorted.txt") if rng.random() < 0.7 else ("values.txt", "ordered.txt")
        body = "\n".join(str(v) for v in values) + "\n"
        expected = ("\n".join(str(v) for v in sorted(values, reverse=True)) + "\n").encode()
        prompt = rng.choice(templates).format(inp=inp, out=out)
        task = {
            "id": f"synth-sort-{len(tasks) + 1:03d}",
            "family": "sort",
            "prompt": prompt,
            "files": {inp: body},
            "checker": _check_bytes(out, expected),
        }
        identity = _task_identity(task)
        if identity in forbidden or identity in seen:
            continue
        seen.add(identity)
        command = rng.choice(flags).format(inp=inp, out=out)
        if rng.random() < 0.75:
            command += f" && cat {out}"
        calls = [("read", {"path": inp}), ("shell", {"command": command})] if rng.random() < 0.6 else [
            ("shell", {"command": f"cat {inp}"}),
            ("shell", {"command": command}),
        ]
        task["calls"] = calls
        tasks.append(task)
    return tasks


def edit_tasks(rng: random.Random, forbidden: set[str]) -> list[dict]:
    """Json-family configs, fresh values, one-line edits at turn 2."""
    hosts = ["127.0.0.1", "0.0.0.0", "localhost", "192.168.1.10", "10.0.0.5"]
    words = ["alpha", "beta", "gamma", "delta", "omega", "cache", "queue", "metrics"]
    templates = [
        "Edit {f} in the current directory: {a}. Keep every other value unchanged and keep the file valid JSON.",
        "Edit {f} in the current directory: {a}. Keep every other value unchanged and keep the file valid JSON.",
        "In {f} in the current directory, {a}. Keep every other value unchanged and keep the file valid JSON.",
        "Change {f} in the current directory: {a}. Keep every other value unchanged and keep the file valid JSON.",
    ]
    tasks: list[dict] = []
    seen: set[str] = set()
    while len(tasks) < EDIT_N:
        filename = "config.json" if rng.random() < 0.8 else "settings.json"
        base = {
            "server": {"host": rng.choice(hosts), "port": rng.randint(1024, 9999), "tls": rng.random() < 0.5},
            "limits": {"max_conn": rng.randint(2, 200), "timeout": rng.choice([5, 10, 30, 45, 60, 120])},
            "features": rng.sample(words, 2),
            "name": f"node{rng.randint(1, 999)}",
        }
        expected = copy.deepcopy(base)
        op = rng.choice(["port", "port_inc", "timeout", "max_conn", "host", "tls", "name"])
        if op == "port":
            new = rng.randint(1024, 9999)
            while new == base["server"]["port"]:
                new = rng.randint(1024, 9999)
            expected["server"]["port"] = new
            action = f"set server.port to the number {new}"
            old, new_s = f'"port": {base["server"]["port"]}', f'"port": {new}'
        elif op == "port_inc":
            step = rng.randint(1, 31)
            expected["server"]["port"] = base["server"]["port"] + step
            action = f"increment server.port by {step}"
            old, new_s = f'"port": {base["server"]["port"]}', f'"port": {expected["server"]["port"]}'
        elif op == "timeout":
            new = rng.choice([7, 15, 22, 90, 180, 300])
            while new == base["limits"]["timeout"]:
                new = rng.choice([7, 15, 22, 90, 180, 300])
            expected["limits"]["timeout"] = new
            action = f"set limits.timeout to the number {new}"
            old, new_s = f'"timeout": {base["limits"]["timeout"]}', f'"timeout": {new}'
        elif op == "max_conn":
            new = rng.randint(2, 500)
            while new == base["limits"]["max_conn"]:
                new = rng.randint(2, 500)
            expected["limits"]["max_conn"] = new
            action = f"set limits.max_conn to the number {new}"
            old, new_s = f'"max_conn": {base["limits"]["max_conn"]}', f'"max_conn": {new}'
        elif op == "host":
            new = rng.choice([h for h in hosts if h != base["server"]["host"]])
            expected["server"]["host"] = new
            action = f"set server.host to the string {new}"
            old, new_s = f'"host": "{base["server"]["host"]}"', f'"host": "{new}"'
        elif op == "tls":
            new = not base["server"]["tls"]
            expected["server"]["tls"] = new
            action = f"set server.tls to the boolean {'true' if new else 'false'}"
            old, new_s = f'"tls": {str(base["server"]["tls"]).lower()}', f'"tls": {str(new).lower()}'
        else:
            new = f"renamed{rng.randint(1, 999)}"
            while new == base["name"]:
                new = f"renamed{rng.randint(1, 999)}"
            expected["name"] = new
            action = f"set name to the string {new}"
            old, new_s = f'"name": "{base["name"]}"', f'"name": "{new}"'
        text = json.dumps(base, indent=2) + "\n"
        if text.count(old) != 1:
            continue
        prompt = rng.choice(templates).format(f=filename, a=action)
        task = {
            "id": f"synth-edit-{len(tasks) + 1:03d}",
            "family": "json",
            "prompt": prompt,
            "files": {filename: text},
            "checker": _json_checker(filename, expected),
        }
        identity = _task_identity(task)
        if identity in forbidden or identity in seen:
            continue
        seen.add(identity)
        task["calls"] = [
            ("read", {"path": filename}),
            ("edit", {"path": filename, "oldString": old, "newString": new_s}),
            ("read", {"path": filename}),
        ]
        tasks.append(task)
    return tasks


def render(task: dict, tokenizer: Tokenizer, assistant_ids: list[int], end_ids: list[int]) -> tuple[np.ndarray, int]:
    """Execute the oracle trajectory in a fresh workspace; refuse unless the checker passes."""
    workspace = Path(tempfile.mkdtemp(prefix="fix2-", dir="/tmp/opencode"))
    try:
        for name, content in task["files"].items():
            path = workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        turns: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _relative(task["prompt"])},
        ]
        for name, arguments in task["calls"]:
            code, output = _tool_text(name, arguments, workspace)
            if code != 0:
                raise SystemExit(f"{task['id']}: oracle call {name} {arguments} exited {code}: {output[:200]}")
            turns.append({"role": "assistant", "content": "Running the command.\n\n" + serialize_tool_call(name, arguments)})
            turns.append({"role": "user", "content": _clean(render_tool_result(code, _relative(output)[:4000]))})
        turns.append({"role": "assistant", "content": "DONE"})
        checked = subprocess.run(["bash", "-c", task["checker"]], cwd=workspace, capture_output=True, timeout=60)
        if checked.returncode != 0:
            raise SystemExit(f"{task['id']}: checker fails after oracle trajectory")
        text = render_chat(turns)
        if _ABSOLUTE.search(text):
            raise SystemExit(f"{task['id']}: trajectory carries an absolute path")
        ids = np.asarray(encode_chat(tokenizer, text), dtype=np.uint16)
        supervised = int(assistant_mask(ids, assistant_ids=assistant_ids, end_ids=end_ids).sum())
        return ids, supervised
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def sort_form_counts(text: str) -> tuple[int, int]:
    descending = ascending = 0
    for match in re.finditer(r"\bsort\s+((?:-\S+\s+)+)", text):
        flags = [t for t in match.group(1).split() if t.startswith("-")]
        if any("r" in t[1:] for t in flags):
            descending += 1
        elif flags:
            ascending += 1
    return descending, ascending


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(tokenizer_path: Path, out: Path) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    src_meta = json.loads((ROOT / "data-posttrain/train.bin.json").read_text())
    src_ids = np.fromfile(ROOT / "data-posttrain/train.bin", dtype=np.uint16)
    if src_ids.size != src_meta["tokens"]:
        raise SystemExit("data-posttrain size disagrees with its manifest")
    heldout_ids, all_ids = _heldout_identities()

    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids

    families = {
        "descending_sort": sort_tasks(random.Random(SORT_SEED), all_ids),
        "edit_completion": edit_tasks(random.Random(EDIT_SEED), all_ids),
    }
    for name, tasks in families.items():
        identities = {_task_identity(t) for t in tasks}
        if identities & heldout_ids:
            raise SystemExit(f"{name}: a synthetic task collides with a heldout task")
        if len(identities) != len(tasks):
            raise SystemExit(f"{name}: duplicate synthetic identities")

    synthetic_parts: list[np.ndarray] = []
    per_family: dict[str, dict] = {}
    seen_text: set[str] = set()
    for name, tasks in families.items():
        parts: list[np.ndarray] = []
        supervised = 0
        for task in tasks:
            ids, doc_supervised = render(task, tokenizer, assistant_ids, end_ids)
            digest = hashlib.sha256(ids.tobytes()).hexdigest()
            if digest in seen_text:
                raise SystemExit(f"{task['id']}: duplicate rendered document")
            seen_text.add(digest)
            parts.append(ids)
            supervised += doc_supervised
        tokens = int(sum(int(p.size) for p in parts))
        per_family[name] = {"documents": len(tasks), "tokens": tokens, "supervised_tokens": supervised,
                            "task_ids": [t["id"] for t in tasks]}
        synthetic_parts.extend(parts)

    merged = np.concatenate([src_ids, *synthetic_parts]).astype(np.uint16)
    total = int(merged.size)
    supervised_total = int(assistant_mask(merged, assistant_ids=assistant_ids, end_ids=end_ids).sum())
    expected_supervised = int(src_meta["supervised_tokens"]) + sum(f["supervised_tokens"] for f in per_family.values())
    if supervised_total != expected_supervised:
        raise SystemExit(f"merged mask supervises {supervised_total}, parts count {expected_supervised}")

    sources_by_name = {s["name"]: s for s in src_meta["sources"]}
    chat_tokens = int(sources_by_name["chat"]["tokens"])
    sources = [
        {"name": "agentic-special", "tokens": int(sources_by_name["agentic-special"]["tokens"]),
         "documents": int(sources_by_name["agentic-special"]["documents"]),
         "supervised_tokens": int(sources_by_name["agentic-special"]["supervised_tokens"])},
        {"name": "chat", "tokens": chat_tokens, "documents": int(sources_by_name["chat"]["documents"]),
         "supervised_tokens": int(sources_by_name["chat"]["supervised_tokens"])},
        {"name": "oracle-synthetic-descending-sort", "tokens": per_family["descending_sort"]["tokens"],
         "documents": per_family["descending_sort"]["documents"],
         "supervised_tokens": per_family["descending_sort"]["supervised_tokens"]},
        {"name": "oracle-synthetic-edit-completion", "tokens": per_family["edit_completion"]["tokens"],
         "documents": per_family["edit_completion"]["documents"],
         "supervised_tokens": per_family["edit_completion"]["supervised_tokens"]},
    ]
    for source in sources:
        source["share"] = round(source["tokens"] / total, 9)
    sources[-1]["share"] = round(1.0 - sum(s["share"] for s in sources[:-1]), 9)

    out.mkdir(parents=True, exist_ok=True)
    bin_path = out / "train.bin"
    bin_path.write_bytes(merged.tobytes())
    if not np.array_equal(np.fromfile(bin_path, dtype=np.uint16)[: src_ids.size], src_ids):
        raise SystemExit("written stream does not start with the data-posttrain bytes")
    manifest = {
        "label": "posttrain-agentic-chat-fix2",
        "kind": "posttrain-sft",
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": total,
        "supervised_tokens": supervised_total,
        "supervised_fraction": round(supervised_total / total, 4),
        "documents": int(src_meta["documents"]) + sum(f["documents"] for f in per_family.values()),
        "bytes_per_token": round(token_bytes(tokenizer, merged.tolist()) / total, 6),
        "sources": sources,
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "built_from": [str(ROOT / "data-posttrain/train.bin")],
        "synthetic": {
            "seeds": {"descending_sort": SORT_SEED, "edit_completion": EDIT_SEED},
            "rendering": "tools/agentic/sft.py messages_for shape via protocol.serialize_tool_call + render_tool_result, harness _tool_text execution, checker-verified in workspace",
            "heldout_identities": len(heldout_ids),
            "heldout_collisions": 0,
            "checker_passed": sum(f["documents"] for f in per_family.values()),
            "families": {k: {kk: vv for kk, vv in v.items() if kk != "task_ids"} for k, v in per_family.items()},
        },
    }
    (out / "train.bin.json").write_text(json.dumps(manifest, indent=1))

    heldout_hashes = {}
    for name in ("heldout.bin", "heldout.bin.json"):
        src = ROOT / "data-agentic-special" / name
        dst = out / name
        shutil.copyfile(src, dst)
        heldout_hashes[name] = {"source_agentic_special": sha256(src), "copy": sha256(dst)}
        fix1 = ROOT / "data-posttrain-fix" / name
        if fix1.exists():
            heldout_hashes[name]["source_posttrain_fix"] = sha256(fix1)
        if heldout_hashes[name]["copy"] != heldout_hashes[name]["source_agentic_special"]:
            raise SystemExit(f"{name}: copy hash differs from source")

    for path in (bin_path, out / "heldout.bin"):
        report = check_manifest(path, tokenizer=tokenizer_path)
        if not report.ok:
            raise SystemExit(f"{path} fails its manifest: " + "; ".join(report.violations))
        SFTBin.from_tokenizer(path, tokenizer_path)

    agentic_before = tokenizer.decode(src_ids[: int(sources_by_name["agentic-special"]["tokens"])].tolist(), skip_special_tokens=False)
    agentic_after_ids = np.concatenate([src_ids[: int(sources_by_name["agentic-special"]["tokens"])], *synthetic_parts])
    agentic_after = tokenizer.decode(agentic_after_ids.tolist(), skip_special_tokens=False)
    return {
        "manifest": manifest,
        "per_family": per_family,
        "heldout_hashes": heldout_hashes,
        "sort_counts_before": sort_form_counts(agentic_before),
        "sort_counts_after": sort_form_counts(agentic_after),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer32k_special.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data-posttrain-fix2")
    args = parser.parse_args(argv)
    result = build(args.tokenizer, args.out)
    manifest = result["manifest"]
    print(f"data-posttrain-fix2/train.bin: {manifest['tokens']} tokens, {manifest['documents']} documents, "
          f"{manifest['supervised_tokens']} supervised ({manifest['supervised_fraction']:.2%})")
    for source in manifest["sources"]:
        print(f"  {source['name']}: {source['tokens']} tokens, {source['documents']} docs, "
              f"{source['supervised_tokens']} supervised, share {source['share']:.4%}")
    for name, family in result["per_family"].items():
        print(f"synthetic {name}: {family['documents']} docs, {family['tokens']} tokens, {family['supervised_tokens']} supervised")
    desc_b, asc_b = result["sort_counts_before"]
    desc_a, asc_a = result["sort_counts_after"]
    print(f"agentic sort invocations before: descending {desc_b}, ascending-flagged {asc_b}")
    print(f"agentic sort invocations after:  descending {desc_a}, ascending-flagged {asc_a}")
    for name, hashes in result["heldout_hashes"].items():
        same_fix = hashes.get("copy") == hashes.get("source_posttrain_fix")
        print(f"heldout {name}: sha256 {hashes['copy']} == data-agentic-special, == data-posttrain-fix copy: {same_fix}")
    print("check_manifest and SFTBin both pass on train.bin and the heldout copy; all synthetic checkers passed in workspace")
    return result


if __name__ == "__main__":
    main()
