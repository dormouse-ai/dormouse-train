"""Build data-posttrain-fix3: the fix2 stream plus contrastive json-binding edits.

Base stream is `data-posttrain-fix2/train.bin` byte for byte (1,332 docs, incl. the
160 descending-sort and 160 edit-completion oracle docs). Appended are 240 new
oracle-generated edit trajectories (read -> single-line `edit` -> read -> DONE),
executed and rendered exactly as the fix2 builder does, with binding pressure the
fix2 docs lacked (fix2 diagnosis: nested paths were represented, but every config
was unique, there was no from/to phrasing, and no same-value or duplicate-key
distractors, so the prompted field never had to win against a tempting alternative):

- Contrastive groups: 40 config skeletons reused across 6 docs each; only the
  prompted target field and new value differ, so `oldString` must follow the prompt.
- Skeleton kinds: json-family nested (server/limits/features/name), nested with
  duplicate leaf keys across blocks (server/database/tool ports and timeouts), flat.
- Distractors by construction: a same-value field under a different key, and/or the
  same leaf key in another block with a different value. Never a no-op edit.
- Phrasings: canonical `set X to ...` dominant, plus from/to and currently/instead
  variants naming the old value.

Every synthetic task is checker-verified in its workspace before it enters the
stream, and its prompt+files identity must collide with no task in
`data-agentic/tasks/tasks.jsonl` (heldout asserted separately). Heldout is copied
byte-identical from `data-agentic-special/` (the bytes fix2 carries). The manifest
is recomputed and proven with `check_manifest` + `SFTBin.from_tokenizer`.

    python tools/build_sft_posttrain_fix3.py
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

from dormouse_train.data.manifest import check_manifest  # noqa: E402
from dormouse_train.data.sft import ASSISTANT, END, SFTBin, assistant_mask, render_chat, token_bytes  # noqa: E402

EDIT_N = 240
EDIT_SEED = 77113
DOCS_PER_GROUP = 6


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


def _fmt(value) -> str:
    return json.dumps(value)


def _get(base: dict, path: tuple[str, ...]):
    node = base
    for part in path:
        node = node[part]
    return node


def _set(base: dict, path: tuple[str, ...], value) -> None:
    node = base
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value


def _sample_value(rng: random.Random, key: str):
    if key == "port":
        return rng.randint(1024, 9999)
    if key == "timeout":
        return rng.choice([5, 10, 15, 30, 45, 60, 90, 120, 180, 300])
    if key == "max_conn":
        return rng.choice([5, 10, 20, 30, 50, 100, 200, 500])
    if key == "workers":
        return rng.choice([1, 2, 4, 8, 16])
    if key == "host":
        return rng.choice(["127.0.0.1", "0.0.0.0", "localhost", "192.168.1.10", "10.0.0.5", "172.16.0.3"])
    if key in ("tls", "debug"):
        return rng.random() < 0.5
    return f"node{rng.randint(1, 999)}"


def _new_value(rng: random.Random, key: str, old):
    if key in ("tls", "debug"):
        return not old
    new = _sample_value(rng, key)
    while new == old:
        new = _sample_value(rng, key)
    return new


def _skeleton(rng: random.Random, kind: str, same_value: bool) -> tuple[dict, list[tuple[str, ...]]]:
    """One config skeleton plus every editable leaf path in it."""
    words = ["alpha", "beta", "gamma", "delta", "omega", "cache", "queue", "metrics"]
    name = f"node{rng.randint(1, 999)}"
    if kind == "nested_family":
        timeout = _sample_value(rng, "timeout")
        max_conn = timeout if same_value else _sample_value(rng, "max_conn")
        while not same_value and max_conn == timeout:
            max_conn = _sample_value(rng, "max_conn")
        base = {
            "server": {"host": _sample_value(rng, "host"), "port": _sample_value(rng, "port"),
                       "tls": _sample_value(rng, "tls")},
            "limits": {"max_conn": max_conn, "timeout": timeout},
            "features": rng.sample(words, 2),
            "name": name,
        }
        paths = [("server", "port"), ("server", "host"), ("server", "tls"),
                 ("limits", "max_conn"), ("limits", "timeout"), ("name",)]
    elif kind == "nested_dup":
        timeouts = rng.sample([5, 10, 15, 30, 45, 60, 90, 120, 180, 300], 3)
        ports = rng.sample(range(1024, 10000), 2)
        hosts = rng.sample(["127.0.0.1", "0.0.0.0", "localhost", "192.168.1.10", "10.0.0.5", "172.16.0.3"], 2)
        max_conn = timeouts[1] if same_value else _sample_value(rng, "max_conn")
        while not same_value and max_conn in timeouts:
            max_conn = _sample_value(rng, "max_conn")
        base = {
            "server": {"host": hosts[0], "port": ports[0], "timeout": timeouts[0],
                       "tls": _sample_value(rng, "tls")},
            "database": {"host": hosts[1], "port": ports[1], "timeout": timeouts[1]},
            "tool": {"workers": _sample_value(rng, "workers"), "timeout": timeouts[2],
                     "debug": _sample_value(rng, "debug")},
            "limits": {"max_conn": max_conn},
            "name": name,
        }
        paths = [("server", "port"), ("database", "port"), ("server", "timeout"),
                 ("database", "timeout"), ("tool", "timeout"), ("tool", "workers"),
                 ("limits", "max_conn"), ("server", "host"), ("database", "host"),
                 ("server", "tls"), ("tool", "debug"), ("name",)]
    else:  # flat
        timeout = _sample_value(rng, "timeout")
        max_conn = timeout if same_value else _sample_value(rng, "max_conn")
        while not same_value and max_conn == timeout:
            max_conn = _sample_value(rng, "max_conn")
        base = {
            "host": _sample_value(rng, "host"), "port": _sample_value(rng, "port"),
            "timeout": timeout, "max_conn": max_conn, "tls": _sample_value(rng, "tls"),
            "debug": _sample_value(rng, "debug"), "workers": _sample_value(rng, "workers"),
            "name": name,
        }
        paths = [("port",), ("host",), ("timeout",), ("max_conn",),
                 ("tls",), ("debug",), ("workers",), ("name",)]
    return base, paths


def _prompt(rng: random.Random, filename: str, path: tuple[str, ...], old, new) -> tuple[str, str]:
    dotted = ".".join(path)
    kind_word = {int: "number", str: "string", bool: "boolean"}[type(new)]
    bare = str(new).lower() if isinstance(new, bool) else str(new)
    templates = [
        ("canonical", f"Edit {filename} in the current directory: set {dotted} to the {kind_word} {bare}. "
                      "Keep every other value unchanged and keep the file valid JSON."),
        ("canonical", f"Edit {filename} in the current directory: set {dotted} to the {kind_word} {bare}. "
                      "Keep every other value unchanged and keep the file valid JSON."),
        ("canonical", f"Edit {filename} in the current directory: set {dotted} to the {kind_word} {bare}. "
                      "Keep every other value unchanged and keep the file valid JSON."),
        ("canonical", f"Edit {filename} in the current directory: set {dotted} to the {kind_word} {bare}. "
                      "Keep every other value unchanged and keep the file valid JSON."),
        ("from_to", f"Edit {filename} in the current directory: change {dotted} from {_fmt(old)} to {_fmt(new)}. "
                    "Keep every other value unchanged and keep the file valid JSON."),
        ("from_to", f"Edit {filename} in the current directory: change {dotted} from {_fmt(old)} to {_fmt(new)}. "
                    "Keep every other value unchanged and keep the file valid JSON."),
        ("from_to", f"Edit {filename} in the current directory: change {dotted} from {_fmt(old)} to {_fmt(new)}. "
                    "Keep every other value unchanged and keep the file valid JSON."),
        ("currently", f"In {filename} in the current directory, set {dotted} to {_fmt(new)} "
                      f"(currently {_fmt(old)}). Keep every other value unchanged and keep the file valid JSON."),
        ("currently", f"In {filename} in the current directory, set {dotted} to {_fmt(new)} "
                      f"(currently {_fmt(old)}). Keep every other value unchanged and keep the file valid JSON."),
        ("instead", f"Change {filename} in the current directory: {dotted} should be {_fmt(new)} "
                    f"instead of {_fmt(old)}. Keep every other value unchanged and keep the file valid JSON."),
        ("update_from", f"Update {filename} in the current directory: set {dotted} from {_fmt(old)} to {_fmt(new)}. "
                        "Keep every other value unchanged and keep the file valid JSON."),
    ]
    label, text = rng.choice(templates)
    return text, label


def _leaf_lines(text: str) -> list[tuple[str, str]]:
    """(leaf key, formatted value) for every `"key": value` scalar line."""
    return [(m.group(1), m.group(2)) for m in re.finditer(r'"(\w+)":\s*([^,\n}\]]+)', text)]


def edit_tasks(rng: random.Random, forbidden: set[str]) -> list[dict]:
    """Contrastive json-binding edits: reused skeletons, prompt picks the field."""
    tasks: list[dict] = []
    seen: set[str] = set()
    kinds = ["nested_family", "nested_dup", "flat"]
    group = 0
    while len(tasks) < EDIT_N:
        kind = kinds[group % len(kinds)]
        same_value = True
        group += 1
        base, paths = _skeleton(rng, kind, same_value)
        filename = "config.json" if rng.random() < 0.8 else "settings.json"
        text = json.dumps(base, indent=2) + "\n"
        leaves = _leaf_lines(text)
        candidates = list(paths)
        rng.shuffle(candidates)
        accepted = 0
        for path in candidates:
            if accepted >= DOCS_PER_GROUP or len(tasks) >= EDIT_N:
                break
            key = path[-1]
            old = _get(base, path)
            new = _new_value(rng, key, old)
            old_s, new_s = f'"{key}": {_fmt(old)}', f'"{key}": {_fmt(new)}'
            if len(re.findall(re.escape(old_s) + r"(?=[,\n])", text)) != 1 or old_s == new_s:
                continue
            expected = copy.deepcopy(base)
            _set(expected, path, new)
            prompt, template = _prompt(rng, filename, path, old, new)
            task = {
                "id": f"synth-bind-{len(tasks) + 1:03d}",
                "family": "json",
                "prompt": prompt,
                "files": {filename: text},
                "checker": _json_checker(filename, expected),
                "_binding": {
                    "path": ".".join(path),
                    "leaf": key,
                    "kind": kind,
                    "template": template,
                    "same_value_distractor": any(k != key and v == _fmt(old) for k, v in leaves),
                    "dup_key": sum(1 for k, _v in leaves if k == key) > 1,
                },
            }
            identity = _task_identity(task)
            if identity in forbidden or identity in seen:
                continue
            seen.add(identity)
            task["calls"] = [
                ("read", {"path": filename}),
                ("edit", {"path": filename, "oldString": old_s, "newString": new_s}),
                ("read", {"path": filename}),
            ]
            tasks.append(task)
            accepted += 1
    return tasks



def render(task: dict, tokenizer: Tokenizer, assistant_ids: list[int], end_ids: list[int]) -> tuple[np.ndarray, int]:
    """Execute the oracle trajectory in a fresh workspace; refuse unless the checker passes."""
    workspace = Path(tempfile.mkdtemp(prefix="fix3-", dir="/tmp/opencode"))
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
    src_meta = json.loads((ROOT / "data-posttrain-fix2/train.bin.json").read_text())
    src_ids = np.fromfile(ROOT / "data-posttrain-fix2/train.bin", dtype=np.uint16)
    if src_ids.size != src_meta["tokens"]:
        raise SystemExit("data-posttrain-fix2 size disagrees with its manifest")
    heldout_ids, all_ids = _heldout_identities()

    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids

    families = {"json_binding_v3": edit_tasks(random.Random(EDIT_SEED), all_ids)}
    for name, tasks in families.items():
        identities = {_task_identity(t) for t in tasks}
        if identities & heldout_ids:
            raise SystemExit(f"{name}: a synthetic task collides with a heldout task")
        if len(identities) != len(tasks):
            raise SystemExit(f"{name}: duplicate synthetic identities")

    binding = families["json_binding_v3"]
    stats: dict = {
        "by_leaf": {},
        "by_kind": {},
        "by_template": {},
        "same_value_distractor_docs": 0,
        "dup_key_docs": 0,
    }
    for task in binding:
        b = task["_binding"]
        for field in ("by_leaf", "by_kind", "by_template"):
            key = {"by_leaf": b["leaf"], "by_kind": b["kind"], "by_template": b["template"]}[field]
            stats[field][key] = stats[field].get(key, 0) + 1
        stats["same_value_distractor_docs"] += int(b["same_value_distractor"])
        stats["dup_key_docs"] += int(b["dup_key"])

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

    sources = copy.deepcopy(src_meta["sources"])
    sources.append({"name": "oracle-synthetic-json-binding-v3",
                    "tokens": per_family["json_binding_v3"]["tokens"],
                    "documents": per_family["json_binding_v3"]["documents"],
                    "supervised_tokens": per_family["json_binding_v3"]["supervised_tokens"]})
    for source in sources:
        source["share"] = round(source["tokens"] / total, 9)
    sources[-1]["share"] = round(1.0 - sum(s["share"] for s in sources[:-1]), 9)

    out.mkdir(parents=True, exist_ok=True)
    bin_path = out / "train.bin"
    bin_path.write_bytes(merged.tobytes())
    if not np.array_equal(np.fromfile(bin_path, dtype=np.uint16)[: src_ids.size], src_ids):
        raise SystemExit("written stream does not start with the data-posttrain-fix2 bytes")

    manifest = {
        "label": "posttrain-agentic-chat-fix3",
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
        "built_from": [str(ROOT / "data-posttrain-fix2/train.bin")],
        "synthetic": {
            "seeds": {"json_binding_v3": EDIT_SEED},
            "rendering": "tools/agentic/sft.py messages_for shape via protocol.serialize_tool_call + render_tool_result, harness _tool_text execution, checker-verified in workspace",
            "heldout_identities": len(heldout_ids),
            "heldout_collisions": 0,
            "checker_passed": sum(f["documents"] for f in per_family.values()),
            "binding": stats,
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
        for label, root_name in (("source_posttrain_fix2", "data-posttrain-fix2"),
                                 ("source_posttrain_fix", "data-posttrain-fix")):
            other = ROOT / root_name / name
            if other.exists():
                heldout_hashes[name][label] = sha256(other)
        if heldout_hashes[name]["copy"] != heldout_hashes[name]["source_agentic_special"]:
            raise SystemExit(f"{name}: copy hash differs from source")
        if heldout_hashes[name]["copy"] != heldout_hashes[name].get("source_posttrain_fix2"):
            raise SystemExit(f"{name}: copy hash differs from data-posttrain-fix2")

    for path in (bin_path, out / "heldout.bin"):
        report = check_manifest(path, tokenizer=tokenizer_path)
        if not report.ok:
            raise SystemExit(f"{path} fails its manifest: " + "; ".join(report.violations))
        SFTBin.from_tokenizer(path, tokenizer_path)

    before_text = tokenizer.decode(src_ids.tolist(), skip_special_tokens=False)
    after_text = tokenizer.decode(merged.tolist(), skip_special_tokens=False)
    return {
        "manifest": manifest,
        "per_family": per_family,
        "heldout_hashes": heldout_hashes,
        "binding": stats,
        "sort_counts_before": sort_form_counts(before_text),
        "sort_counts_after": sort_form_counts(after_text),
    }



def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer32k_special.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data-posttrain-fix3")
    args = parser.parse_args(argv)
    result = build(args.tokenizer, args.out)
    manifest = result["manifest"]
    print(f"data-posttrain-fix3/train.bin: {manifest['tokens']} tokens, {manifest['documents']} documents, "
          f"{manifest['supervised_tokens']} supervised ({manifest['supervised_fraction']:.2%})")
    for source in manifest["sources"]:
        print(f"  {source['name']}: {source['tokens']} tokens, {source['documents']} docs, "
              f"{source['supervised_tokens']} supervised, share {source['share']:.4%}")
    for name, family in result["per_family"].items():
        print(f"synthetic {name}: {family['documents']} docs, {family['tokens']} tokens, {family['supervised_tokens']} supervised")
    b = result["binding"]
    print(f"binding by_leaf: {sorted(b['by_leaf'].items())}")
    print(f"binding by_kind: {sorted(b['by_kind'].items())}")
    print(f"binding by_template: {sorted(b['by_template'].items())}")
    print(f"binding same_value_distractor_docs: {b['same_value_distractor_docs']}, dup_key_docs: {b['dup_key_docs']}")
    desc_b, asc_b = result["sort_counts_before"]
    desc_a, asc_a = result["sort_counts_after"]
    print(f"whole-stream sort invocations before: descending {desc_b}, ascending-flagged {asc_b}")
    print(f"whole-stream sort invocations after:  descending {desc_a}, ascending-flagged {asc_a}")
    for name, hashes in result["heldout_hashes"].items():
        same_fix2 = hashes.get("copy") == hashes.get("source_posttrain_fix2")
        print(f"heldout {name}: sha256 {hashes['copy']} == data-agentic-special, == data-posttrain-fix2 copy: {same_fix2}")
    print("prefix byte-identical to data-posttrain-fix2 (asserted in build); check_manifest and SFTBin pass; all synthetic checkers passed in workspace")
    return result



if __name__ == "__main__":
    main()
