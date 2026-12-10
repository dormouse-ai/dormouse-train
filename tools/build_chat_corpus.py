"""Build the chat-distillation corpus from a local teacher, and its mixed SFT config.

The 191M student cannot learn chat from more pretraining; it can only imitate the teacher
we already serve. This builder asks the teacher one short prompt at a time, truncates the
reply to `MAX_REPLY_TOKENS` so the student is never taught to ramble, and renders
`<|system|>…<|user|>…<|assistant|>reply<|end|>` so the stop is a supervised target.

Every reply is cached in `teacher.jsonl` before it is used, so a rerun never invents a
reply and never calls the teacher twice for the same prompt. A teacher that is not
reachable is an error, not a fallback.

The held-out prompts are rendered with their teacher replies into `chat_heldout.jsonl`
and `heldout.bin`, but never into `train.bin`. `docs/eval` reads the same file, so the
`exact_match` and `parses` rates are measured against prompts the SFT never saw.

    .venv/bin/python tools/build_chat_corpus.py --teacher http://127.0.0.1:8092/v1

`--mix` then concatenates `data-agentic-special` with `chat-epochs` copies of the chat
corpus, writes the mixed bins and `runs/chat_distil/config.toml`. The chat share is
`chat_tokens * chat-epochs / total`, stated in the manifest and on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from chat_checks import extract_code, parses, sorts  # noqa: E402
from sft_encode import encode_chat, sha_file  # noqa: E402

from dormouse_train.data.sft import assistant_mask, render_chat  # noqa: E402

TOKENIZER = ROOT / "tokenizer32k_special.json"
MAX_REPLY_TOKENS = 120
MAX_TEACHER_TOKENS = 192
RESERVED = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|think|>", "<|/think|>")

#: The instruction every corpus and eval prompt is asked under. One constant, imported by
#: `tools/chat_eval.py`: a corpus rendered under one system turn and scored under another
#: measures the difference between them.
CHAT_SYSTEM = (
    "You are a helpful assistant. Answer the user directly and briefly, in the same "
    "language as the question: one short code block or one or two sentences. Stop when "
    "the answer is complete."
)

TRAIN_PROMPTS = (
    "привет",
    "привет, как дела?",
    "привет, напиши сортировку пузырьком на питоне",
    "напиши функцию сложения двух чисел на питоне",
    "напиши функцию, которая возвращает факториал числа",
    "напиши функцию проверки на чётность",
    "напиши функцию, которая переворачивает строку",
    "напиши функцию, которая считает сумму списка",
    "напиши функцию поиска максимума в списке",
    "напиши функцию, которая проверяет палиндром",
    "напиши функцию, которая считает гласные в строке",
    "напиши функцию, которая переводит градусы Цельсия в Фаренгейты",
    "напиши функцию, которая считает длину строки без len",
    "напиши функцию, которая убирает пробелы по краям строки",
    "напиши функцию, которая возвращает квадрат числа",
    "напиши функцию, которая меняет два числа местами",
    "напиши функцию, которая считает количество слов в строке",
    "что такое переменная?",
    "что такое список в питоне?",
    "что такое словарь в питоне?",
    "что такое цикл for?",
    "что такое функция?",
    "что такое рекурсия?",
    "что такое модуль в питоне?",
    "что делает print?",
    "что делает len?",
    "что делает range?",
    'исправь ошибку: print("привет)',
    'исправь ошибку: x = 1 + "2"',
    "исправь ошибку: for i in range(10) print(i)",
    "почему код не работает: if x = 5:",
    "как объявить список в питоне?",
    "как добавить элемент в список?",
    "как прочитать файл в питоне?",
    "как проверить, что число положительное?",
    "как округлить число в питоне?",
    "как соединить две строки?",
    "как получить длину списка?",
    "как вывести число с двумя знаками после запятой?",
    "спасибо, пока",
)

#: `check` marks what can be judged without a model: `sorts` -> run the function,
#: `code` -> the reply must contain Python that parses.
HELDOUT_PROMPTS: tuple[dict[str, str | None], ...] = (
    {"prompt": "напиши сортировку пузырьком на питоне", "check": "sorts"},
    {"prompt": "напиши на питоне функцию, которая складывает два числа", "check": "code"},
    {"prompt": "напиши на питоне функцию, которая считает факториал", "check": "code"},
    {"prompt": "напиши на питоне функцию, которая проверяет, чётное ли число", "check": "code"},
    {"prompt": "напиши функцию, которая находит минимальный элемент списка", "check": "code"},
    {"prompt": "напиши функцию, которая считает сумму цифр числа", "check": "code"},
    {"prompt": "напиши функцию, которая проверяет, является ли строка числом", "check": "code"},
    {"prompt": "напиши функцию, которая возвращает последний элемент списка", "check": "code"},
    {"prompt": "что такое кортеж в питоне?", "check": None},
    {"prompt": "что такое генератор списка?", "check": None},
    {"prompt": "что делает функция sorted?", "check": None},
    {"prompt": "что делает оператор //?", "check": None},
    {"prompt": "исправь ошибку: my_list = [1, 2, 3; print(my_list)", "check": "code"},
    {"prompt": "исправь ошибку: def f(x) return x + 1", "check": "code"},
    {"prompt": "как перевернуть список в питоне?", "check": None},
    {"prompt": "как проверить тип переменной?", "check": None},
    {"prompt": "как записать строку в файл?", "check": None},
    {"prompt": "как удалить элемент из списка?", "check": None},
    {"prompt": "как создать пустой словарь?", "check": None},
    {"prompt": "как сложить все числа от 1 до 100?", "check": None},
)

MODEL_BLOCK = """[model]
layers = 12
d_model = 768
n_heads = 12
n_kv_heads = 2
head_dim = 64
d_ffn = 3072
vocab = 32773
seq_len = 1024
attn_pattern = ["kda", "kda", "gqa"]
c_lat = 64
kda_chunk = 64
weight_qat = "ternary_native"
lowbit_mode = "nvfp4"
hi_precision_blocks = 1
factor_bits = 2
embed_rank = 128
ffn_tsct_rank = 0
moe_experts = 1
moe_topk = 1
moe_shared = 1
moe_dispatch = "capacity"
loop_passes = 1
loop_start_frac = 0.0
loop_end_frac = 1.0
loop_form = "residual"
loop_spectral = 0.0
loop_no_skip = false
activation_store = "bf16"
format_rank = 64
format_vocab = 32773
"""


def _clean(text: str) -> str:
    """No reply may smuggle a role marker into the stream."""
    for marker in RESERVED:
        text = text.replace(marker, marker.replace("<|", "< |").replace("|>", "| >"))
    return text


def _model_id(base_url: str) -> str:
    """The teacher's served model id, so a call cannot name a model it does not serve."""
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=10) as response:
            payload = json.load(response)
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"teacher {base_url} is not reachable: {error}") from error
    models = payload.get("data") or payload.get("models") or []
    if not models:
        raise SystemExit(f"teacher {base_url} lists no model")
    first = models[0]
    return first.get("id") or first.get("model") or first.get("name")


def _ask(base_url: str, model: str, user: str, timeout: float) -> str:
    """One greedy teacher reply, or SystemExit. Never an empty string."""
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": CHAT_SYSTEM},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": MAX_TEACHER_TOKENS,
            "stream": False,
            #: The teacher is a reasoning model: with thinking on it spends the whole
            #: budget in `reasoning_content` and returns an empty answer. The corpus
            #: needs the answer, so the template's thinking branch is switched off.
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"teacher refused {user!r}: HTTP {error.code} {detail}") from error
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"teacher {base_url} failed on {user!r}: {error}") from error
    try:
        text = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise SystemExit(f"teacher returned no message for {user!r}: {error}") from error
    if not isinstance(text, str) or not text.strip():
        raise SystemExit(f"teacher returned an empty reply for {user!r}")
    return text.strip()


def _truncate(tokenizer: Tokenizer, text: str) -> tuple[str, bool]:
    """Cut the reply to the student's length budget; True when the cut happened.

    A hard cut lands mid-sentence and teaches the student to stop mid-sentence. When a
    newline falls in the back half of the budget, cut there instead so the target ends on
    a line boundary; a code fence that opened before the cut is closed by the renderer's
    own stop marker, not invented text.
    """
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) <= MAX_REPLY_TOKENS:
        return text, False
    cut = tokenizer.decode(ids[:MAX_REPLY_TOKENS]).strip()
    newline = cut.rfind("\n")
    if newline > len(cut) // 2:
        cut = cut[:newline].rstrip()
    return cut, True


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    """Teacher replies from an earlier run, keyed by prompt. No entry is ever invented."""
    found: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            found[row["prompt"]] = row
    return found


def _reply(
    prompt: str,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    tokenizer: Tokenizer,
    base_url: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    """The cached teacher reply for `prompt`, or one call that is cached immediately."""
    if prompt in cache:
        return cache[prompt]
    raw = _ask(base_url, model, prompt, timeout)
    text, truncated = _truncate(tokenizer, _clean(raw))
    if not text.strip():
        raise SystemExit(f"teacher reply for {prompt!r} is empty after cleaning")
    row = {
        "prompt": prompt,
        "reply": text,
        "raw_reply": raw,
        "truncated": truncated,
        "model": model,
        "endpoint": base_url,
        "temperature": 0,
    }
    with cache_path.open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    cache[prompt] = row
    return row


def _doc(tokenizer: Tokenizer, system: str, prompt: str, reply: str) -> np.ndarray:
    """One rendered, tokenised turn triple. The stop marker is part of the assistant turn."""
    text = render_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": reply},
        ]
    )
    return np.asarray(encode_chat(tokenizer, text), dtype=np.uint16)


def _write(
    out: Path,
    name: str,
    docs: list[np.ndarray],
    tokenizer: Tokenizer,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Write one bin plus the sidecar the SFT loader will cross-check."""
    ids = np.concatenate(docs) if docs else np.zeros(0, dtype=np.uint16)
    assistant_ids = tokenizer.encode("<|assistant|>", add_special_tokens=False).ids
    end_ids = tokenizer.encode("<|end|>", add_special_tokens=False).ids
    mask = assistant_mask(ids, assistant_ids=assistant_ids, end_ids=end_ids)
    if not mask.any():
        raise SystemExit(f"{name}: the assistant mask selects no token")
    raw = "".join(tokenizer.decode(doc.tolist(), skip_special_tokens=False) for doc in docs)
    meta = {
        "kind": "chat-distil-sft",
        "distillation": True,
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": int(ids.size),
        "supervised_tokens": int(mask.sum()),
        "supervised_fraction": round(float(mask.sum()) / max(1, ids.size), 4),
        "documents": len(docs),
        "document_lengths": [int(doc.size) for doc in docs],
        "bytes_per_token": round(len(raw.encode()) / max(1, ids.size), 6),
        "tokenizer_sha": sha_file(TOKENIZER),
        **extra,
    }
    bin_path = out / f"{name}.bin"
    bin_path.write_bytes(ids.tobytes())
    (out / f"{name}.bin.json").write_text(json.dumps(meta, indent=1))
    return meta


def build_corpus(args: argparse.Namespace, tokenizer: Tokenizer) -> dict[str, Any]:
    """Ask the teacher, cache every reply, and write train/heldout bins plus the eval file."""
    cache_path = args.out / "teacher.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(cache_path)
    model = args.model or _model_id(args.teacher)
    if args.out.exists() and cache:
        print(f"reusing {len(cache)} cached teacher replies", flush=True)
    print(f"teacher {args.teacher} model {model}", flush=True)

    train_docs: list[np.ndarray] = []
    for index, prompt in enumerate(TRAIN_PROMPTS, 1):
        row = _reply(prompt, cache, cache_path, tokenizer, args.teacher, model, args.timeout)
        train_docs.append(_doc(tokenizer, CHAT_SYSTEM, prompt, row["reply"]))
        print(f"[train {index}/{len(TRAIN_PROMPTS)}] {prompt[:48]}", flush=True)

    hold_docs: list[np.ndarray] = []
    hold_rows: list[dict[str, Any]] = []
    for index, entry in enumerate(HELDOUT_PROMPTS, 1):
        prompt = str(entry["prompt"])
        row = _reply(prompt, cache, cache_path, tokenizer, args.teacher, model, args.timeout)
        hold_docs.append(_doc(tokenizer, CHAT_SYSTEM, prompt, row["reply"]))
        code = extract_code(row["reply"])
        hold_rows.append(
            {
                "messages": [
                    {"role": "system", "content": CHAT_SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": row["reply"]},
                ],
                "prompt": prompt,
                "teacher": row["reply"],
                "check": entry["check"],
                "teacher_parses": parses(code),
                "teacher_sorts": sorts(code) if entry["check"] == "sorts" else None,
            }
        )
        print(f"[heldout {index}/{len(HELDOUT_PROMPTS)}] {prompt[:48]}", flush=True)

    if not set(TRAIN_PROMPTS).isdisjoint({str(entry["prompt"]) for entry in HELDOUT_PROMPTS}):
        raise SystemExit("a held-out prompt is also in the training list")

    extra = {
        "teacher": f"Bonsai 2.5 27B (local llama-server, {args.teacher})",
        "system": CHAT_SYSTEM,
        "max_reply_tokens": MAX_REPLY_TOKENS,
        "truncated_replies": sum(1 for row in cache.values() if row.get("truncated")),
    }
    train_meta = _write(args.out, "train", train_docs, tokenizer, extra)
    hold_meta = _write(args.out, "heldout", hold_docs, tokenizer, extra)
    (args.out / "chat_heldout.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in hold_rows) + "\n"
    )
    judged = [row for row in hold_rows if row["check"]]
    print(
        f"teacher quality: parses {sum(row['teacher_parses'] for row in judged)}/{len(judged)}, "
        f"sorts {int(bool(sum(bool(row['teacher_sorts']) for row in hold_rows)))}/1",
        flush=True,
    )
    print(
        f"train {train_meta['tokens']:,} tokens {train_meta['documents']} docs; "
        f"heldout {hold_meta['tokens']:,} tokens {hold_meta['documents']} docs",
        flush=True,
    )
    return {"train": train_meta, "heldout": hold_meta}


def _read(path: Path) -> np.ndarray:
    if not path.exists():
        raise SystemExit(f"missing corpus {path}")
    return np.fromfile(path, dtype=np.uint16)


def mix(args: argparse.Namespace, tokenizer: Tokenizer) -> None:
    """Concatenate agent and chat streams; write the mixed bins and the run config."""
    agent = Path(args.agent)
    chat_train = _read(args.out / "train.bin")
    chat_hold = _read(args.out / "heldout.bin")
    agent_train = _read(agent / "train.bin")
    agent_hold = _read(agent / "heldout.bin")
    agent_meta = json.loads((agent / "train.bin.json").read_text())
    agent_hold_meta = json.loads((agent / "heldout.bin.json").read_text())

    train = np.concatenate([np.tile(chat_train, args.chat_epochs), agent_train])
    hold = np.concatenate([chat_hold, agent_hold])
    out = args.mix_out
    out.mkdir(parents=True, exist_ok=True)
    chat_tokens = int(chat_train.size) * args.chat_epochs
    share = chat_tokens / int(train.size)
    hold_chat = int(chat_hold.size)
    hold_share = hold_chat / int(hold.size)
    assistant_ids = tokenizer.encode("<|assistant|>", add_special_tokens=False).ids
    end_ids = tokenizer.encode("<|end|>", add_special_tokens=False).ids
    splits = (
        (
            "train",
            train,
            assistant_mask(train, assistant_ids=assistant_ids, end_ids=end_ids),
            chat_tokens,
            int(agent_train.size),
            share,
            args.chat_epochs * len(TRAIN_PROMPTS) + int(agent_meta.get("documents", 0)),
        ),
        (
            "heldout",
            hold,
            assistant_mask(hold, assistant_ids=assistant_ids, end_ids=end_ids),
            hold_chat,
            int(agent_hold.size),
            hold_share,
            len(HELDOUT_PROMPTS) + int(agent_hold_meta.get("documents", 0)),
        ),
    )
    for name, ids, mask, chat_side, agent_side, split_share, documents in splits:
        if not mask.any():
            raise SystemExit(f"mixed {name}: the assistant mask selects no token")
        raw = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        meta = {
            "kind": "mixed-chat-sft",
            "distillation": True,
            "format": "render_chat turns, uint16",
            "dtype": "uint16",
            "tokens": int(ids.size),
            "supervised_tokens": int(mask.sum()),
            "supervised_fraction": round(float(mask.sum()) / max(1, ids.size), 4),
            "documents": documents,
            "bytes_per_token": round(len(raw.encode()) / max(1, ids.size), 6),
            "tokenizer_sha": sha_file(TOKENIZER),
            "chat_tokens": chat_side,
            "agent_tokens": agent_side,
            "chat_share": round(split_share, 4),
            "chat_epochs": args.chat_epochs,
            "agent_epochs": 1,
            "sources": {
                "agent": {
                    "path": str(agent / f"{name}.bin"),
                    "tokens": agent_side,
                    "documents": int(
                        (agent_meta if name == "train" else agent_hold_meta).get("documents", 0)
                    ),
                },
                "chat": {
                    "path": str(args.out / f"{name}.bin"),
                    "tokens": chat_tokens if name == "train" else chat_side,
                    "copies": args.chat_epochs if name == "train" else 1,
                },
            },
            "source_share": {
                "agent": round(1.0 - split_share, 9),
                "chat": round(split_share, 9),
            },
            "source_tokens": {"agent": agent_side, "chat": chat_side},
        }
        (out / f"{name}.bin").write_bytes(ids.tobytes())
        (out / f"{name}.bin.json").write_text(json.dumps(meta, indent=1))

    steps = int(train.size) // (args.batch * 1024)
    config = args.config
    config.parent.mkdir(parents=True, exist_ok=True)
    train_bytes = len(tokenizer.decode(train.tolist(), skip_special_tokens=False).encode())
    config.write_text(
        f"""# chat_distil: agent corpus + {args.chat_epochs} copies of the teacher chat corpus.
# Chat share: {share:.1%} of the training tokens ({chat_tokens:,} of {int(train.size):,}).
# Generated by tools/build_chat_corpus.py; edit that file, not this one.
#
# One pass over the mixed stream: each chat prompt is read ~{args.chat_epochs} times and
# each agent trajectory once. `format_frozen` keeps 17.68M trainable (last block, norms,
# head) and leaves the tied table alone; it learns the shape of an answer, not facts.
#
# {steps} steps at {args.batch} x 1024 = {int(train.size):,} tokens.
{MODEL_BLOCK}
[data]
kind = "sft"
train = "{out / "train.bin"}"
heldout = "{out / "heldout.bin"}"
replay = "data-pretrain-bound/train.bin"
replay_fraction = 0.1
base_heldout = "/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/heldout.bin"
tokenizer = "tokenizer32k_special.json"
dtype = "uint16"

[train]
tokens = {int(train.size)}
batch = {args.batch}
accum = 1
lr = 1e-5
warmup = 0.05
schedule = "cosine"
min_lr_ratio = 0.1
seed = 7
out = "runs/chat_distil"
init_from = "../train-frozen/runs/cont_v2/ckpt.pt"
trainable = "format_frozen"
gate_every = 25
ckpt_every = 25
eval_batches = 4
eval_every = 50
grad_clip = 1.0
bytes_per_token = {round(train_bytes / max(1, train.size), 6)}
grad_checkpoint = true
shadow_dtype = "bf16"
optimizer = "adamw8bit"
"""
    )
    print(
        f"mixed train {int(train.size):,} tokens, chat {share:.1%} "
        f"({chat_tokens:,}), {steps} steps, heldout {int(hold.size):,}",
        flush=True,
    )
    print(f"config {config}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", default="http://127.0.0.1:8092/v1")
    parser.add_argument("--model", default=None, help="default: first model the teacher serves")
    parser.add_argument("--out", type=Path, default=ROOT / "data-chat-distil")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--agent", type=Path, default=ROOT / "data-agentic-special")
    parser.add_argument("--mix", action="store_true", help="also write the mixed bins + config")
    parser.add_argument("--chat-epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--mix-out", type=Path, default=ROOT / "data-chat-distil" / "mixed")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "runs" / "chat_distil" / "config.toml"
    )
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    build_corpus(args, tokenizer)
    if args.mix:
        mix(args, tokenizer)


if __name__ == "__main__":
    main()
