"""Depth vs reasoning: exact-match on six procedural tasks and BPB on held-out bytes.

One model per (task, arm). The model is 3 blocks, d=768, looped over the full stack
`loop_passes` times in the residual form. Training documents are short (4-16 items);
evaluation asks the same rule at 32/64/128 items. The loss is next-token CE on the
document; exact match is free-running greedy decoding of the answer.

    python tools/depth_reason.py --task copy --passes 1 --steps 2500

The answer-copy audit is in `shortcut`: a task whose target is a substring of its prompt
is rejected before it reaches the trainer. Copy is the exception and is marked.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import string
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path("/home/sehaxe/dormouse2/train")
for extra in (
    ROOT / "src",
    Path("/home/sehaxe/dormouse2/core/src"),
    Path("/home/sehaxe/dormouse2/dormouse-kernels/src"),
):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.muon import ADAMW_BETAS, WEIGHT_DECAY, build_optimizer, decay_groups
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.schedule import lr_at
from dormouse_train.train.step import train_step

BYTES = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-bytes-final/heldout.bin")
EOS = 256
TASKS = ("copy", "reverse", "add", "sort", "brackets", "palindrome")
LETTERS = string.ascii_lowercase
BRACKETS = {"(": ")", "[": "]", "{": "}"}
OPENERS = tuple(BRACKETS)
CLOSERS = tuple(BRACKETS.values())
TEST_LENGTHS = {
    "copy": (16, 32, 64),
    "reverse": (16, 32, 64),
    "add": (16, 32),
    "sort": (32, 64),
    "brackets": (32, 64),
    "palindrome": (32, 64, 128),
}
TRAIN_LOW, TRAIN_HIGH = 4, 16
TRAIN_WIDTH = 72
#: The longest training condition per task; the probe that shows whether depth helped
#: at all, before the length-generalisation question is asked.
TRAIN_PROBE = {
    "copy": 16,
    "reverse": 16,
    "add": 8,
    "sort": 16,
    "brackets": 16,
    "palindrome": 16,
}


def is_balanced(text: str) -> bool:
    """The exact verifier for the bracket task."""
    stack: list[str] = []
    for char in text:
        if char in BRACKETS:
            stack.append(BRACKETS[char])
        elif char in CLOSERS:
            if not stack or stack.pop() != char:
                return False
        else:
            return False
    return not stack


def make_instance(task: str, length: int, rng: random.Random) -> tuple[str, str]:
    """One prompt and its exact target. `length` is items for every task."""
    if task in ("copy", "reverse"):
        text = "".join(rng.choice(LETTERS) for _ in range(length))
        if task == "copy":
            return f"copy {text}", text
        return f"reverse {text}", text[::-1]
    if task == "add":
        width = length
        low = 10 ** (width - 1)
        a = rng.randrange(low, 10**width)
        b = rng.randrange(low, 10**width)
        return f"add {a:0{width}d}+{b:0{width}d}=", f"{a + b:0{width + 1}d}"
    if task == "sort":
        values = [rng.randrange(10) for _ in range(length)]
        return "sort " + " ".join(map(str, values)), " ".join(map(str, sorted(values)))
    if task == "brackets":
        text = make_balanced(length, rng)
        if rng.random() >= 0.5:
            #: A shuffled balanced word keeps the counts and breaks the order. That is
            #: the non-local case: a local glance at one pair cannot certify it, only a
            #: stack can. Retry until the exact verifier says it is not balanced.
            chars = list(text)
            for _ in range(100):
                rng.shuffle(chars)
                if not is_balanced("".join(chars)):
                    break
            text = "".join(chars)
            if is_balanced(text):
                return make_instance(task, length, rng)
        return "brackets " + text, ""
    if task == "palindrome":
        half = "".join(rng.choice(LETTERS) for _ in range(length // 2))
        middle = rng.choice(LETTERS) if length % 2 else ""
        text = half + middle + half[::-1]
        if rng.random() < 0.5:
            return "palindrome " + text, ""
        #: A palindrome with one interior mutation. A model that checks only the two
        #: ends cannot separate this from a true palindrome; the mismatch can be at any
        #: mirrored pair, so the exact answer needs every pair checked.
        chars = list(text)
        index = rng.randrange(1, length - 1)
        chars[index] = rng.choice(tuple(c for c in LETTERS if c != chars[index]))
        return "palindrome " + "".join(chars), ""
    raise ValueError(f"unknown task {task!r}")


def make_balanced(length: int, rng: random.Random) -> str:
    """A random Dyck word of exactly `length` bracket characters."""
    if length % 2:
        length -= 1
    half = length // 2
    stack: list[str] = []
    out: list[str] = []
    opened = closed = 0
    while len(out) < length:
        must_close = opened == half
        must_open = opened == closed
        if not must_close and (must_open or rng.random() < 0.5):
            opener = rng.choice(OPENERS)
            stack.append(BRACKETS[opener])
            out.append(opener)
            opened += 1
        else:
            out.append(stack.pop())
            closed += 1
    while stack:
        out.append(stack.pop())
    return "".join(out)


def labelled(task: str, length: int, rng: random.Random) -> tuple[str, str]:
    """A prompt and its target, with the label for the two classification tasks."""
    prompt, target = make_instance(task, length, rng)
    if task == "brackets":
        return prompt, "yes" if is_balanced(prompt.removeprefix("brackets ")) else "no"
    if task == "palindrome":
        text = prompt.removeprefix("palindrome ")
        return prompt, "yes" if text == text[::-1] else "no"
    return prompt, target


def shortcut_free(task: str, prompt: str, target: str) -> bool:
    """False when the target can be read as a contiguous copy of the prompt.

    Copy is the control and returns False by design; it is never evidence for reasoning.
    """
    if task == "copy":
        return False
    return target not in prompt


def draw(task: str, length: int, rng: random.Random) -> tuple[str, str]:
    """One instance that passes the shortcut audit (retry on a visible answer)."""
    if task == "copy":
        return labelled(task, length, rng)
    for _ in range(1000):
        prompt, target = labelled(task, length, rng)
        if shortcut_free(task, prompt, target):
            return prompt, target
        if task in ("brackets", "palindrome"):
            # A one-letter answer inside a letter prompt is the only collision; another
            # draw resolves it without changing the task.
            continue
    raise RuntimeError(f"{task}: no shortcut-free instance of length {length}")


def doc_ids(prompt: str, target: str) -> list[int]:
    """BOS, prompt, newline, target, newline, EOS; every byte is one token."""
    text = f"{prompt}\n{target}\n"
    return [EOS, *text.encode("utf-8"), EOS]


def train_batch(task: str, batch: int, rng: random.Random) -> tuple[torch.Tensor, ...]:
    """A padded batch of short documents, with the padding masked out of the loss."""
    docs = []
    for _ in range(batch):
        if task == "add":
            length = rng.randint(2, 8)
        elif task == "brackets":
            length = rng.choice((4, 6, 8, 10, 12, 14, 16))
        else:
            length = rng.randint(TRAIN_LOW, TRAIN_HIGH)
        prompt, target = draw(task, length, rng)
        docs.append(doc_ids(prompt, target))
    width = max(len(doc) for doc in docs)
    x = torch.zeros((batch, width), dtype=torch.long)
    y = torch.zeros((batch, width), dtype=torch.long)
    mask = torch.zeros((batch, width), dtype=torch.float32)
    for row, doc in enumerate(docs):
        tokens = torch.tensor(doc, dtype=torch.long)
        x[row, : len(doc) - 1] = tokens[:-1]
        y[row, : len(doc) - 1] = tokens[1:]
        mask[row, : len(doc) - 1] = 1.0
    return x, y, mask


def packed_batch(task: str, batch: int, width: int, rng: random.Random) -> tuple[torch.Tensor, ...]:
    """One short document per row, padded with EOS to a fixed width.

    The CUDA graph needs one shape and no mask, so every position is supervised. EOS
    padding is cheap for the model to predict and keeps each document's attention free
    of a neighbour; generation starts with the same EOS marker.
    """
    rows: list[list[int]] = []
    need = width + 1
    while len(rows) < batch:
        if task == "add":
            length = rng.randint(2, 8)
        elif task == "brackets":
            length = rng.choice((4, 6, 8, 10, 12, 14, 16))
        else:
            length = rng.randint(TRAIN_LOW, TRAIN_HIGH)
        prompt, target = draw(task, length, rng)
        doc = doc_ids(prompt, target)
        if len(doc) > need:
            continue
        rows.append(doc + [EOS] * (need - len(doc)))
    tokens = torch.tensor(rows, dtype=torch.long)
    return tokens[:, :-1], tokens[:, 1:]


def build_model(
    passes: int,
    tape_cells: int,
    seed: int,
    rope: bool,
    loop_loss_weight: float,
    tape_read_mode: str = "add",
    tape_read_alpha: float = 0.0,
) -> tuple[DormouseModel, Config]:
    """The fixed 3x768 stack; only the pass count, the tape and the pass loss change."""
    model = ModelConfig(
        layers=3,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        head_dim=64,
        d_ffn=3072,
        vocab=257,
        seq_len=384,
        rope=rope,
        loop_passes=passes,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        loop_no_skip=False,
        loop_form="residual",
        loop_spectral=0.0,
        tape_cells=tape_cells,
        tape_read_mode=tape_read_mode,
        tape_read_alpha=tape_read_alpha,
        loop_log_pass_loss=False,
        loop_loss_weight=loop_loss_weight,
        #: No checkpointed segment runs here, so the fp4 store is not built; the default
        #: `fp4` is a production setting and its validator wants the segment that stores it.
        activation_store="bf16",
    )
    train = TrainConfig(
        tokens=10**9,
        batch=16,
        lr=3e-4,
        warmup=0.03,
        schedule="wsd",
        seed=seed,
        out=ROOT / "runs/depth_reason",
        eval_batches=1,
        eval_every=500,
        ckpt_every=500,
        grad_clip=1.0,
        bytes_per_token=1.0,
        grad_checkpoint=False,
        cuda_graph=False,
        param_clip=0.0,
    )
    data = DataConfig(train=BYTES, heldout=BYTES, tokenizer=BYTES, dtype="uint16")
    built = DormouseModel(model, grad_checkpoint=False)
    config = Config(model=model, data=data, train=train)
    validate(config)
    #: Print the constructed values, not the requested ones: a field this tool never
    #: parsed has silently changed six runs in this project.
    print(
        "constructed config: "
        f"layers={built.config.layers} d_model={built.config.d_model} "
        f"loop_passes={built.loop_passes} "
        f"loop_loss_weight={built.config.loop_loss_weight} "
        f"loop_form={built.config.loop_form} loop_spectral={built.config.loop_spectral} "
        f"loop_start={built.loop_start} loop_end={built.loop_end} seed={seed}",
        flush=True,
    )
    return built, config


@torch.no_grad()
def generate(model: DormouseModel, prompts: list[str], max_new: int) -> list[str]:
    """Greedy byte generation, batched at a fixed prompt width, stopping at newline."""
    model.eval()
    ids = torch.tensor([[EOS] + [b for b in p.encode("utf-8")] for p in prompts], dtype=torch.long)
    ids = ids.to(next(model.parameters()).device)
    out: list[list[int]] = [[] for _ in prompts]
    done = [False] * len(prompts)
    for _ in range(max_new):
        logits = model(ids)
        nxt = logits[:, -1].argmax(dim=-1)
        for row, token in enumerate(nxt.tolist()):
            if done[row]:
                continue
            if token == 10 or token == EOS:
                done[row] = True
                continue
            out[row].append(token)
        if all(done):
            break
        ids = torch.cat((ids, nxt[:, None]), dim=1)
    return [bytes(tokens).decode("utf-8", "replace") for tokens in out]


def exact_match(
    model: DormouseModel, task: str, length: int, n: int, batch: int, seed: int
) -> dict[str, float]:
    """Greedy exact-match accuracy on `n` unseen instances of one task and length."""
    rng = random.Random(seed)
    examples = [draw(task, length, rng) for _ in range(n)]
    correct = 0
    for start in range(0, n, batch):
        chunk = examples[start : start + batch]
        prompts = [prompt + "\n" for prompt, _ in chunk]
        max_new = max(len(target) for _, target in chunk) + 2
        decoded = generate(model, prompts, max_new)
        correct += sum(got == target for got, (_, target) in zip(decoded, chunk, strict=True))
    return {"n": n, "correct": correct, "accuracy": correct / n}


@torch.no_grad()
def natural_bpb(model: DormouseModel, n_bytes: int = 200_000, batch: int = 4) -> float:
    """Held-out natural-text BPB; one uint16 token is one byte in this corpus."""
    import numpy as np

    data = np.memmap(BYTES, dtype=np.uint16, mode="r")[: n_bytes + 1]
    seq = 256
    window = seq + 1
    total = 0.0
    rows = 0
    model.eval()
    for start in range(0, n_bytes - window * batch, window * batch):
        x_rows = []
        y_rows = []
        for index in range(batch):
            base = start + index * window
            x_rows.append(data[base : base + seq])
            y_rows.append(data[base + 1 : base + seq + 1])
        x = torch.from_numpy(np.stack(x_rows).astype(np.int64))
        y = torch.from_numpy(np.stack(y_rows).astype(np.int64))
        device = next(model.parameters()).device
        loss = model.loss(x.to(device), y.to(device))
        total += float(loss) * seq * batch
        rows += seq * batch
    return total / rows / math.log(2)


def graph_optimizer(
    model: DormouseModel, lr: float, device: torch.device
) -> tuple[torch.optim.Optimizer, torch.Tensor]:
    """AdamW with the tensor learning rate a captured step requires."""
    decay, no_decay = decay_groups(model)
    rate = torch.tensor(lr, device=device)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=rate,
        betas=ADAMW_BETAS,
        capturable=True,
    )
    return optimizer, rate


@torch.no_grad()
def short_bpb(model: DormouseModel, task: str, seed: int, batches: int = 8) -> float:
    """Held-out BPB on short task documents: the in-distribution half of the metric."""
    rng = random.Random(seed + 999)
    total = 0.0
    mass = 0.0
    model.eval()
    for _ in range(batches):
        x, y, mask = train_batch(task, 16, rng)
        device = next(model.parameters()).device
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        loss = model.loss(x, y, mask=mask)
        count = float(mask.sum())
        total += float(loss) * count
        mass += count
    return total / mass / math.log(2)


def pass_diagnostics(model: DormouseModel, task: str, seed: int) -> list[dict]:
    """Cross-token std and pass-to-pass cosine, measured on one training batch.

    The first pass state is the output of the last window block before `run_loop`; the
    remaining states are the ones `loop_loss_weight` keeps. A state that collapses to a
    constant loses its cross-token std, and a pass that rewrites rather than refines its
    input loses the cosine with the previous pass.
    """
    rng = random.Random(seed + 4242)
    x, _, _ = train_batch(task, 16, rng)
    device = next(model.parameters()).device
    x = x.to(device)
    first: list[torch.Tensor] = []

    def capture(_module: object, _inputs: object, output: torch.Tensor) -> None:
        if not first:
            first.append(output.detach())

    handle = model.blocks[model.loop_end - 1].register_forward_hook(capture)
    original = model.config
    #: Retention only: the flag decides whether pass states are kept, not what the
    #: forward computes. The control arm needs the same measurement as the supervised one.
    if model.loop_passes > 1 and not original.loop_loss_weight:
        model.config = replace(original, loop_loss_weight=0.5)
    model.eval()
    try:
        with torch.enable_grad():
            model(x)
    finally:
        model.config = original
        model.train()
        handle.remove()
    states = first + [state.detach() for state in model.pass_states]
    model.pass_states = []
    out: list[dict] = []
    previous: torch.Tensor | None = None
    for index, state in enumerate(states):
        flat = state.reshape(-1, state.shape[-1]).float()
        cosine = None
        if previous is not None:
            prev = previous.reshape(-1, previous.shape[-1]).float()
            cosine = float(torch.nn.functional.cosine_similarity(flat, prev, dim=-1).mean())
        out.append(
            {
                "pass": index + 1,
                "cos_to_prev": cosine,
                "cross_token_std": float(flat.std(dim=0).mean()),
            }
        )
        previous = state
    print(f"{task} p{model.loop_passes} pass diagnostics {out}", flush=True)
    return out


def train_one(
    task: str,
    passes: int,
    loop_loss_weight: float,
    tape_cells: int,
    steps: int,
    seed: int,
    out: Path,
    resume: bool,
    graph: bool,
    rope: bool,
    batch: int,
    tape_read_mode: str = "add",
    tape_read_alpha: float = 0.0,
) -> dict:
    """Train one model, checkpoint it, and return the final metrics."""
    torch.manual_seed(seed)
    random.seed(seed)
    model, config = build_model(
        passes, tape_cells, seed, rope, loop_loss_weight, tape_read_mode, tape_read_alpha
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if graph:
        optimizer, _ = graph_optimizer(model, config.train.lr, device)
    else:
        optimizer = build_optimizer(model, config, total_steps=steps)
    start = 0
    curve: list[dict] = []
    ckpt = out / "ckpt.pt"
    if resume and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = int(saved["step"])
        curve = list(saved.get("curve", []))
        print(f"resumed {task} p{passes} at {start}", flush=True)
    rng = random.Random(seed * 1000 + TASKS.index(task))
    captured = None
    if graph:
        captured = GraphStep(
            model,
            optimizer,
            batch=batch,
            seq_len=TRAIN_WIDTH,
            clip=1.0,
            device=device,
        )
    for step in range(start, steps):
        rate = lr_at(
            step,
            steps,
            config.train.lr,
            schedule="wsd",
            warmup=0.03,
            stable=0.8,
            min_ratio=0.05,
        )
        if captured is not None:
            x, y = packed_batch(task, batch, TRAIN_WIDTH, rng)
            result = captured.step(x, y, lr=rate)
        else:
            for group in optimizer.param_groups:
                group["lr"] = rate
            x, y, mask = train_batch(task, batch, rng)
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            result = train_step(model, optimizer, x, y, clip=1.0, mask=mask, param_clip=None)
        if step % 100 == 0 or step == steps - 1:
            print(
                f"{task} p{passes} step {step} loss {result.loss:.4f} lr {rate:.2e}",
                flush=True,
            )
        if (step + 1) % 500 == 0 or step == steps - 1:
            short = TRAIN_PROBE[task]
            probe = exact_match(
                model, task, short, n=50, batch=4 if tape_cells else 16, seed=seed + step
            )
            curve.append(
                {
                    "step": step + 1,
                    "loss": round(result.loss, 5),
                    "probe_length": short,
                    "probe_accuracy": probe["accuracy"],
                }
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "task": task,
                    "passes": passes,
                    "tape_cells": tape_cells,
                    "tape_read_mode": tape_read_mode,
                    "tape_read_alpha": tape_read_alpha,
                    "tape_alphas": (
                        [float(value) for value in model.tape_alpha.detach().cpu()]
                        if model.tape_alpha is not None
                        else None
                    ),
                    "curve": curve,
                },
                ckpt,
            )
    metrics = {
        "task": task,
        "passes": passes,
        "tape_cells": tape_cells,
        "tape_read_mode": tape_read_mode,
        "tape_read_alpha": tape_read_alpha,
        "tape_alphas": (
            [float(value) for value in model.tape_alpha.detach().cpu()]
            if model.tape_alpha is not None
            else None
        ),
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": {
            "layers": model.config.layers,
            "d_model": model.config.d_model,
            "n_heads": model.config.n_heads,
            "n_kv_heads": model.config.n_kv_heads,
            "d_ffn": model.config.d_ffn,
            "loop_passes": model.loop_passes,
            "loop_loss_weight": float(model.config.loop_loss_weight),
            "loop_loss_passes": model.config.loop_loss_passes,
            "loop_form": model.config.loop_form,
            "loop_spectral": model.config.loop_spectral,
            "loop_start": model.loop_start,
            "loop_end": model.loop_end,
            "seq_len": model.config.seq_len,
            "tape_cells": model.config.tape_cells,
            "tape_read_mode": model.config.tape_read_mode,
            "seed": seed,
            "steps": steps,
            "batch": batch,
        },
        "curve": curve,
        "exact": {},
        "train_exact": {},
    }
    metrics["train_exact"][str(TRAIN_PROBE[task])] = exact_match(
        model,
        task,
        TRAIN_PROBE[task],
        n=200,
        batch=4 if tape_cells else 32,
        seed=seed + TRAIN_PROBE[task],
    )
    print(f"{task} p{passes} train len {TRAIN_PROBE[task]}: {metrics['train_exact']}", flush=True)
    for length in TEST_LENGTHS[task]:
        batch = 4 if tape_cells else (32 if length <= 64 else 8)
        metrics["exact"][str(length)] = exact_match(
            model, task, length, n=200, batch=batch, seed=seed + length
        )
        print(f"{task} p{passes} len {length}: {metrics['exact'][str(length)]}", flush=True)
    metrics["task_bpb"] = short_bpb(model, task, seed)
    metrics["pass_diagnostics"] = pass_diagnostics(model, task, seed)
    print(f"{task} p{passes} short BPB {metrics['task_bpb']:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--loop-loss-weight", type=float, default=0.0)
    parser.add_argument("--tape-cells", type=int, default=0)
    parser.add_argument(
        "--tape-read-mode", default="add", choices=("add", "unit", "learned", "clip")
    )
    parser.add_argument("--tape-read-alpha", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    out = args.out or (
        ROOT / f"runs/depth_sup/{args.task}_p{args.passes}_w{args.loop_loss_weight:g}"
    )
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    metrics = train_one(
        args.task,
        args.passes,
        args.loop_loss_weight,
        args.tape_cells,
        args.steps,
        args.seed,
        out,
        args.resume,
        args.graph,
        not args.no_rope,
        args.batch,
        args.tape_read_mode,
        args.tape_read_alpha,
    )
    metrics["seconds"] = round(time.time() - started, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"out": str(out), "seconds": metrics["seconds"]}))


if __name__ == "__main__":
    main()
