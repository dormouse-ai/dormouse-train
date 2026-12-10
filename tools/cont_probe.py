"""One chat probe on a continuation checkpoint: does it stop, and does it loop?

The continuation run is judged on two things the loss does not show: whether the model
emits `<|end|>` instead of running to the budget, and whether its greedy continuation
repeats itself. This reads five held-out prompts (never in the training mixture), runs
the newest checkpoint greedily on CPU so the card stays with the trainer, and appends one
JSON line per probe to the run's journal.

Stop rate is the share of probes that emitted `<|end|>` inside the budget. Repetition
rate is the share of generated tokens that sit inside a repeated 4-gram, which is 0 for
text that does not repeat and near 1 when the model cycles.

    python tools/cont_probe.py --ckpt runs/cont_v1/ckpt.pt --config configs/cont_v1.toml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.sft import END, render_chat
from dormouse_train.model.model import DormouseModel

#: Held-out chat prompts, one per line; the assistant text is never read here.
HELD = Path("data-merged/chat_heldout.jsonl")

#: Five prompts, fixed by position, so the same probe is comparable across checkpoints.
PROMPTS = 5


def repetition(out: list[int], n: int = 4) -> float:
    """Share of tokens inside a 4-gram that occurred earlier in the same continuation."""
    if len(out) < n:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    repeated = 0
    for i in range(len(out) - n + 1):
        gram = tuple(out[i : i + n])
        if gram in seen:
            repeated += n
        else:
            seen.add(gram)
    return min(1.0, repeated / len(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="defaults beside the checkpoint")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    payload = torch.load(args.ckpt, map_location=args.device, weights_only=True)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(config.data.tokenizer))
    end = tok.encode(END, add_special_tokens=False).ids
    users = [
        json.loads(line)["messages"][0]["content"]
        for line in HELD.read_text().splitlines()[:PROMPTS]
    ]
    stopped = 0
    repeats = []
    stop_logits = []
    for user in users:
        prompt = render_chat(
            ({"role": "user", "content": user}, {"role": "assistant", "content": ""})
        )
        window = tok.encode(prompt, add_special_tokens=False).ids[-2048:]
        out: list[int] = []
        for _ in range(args.tokens):
            pad = (-len(window)) % 64
            batch = torch.tensor([window + [0] * pad], dtype=torch.long)
            with torch.no_grad():
                logits = model(batch)
            if not torch.is_tensor(logits):
                logits = logits[0]
            nxt = int(logits[0, len(window) - 1].argmax())
            stop_logits.append(float(logits[0, len(window) - 1, end[0]]))
            out.append(nxt)
            window.append(nxt)
            if len(out) >= len(end) and out[-len(end) :] == end:
                stopped += 1
                break
        repeats.append(repetition(out))

    rows = payload["model"]["embed.a"][32768:].float()
    record = {
        "kind": "chat_probe",
        "step": int(payload.get("step", -1)),
        "checkpoint": str(args.ckpt),
        "prompts": len(users),
        "stop_rate": stopped / len(users),
        "repetition_rate": sum(repeats) / len(repeats),
        "budget": args.tokens,
        #: The grown rows must move; zero means the run cannot learn the stop token.
        "rows_l2": float(rows.norm()),
        #: Mean logit the probe's own last position gave `<|end|>`; the manual
        #: `tools/row_probe.py` reports the teacher-forced number at true turn ends.
        "probe_stop_logit_mean": sum(stop_logits) / len(stop_logits) if stop_logits else 0.0,
    }
    target = args.out or args.ckpt.parent / "chat_probe.jsonl"
    with target.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
