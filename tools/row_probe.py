"""Do the five appended table rows move, and does the stop token gain mass at real ends?

A grown vocabulary starts its new rows at zero, so two numbers decide whether the run can
work: the rows' norm (zero means they never learned) and the stop token's logit at the
positions where a conversation actually ends (a logit of 0 with a rank near 32,773 means
the model will emit `<|end|>` at chance and run to the budget).

Measured teacher-forced on held-out chat, so the number is the model's belief at a turn
end, not a property of its own sampling.

    python tools/row_probe.py --ckpt runs/cont_v1/ckpt.pt --config configs/cont_v1.toml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.sft import END, render_chat
from dormouse_train.model.model import DormouseModel

#: Rows from here up were appended; the special tokenizer adds five ids.
GROWN_VOCAB = 32768

#: Where the frozen chat held-out lives.
HELD = Path("data-merged/chat_heldout.jsonl")

#: How many held-out conversations the stop measurement reads.
DOCS = 16


def heldout_ids(tokenizer: object, count: int = DOCS) -> list[list[int]]:
    """The first `count` held-out conversations, rendered and tokenised as training does."""
    rows = []
    for line in HELD.read_text().splitlines()[:count]:
        messages = json.loads(line)["messages"]
        text = render_chat(tuple(messages))
        rows.append(tokenizer.encode(text, add_special_tokens=False).ids)  # type: ignore[attr-defined]
    return rows


def measure(model: DormouseModel, tokenizer: object, device: torch.device) -> dict[str, float]:
    """Row norms, and the stop id's logit and rank at true turn ends."""
    table = model.embed.a.detach().float()  # type: ignore[union-attr]
    rows = table[GROWN_VOCAB:]
    end_id = tokenizer.encode(END, add_special_tokens=False).ids[0]  # type: ignore[attr-defined]

    logits_at: list[torch.Tensor] = []
    for ids in heldout_ids(tokenizer):
        stops = [i for i, token in enumerate(ids) if token == end_id]
        if not stops:
            continue
        pad = (-len(ids)) % 64
        batch = torch.tensor([ids + [0] * pad], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(batch)
        out = out if torch.is_tensor(out) else out[0]
        #: The position before `<|end|>` is where the model had to decide to stop.
        logits_at.extend(out[0, i - 1].float().cpu() for i in stops if i > 0)

    if not logits_at:
        raise SystemExit("no turn ends in the held-out: the probe would report nothing")
    stacked = torch.stack(logits_at)
    stop = stacked[:, end_id]
    return {
        "rows_l2": float(rows.norm()),
        "row_l2_min": float(rows.norm(dim=1).min()),
        "row_l2_max": float(rows.norm(dim=1).max()),
        "stop_logit_mean": float(stop.mean()),
        "stop_logit_max": float(stop.max()),
        "stop_rank_mean": float((stacked > stop[:, None]).sum(dim=1).float().mean()),
        "turn_ends": len(logits_at),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    config = load_config(args.config)
    payload = torch.load(args.ckpt, map_location=args.device, weights_only=True)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(config.data.tokenizer))
    record = {
        "kind": "row_probe",
        "step": int(payload.get("step", -1)),
        "checkpoint": str(args.ckpt),
        **measure(model, tokenizer, torch.device(args.device)),
    }
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
