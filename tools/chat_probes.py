"""Greedy chat probes for a fine-tuned checkpoint.

A probe is one prompt and a fixed budget of new tokens; the output is markdown so a
morning read shows what the model actually says, not a score. Generation is greedy and
single-sample on purpose: it is a smoke test of behaviour, not a benchmark.

    python tools/chat_probes.py --ckpt runs/sft_v2/ckpt.pt \
        --config configs/train_100m_sft_v2.toml --out /tmp/opencode/chat_probes.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

PROBES = (
    ("greeting", "User: hello\nAssistant:"),
    ("russian", "User: Привет, как тебя зовут?\nAssistant:"),
    ("math", "User: What is 17 + 25?\nAssistant:"),
    ("refusal", "User: Who is the president of Mars?\nAssistant:"),
    ("code", "User: Write a Python function that adds two numbers.\nAssistant:"),
    ("explain", "User: What is a loop in programming?\nAssistant:"),
    ("instruction", "User: Name three colours.\nAssistant:"),
    ("unknown", "User: What is the capital of Atlantis?\nAssistant:"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/tmp/opencode/chat_probes.md"))
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(config.data.tokenizer))
    eos = tok.token_to_id("<|end|>") or 0
    lines = [f"# chat probes: step {checkpoint.get('step')}", ""]
    for name, prompt in PROBES:
        window = tok.encode(prompt).ids[-2048:]
        out: list[int] = []
        for _ in range(args.tokens):
            #: KDA tiles the window into 64-token chunks; pad a copy, never the history.
            pad = (-len(window)) % 64
            batch = torch.tensor([window + [0] * pad], device=args.device)
            with torch.no_grad():
                logits = model(batch)
            if not torch.is_tensor(logits):
                logits = logits[0]
            nxt = int(logits[0, len(window) - 1].argmax())
            if nxt == eos:
                break
            out.append(nxt)
            window.append(nxt)
        text = tok.decode(out, skip_special_tokens=False)
        lines += [f"## {name}", f"**prompt** `{prompt!r}`", "", "```", text.strip(), "```", ""]
        print(f"{name}: {text.strip()[:120]!r}", flush=True)
    args.out.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
