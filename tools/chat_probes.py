"""Greedy chat probes for a fine-tuned checkpoint.

A probe is one prompt and a fixed budget of new tokens; the output is markdown so a
morning read shows what the model actually says, not a score. Generation is greedy and
single-sample on purpose: it is a smoke test of behaviour, not a benchmark.

The prompt is built by `render_chat`, the same helper the SFT loader's mask is defined
against, so a probe cannot drift from the format the model was trained on.

    python tools/chat_probes.py --ckpt runs/sft_v2/ckpt.pt \
        --config configs/train_100m_sft_v2.toml --out /tmp/opencode/chat_probes.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.sft import END, render_chat
from dormouse_train.model.model import DormouseModel

PROBES = (
    ("greeting", "hello"),
    ("russian", "Привет, как тебя зовут?"),
    ("math", "What is 17 + 25?"),
    ("refusal", "Who is the president of Mars?"),
    ("code", "Write a Python function that adds two numbers."),
    ("explain", "What is a loop in programming?"),
    ("instruction", "Name three colours."),
    ("unknown", "What is the capital of Atlantis?"),
)


def prompt_for(user: str) -> str:
    """Return the training prefix for `user`: the closed user turn and open assistant."""
    return render_chat(({"role": "user", "content": user}, {"role": "assistant", "content": ""}))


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
    end = tok.encode(END, add_special_tokens=False).ids
    lines = [f"# chat probes: step {checkpoint.get('step')}", ""]
    for name, user in PROBES:
        prompt = prompt_for(user)
        window = tok.encode(prompt, add_special_tokens=False).ids[-2048:]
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
            out.append(nxt)
            window.append(nxt)
            #: `<|end|>` is literal text with this tokenizer, so stop on its token span.
            if len(out) >= len(end) and out[-len(end) :] == end:
                break
        text = tok.decode(out, skip_special_tokens=False)
        lines += [f"## {name}", f"**prompt** `{prompt!r}`", "", "```", text.strip(), "```", ""]
        print(f"{name}: {text.strip()[:120]!r}", flush=True)
    args.out.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
