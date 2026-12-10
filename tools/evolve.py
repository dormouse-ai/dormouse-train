"""Self-evolution round: sample, verify, keep the passes, fine-tune on them.

The loop is the one that costs no teacher: the model answers prompts it has seen, an
exact-match checker decides which answers are right, and the surviving traces become the
next round's training data. It only works on tasks with a verifier, which is why the
default is arithmetic: the gold number is in the dataset, not in a judge.

    python tools/evolve.py --ckpt runs/sft_v3/ckpt.pt --config configs/train_100m_sft_v3.toml \
        --prompts data/bench/gsm8k_train.json --rounds 3 --samples 4 --out runs/evolve
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import gsm8k_answer, last_number

TEMPLATE = "<|user|>{question}<|end|><|assistant|>"


def sample(model, tok, prompt: str, tokens: int, temperature: float, device: str) -> str:
    """Multinomial decode; greedy decoding cannot explore, so the sampler is required."""
    window = tok.encode(prompt).ids[-2048:]
    eos = tok.token_to_id("<|end|>")
    if eos is None:
        raise SystemExit("tokenizer has no <|end|>")
    out: list[int] = []
    for _ in range(tokens):
        pad = (-len(window)) % 64
        batch = torch.tensor([window + [0] * pad], device=device)
        with torch.no_grad():
            logits = model(batch)
        if not torch.is_tensor(logits):
            logits = logits[0]
        row = logits[0, len(window) - 1].float() / temperature
        probs = torch.softmax(row, -1)
        nxt = int(torch.multinomial(probs, 1))
        if nxt == eos:
            break
        out.append(nxt)
        window.append(nxt)
    return tok.decode(out)


def write_bins(rows: list[dict], tok, out: Path, heldout: int) -> dict:
    """Write the accepted traces as the same uint16 bins the trainer already reads."""
    texts = [
        TEMPLATE.format(question=row["question"]) + row["completion"] + "<|end|>" for row in rows
    ]
    ids = [np.asarray(tok.encode(text).ids, dtype=np.uint16) for text in texts]
    sizes = [len(text.encode("utf-8")) for text in texts]
    split = max(0, len(ids) - heldout)
    train_ids = np.concatenate(ids[:split]) if split else np.zeros(0, dtype=np.uint16)
    hold_ids = np.concatenate(ids[split:]) if split < len(ids) else np.zeros(0, dtype=np.uint16)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.bin").write_bytes(train_ids.tobytes())
    (out / "heldout.bin").write_bytes(hold_ids.tobytes())
    bytes_per_token = sum(sizes) / max(1, len(train_ids) + len(hold_ids))
    for name, array in (("train", train_ids), ("heldout", hold_ids)):
        (out / f"{name}.bin.json").write_text(
            json.dumps(
                {
                    "tokens": int(array.size),
                    "documents": len(ids),
                    "bytes_per_token": round(bytes_per_token, 6),
                    "dtype": "uint16",
                }
            )
        )
    return {"tokens": int(train_ids.size), "heldout": int(hold_ids.size)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--prompts-per-round", type=int, default=400)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("runs/evolve"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = args.device
    prompts = json.loads(args.prompts.read_text())
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(config.data.tokenizer))
    report = []
    ckpt = args.ckpt

    for round_index in range(args.rounds):
        checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
        model = DormouseModel(config.model).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()

        batch = prompts[: args.prompts_per_round]
        accepted: list[dict] = []
        solved = 0
        for item in batch:
            gold = gsm8k_answer(item["answer"])
            if gold is None:
                continue
            prompt = f"Question: {item['question']}\nAnswer:"
            hit = False
            for _ in range(args.samples):
                text = sample(model, tok, prompt, args.tokens, args.temperature, device)
                if last_number(text) == gold:
                    accepted.append(
                        {
                            "question": item["question"],
                            "completion": text.split("<|end|>")[0].strip(),
                        }
                    )
                    hit = True
            solved += int(hit)
        pass_rate = solved / max(1, len(batch))
        print(f"round {round_index}: pass@{args.samples} {pass_rate:.3f}, kept {len(accepted)}")

        if not accepted:
            report.append({"round": round_index, "pass": pass_rate, "kept": 0})
            break

        data = args.out / f"round-{round_index}"
        counts = write_bins(accepted, tok, data, heldout=max(1, len(accepted) // 20))
        print(f"  wrote {counts['tokens']} tokens, {counts['heldout']} held out")

        next_config = args.out / f"round-{round_index}.toml"
        text = Path(args.config).read_text()
        previous = f"runs/evolve/round-{round_index - 1}/ckpt.pt" if round_index else str(args.ckpt)
        text = text.replace('out = "runs/', 'out = "runs/evolve/out-')
        text = text.replace("tokens = 100_015_722", f"tokens = {counts['tokens']}")
        text = text.replace(
            'train = "../wt/arch-csa-hca/data-sft-v2/train.bin"', f'train = "{data}/train.bin"'
        )
        text = text.replace(
            'heldout = "../wt/arch-csa-hca/data-sft-v2/heldout.bin"',
            f'heldout = "{data}/heldout.bin"',
        )
        text += f'\ninit_from = "{previous}"\n'
        next_config.write_text(text)
        subprocess.run(
            [sys.executable, "-m", "dormouse_train.cli", "train", "--config", str(next_config)],
            check=True,
        )
        #: The CLI writes `<out>/ckpt.pt`; the next round starts from it.
        written = sorted((args.out).glob("out-*/ckpt.pt"))
        if not written:
            raise SystemExit("no checkpoint after the round")
        ckpt = written[-1]
        report.append(
            {"round": round_index, "pass": pass_rate, "kept": len(accepted), "ckpt": str(ckpt)}
        )

    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
