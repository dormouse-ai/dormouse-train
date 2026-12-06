"""Decode 32 tokens twice and require the same answer from both weight reads.

The shipped read dequantises a weight into fp32 and hands it to cuBLAS; the packed read
unpacks 2-bit codes inside its own kernel. They accumulate in different orders, so the
logits differ by reassociation; the greedy tokens must not move at all.

What "reassociation" is worth here is measured, not assumed: the 8-pass residual loop
has gain near one, so a one-ulp change to a single weight matrix already moves the
logits by ~0.4. The gate is therefore `packed delta <= 4x the one-ulp delta` measured on
the same weights in the same run, plus 32/32 identical greedy tokens.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src ../app/.venv-cuda/bin/python \
        tools/decode_regress.py
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model import packed
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel

TOKENS = 32


def build(config_path: Path, ckpt: Path) -> DormouseModel:
    config = replace(load_config(config_path).model, loop_agree_stop=1.0)
    model = DormouseModel(config).to("cuda")
    model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False)["model"])
    model.eval()
    return model


@torch.no_grad()
def probe(model: DormouseModel, ids: torch.Tensor) -> float:
    """One ulp on one ternary factor: the logit move the stack makes from fp32 noise."""
    packed.set_packed(False)
    want = DecodeSession(model).prefill(ids)[0]
    other = copy.deepcopy(model)
    with torch.no_grad():
        for name, param in other.named_parameters():
            if name.endswith("mlp.gate.v"):
                param.mul_(1.0 + 2.0**-23)
    got = DecodeSession(other).prefill(ids)[0]
    return float((want - got).abs().max())


@torch.no_grad()
def decode(model: DormouseModel, ids: torch.Tensor) -> tuple[list[int], list[torch.Tensor]]:
    session = DecodeSession(model)
    session.prefill(ids)
    tokens: list[int] = []
    logits: list[torch.Tensor] = []
    for _ in range(TOKENS):
        out = session.step()
        token = int(session.token[0, 0])
        tokens.append(token)
        logits.append(out[0, 0].clone())
    return tokens, logits


def main() -> None:
    model = build(Path("configs/chat_v3.toml"), Path("runs/chat_v3/ckpt.pt"))
    gen = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(0, model.config.vocab, (1, 960), device="cuda", generator=gen)

    band = 4.0 * probe(model, ids)
    packed.set_packed(False)
    want_tokens, want_logits = decode(model, ids)
    packed.set_packed(True)
    got_tokens, got_logits = decode(model, ids)

    diff = max(float((a - b).abs().max()) for a, b in zip(got_logits, want_logits, strict=True))
    same = got_tokens == want_tokens
    print(f"tokens match {same}  logit max|diff| {diff:.2e}  fp32 band {band:.2e}")
    print(f"packed tail {got_tokens[-6:]}")
    print(f"dense  tail {want_tokens[-6:]}")
    if not same:
        pairs = zip(got_tokens, want_tokens, strict=True)
        first = next(i for i, (a, b) in enumerate(pairs) if a != b)
        raise SystemExit(
            f"packed decode diverged at token {first}: {got_tokens[first]} != {want_tokens[first]}"
        )
    if diff > band:
        raise SystemExit(f"logits differ by {diff:.2e}, above the {band:.2e} fp32 band")


if __name__ == "__main__":
    main()
