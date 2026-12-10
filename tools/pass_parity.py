"""Step-0 parity across the per-pass arms: same seed, same logits, to the bit.

A mechanism that changes the initial function is not measuring depth. This builds every
config from the same seed and compares the logits on one held-out window; the signal
parameters are zero (`embed`, `film`) or leave a zero `up` factor (`adapter`), so the
difference must be exactly zero. It also prints the parameter count each arm adds.

    python tools/pass_parity.py --configs configs/archive/passsig_p0.toml \
        configs/archive/passsig_p1.toml configs/archive/passsig_p2.toml \
        configs/archive/passsig_p3.toml
"""

from __future__ import annotations

import argparse
import json

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel


def main() -> None:
    """Compare each arm's step-0 logits and parameter count against the first config."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    reference = None
    reference_config = None
    rows = []
    for path in args.configs:
        config = load_config(path)
        #: A forward on a short window is enough: step 0 has no data-dependent state.
        tokens = TokenBin(config.data.heldout, config.data.dtype)
        x, _ = tokens.eval_batch(0, 1, min(args.tokens, config.model.seq_len))
        x = x.to(device)
        torch.manual_seed(config.train.seed)
        model = DormouseModel(config.model).to(device).eval()
        with torch.no_grad():
            logits = model(x)
        parameters = sum(value.numel() for value in model.parameters())
        signal = None if model.pass_signals is None else model.pass_signals.report()
        if reference is None:
            reference = logits
            reference_config = path
            difference = 0.0
            identical = True
        else:
            difference = float((logits - reference).abs().max())
            identical = bool(torch.equal(logits, reference))
        rows.append(
            {
                "config": path,
                "mode": config.model.loop_pass_signal,
                "parameters": parameters,
                "signal_parameters": 0
                if model.pass_signals is None
                else sum(value.numel() for value in model.pass_signals.parameters()),
                "max_abs_logit_difference": difference,
                "bit_identical": identical,
                "signal": signal,
            }
        )
    payload = {"reference": reference_config, "device": str(device), "rows": rows}
    print(json.dumps(payload, indent=1))
    if not all(row["bit_identical"] for row in rows):
        raise SystemExit("step-0 parity failed")


if __name__ == "__main__":
    main()
