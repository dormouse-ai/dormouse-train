"""Build the loop arm's init: the flat init plus one zeroed, open write gate.

`LoopGates` exists only on a model with more than one pass, so `cont_v1_init.pt` has
no `loop_gates.*` and `warm_start` would refuse the key as absent on the loop arm.
The weights are zero (a neutral gate) and `exposure` is 2.2, so pass 2 writes at
sigmoid(2.2) = 0.90 from step 0 instead of starting closed.

    uv run --no-sync python tools/make_loop_init.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dormouse_train.config import ModelConfig  # noqa: E402
from dormouse_train.model import DormouseModel  # noqa: E402
from dormouse_train.train.checkpoint import warm_start  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/cont_v1_init.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/cont_v1_init_loop.pt")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--exposure", type=float, default=2.2)
    args = parser.parse_args()
    if args.passes < 2:
        raise SystemExit("passes must be >= 2: one pass builds no gate")

    state = torch.load(args.source, map_location="cpu", weights_only=True)
    tensors = state["model"]
    d_model = int(state["config"]["model"]["d_model"])
    for index in range(args.passes - 1):
        tensors[f"loop_gates.gates.{index}.weight"] = torch.zeros(1, d_model)
        tensors[f"loop_gates.gates.{index}.bias"] = torch.zeros(1)
    tensors["loop_gates.exposure"] = torch.tensor(float(args.exposure))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)

    #: Prove the file loads into the shape the loop arm builds. `warm_start` tolerates
    #: only an absent `head.*`/`keystore.*`, so a wrong key or shape is refused here.
    fields = dict(state["config"]["model"])
    fields["loop_passes"] = args.passes
    fields["loop_bias_start"] = args.exposure
    fields["loop_bias_end"] = args.exposure
    model = DormouseModel(ModelConfig(**fields))
    warm_start(model, tensors)
    print(
        f"wrote {args.out} ({len(tensors)} model tensors, {args.passes - 1} gate(s), "
        f"exposure {args.exposure}); warm_start accepted {model.loop_passes} pass(es)"
    )


if __name__ == "__main__":
    main()
