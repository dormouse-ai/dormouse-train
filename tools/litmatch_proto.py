"""Literature-matched protocol arms for StepJEPA and the tape (research/LITMATCH.md).

JEPA arm (`jepa`): StepJEPA paper (arXiv:2611.40377v3) settings that the faithful
proto in research/JEPA-FAITHFUL.md simplified, taken from Table 16 (124M refined
depth-extrapolation / iGSM row) and Appendix A:
  * full-width latents z in R^{K x d} (d_z = backbone d = 384, not 64) with
    W_in, W_out in R^{d x d};
  * SIGReg sketch D_u = 256 directions (proto used 128);
  * gold-mixed readout alpha_g = 0.5 (readout CE on gold chains with weight
    alpha_g and on predicted chains with weight 1-alpha_g; proto alpha_g = 0);
  * weight decay 0.01 (proto 0.0) and steps x4 (8000 vs 2000) as the grokking /
    epochs proxy. Everything else (data, depths 1..3 train, M=2, S_ro=2,
    lambda_J ramp over 50%, w_cot=1, lr 1e-3 cosine) is identical to the
    faithful run so the comparison isolates the protocol changes.

Tape arm (`tape`): Graves et al. 2014 NTM (arXiv:1410.5401) location addressing
(SS3.3.1-3.3.2, eqs. 5-9) on the shared content tape of
tools/tape_reverse_proto.py: per query position the read weighting is built
sequentially as content softmax with learned strength beta_t, interpolated
with the previous position's weighting by a learned gate g_t, convolved with a
learned shift distribution over {-1,0,+1}, then sharpened by a learned
gamma_t >= 1. Writes stay sequential (position s -> cell s, the learned NTM
write behaviour). Training is the tape_visible T2 recipe (3L/768, train
lengths 4-16, 5000 steps) so reverse-at-32 is pure length extrapolation.

Run:
  .venv/bin/python tools/litmatch_proto.py jepa --seed 1 --steps 8000
  .venv/bin/python tools/litmatch_proto.py tape --task reverse --steps 5000
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path("/home/sehaxe/dormouse2/train")
for extra in (ROOT / "src", ROOT / "core/src", ROOT / "dormouse-kernels/src", ROOT / "tools"):
    import sys

    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import depth_reason  # noqa: E402
import step_jepa2_action_test as sj  # noqa: E402
import tape_reverse_proto as trp  # noqa: E402
from dormouse_core.counters import Counters  # noqa: E402

from dormouse_train.model import loops  # noqa: E402
from dormouse_train.model.step_jepa2 import FaithfulStepJEPA, sigreg_loss  # noqa: E402
from dormouse_train.model.tape import TapeState  # noqa: E402
from dormouse_train.optim.muon import build_optimizer  # noqa: E402
from dormouse_train.train.schedule import lr_at  # noqa: E402
from dormouse_train.train.step import train_step  # noqa: E402

# ---------------------------------------------------------------------- JEPA


def train_b_step_lit(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    lam_j: float,
    alpha_g: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """step_jepa2_action_test.train_b_step + alpha_g gold-mixed readout CE."""
    dev = batch["prompt"].device
    prompt = batch["prompt"]
    steps = batch["steps"]
    actions = batch["actions"]
    dep = batch["depth"].to(dev)
    b, tmax, _act = actions.shape
    valid_step = torch.arange(tmax + 1, device=dev).unsqueeze(0) <= dep.unsqueeze(1)
    valid_trans = torch.arange(tmax, device=dev).unsqueeze(0) < dep.unsqueeze(1)
    token_valid = steps != PAD_V

    gold_z = model.encode_steps(steps.to(dev), token_valid.to(dev))
    delta = torch.randint(0, model.jitter_max + 1, (b,), device=dev)
    pred1, _ = model.predict_from_chain(prompt.to(dev), gold_z, actions.to(dev), delta)
    source2 = torch.cat([gold_z[:, :1], pred1], dim=1)
    pred2, halt2 = model.predict_from_chain(prompt.to(dev), source2, actions.to(dev), delta)

    tgt = gold_z.detach()[:, 1:]
    denom = valid_trans.sum().clamp(min=1)
    jepa_tf = (((pred1 - tgt) ** 2).mean(dim=(-1, -2)) * valid_trans).sum() / denom
    jepa_final = (((pred2 - tgt) ** 2).mean(dim=(-1, -2)) * valid_trans).sum() / denom

    gold_slots = gold_z[valid_step].reshape(-1, model.latent_dim)
    pred_slots = pred2[valid_trans].reshape(-1, model.latent_dim)
    sig_gold = sigreg_loss(gold_slots, model.sigreg_directions)
    sig_pred = sigreg_loss(pred_slots, model.sigreg_directions)
    sigreg = 0.5 * (sig_gold + sig_pred)

    logits_rec = model.decode_steps(gold_z, steps.to(dev))
    rec_ce = F.cross_entropy(
        logits_rec.reshape(-1, sj.VOCAB).float(),
        steps.to(dev).reshape(-1),
        reduction="none",
    ).view(steps.shape)
    rec_mask = valid_step.unsqueeze(-1) & token_valid.to(dev)
    rec = rec_ce[rec_mask].mean()
    logits_pdec_all = model.decode_steps(pred2, steps[:, 1:].to(dev))
    pdec_ce = F.cross_entropy(
        logits_pdec_all.reshape(-1, sj.VOCAB).float(),
        steps[:, 1:].to(dev).reshape(-1),
        reduction="none",
    ).view(steps[:, 1:].shape)
    pdec_mask = valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD_V).to(dev)
    pdec = pdec_ce[pdec_mask].mean()

    done_tgt = (torch.arange(1, tmax + 1, device=dev).unsqueeze(0) == dep.unsqueeze(1)).float()
    done = F.binary_cross_entropy_with_logits(halt2.float(), done_tgt, reduction="none")
    done_loss = (done * valid_trans).sum() / valid_trans.sum().clamp(min=1)

    ans_tgt = torch.tensor([sj.val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
    ans_logits = model.readout_logits(prompt.to(dev), pred2, sj.ANS)
    ans_pred_ce = F.cross_entropy(ans_logits.float(), ans_tgt)
    gold_logits = model.readout_logits(prompt.to(dev), gold_z[:, 1:], sj.ANS)
    ans_gold_ce = F.cross_entropy(gold_logits.float(), ans_tgt)
    ans_loss = (1.0 - alpha_g) * ans_pred_ce + alpha_g * ans_gold_ce

    cot_ce = model.trace_step_ce(prompt.to(dev), steps[:, 1:].to(dev))
    cot_mask = valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD_V).to(dev)
    cot = cot_ce[cot_mask].mean()
    total = float(lam_j) * jepa_final + sigreg + rec + pdec + done_loss + ans_loss + cot
    parts = {
        "jepa_tf": float(jepa_tf.detach()),
        "jepa_final": float(jepa_final.detach()),
        "sigreg_gold": float(sig_gold.detach()),
        "sigreg_pred": float(sig_pred.detach()),
        "rec": float(rec.detach()),
        "pdec": float(pdec.detach()),
        "done": float(done_loss.detach()),
        "ans_pred": float(ans_pred_ce.detach()),
        "ans_gold": float(ans_gold_ce.detach()),
        "ans_mix": float(ans_loss.detach()),
        "cot": float(cot.detach()),
        "total": float(total.detach()),
    }
    return total, parts


PAD_V = sj.PAD


@torch.no_grad()
def _depth_acc(model: FaithfulStepJEPA, depth: int, n: int, dev: torch.device) -> float:
    rng = random.Random(777_000 + depth)
    batch = sj.gen_batch(rng, n, depth)
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
    acc = sj.eval_b(model, batch)["acc"]
    model.train()
    return acc


def run_jepa(args) -> dict:
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    backbone = sj.make_backbone(args.seed)
    model = FaithfulStepJEPA(backbone, latent_dim=backbone.config.d_model, sigreg_dirs=256).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.1
    )
    agg: dict[str, float] = {}
    count = 0
    probes = []
    started = time.time()
    for step in range(args.steps):
        batch = sj.gen_batch(sj.batch_rng(args.seed, step), args.batch, None)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        lam_j = min(1.0, step / max(1, int(0.5 * args.steps))) if args.steps > 1 else 1.0
        loss, parts = train_b_step_lit(model, batch, lam_j, alpha_g=args.alpha_g)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= args.steps - 50:
            for kk, vv in parts.items():
                agg[kk] = agg.get(kk, 0.0) + vv
            count += 1
        if (step + 1) % 1000 == 0 or step == args.steps - 1:
            d6 = _depth_acc(model, 6, 250, dev)
            d3 = _depth_acc(model, 3, 250, dev)
            probes.append({"step": step + 1, "d6_n250": d6, "d3_n250": d3})
            print(
                f"  JEPA-lit seed={args.seed} step {step} total {parts['total']:.3f} "
                f"jepa {parts['jepa_final']:.3f} ans_pred {parts['ans_pred']:.3f} "
                f"ans_gold {parts['ans_gold']:.3f} probe d3={d3:.3f} d6={d6:.3f} "
                f"elapsed {time.time() - started:.0f}s",
                flush=True,
            )
    if count:
        agg = {kk: vv / count for kk, vv in agg.items()}
    ev = sj.eval_b_depths(model, args.eval_n, dev)
    out = {
        "arm": "B-lit",
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "wd": args.wd,
        "alpha_g": args.alpha_g,
        "latent_dim": model.latent_dim,
        "sigreg_dirs": int(model.sigreg_directions.shape[0]),
        "params_backbone": sum(p.numel() for p in model.backbone.parameters()),
        "params_total": sum(p.numel() for p in model.parameters()),
        "accuracy": ev["acc"],
        "detail": ev["detail"],
        "shuffle": ev["shuffle"],
        "final50_losses": agg,
        "probes": probes,
        "seconds": round(time.time() - started, 1),
        "device": str(dev),
    }
    print("RESULT_JSON " + json.dumps(out), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    return out


# ---------------------------------------------------------------------- tape


class NTMLocationTape(trp.ContentTape):
    """Shared tape with NTM location addressing on the read side (eqs. 5-9).

    Per query position t (sequentially, the head state w_{t-1} is carried):
      w^c  = softmax(beta_t * cos(key(h_t), cells))          causal-masked
      w^g  = g_t w^c + (1-g_t) w_{t-1}                       interpolation gate
      w~   = sum_k s_t(k) roll(w^g, k), k in {-1,0,+1}       shift convolution
      w_t  = w~^{gamma_t} / sum, re-masked to readable cells sharpening
    beta/gamma/gamma heads are zero-init weights with biases so training
    starts near the content tape (beta ~ 12.8, g = 0.5, gamma ~ 1.13).
    """

    def __init__(self, cells: int, width: int) -> None:
        super().__init__(cells, width)
        self.beta_head = nn.Linear(width, 1)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.constant_(self.beta_head.bias, 2.0)
        self.gate_head = nn.Linear(width, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)
        self.shift_head = nn.Linear(width, 3, bias=False)
        self.gamma_head = nn.Linear(width, 1)
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.constant_(self.gamma_head.bias, -2.0)
        self.zero_read = False

    def read_ntm(self, cells: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        _b, seq, _w = h.shape
        q = F.normalize(self.key(h), dim=-1)
        k = F.normalize(cells.float(), dim=-1)
        cos = torch.einsum("bsd,bcd->bsc", q.float(), k)  # [B,S,C]
        beta = F.softplus(self.beta_head(h).squeeze(-1)) * 6.0  # [B,S]
        gate = torch.sigmoid(self.gate_head(h).squeeze(-1))  # [B,S]
        shift = torch.softmax(self.shift_head(h), dim=-1)  # [B,S,3]
        gamma = 1.0 + F.softplus(self.gamma_head(h).squeeze(-1))  # [B,S]
        cell_pos = torch.arange(cells.shape[1], device=h.device)[None, :]
        readable = (cell_pos <= torch.arange(seq, device=h.device)[:, None]) & (
            cell_pos < seq
        )  # [S,C]
        w_prev = torch.zeros(h.shape[0], cells.shape[1], device=h.device, dtype=torch.float32)
        w_prev[:, 0] = 1.0
        reads = []
        for t in range(seq):
            scores = cos[:, t] * beta[:, t, None]
            scores = scores.masked_fill(~readable[t].unsqueeze(0), -1e9)
            wc = torch.softmax(scores, dim=-1)
            gt = gate[:, t, None]
            wg = gt * wc + (1.0 - gt) * w_prev
            st = shift[:, t]  # [B,3] for -1,0,+1
            wsh = (
                st[:, 0:1] * torch.roll(wg, shifts=1, dims=-1)
                + st[:, 1:2] * wg
                + st[:, 2:3] * torch.roll(wg, shifts=-1, dims=-1)
            )
            w = wsh.clamp_min(1e-12).pow(gamma[:, t, None])
            w = w * readable[t].unsqueeze(0).float()
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            reads.append(torch.einsum("bc,bcd->bd", w.to(cells.dtype), cells))
            w_prev = w
        return torch.stack(reads, dim=1)


def apply_ntm_tape(model, h, counters, pass_index=0):
    tape = model.tape
    if tape is None or not isinstance(tape, NTMLocationTape):
        return h
    cells = tape.write_sequential(h)
    read = torch.zeros_like(h) if tape.zero_read else tape.read_ntm(cells, h)
    read = tape.visible(h, read, mode="unit", alpha=1.0)
    model.tape_state = TapeState(
        cells=cells,
        head=torch.zeros(cells.shape[0], cells.shape[1], device=h.device, dtype=h.dtype),
    )
    if counters is not None:
        counters.count("tape_write", int(h.shape[1]))
        counters.count("tape_read", int(h.shape[1]))
    return h + read.to(h.dtype)


def run_tape(args) -> dict:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, config = depth_reason.build_model(2, args.cells, args.seed, True, 0.0, "unit", 0.0)
    model.tape = NTMLocationTape(args.cells, model.config.d_model)
    model = model.to(device)
    loops.apply_tape = apply_ntm_tape  # proto-process only; src untouched
    print(
        f"device={device} cells={args.cells} lr={config.train.lr} "
        f"train_lengths={depth_reason.TRAIN_LOW}-{depth_reason.TRAIN_HIGH}",
        flush=True,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optimizer = build_optimizer(model, config, total_steps=args.steps)
    rng = random.Random(args.seed * 1000 + depth_reason.TASKS.index(args.task))
    started = time.time()
    for step in range(args.steps):
        rate = lr_at(
            step,
            args.steps,
            config.train.lr,
            schedule="wsd",
            warmup=0.03,
            stable=0.8,
            min_ratio=0.05,
        )
        for group in optimizer.param_groups:
            group["lr"] = rate
        x, y, mask = depth_reason.train_batch(args.task, args.batch, rng)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        result = train_step(model, optimizer, x, y, clip=1.0, mask=mask, param_clip=None)
        if step % 250 == 0 or step == args.steps - 1:
            print(
                f"tape-lit {args.task} step {step} loss {result.loss:.4f} "
                f"elapsed {time.time() - started:.0f}s",
                flush=True,
            )
    train_seconds = round(time.time() - started, 1)
    eval_lengths = tuple(int(v) for v in args.eval_lengths.split(","))
    metrics = {
        "arm": "ntm-location",
        "task": args.task,
        "cells": args.cells,
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "lr": config.train.lr,
        "train_seconds": train_seconds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_lengths": [depth_reason.TRAIN_LOW, depth_reason.TRAIN_HIGH],
        "exact": trp.evaluate(
            model, args.task, args.seed, args.eval_n, args.eval_batch, eval_lengths
        ),
        "teacher_forced": trp.teacher_forced(
            model, args.task, args.seed, args.eval_n, 16, eval_lengths
        ),
        "counters": trp.counter_table(model, args.task, args.seed, eval_lengths),
    }
    model.tape.zero_read = True
    metrics["ablation_zero_read_exact"] = trp.evaluate(
        model, args.task, args.seed, args.eval_n, args.eval_batch, eval_lengths
    )
    metrics["ablation_zero_read_tf"] = trp.teacher_forced(
        model, args.task, args.seed, args.eval_n, 16, eval_lengths
    )
    model.tape.zero_read = False
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"out": str(out), "exact": metrics["exact"]}), flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pj = sub.add_parser("jepa")
    pj.add_argument("--seed", type=int, default=1)
    pj.add_argument("--steps", type=int, default=8000)
    pj.add_argument("--batch", type=int, default=64)
    pj.add_argument("--lr", type=float, default=1e-3)
    pj.add_argument("--wd", type=float, default=0.01)
    pj.add_argument("--alpha-g", type=float, default=0.5)
    pj.add_argument("--eval-n", type=int, default=500)
    pj.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pj.add_argument("--out", default=str(ROOT / "research/litmatch_jepa_results.json"))
    pt = sub.add_parser("tape")
    pt.add_argument("--task", default="reverse", choices=("reverse", "copy"))
    pt.add_argument("--steps", type=int, default=5000)
    pt.add_argument("--batch", type=int, default=8)
    pt.add_argument("--seed", type=int, default=7)
    pt.add_argument("--cells", type=int, default=160)
    pt.add_argument("--threads", type=int, default=4)
    pt.add_argument("--cpu", action="store_true")
    pt.add_argument("--eval-n", type=int, default=200)
    pt.add_argument("--eval-batch", type=int, default=4)
    pt.add_argument("--eval-lengths", default="16,32,64")
    pt.add_argument("--out", default=str(ROOT / "runs/litmatch_tape/ntm_reverse"))
    args = ap.parse_args()
    # counters import used by counter_table path in tape_reverse_proto; keep deps warm
    _ = Counters
    if args.cmd == "jepa":
        run_jepa(args)
    else:
        run_tape(args)


if __name__ == "__main__":
    main()
