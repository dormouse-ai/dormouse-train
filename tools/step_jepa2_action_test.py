"""Faithful StepJEPA vs plain LM on synthetic agent-like action chains.

Decisive matched protocol (see research/JEPA-FAITHFUL.md): train depth
1..3, test depths 2/3/6/8, same steps/batch/lr/seeds for both arms,
params matched within 5% (Arm B carries the StepJEPA projections on top
of the identical backbone).

Data: register-machine action chains in Z_32. A step is
``[CALL, op, arg, result, aux, EOS]`` with aux = (result + arg) mod 32;
the initial step is ``[INIT, v0, v0, v0, v0, EOS]`` and the prompt is
``[BOS, INIT, v0]``. Ops: ADD/SUB by 1..7, MUL by 3 or 5, XOR by 1..31
(all bijective mod 32, so the latent must carry the exact register value;
arguments vary per step and determine the next state). Answer: final
register value as one VAL token.

Arm A: the same DormouseModel backbone as a plain causal LM (token CE
on the full explicit chain, CoT-style). At eval the action spec tokens
are fed per step (the plan is given, as it is to Arm B's predictor) and
result/aux/EOS tokens are generated greedily; the answer token is the
greedy token after the ANS canvas token.

Arm B: FaithfulStepJEPA (model/step_jepa2.py). Loss (paper eq. 1, unit
weights, w_dec=1, w_cot=1 per the from-scratch iGSM setting in App. A.1):
lambda_J * JEPA-MSE (slot MSE vs stop-gradient gold on the final rollout
pass, lambda_J ramped over the first 50% of steps per App. A.2 warmup) +
SIGReg(gold, pred) + L_rec + L_pdec + L_done + L_ans + L_cot (step-token
trace CE), with S_ro=2 differentiable passes: pass 1 teacher-forced
(gold priors), pass 2 feeds pass-1 predictions back (Jacobi-style
self-rollout) and carries all final-rollout losses incl. readout.
Eval rolls out sequentially (§2.3) for as many steps as the supplied
action list has; the halting head is scored diagnostically (termination
here is the plan length, exogenous to the latent state).

Run:  .venv/bin/python tools/step_jepa2_action_test.py --steps 2000 --seeds 0,1
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.step_jepa2 import (
    ROLE_ANS,
    ROLE_LAT,
    ROLE_PROB,
    FaithfulStepJEPA,
    sigreg_loss,
)

# --------------------------------------------------------------- token layout
PAD, BOS, EOS, ANS, INIT, CALL = 0, 1, 2, 3, 4, 5
VAL0 = 6  # VAL(v) = 6 + v, v in 0..31
OP0 = VAL0 + 32  # ADD, SUB, MUL, XOR
VOCAB = OP0 + 4
STEP_LEN = 6
PROMPT_LEN = 3


def val_tok(v: int) -> int:
    return VAL0 + v


def apply_op(v: int, op: int, arg: int) -> int:
    if op == 0:
        return (v + arg) % 32
    if op == 1:
        return (v - arg) % 32
    if op == 2:
        return (v * arg) % 32
    return (v ^ arg) % 32


def sample_op(rng: random.Random) -> tuple[int, int]:
    op = rng.randrange(4)
    if op in (0, 1):
        arg = rng.randint(1, 7)
    elif op == 2:
        arg = rng.choice((3, 5))
    else:
        arg = rng.randint(1, 31)
    return op, arg


def gen_batch(
    rng: random.Random,
    batch: int,
    depth: int | None,
    depth_min: int = 1,
    depth_max: int = 3,
) -> dict[str, torch.Tensor]:
    """Chains with per-row depth in depth_min..depth_max (default 1..3) or fixed ``depth``."""
    rows = []
    for _ in range(batch):
        d = depth if depth is not None else rng.randint(depth_min, depth_max)
        v = rng.randrange(32)
        v0 = v
        steps: list[list[int]] = [[INIT, val_tok(v0), val_tok(v0), val_tok(v0), val_tok(v0), EOS]]
        actions: list[list[int]] = []
        values = [v0]
        for _ in range(d):
            op, arg = sample_op(rng)
            v = apply_op(v, op, arg)
            values.append(v)
            actions.append([CALL, OP0 + op, val_tok(arg)])
            steps.append([CALL, OP0 + op, val_tok(arg), val_tok(v), val_tok((v + arg) % 32), EOS])
        rows.append((d, v0, steps, actions, values))
    dmax = max(r[0] for r in rows)
    prompt = torch.zeros(batch, PROMPT_LEN, dtype=torch.long)
    steps_t = torch.full((batch, dmax + 1, STEP_LEN), PAD, dtype=torch.long)
    actions_t = torch.full((batch, dmax, 3), PAD, dtype=torch.long)
    values_t = torch.zeros(batch, dmax + 1, dtype=torch.long)
    dep = torch.zeros(batch, dtype=torch.long)
    for i, (d, v0, steps, actions, values) in enumerate(rows):
        prompt[i] = torch.tensor([BOS, INIT, val_tok(v0)])
        steps_t[i, : d + 1] = torch.tensor(steps)
        actions_t[i, :d] = torch.tensor(actions)
        values_t[i, : d + 1] = torch.tensor(values)
        dep[i] = d
    return {
        "prompt": prompt,
        "steps": steps_t,
        "actions": actions_t,
        "values": values_t,
        "depth": dep,
        "dmax": dmax,
        "answer": values_t[torch.arange(batch), dep],
    }


def make_backbone(seed: int) -> DormouseModel:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        layers=3,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=1024,
        vocab=VOCAB,
        seq_len=96,
        weight_qat="off",
        attn_pattern=("gqa", "gqa", "gqa"),
        loop_passes=1,
        rope=True,
    )
    return DormouseModel(cfg)


def batch_rng(seed: int, step: int) -> random.Random:
    return random.Random(seed * 1_000_003 + step)


# --------------------------------------------------------------------- Arm A
class PlainLM:
    """Namespace for Arm A helpers (same backbone, token CE only)."""

    @staticmethod
    def sequence(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Full explicit chain ids + valid-target mask for next-token CE."""
        b = batch["prompt"].shape[0]
        dmax = int(batch["depth"].max())
        length = PROMPT_LEN + dmax * STEP_LEN + 3
        ids = torch.full((b, length), PAD, dtype=torch.long)
        for i in range(b):
            d = int(batch["depth"][i])
            toks = batch["prompt"][i].tolist()
            for t in range(d):
                toks += batch["steps"][i, t + 1].tolist()
            toks += [ANS, val_tok(int(batch["answer"][i])), EOS]
            ids[i, : len(toks)] = torch.tensor(toks)
        # target at position j is ids[j+1]; valid where ids[j+1] != PAD
        return ids, ids[:, 1:] != PAD

    @staticmethod
    def train_loss(model: DormouseModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        ids, valid = PlainLM.sequence(batch)
        logits = model(ids.to(next(model.parameters()).device))
        tgt = ids[:, 1:].to(logits.device)
        return (
            F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                tgt.reshape(-1),
                reduction="none",
            )
            .view(tgt.shape)[valid.to(tgt.device)]
            .mean()
        )

    @torch.no_grad()
    def eval_answer(model: DormouseModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Greedy explicit generation; action specs fed per step, rest free."""
        dev = next(model.parameters()).device
        model.eval()
        b = batch["prompt"].shape[0]
        dmax = int(batch["depth"].max())
        ids = batch["prompt"].clone().to(dev)

        def gen_one() -> torch.Tensor:
            logits = model(ids)
            return logits[:, -1].argmax(dim=-1, keepdim=True)

        for t in range(dmax):
            ids = torch.cat([ids, batch["actions"][:, t].to(dev)], dim=1)
            for _ in range(3):  # result, aux, EOS(step end)
                ids = torch.cat([ids, gen_one()], dim=1)
        ids = torch.cat([ids, torch.full((b, 1), ANS, dtype=torch.long, device=dev)], dim=1)
        pred = gen_one().squeeze(1)
        return pred


# --------------------------------------------------------------------- Arm B
def train_b_step(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    lam_j: float,
    w_cot: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = batch["prompt"].device
    prompt = batch["prompt"]
    steps = batch["steps"]
    actions = batch["actions"]
    dep = batch["depth"].to(dev)
    b, tmax, _act = actions.shape
    valid_step = torch.arange(tmax + 1, device=dev).unsqueeze(0) <= dep.unsqueeze(1)  # [B,T+1]
    valid_trans = torch.arange(tmax, device=dev).unsqueeze(0) < dep.unsqueeze(1)  # [B,T]
    token_valid = steps != PAD

    gold_z = model.encode_steps(steps.to(dev), token_valid.to(dev))  # [B,T+1,K,dz]
    delta = torch.randint(0, model.jitter_max + 1, (b,), device=dev)
    # S_ro pass 1: teacher-forced (gold priors). Pass 2: feed pass-1 preds back.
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
        logits_rec.reshape(-1, VOCAB).float(),
        steps.to(dev).reshape(-1),
        reduction="none",
    ).view(steps.shape)
    rec_mask = valid_step.unsqueeze(-1) & token_valid.to(dev)
    rec = rec_ce[rec_mask].mean()
    logits_pdec_all = model.decode_steps(pred2, steps[:, 1:].to(dev))
    pdec_ce = F.cross_entropy(
        logits_pdec_all.reshape(-1, VOCAB).float(),
        steps[:, 1:].to(dev).reshape(-1),
        reduction="none",
    ).view(steps[:, 1:].shape)
    pdec_mask = valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)
    pdec = pdec_ce[pdec_mask].mean()

    done_tgt = (torch.arange(1, tmax + 1, device=dev).unsqueeze(0) == dep.unsqueeze(1)).float()
    done = F.binary_cross_entropy_with_logits(halt2.float(), done_tgt, reduction="none")
    done_loss = (done * valid_trans).sum() / valid_trans.sum().clamp(min=1)

    ans_logits = model.readout_logits(prompt.to(dev), pred2, ANS)
    ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
    ans_loss = F.cross_entropy(ans_logits.float(), ans_tgt)

    cot_ce = model.trace_step_ce(prompt.to(dev), steps[:, 1:].to(dev))
    cot_mask = valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)
    cot = cot_ce[cot_mask].mean()
    # Paper App. A.1: JEPA/step losses on the final rollout pass only (the
    # teacher-forced pass receives gradient through the final pass's priors).
    total = (
        float(lam_j) * jepa_final + sigreg + rec + pdec + done_loss + ans_loss + float(w_cot) * cot
    )
    parts = {
        "jepa_tf": float(jepa_tf.detach()),
        "jepa_final": float(jepa_final.detach()),
        "sigreg_gold": float(sig_gold.detach()),
        "sigreg_pred": float(sig_pred.detach()),
        "rec": float(rec.detach()),
        "pdec": float(pdec.detach()),
        "done": float(done_loss.detach()),
        "ans": float(ans_loss.detach()),
        "cot": float(cot.detach()),
        "total": float(total.detach()),
    }
    return total, parts


@torch.no_grad()
def eval_b(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    *,
    shuffle_chain: bool = False,
    shuffle_z0: bool = False,
) -> dict:
    model.eval()
    dev = batch["prompt"].device
    prompt = batch["prompt"].to(dev)
    steps = batch["steps"].to(dev)
    actions = batch["actions"].to(dev)
    gold_z = model.encode_steps(steps, steps != PAD)
    z0 = gold_z[:, 0]
    if shuffle_z0 and z0.shape[0] > 1:
        z0 = torch.roll(z0, shifts=1, dims=0)
    pred, halt = model.rollout_sequential(prompt, actions, z0)
    chain = pred
    if shuffle_chain and chain.shape[0] > 1:
        chain = torch.roll(chain, shifts=1, dims=0)
    logits = model.readout_logits(prompt, chain, ANS)
    ans_pred = logits.argmax(dim=-1)
    ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
    acc = float((ans_pred == ans_tgt).float().mean())
    # gold-chain readout (diagnostic ceiling)
    gold_logits = model.readout_logits(prompt, gold_z[:, 1:], ANS)
    gold_acc = float((gold_logits.argmax(dim=-1) == ans_tgt).float().mean())
    # latent stats
    gz = gold_z.reshape(-1, model.latent_dim)
    pz = pred.reshape(-1, model.latent_dim)

    def cosdist(z: torch.Tensor) -> float:
        a, bb = z[:, :-1].float(), z[:, 1:].float()
        if a.shape[0] == 0:
            return 0.0
        cos = F.cosine_similarity(a.reshape(a.shape[0], -1), bb.reshape(bb.shape[0], -1), dim=-1)
        return float((1 - cos).mean())

    tsteps = torch.arange(1, pred.shape[1] + 1, device=dev).unsqueeze(0)
    done_tgt = (tsteps == batch["depth"].unsqueeze(1).to(dev)).float()
    halt_acc = float(((halt > 0).float() == done_tgt).float().mean())
    return {
        "acc": acc,
        "gold_readout_acc": gold_acc,
        "gold_std": float(gz.float().std(dim=0).mean()),
        "pred_std": float(pz.float().std(dim=0).mean()),
        "gold_cosdist": cosdist(gold_z),
        "pred_cosdist": cosdist(pred),
        "halt_acc": halt_acc,
    }


def run_arm_a(seed: int, steps: int, batch_n: int, lr: float, dev: torch.device, log_every: int):
    torch.manual_seed(seed)
    backbone = make_backbone(seed).to(dev)
    opt = torch.optim.AdamW(backbone.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    last = float("nan")
    for step in range(steps):
        batch = gen_batch(batch_rng(seed, step), batch_n, None)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        loss = PlainLM.train_loss(backbone, batch)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
        opt.step()
        sched.step()
        last = float(loss.detach())
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"  A seed={seed} step {step} loss {last:.4f}", flush=True)
    return backbone, last


def eval_a_depths(model: DormouseModel, eval_n: int, dev: torch.device) -> dict[int, float]:
    accs = {}
    for d in (2, 3, 6, 8):
        rng = random.Random(777_000 + d)
        correct = 0
        left = eval_n
        while left:
            bn = min(250, left)
            batch = gen_batch(rng, bn, d)
            pred = PlainLM.eval_answer(model, batch)
            tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
            correct += int((pred.cpu() == tgt.cpu()).sum())
            left -= bn
        accs[d] = correct / eval_n
        model.train()
    return accs


def run_arm_b(
    seed: int,
    steps: int,
    batch_n: int,
    lr: float,
    dev: torch.device,
    log_every: int,
    w_cot: float = 1.0,
    lam_ramp_frac: float = 0.5,
):
    torch.manual_seed(seed)
    backbone = make_backbone(seed)
    model = FaithfulStepJEPA(backbone).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    agg: dict[str, float] = {}
    count = 0
    for step in range(steps):
        batch = gen_batch(batch_rng(seed, step), batch_n, None)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        lam_j = min(1.0, step / max(1, int(lam_ramp_frac * steps))) if steps > 1 else 1.0
        loss, parts = train_b_step(model, batch, lam_j, w_cot)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= steps - 50:
            for k2, v2 in parts.items():
                agg[k2] = agg.get(k2, 0.0) + v2
            count += 1
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(
                f"  B seed={seed} step {step} "
                + " ".join(f"{k}={v:.3f}" for k, v in parts.items()),
                flush=True,
            )
    if count:
        agg = {k: v / count for k, v in agg.items()}
    return model, agg


def eval_b_depths(model: FaithfulStepJEPA, eval_n: int, dev: torch.device) -> dict:
    out: dict = {"acc": {}, "detail": {}}
    for d in (2, 3, 6, 8):
        rng = random.Random(777_000 + d)
        rows = []
        left = eval_n
        while left:
            bn = min(250, left)
            batch = gen_batch(rng, bn, d)
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rows.append(eval_b(model, batch))
            left -= bn
        keys = rows[0].keys()
        det = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        out["acc"][d] = det["acc"]
        out["detail"][d] = det
    # shuffle ablations at depths 3 and 6
    sh = {}
    for d in (3, 6):
        rng = random.Random(777_000 + d)
        batch = gen_batch(rng, min(250, eval_n), d)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        sh[str(d)] = {
            "chain_shuffle_acc": eval_b(model, batch, shuffle_chain=True)["acc"],
            "z0_shuffle_acc": eval_b(model, batch, shuffle_z0=True)["acc"],
        }
    out["shuffle"] = sh
    model.train()
    return out


# --------------------------------------------------------------------- Arm B2
# V2 iteration (research/JEPA-FAITHFUL.md): exactly the two charged fixes on
# top of faithful B -- (1) predictor precision: draft refinement M=2->4 and
# rollout curriculum S_ro=2->3 passes (1 teacher-forced + 2 feedback) with a
# scheduled-sampling ramp (feedback priors are predicted with probability
# p_t rising 0->1 over the first 50% of steps, gold otherwise); (2) chunked
# readout (model/step_jepa2.py readout_chunked_*): emitted <=4-token chunks,
# last-2-chunk window, positions restart per pass. R-old (whole-chain) and
# both chunked variants (full-chain / Markov-local blocks) are trained
# jointly on the same predictor so they compare within-model; chunked
# variants train on gold and predicted chains (like decoder L_rec/L_pdec),
# R-old only on predicted (faithful recipe). No other tuning.
B2_DRAFT_PASSES = 4
B2_FEEDBACK_PASSES = 2
B2_SCHED_RAMP_FRAC = 0.5


def _masked_jepa(pred: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    denom = valid.sum().clamp(min=1)
    return (((pred - tgt) ** 2).mean(dim=(-1, -2)) * valid).sum() / denom


def train_b2_step(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    lam_j: float,
    sched_p: float,
    w_cot: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = batch["prompt"].device
    prompt, steps, actions = batch["prompt"], batch["steps"], batch["actions"]
    dep = batch["depth"].to(dev)
    b, tmax, _act = actions.shape
    valid_step = torch.arange(tmax + 1, device=dev).unsqueeze(0) <= dep.unsqueeze(1)
    valid_trans = torch.arange(tmax, device=dev).unsqueeze(0) < dep.unsqueeze(1)
    token_valid = steps != PAD
    gold_z = model.encode_steps(steps.to(dev), token_valid.to(dev))
    delta = torch.randint(0, model.jitter_max + 1, (b,), device=dev)
    tgt = gold_z.detach()[:, 1:]
    # S_ro passes: pass 1 teacher-forced; feedback passes mix gold/predicted
    # priors per (batch, step) with scheduled-sampling probability sched_p.
    pred, _ = model.predict_from_chain(prompt.to(dev), gold_z, actions.to(dev), delta)
    jepa_tf = _masked_jepa(pred, tgt, valid_trans)
    jepa_mid = jepa_tf
    halt = None
    for fb in range(B2_FEEDBACK_PASSES):
        use_pred = (torch.rand(b, tmax, device=dev) < sched_p).unsqueeze(-1).unsqueeze(-1)
        mixed = torch.where(use_pred, pred, gold_z[:, 1:])
        source = torch.cat([gold_z[:, :1], mixed], dim=1)
        pred, halt = model.predict_from_chain(prompt.to(dev), source, actions.to(dev), delta)
        if fb == 0:
            jepa_mid = _masked_jepa(pred, tgt, valid_trans)
    assert halt is not None
    jepa_final = _masked_jepa(pred, tgt, valid_trans)
    gold_slots = gold_z[valid_step].reshape(-1, model.latent_dim)
    pred_slots = pred[valid_trans].reshape(-1, model.latent_dim)
    sig_gold = sigreg_loss(gold_slots, model.sigreg_directions)
    sig_pred = sigreg_loss(pred_slots, model.sigreg_directions)
    sigreg = 0.5 * (sig_gold + sig_pred)
    logits_rec = model.decode_steps(gold_z, steps.to(dev))
    rec_ce = F.cross_entropy(
        logits_rec.reshape(-1, VOCAB).float(), steps.to(dev).reshape(-1), reduction="none"
    ).view(steps.shape)
    rec = rec_ce[valid_step.unsqueeze(-1) & token_valid.to(dev)].mean()
    logits_pdec_all = model.decode_steps(pred, steps[:, 1:].to(dev))
    pdec_ce = F.cross_entropy(
        logits_pdec_all.reshape(-1, VOCAB).float(),
        steps[:, 1:].to(dev).reshape(-1),
        reduction="none",
    ).view(steps[:, 1:].shape)
    pdec = pdec_ce[valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)].mean()
    done_tgt = (torch.arange(1, tmax + 1, device=dev).unsqueeze(0) == dep.unsqueeze(1)).float()
    done_loss = (
        F.binary_cross_entropy_with_logits(halt.float(), done_tgt, reduction="none") * valid_trans
    ).sum() / valid_trans.sum().clamp(min=1)
    ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
    ans_logits = model.readout_logits(prompt.to(dev), pred, ANS)
    ans_loss = F.cross_entropy(ans_logits.float(), ans_tgt)
    emitted = (VAL0 + batch["values"][:, 1:]).to(dev)  # [B,T] v_1..v_T tokens

    def chunked_ce(chain: torch.Tensor, full_chain: bool) -> torch.Tensor:
        lg = model.readout_chunked_logits(
            prompt.to(dev), chain, emitted, ANS, full_chain=full_chain
        )
        ce = F.cross_entropy(
            lg.reshape(-1, VOCAB).float(), emitted.reshape(-1), reduction="none"
        ).view(emitted.shape)
        return ce[valid_trans].mean()

    ans_full_pred = chunked_ce(pred, True)
    ans_full_gold = chunked_ce(gold_z[:, 1:], True)
    ans_local_pred = chunked_ce(pred, False)
    ans_local_gold = chunked_ce(gold_z[:, 1:], False)
    cot = model.trace_step_ce(prompt.to(dev), steps[:, 1:].to(dev))[
        valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)
    ].mean()
    total = (
        float(lam_j) * jepa_final
        + sigreg
        + rec
        + pdec
        + done_loss
        + ans_loss
        + ans_full_pred
        + ans_full_gold
        + ans_local_pred
        + ans_local_gold
        + float(w_cot) * cot
    )
    parts = {
        "jepa_tf": float(jepa_tf.detach()),
        "jepa_mid": float(jepa_mid.detach()),
        "jepa_final": float(jepa_final.detach()),
        "sigreg_gold": float(sig_gold.detach()),
        "sigreg_pred": float(sig_pred.detach()),
        "rec": float(rec.detach()),
        "pdec": float(pdec.detach()),
        "done": float(done_loss.detach()),
        "ans": float(ans_loss.detach()),
        "ans_full_pred": float(ans_full_pred.detach()),
        "ans_full_gold": float(ans_full_gold.detach()),
        "ans_local_pred": float(ans_local_pred.detach()),
        "ans_local_gold": float(ans_local_gold.detach()),
        "cot": float(cot.detach()),
        "total": float(total.detach()),
    }
    return total, parts


@torch.no_grad()
def eval_b2(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    *,
    shuffle_chain: bool = False,
    shuffle_z0: bool = False,
) -> dict:
    model.eval()
    dev = batch["prompt"].device
    prompt, steps, actions = (
        batch["prompt"].to(dev),
        batch["steps"].to(dev),
        batch["actions"].to(dev),
    )
    gold_z = model.encode_steps(steps, steps != PAD)
    z0 = gold_z[:, 0]
    if shuffle_z0 and z0.shape[0] > 1:
        z0 = torch.roll(z0, shifts=1, dims=0)
    pred, halt = model.rollout_sequential(prompt, actions, z0)
    chain = torch.roll(pred, shifts=1, dims=0) if shuffle_chain and pred.shape[0] > 1 else pred
    ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
    emitted_gold = (VAL0 + batch["values"][:, 1:]).to(dev)
    out: dict[str, float] = {}
    out["acc_old"] = float(
        (model.readout_logits(prompt, chain, ANS).argmax(-1) == ans_tgt).float().mean()
    )
    out["gold_old"] = float(
        (model.readout_logits(prompt, gold_z[:, 1:], ANS).argmax(-1) == ans_tgt).float().mean()
    )
    for name, full in (("full", True), ("local", False)):
        for src, ch in (("pred", chain), ("gold", gold_z[:, 1:])):
            gen = model.readout_chunked_generate(prompt, ch, ANS, full_chain=full)
            out[f"{name}_{src}"] = float((gen[:, -1] == ans_tgt).float().mean())
            out[f"{name}_{src}_tok"] = float((gen == emitted_gold).float().mean())
    gz = gold_z.reshape(-1, model.latent_dim)
    pz = pred.reshape(-1, model.latent_dim)
    out["gold_std"] = float(gz.float().std(dim=0).mean())
    out["pred_std"] = float(pz.float().std(dim=0).mean())

    def cosdist(z: torch.Tensor) -> float:
        a, bb = z[:, :-1].float(), z[:, 1:].float()
        if a.shape[0] == 0:
            return 0.0
        return float(
            (
                1
                - F.cosine_similarity(
                    a.reshape(a.shape[0], -1), bb.reshape(bb.shape[0], -1), dim=-1
                )
            ).mean()
        )

    out["gold_cosdist"] = cosdist(gold_z)
    out["pred_cosdist"] = cosdist(pred)
    tsteps = torch.arange(1, pred.shape[1] + 1, device=dev).unsqueeze(0)
    done_tgt = (tsteps == batch["depth"].unsqueeze(1).to(dev)).float()
    out["halt_acc"] = float(((halt > 0).float() == done_tgt).float().mean())
    return out


def run_arm_b2(
    seed: int,
    steps: int,
    batch_n: int,
    lr: float,
    dev: torch.device,
    log_every: int,
    w_cot: float = 1.0,
    lam_ramp_frac: float = 0.5,
):
    torch.manual_seed(seed)
    backbone = make_backbone(seed)
    model = FaithfulStepJEPA(backbone, draft_passes=B2_DRAFT_PASSES).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    agg: dict[str, float] = {}
    count = 0
    history: list[dict] = []
    ramp_steps = max(1, int(B2_SCHED_RAMP_FRAC * steps))
    for step in range(steps):
        batch = gen_batch(batch_rng(seed, step), batch_n, None)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        lam_j = min(1.0, step / max(1, int(lam_ramp_frac * steps))) if steps > 1 else 1.0
        sched_p = min(1.0, (step + 1) / ramp_steps)
        loss, parts = train_b2_step(model, batch, lam_j, sched_p, w_cot)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= steps - 50:
            for k2, v2 in parts.items():
                agg[k2] = agg.get(k2, 0.0) + v2
            count += 1
        if log_every and (step % log_every == 0 or step == steps - 1):
            history.append(
                {
                    "step": step,
                    **{
                        k: parts[k]
                        for k in (
                            "jepa_tf",
                            "jepa_mid",
                            "jepa_final",
                            "ans",
                            "ans_full_pred",
                            "ans_local_pred",
                            "pdec",
                            "total",
                        )
                    },
                }
            )
            print(
                f"  B2 seed={seed} step {step} sched_p={sched_p:.2f} "
                + " ".join(f"{k}={v:.3f}" for k, v in parts.items()),
                flush=True,
            )
    if count:
        agg = {k: v / count for k, v in agg.items()}
    return model, agg, history


def eval_b2_depths(model: FaithfulStepJEPA, eval_n: int, dev: torch.device) -> dict:
    readout_keys = (
        "acc_old",
        "gold_old",
        "full_pred",
        "full_gold",
        "full_pred_tok",
        "full_gold_tok",
        "local_pred",
        "local_gold",
        "local_pred_tok",
        "local_gold_tok",
    )
    out: dict = {"acc": {}, "readout": {k: {} for k in readout_keys}, "detail": {}}
    for d in (2, 3, 6, 8):
        rng = random.Random(777_000 + d)
        rows = []
        left = eval_n
        while left:
            bn = min(250, left)
            batch = gen_batch(rng, bn, d)
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            rows.append(eval_b2(model, batch))
            left -= bn
        det = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        out["acc"][d] = det["acc_old"]
        out["detail"][d] = det
        for k in readout_keys:
            out["readout"][k][d] = det[k]
    sh = {}
    for d in (3, 6):
        rng = random.Random(777_000 + d)
        batch = gen_batch(rng, min(250, eval_n), d)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        r = eval_b2(model, batch, shuffle_chain=True)
        sh[str(d)] = {k: r[k] for k in ("acc_old", "full_pred", "local_pred")}
    out["shuffle"] = sh
    model.train()
    return out


# --------------------------------------------------------------- Arm P-ISO
# Predictor-only isolation (research/JEPA-FAITHFUL.md v3): does the predictor
# package (M=4 draft passes + small-random output init, std 0.05 as in the
# production bolt-on's arm C) train to faithful-level JEPA MSE when NOTHING
# else pulls on the shared backbone? Phase 1 losses: lambda_J * JEPA-MSE
# (final rollout pass, faithful S_ro=2 structure) + SIGReg + L_rec + L_pdec
# + L_done + L_cot. No readout loss at all (ans_weight=0); P-JOINT-AUDIT is
# the same recipe with the R-old readout CE at weight 0.1 (dose-response).
# L_cot stays at w=1: it is a step-token trace loss, not a readout loss, and
# the pilot showed dropping it re-opens the op/arg shortcut (JEPA MSE ->0.01
# with decode at chance) — keeping it keeps the faithful comparison clean.
# Phase 2 (P-ISO only): backbone+predictor frozen; a chunked readout (v2
# local/Markov form) with its OWN parameters (cloned roles/W_in/head, the
# v2 report's named lever (b)) trained on gold and frozen-predictor rollout
# chains at depths <=3, then evaluated gold/predicted at depths 2/3/6/8.
PISO_DRAFT_PASSES = 4
PISO_WOUT_INIT_STD = 0.05
PISO_ANS_WEIGHT_JOINT = 0.1


def train_piso_step(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    lam_j: float,
    w_cot: float = 1.0,
    ans_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = batch["prompt"].device
    prompt, steps, actions = batch["prompt"], batch["steps"], batch["actions"]
    dep = batch["depth"].to(dev)
    b, tmax, _act = actions.shape
    valid_step = torch.arange(tmax + 1, device=dev).unsqueeze(0) <= dep.unsqueeze(1)
    valid_trans = torch.arange(tmax, device=dev).unsqueeze(0) < dep.unsqueeze(1)
    token_valid = steps != PAD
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
    sigreg = 0.5 * (
        sigreg_loss(gold_slots, model.sigreg_directions)
        + sigreg_loss(pred_slots, model.sigreg_directions)
    )
    logits_rec = model.decode_steps(gold_z, steps.to(dev))
    rec_ce = F.cross_entropy(
        logits_rec.reshape(-1, VOCAB).float(), steps.to(dev).reshape(-1), reduction="none"
    ).view(steps.shape)
    rec = rec_ce[valid_step.unsqueeze(-1) & token_valid.to(dev)].mean()
    logits_pdec_all = model.decode_steps(pred2, steps[:, 1:].to(dev))
    pdec_ce = F.cross_entropy(
        logits_pdec_all.reshape(-1, VOCAB).float(),
        steps[:, 1:].to(dev).reshape(-1),
        reduction="none",
    ).view(steps[:, 1:].shape)
    pdec = pdec_ce[valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)].mean()
    done_tgt = (torch.arange(1, tmax + 1, device=dev).unsqueeze(0) == dep.unsqueeze(1)).float()
    done_loss = (
        F.binary_cross_entropy_with_logits(halt2.float(), done_tgt, reduction="none") * valid_trans
    ).sum() / valid_trans.sum().clamp(min=1)
    ans_logits = model.readout_logits(prompt.to(dev), pred2, ANS)
    ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
    ans_loss = F.cross_entropy(ans_logits.float(), ans_tgt)
    cot = model.trace_step_ce(prompt.to(dev), steps[:, 1:].to(dev))[
        valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)
    ].mean()
    total = (
        float(lam_j) * jepa_final
        + sigreg
        + rec
        + pdec
        + done_loss
        + float(ans_weight) * ans_loss
        + float(w_cot) * cot
    )
    parts = {
        "jepa_tf": float(jepa_tf.detach()),
        "jepa_final": float(jepa_final.detach()),
        "sigreg": float(sigreg.detach()),
        "rec": float(rec.detach()),
        "pdec": float(pdec.detach()),
        "done": float(done_loss.detach()),
        "ans": float(ans_loss.detach()),
        "cot": float(cot.detach()),
        "total": float(total.detach()),
    }
    return total, parts


class ReadoutAfter(nn.Module):
    """Chunked readout (v2 local/Markov form) with readout-owned parameters.

    The v2 chunked readout reuses roles/W_in/head, which is precisely why it
    could not be trained on a frozen predictor. Here those three are cloned
    (roles param, W_in copy, deepcopy of the backbone head) and only the
    clones train; every FaithfulStepJEPA parameter is frozen. The pass is
    `FaithfulStepJEPA._chunked_pass` with local block scope and the clones
    substituted; positions/window/canvas logic identical.
    """

    def __init__(self, model: FaithfulStepJEPA) -> None:
        super().__init__()
        self.model = model
        self.roles_r = nn.Parameter(model.roles.detach().clone())
        self.w_in_r = nn.Linear(model.latent_dim, model.d_model, bias=False)
        with torch.no_grad():
            self.w_in_r.weight.copy_(model.w_in.weight.detach())
        self.head_r = copy.deepcopy(model.backbone.head)

    def _embed(self, ids: torch.Tensor, role: int) -> torch.Tensor:
        return self.model.backbone.embed(ids) + self.roles_r[role]

    def _latent(self, z: torch.Tensor, role: int) -> torch.Tensor:
        return self.w_in_r(z) + self.roles_r[role]

    def chunk_pass(
        self,
        prompt_ids: torch.Tensor,
        blocks: torch.Tensor,
        window_ids: torch.Tensor,
        canvas_ids: torch.Tensor,
    ) -> torch.Tensor:
        b, px = prompt_ids.shape
        dev = prompt_ids.device
        k = self.model.slots
        bc = blocks.shape[1]
        lat = self._latent(blocks, ROLE_LAT).reshape(b, bc * k, self.model.d_model)
        seqs = [self._embed(prompt_ids, ROLE_PROB), lat]
        slot_off = torch.arange(k, device=dev).repeat(bc)
        poss = [
            torch.arange(px, device=dev).unsqueeze(0).expand(b, px),
            (px + slot_off).unsqueeze(0).expand(b, bc * k),
        ]
        wlen = window_ids.shape[1]
        if wlen:
            seqs.append(self._embed(window_ids, ROLE_ANS))
            poss.append((px + k + torch.arange(wlen, device=dev)).unsqueeze(0).expand(b, wlen))
        clen = canvas_ids.shape[1]
        seqs.append(self._embed(canvas_ids, ROLE_ANS))
        poss.append((px + k + wlen + torch.arange(clen, device=dev)).unsqueeze(0).expand(b, clen))
        return self.model.backbone_pass(torch.cat(seqs, dim=1), torch.cat(poss, dim=1))

    def logits(
        self,
        prompt_ids: torch.Tensor,
        z_chain: torch.Tensor,
        emitted_ids: torch.Tensor,
        ans_token: int,
        *,
        chunk_tokens: int = 4,
        window_chunks: int = 2,
    ) -> torch.Tensor:
        """Teacher-forced local chunked logits `[B,T,V]` (v2 form, local scope)."""
        b = prompt_ids.shape[0]
        tmax = z_chain.shape[1]
        dev = prompt_ids.device
        outs: list[torch.Tensor] = []
        for lo in range(0, tmax, chunk_tokens):
            hi = min(lo + chunk_tokens, tmax)
            win_lo = max(0, lo - window_chunks * chunk_tokens)
            window = emitted_ids[:, win_lo:lo]
            ans_col = torch.full((b, 1), ans_token, dtype=torch.long, device=dev)
            canvas = torch.cat([ans_col, emitted_ids[:, lo : hi - 1]], dim=1)
            h = self.chunk_pass(prompt_ids, z_chain[:, lo:hi], window, canvas)
            outs.append(self.head_r(h[:, -(hi - lo) :, :]))
        return torch.cat(outs, dim=1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        z_chain: torch.Tensor,
        ans_token: int,
        *,
        chunk_tokens: int = 4,
        window_chunks: int = 2,
    ) -> torch.Tensor:
        """Greedy local chunked emission `[B,T]` (v2 form, local scope)."""
        b = prompt_ids.shape[0]
        tmax = z_chain.shape[1]
        dev = prompt_ids.device
        done = torch.empty(b, 0, dtype=torch.long, device=dev)
        for lo in range(0, tmax, chunk_tokens):
            hi = min(lo + chunk_tokens, tmax)
            window = done[:, max(0, done.shape[1] - window_chunks * chunk_tokens) :]
            canvas = torch.full((b, 1), ans_token, dtype=torch.long, device=dev)
            for _ in range(hi - lo):
                h = self.chunk_pass(prompt_ids, z_chain[:, lo:hi], window, canvas)
                nxt = self.head_r(h[:, -1:, :]).argmax(dim=-1)
                canvas = torch.cat([canvas, nxt], dim=1)
            done = torch.cat([done, canvas[:, 1:]], dim=1)
        return done


def train_readout_after(
    model: FaithfulStepJEPA,
    seed: int,
    steps: int,
    batch_n: int,
    lr: float,
    dev: torch.device,
    log_every: int,
    depth_max: int = 3,
    gold_weight: float = 0.5,
):
    """Phase 2: freeze the whole JEPA model; train only ReadoutAfter clones.

    Chains are drawn at depths 1..``depth_max``; loss is
    ``gold_weight`` * gold-chain CE + (1-gold_weight) * predicted-chain CE
    (v3 defaults 3 / 0.5; v4 uses 6 / 0.0 = predicted chains only).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    ro = ReadoutAfter(model).to(dev)
    trainable = [p for n, p in ro.named_parameters() if not n.startswith("model.")]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    agg: dict[str, float] = {}
    count = 0
    for step in range(steps):
        batch = gen_batch(batch_rng(seed + 777_000, step), batch_n, None, depth_max=depth_max)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        prompt, steps_t, actions = batch["prompt"], batch["steps"], batch["actions"]
        dep = batch["depth"].to(dev)
        _b, tmax, _act = actions.shape
        valid_trans = torch.arange(tmax, device=dev).unsqueeze(0) < dep.unsqueeze(1)
        with torch.no_grad():
            gold_z = model.encode_steps(steps_t, steps_t != PAD)
            pred_z, _halt = model.rollout_sequential(prompt, actions, gold_z[:, 0])
        emitted = (VAL0 + batch["values"][:, 1:]).to(dev)

        def chain_ce(chain: torch.Tensor, prompt=prompt, emitted=emitted, valid=valid_trans):
            lg = ro.logits(prompt, chain, emitted, ANS)
            ce = F.cross_entropy(
                lg.reshape(-1, VOCAB).float(), emitted.reshape(-1), reduction="none"
            ).view(emitted.shape)
            return ce[valid].mean()

        loss_gold = chain_ce(gold_z[:, 1:])
        loss_pred = chain_ce(pred_z)
        loss = float(gold_weight) * loss_gold + (1.0 - float(gold_weight)) * loss_pred
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        parts = {
            "ra_gold": float(loss_gold.detach()),
            "ra_pred": float(loss_pred.detach()),
            "ra_total": float(loss.detach()),
        }
        if step >= steps - 50:
            for k2, v2 in parts.items():
                agg[k2] = agg.get(k2, 0.0) + v2
            count += 1
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(
                f"  RA seed={seed} step {step} "
                + " ".join(f"{k}={v:.3f}" for k, v in parts.items()),
                flush=True,
            )
    if count:
        agg = {k: v / count for k, v in agg.items()}
    return ro, agg


@torch.no_grad()
def eval_readout_after(
    model: FaithfulStepJEPA, ro: ReadoutAfter, eval_n: int, dev: torch.device
) -> dict:
    out: dict = {"gold": {}, "pred": {}, "gold_tok": {}, "pred_tok": {}, "halt": {}, "detail": {}}
    for d in (2, 3, 6, 8):
        rng = random.Random(777_000 + d)
        accs = {"gold": 0.0, "pred": 0.0, "gold_tok": 0.0, "pred_tok": 0.0}
        gstd = pstd = 0.0
        halt_sum = 0.0
        rows = 0
        left = eval_n
        while left:
            bn = min(250, left)
            batch = gen_batch(rng, bn, d)
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            prompt, steps_t, actions = batch["prompt"], batch["steps"], batch["actions"]
            gold_z = model.encode_steps(steps_t, steps_t != PAD)
            pred_z, halt_z = model.rollout_sequential(prompt, actions, gold_z[:, 0])
            emitted = (VAL0 + batch["values"][:, 1:]).to(dev)
            ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
            halt_tgt = (torch.arange(1, d + 1, device=dev).unsqueeze(0) == d).float()
            halt_sum += float(((halt_z > 0).float() == halt_tgt).float().mean())
            gen_g = ro.generate(prompt, gold_z[:, 1:], ANS)
            gen_p = ro.generate(prompt, pred_z, ANS)
            accs["gold"] += float((gen_g[:, -1] == ans_tgt).float().mean())
            accs["pred"] += float((gen_p[:, -1] == ans_tgt).float().mean())
            accs["gold_tok"] += float((gen_g == emitted).float().mean())
            accs["pred_tok"] += float((gen_p == emitted).float().mean())
            gstd += float(gold_z.float().reshape(-1, model.latent_dim).std(dim=0).mean())
            pstd += float(pred_z.reshape(-1, model.latent_dim).float().std(dim=0).mean())
            rows += 1
            left -= bn
        for k in accs:
            out[k][d] = accs[k] / rows
        out["halt"][d] = halt_sum / rows
        out["detail"][d] = {"gold_std": gstd / rows, "pred_std": pstd / rows}
    out["shuffle"] = {}
    for d in (3, 6):
        rng = random.Random(777_000 + d)
        batch = gen_batch(rng, min(250, eval_n), d)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        prompt, steps_t, actions = batch["prompt"], batch["steps"], batch["actions"]
        gold_z = model.encode_steps(steps_t, steps_t != PAD)
        pred_z, _h = model.rollout_sequential(prompt, actions, gold_z[:, 0])
        rolled = torch.roll(pred_z, shifts=1, dims=0) if pred_z.shape[0] > 1 else pred_z
        gen_s = ro.generate(prompt, rolled, ANS)
        ans_tgt = torch.tensor([val_tok(int(v)) for v in batch["answer"].tolist()], device=dev)
        out["shuffle"][str(d)] = float((gen_s[:, -1] == ans_tgt).float().mean())
    return out


def run_arm_piso(
    seed: int,
    steps: int,
    batch_n: int,
    lr: float,
    dev: torch.device,
    log_every: int,
    w_cot: float = 1.0,
    lam_ramp_frac: float = 0.5,
    ans_weight: float = 0.0,
    readout_after_steps: int = 0,
    eval_n: int = 1000,
):
    """Phase 1 (predictor isolation) + optional phase 2 (readout-after)."""
    torch.manual_seed(seed)
    backbone = make_backbone(seed)
    model = FaithfulStepJEPA(backbone, draft_passes=PISO_DRAFT_PASSES).to(dev)
    with torch.no_grad():
        nn.init.normal_(model.w_out.weight, std=PISO_WOUT_INIT_STD)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    agg: dict[str, float] = {}
    count = 0
    history: list[dict] = []
    t_phase1 = time.time()
    for step in range(steps):
        batch = gen_batch(batch_rng(seed, step), batch_n, None)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        lam_j = min(1.0, step / max(1, int(lam_ramp_frac * steps))) if steps > 1 else 1.0
        loss, parts = train_piso_step(model, batch, lam_j, w_cot, ans_weight)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= steps - 50:
            for k2, v2 in parts.items():
                agg[k2] = agg.get(k2, 0.0) + v2
            count += 1
        if log_every and (step % log_every == 0 or step == steps - 1):
            history.append(
                {
                    "step": step,
                    **{
                        k: parts[k]
                        for k in ("jepa_tf", "jepa_final", "rec", "pdec", "ans", "total")
                    },
                }
            )
            print(
                f"  PISO seed={seed} step {step} "
                + " ".join(f"{k}={v:.3f}" for k, v in parts.items()),
                flush=True,
            )
    if count:
        agg = {k: v / count for k, v in agg.items()}
    phase1_seconds = round(time.time() - t_phase1, 1)
    ra_result = None
    if readout_after_steps > 0:
        t_ra = time.time()
        ro, agg_ra = train_readout_after(
            model, seed, readout_after_steps, batch_n, lr, dev, log_every
        )
        ev_ra = eval_readout_after(model, ro, eval_n, dev)
        ra_result = {
            "steps": readout_after_steps,
            "final50_losses": agg_ra,
            "eval": ev_ra,
            "seconds": round(time.time() - t_ra, 1),
        }
        del ro
    return model, agg, history, phase1_seconds, ra_result


# --------------------------------------------------------------- Arm V4
# Rollout-depth curriculum (research/JEPA-FAITHFUL.md v4): phase 1 trains the
# predictor only (isolation preserved, no readout loss) on depths 1..6 with
# scheduled-sampling sequential self-rollout (rollout_scheduled, self_prob
# ramped 0->1 over the first 50% of steps), so steps 4..6 train with the
# model's own predicted priors fed back. Phase 2 freezes the predictor and
# trains the chunked local readout-after on frozen PREDICTED chains at
# depths 1..6 only (gold_weight=0). Predictor package otherwise as P-ISO
# (M=4, w_out init std 0.05, lambda_J ramp 50%, L_cot on, w_cot=1).
V4_DEPTH_MAX = 6
V4_SCHED_RAMP_FRAC = 0.5
V4_PHASE2_GOLD_WEIGHT = 0.0


def train_v4_step(
    model: FaithfulStepJEPA,
    batch: dict[str, torch.Tensor],
    lam_j: float,
    sched_p: float,
    w_cot: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = batch["prompt"].device
    prompt, steps, actions = batch["prompt"], batch["steps"], batch["actions"]
    dep = batch["depth"].to(dev)
    b, tmax, _act = actions.shape
    valid_step = torch.arange(tmax + 1, device=dev).unsqueeze(0) <= dep.unsqueeze(1)
    valid_trans = torch.arange(tmax, device=dev).unsqueeze(0) < dep.unsqueeze(1)
    token_valid = steps != PAD
    gold_z = model.encode_steps(steps.to(dev), token_valid.to(dev))
    delta = torch.randint(0, model.jitter_max + 1, (b,), device=dev)
    pred_seq, halt_seq = model.rollout_scheduled(
        prompt.to(dev), actions.to(dev), gold_z[:, 0], gold_z[:, 1:].detach(), float(sched_p), delta
    )
    tgt = gold_z.detach()[:, 1:]
    pos_mse = ((pred_seq - tgt) ** 2).mean(dim=(-1, -2))  # [B,T] by rollout position
    denom = valid_trans.sum().clamp(min=1)
    jepa_seq = (pos_mse * valid_trans).sum() / denom
    gold_slots = gold_z[valid_step].reshape(-1, model.latent_dim)
    pred_slots = pred_seq[valid_trans].reshape(-1, model.latent_dim)
    sigreg = 0.5 * (
        sigreg_loss(gold_slots, model.sigreg_directions)
        + sigreg_loss(pred_slots, model.sigreg_directions)
    )
    logits_rec = model.decode_steps(gold_z, steps.to(dev))
    rec_ce = F.cross_entropy(
        logits_rec.reshape(-1, VOCAB).float(), steps.to(dev).reshape(-1), reduction="none"
    ).view(steps.shape)
    rec = rec_ce[valid_step.unsqueeze(-1) & token_valid.to(dev)].mean()
    logits_pdec_all = model.decode_steps(pred_seq, steps[:, 1:].to(dev))
    pdec_ce = F.cross_entropy(
        logits_pdec_all.reshape(-1, VOCAB).float(),
        steps[:, 1:].to(dev).reshape(-1),
        reduction="none",
    ).view(steps[:, 1:].shape)
    pdec = pdec_ce[valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)].mean()
    done_tgt = (torch.arange(1, tmax + 1, device=dev).unsqueeze(0) == dep.unsqueeze(1)).float()
    done_loss = (
        F.binary_cross_entropy_with_logits(halt_seq.float(), done_tgt, reduction="none")
        * valid_trans
    ).sum() / valid_trans.sum().clamp(min=1)
    cot = model.trace_step_ce(prompt.to(dev), steps[:, 1:].to(dev))[
        valid_trans.unsqueeze(-1) & (steps[:, 1:] != PAD).to(dev)
    ].mean()
    total = float(lam_j) * jepa_seq + sigreg + rec + pdec + done_loss + float(w_cot) * cot
    parts = {
        "jepa_seq": float(jepa_seq.detach()),
        "sigreg": float(sigreg.detach()),
        "rec": float(rec.detach()),
        "pdec": float(pdec.detach()),
        "done": float(done_loss.detach()),
        "cot": float(cot.detach()),
        "total": float(total.detach()),
    }
    for t in range(tmax):
        m = valid_trans[:, t]
        parts[f"jepa_pos{t + 1}"] = (
            float(pos_mse[:, t][m].mean().detach()) if bool(m.any()) else 0.0
        )
    return total, parts


@torch.no_grad()
def eval_mse_by_position(
    model: FaithfulStepJEPA, eval_n: int, dev: torch.device, depths: tuple[int, ...] = (6, 8)
) -> dict:
    """JEPA MSE per rollout position: sequential closed loop vs teacher-forced."""
    model.eval()
    out: dict = {}
    for d in depths:
        rng = random.Random(777_000 + d)
        seq_sum = torch.zeros(d, device=dev)
        tf_sum = torch.zeros(d, device=dev)
        rows = 0
        left = eval_n
        while left:
            bn = min(250, left)
            batch = gen_batch(rng, bn, d)
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            prompt, steps_t, actions = batch["prompt"], batch["steps"], batch["actions"]
            gold_z = model.encode_steps(steps_t, steps_t != PAD)
            gold_trans = gold_z[:, 1:]
            seq_z, _h = model.rollout_sequential(prompt, actions, gold_z[:, 0])
            tf_z, _h2 = model.predict_from_chain(prompt, gold_z, actions)
            seq_sum += ((seq_z - gold_trans) ** 2).mean(dim=(-1, -2)).sum(dim=0)
            tf_sum += ((tf_z - gold_trans) ** 2).mean(dim=(-1, -2)).sum(dim=0)
            rows += bn
            left -= bn
        out[str(d)] = {
            "seq": [float(v) for v in (seq_sum / rows).tolist()],
            "tf": [float(v) for v in (tf_sum / rows).tolist()],
        }
    model.train()
    return out


def run_arm_v4(
    seed: int,
    steps: int,
    batch_n: int,
    lr: float,
    dev: torch.device,
    log_every: int,
    w_cot: float = 1.0,
    lam_ramp_frac: float = 0.5,
    readout_after_steps: int = 0,
    eval_n: int = 1000,
):
    """Curriculum predictor (depths 1..6, scheduled self-rollout) + readout-after."""
    torch.manual_seed(seed)
    backbone = make_backbone(seed)
    model = FaithfulStepJEPA(backbone, draft_passes=PISO_DRAFT_PASSES).to(dev)
    with torch.no_grad():
        nn.init.normal_(model.w_out.weight, std=PISO_WOUT_INIT_STD)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    agg: dict[str, float] = {}
    count = 0
    history: list[dict] = []
    t_phase1 = time.time()
    for step in range(steps):
        batch = gen_batch(batch_rng(seed, step), batch_n, None, depth_max=V4_DEPTH_MAX)
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        lam_j = min(1.0, step / max(1, int(lam_ramp_frac * steps))) if steps > 1 else 1.0
        sched_p = min(1.0, (step + 1) / max(1, int(V4_SCHED_RAMP_FRAC * steps)))
        loss, parts = train_v4_step(model, batch, lam_j, sched_p, w_cot)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= steps - 50:
            for k2, v2 in parts.items():
                agg[k2] = agg.get(k2, 0.0) + v2
            count += 1
        if log_every and (step % log_every == 0 or step == steps - 1):
            history.append(
                {
                    "step": step,
                    "sched_p": sched_p,
                    **{
                        k: parts[k]
                        for k in (
                            "jepa_seq",
                            "jepa_pos1",
                            "jepa_pos3",
                            "jepa_pos6",
                            "rec",
                            "pdec",
                            "total",
                        )
                        if k in parts
                    },
                }
            )
            print(
                f"  V4 seed={seed} step {step} sched_p={sched_p:.2f} "
                + " ".join(f"{k}={v:.3f}" for k, v in parts.items()),
                flush=True,
            )
    if count:
        agg = {k: v / count for k, v in agg.items()}
    phase1_seconds = round(time.time() - t_phase1, 1)
    ra_result = None
    mse_pos = eval_mse_by_position(model, eval_n, dev)
    if readout_after_steps > 0:
        t_ra = time.time()
        ro, agg_ra = train_readout_after(
            model,
            seed,
            readout_after_steps,
            batch_n,
            lr,
            dev,
            log_every,
            depth_max=V4_DEPTH_MAX,
            gold_weight=V4_PHASE2_GOLD_WEIGHT,
        )
        ev_ra = eval_readout_after(model, ro, eval_n, dev)
        ra_result = {
            "steps": readout_after_steps,
            "final50_losses": agg_ra,
            "eval": ev_ra,
            "seconds": round(time.time() - t_ra, 1),
        }
        del ro
    return model, agg, history, phase1_seconds, ra_result, mse_pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arms", default="a,b")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--w-cot", type=float, default=1.0)
    ap.add_argument("--lam-ramp-frac", type=float, default=0.5)
    ap.add_argument("--readout-after-steps", type=int, default=1000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = torch.device(args.device)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    results: dict = {
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seeds": seeds,
        "eval_n": args.eval_n,
        "device": str(dev),
        "w_cot": args.w_cot,
        "lam_ramp_frac": args.lam_ramp_frac,
        "arms": {},
    }
    print(f"device={dev} steps={args.steps} seeds={seeds} lr={args.lr}", flush=True)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        results["arms"][arm] = {}
        for seed in seeds:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            if arm == "a":
                model_a, last = run_arm_a(
                    seed, args.steps, args.batch, args.lr, dev, args.log_every
                )
                npar = sum(p.numel() for p in model_a.parameters())
                accs = eval_a_depths(model_a, args.eval_n, dev)
                row = {
                    "params": npar,
                    "accuracy": accs,
                    "final_loss": last,
                    "seconds": round(time.time() - t0, 1),
                }
                del model_a
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            elif arm == "b2":
                model_b, agg, hist = run_arm_b2(
                    seed,
                    args.steps,
                    args.batch,
                    args.lr,
                    dev,
                    args.log_every,
                    w_cot=args.w_cot,
                    lam_ramp_frac=args.lam_ramp_frac,
                )
                npar_bb = sum(p.numel() for p in model_b.backbone.parameters())
                npar_tot = sum(p.numel() for p in model_b.parameters())
                ev = eval_b2_depths(model_b, args.eval_n, dev)
                row = {
                    "params_backbone": npar_bb,
                    "params_total": npar_tot,
                    "extra_params": npar_tot - npar_bb,
                    "overhead_pct": 100.0 * (npar_tot - npar_bb) / npar_bb,
                    "accuracy": ev["acc"],
                    "readout": ev["readout"],
                    "detail": ev["detail"],
                    "shuffle": ev["shuffle"],
                    "final50_losses": agg,
                    "jepa_history": hist,
                    "config_b2": {
                        "draft_passes": B2_DRAFT_PASSES,
                        "feedback_passes": B2_FEEDBACK_PASSES,
                        "sched_ramp_frac": B2_SCHED_RAMP_FRAC,
                        "chunk_tokens": 4,
                        "window_chunks": 2,
                    },
                    "seconds": round(time.time() - t0, 1),
                }
                del model_b
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            elif arm in ("piso", "pjoint"):
                ans_w = 0.0 if arm == "piso" else PISO_ANS_WEIGHT_JOINT
                ra_steps = args.readout_after_steps if arm == "piso" else 0
                model_b, agg, hist, ph1_s, ra = run_arm_piso(
                    seed,
                    args.steps,
                    args.batch,
                    args.lr,
                    dev,
                    args.log_every,
                    w_cot=args.w_cot,
                    lam_ramp_frac=args.lam_ramp_frac,
                    ans_weight=ans_w,
                    readout_after_steps=ra_steps,
                    eval_n=args.eval_n,
                )
                npar_bb = sum(p.numel() for p in model_b.backbone.parameters())
                npar_tot = sum(p.numel() for p in model_b.parameters())
                row = {
                    "params_backbone": npar_bb,
                    "params_total": npar_tot,
                    "extra_params": npar_tot - npar_bb,
                    "overhead_pct": 100.0 * (npar_tot - npar_bb) / npar_bb,
                    "final50_losses": agg,
                    "jepa_history": hist,
                    "phase1_seconds": ph1_s,
                    "config_piso": {
                        "draft_passes": PISO_DRAFT_PASSES,
                        "wout_init_std": PISO_WOUT_INIT_STD,
                        "ans_weight": ans_w,
                        "w_cot": args.w_cot,
                        "rollout": "faithful S_ro=2 (1 TF + 1 Jacobi feedback), lam ramp 50%",
                        "readout_after": ra,
                    },
                    "seconds": round(time.time() - t0, 1),
                }
                if arm == "pjoint":
                    ev = eval_b_depths(model_b, args.eval_n, dev)
                    row["accuracy"] = ev["acc"]
                    row["detail"] = ev["detail"]
                    row["shuffle"] = ev["shuffle"]
                del model_b
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            elif arm == "v4":
                model_b, agg, hist, ph1_s, ra, mse_pos = run_arm_v4(
                    seed,
                    args.steps,
                    args.batch,
                    args.lr,
                    dev,
                    args.log_every,
                    w_cot=args.w_cot,
                    lam_ramp_frac=args.lam_ramp_frac,
                    readout_after_steps=args.readout_after_steps,
                    eval_n=args.eval_n,
                )
                npar_bb = sum(p.numel() for p in model_b.backbone.parameters())
                npar_tot = sum(p.numel() for p in model_b.parameters())
                row = {
                    "params_backbone": npar_bb,
                    "params_total": npar_tot,
                    "extra_params": npar_tot - npar_bb,
                    "overhead_pct": 100.0 * (npar_tot - npar_bb) / npar_bb,
                    "final50_losses": agg,
                    "jepa_history": hist,
                    "phase1_seconds": ph1_s,
                    "config_v4": {
                        "draft_passes": PISO_DRAFT_PASSES,
                        "wout_init_std": PISO_WOUT_INIT_STD,
                        "depth_max_phase1": V4_DEPTH_MAX,
                        "depth_max_phase2": V4_DEPTH_MAX,
                        "phase2_gold_weight": V4_PHASE2_GOLD_WEIGHT,
                        "sched_ramp_frac": V4_SCHED_RAMP_FRAC,
                        "sched_p": "per-row own-vs-gold prior, ramp 0->1 over first 50% of steps",
                        "w_cot": args.w_cot,
                        "readout_loss_phase1": 0,
                        "readout_after": ra,
                    },
                    "mse_by_position": mse_pos,
                    "seconds": round(time.time() - t0, 1),
                }
                del model_b
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                model_b, agg = run_arm_b(
                    seed,
                    args.steps,
                    args.batch,
                    args.lr,
                    dev,
                    args.log_every,
                    w_cot=args.w_cot,
                    lam_ramp_frac=args.lam_ramp_frac,
                )
                npar_bb = sum(p.numel() for p in model_b.backbone.parameters())
                npar_tot = sum(p.numel() for p in model_b.parameters())
                ev = eval_b_depths(model_b, args.eval_n, dev)
                row = {
                    "params_backbone": npar_bb,
                    "params_total": npar_tot,
                    "extra_params": npar_tot - npar_bb,
                    "overhead_pct": 100.0 * (npar_tot - npar_bb) / npar_bb,
                    "accuracy": ev["acc"],
                    "detail": ev["detail"],
                    "shuffle": ev["shuffle"],
                    "final50_losses": agg,
                    "seconds": round(time.time() - t0, 1),
                }
                del model_b
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            results["arms"][arm][str(seed)] = row
            print(f"[{arm} seed={seed}] params/acc/time: {row}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
