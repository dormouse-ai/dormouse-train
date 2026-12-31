"""Pure JEPA (P) vs hybrid (H) vs plain LM (L) on real text, paragraph steps.

Text track of research/JEPA-PURE-VS-HYBRID.md. The synthetic track (vocab 42)
cannot share one backbone with real text (vocab 32768) without changing the
faithful run's embedding/head size, so text is a separate track with the same
3L/d384 all-GQA backbone shapes; comparability is within-track.

Data: data-pretrain-bound/train.bin (uint16 token stream). Paragraph segments
are maximal runs between sep token 683 (decoded newline-newline), truncated to
--para-len tokens and PAD-filled (id 0). heldout.bin is empty (0 bytes), so the
held-out set is carved from a disjoint tail slice of train.bin (offsets >=
--heldout-offset) that training sampling never touches (--train-max-offset).

Arms (single-variable cot ablation between P and H):
- p: JEPA transition + SIGReg + decoder rec/pdec + halt. No token LM loss.
- h: p + cot (trace_step_ce LM loss over paragraph tokens).
- l: plain causal LM (next-token CE over the flattened paragraph sequence).

Eval (held-out rows, gold latents): decoder CE (teacher-forced canvas) from
gold-encoded latents [charge metric] and from sequentially predicted latents;
L gets LM CE on the same token set. BPB = sum CE (nats) / ln2 / total UTF-8
bytes of the decoded valid tokens, summed over rows.

Run: .venv/bin/python tools/step_jepa_pure_text_test.py --arm p --seed 0 --steps 1000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.step_jepa2 import FaithfulStepJEPA, sigreg_loss

PAD, BOS = 0, 1  # tokenizer32k: <pad>=0, <s>=1, </s>=2
SEP = 683  # decoded newline-newline paragraph separator in this stream
VOCAB = 32768


def segment_index(buf: np.memmap, lo: int, hi: int) -> list[tuple[int, int]]:
    """(start, len) of each sep-delimited segment within buf[lo:hi], len>=8."""
    x = np.asarray(buf[lo:hi])
    pos = np.flatnonzero(x == SEP)
    starts = np.concatenate([[0], pos + 1])
    ends = np.concatenate([pos, [len(x)]])
    out = [
        (lo + int(s), int(e - s))
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
        if e - s >= 8
    ]
    return out


def make_batch(
    buf: np.memmap,
    segments: list[tuple[int, int]],
    rng: random.Random,
    rows: int,
    paras: int,
    para_len: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, paras, para_len] ids + valid mask from consecutive segment groups."""
    ids = torch.full((rows, paras, para_len), PAD, dtype=torch.long)
    valid = torch.zeros((rows, paras, para_len), dtype=torch.bool)
    for i in range(rows):
        j = rng.randrange(len(segments) - paras + 1)
        for t in range(paras):
            s, ln = segments[j + t]
            take = min(ln, para_len)
            toks = np.asarray(buf[s : s + take]).astype(np.int64)
            # Stream id 32770 sits outside the 32768 tokenizer vocab (0.13% of
            # tokens); map OOB ids to PAD and mask them out of every loss.
            bad = toks >= VOCAB
            toks[bad] = PAD
            ids[i, t, :take] = torch.from_numpy(toks)
            valid[i, t, :take] = torch.from_numpy(~bad)
    return ids.to(dev), valid.to(dev)


def make_backbone(seed: int, vocab: int, seq_len: int) -> DormouseModel:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        layers=3,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=1024,
        vocab=vocab,
        seq_len=seq_len,
        weight_qat="off",
        attn_pattern=("gqa", "gqa", "gqa"),
        loop_passes=1,
        rope=True,
    )
    return DormouseModel(cfg)


def train_text_step(
    model: FaithfulStepJEPA,
    ids: torch.Tensor,
    valid: torch.Tensor,
    lam_j: float,
    cot: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = ids.device
    b, paras, _plen = ids.shape
    trans = paras - 1
    prompt = torch.full((b, 1), BOS, dtype=torch.long, device=dev)
    dummy_act = torch.full((b, trans, 1), BOS, dtype=torch.long, device=dev)
    gold_z = model.encode_steps(ids, valid)  # [B,paras,K,dz]
    delta = torch.randint(0, model.jitter_max + 1, (b,), device=dev)
    pred1, _ = model.predict_from_chain(prompt, gold_z, dummy_act, delta)
    source2 = torch.cat([gold_z[:, :1], pred1], dim=1)
    pred2, halt2 = model.predict_from_chain(prompt, source2, dummy_act, delta)
    tgt = gold_z.detach()[:, 1:]
    jepa_tf = ((pred1 - tgt) ** 2).mean(dim=(-1, -2)).mean()
    jepa_final = ((pred2 - tgt) ** 2).mean(dim=(-1, -2)).mean()
    sig_gold = sigreg_loss(gold_z.reshape(-1, model.latent_dim), model.sigreg_directions)
    sig_pred = sigreg_loss(pred2.reshape(-1, model.latent_dim), model.sigreg_directions)
    sigreg = 0.5 * (sig_gold + sig_pred)
    logits_rec = model.decode_steps(gold_z, ids)
    rec_ce = F.cross_entropy(
        logits_rec.reshape(-1, VOCAB).float(), ids.reshape(-1), reduction="none"
    ).view(ids.shape)
    rec = rec_ce[valid].mean()
    logits_pdec = model.decode_steps(pred2, ids[:, 1:])
    pdec_ce = F.cross_entropy(
        logits_pdec.reshape(-1, VOCAB).float(), ids[:, 1:].reshape(-1), reduction="none"
    ).view(ids[:, 1:].shape)
    pdec = pdec_ce[valid[:, 1:]].mean()
    done_tgt = torch.zeros(b, trans, device=dev)
    done_tgt[:, -1] = 1.0
    done_loss = F.binary_cross_entropy_with_logits(halt2.float(), done_tgt)
    total = float(lam_j) * jepa_final + sigreg + rec + pdec + done_loss
    parts = {
        "jepa_tf": float(jepa_tf.detach()),
        "jepa_final": float(jepa_final.detach()),
        "sigreg_gold": float(sig_gold.detach()),
        "sigreg_pred": float(sig_pred.detach()),
        "rec": float(rec.detach()),
        "pdec": float(pdec.detach()),
        "done": float(done_loss.detach()),
    }
    if cot:
        cot_ce = model.trace_step_ce(prompt, ids)
        cot_loss = cot_ce[valid].mean()
        total = total + cot_loss
        parts["cot"] = float(cot_loss.detach())
    parts["total"] = float(total.detach())
    return total, parts


def lm_loss(model: DormouseModel, ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Plain LM CE over [BOS; flattened paragraphs], targets = valid tokens."""
    b, paras, plen = ids.shape
    dev = ids.device
    flat = ids.reshape(b, paras * plen)
    fvalid = valid.reshape(b, paras * plen)
    bos = torch.full((b, 1), BOS, dtype=torch.long, device=dev)
    seq = torch.cat([bos, flat], dim=1)
    logits = model(seq)
    ce = F.cross_entropy(
        logits[:, :-1].reshape(-1, VOCAB).float(), flat.reshape(-1), reduction="none"
    ).view(b, -1)
    return ce[fvalid].mean()


@torch.no_grad()
def eval_rows(
    arm: str,
    model: nn.Module,
    ids: torch.Tensor,
    valid: torch.Tensor,
    byte_lens: list[int],
) -> dict:
    """Held-out CE sums (nats) + token/byte counts; BPB derived by caller."""
    dev = ids.device
    out: dict[str, float] = {"tokens": int(valid.sum()), "bytes": 0}
    for i in range(ids.shape[0]):
        out["bytes"] += int(sum(byte_lens[int(t)] for t in ids[i][valid[i]].tolist()))
    chunk = 16  # full-batch logits [128,T,32768] OOM; accumulate over row chunks
    if arm == "l":
        total_ce = 0.0
        for lo in range(0, ids.shape[0], chunk):
            c_ids, c_valid = ids[lo : lo + chunk], valid[lo : lo + chunk]
            flat = c_ids.reshape(c_ids.shape[0], -1)
            bos = torch.full((flat.shape[0], 1), BOS, dtype=torch.long, device=dev)
            logits = model(torch.cat([bos, flat], dim=1))  # type: ignore[operator]
            ce = F.cross_entropy(
                logits[:, :-1].reshape(-1, VOCAB).float(), flat.reshape(-1), reduction="none"
            ).view(flat.shape)
            total_ce += float(ce[c_valid.reshape(flat.shape)].sum())
        out["lm_ce_sum"] = total_ce
    else:
        jm = model  # FaithfulStepJEPA
        gold_sum = pred_sum = 0.0
        pred_tokens = 0
        halt_correct = halt_total = 0
        mse_sum, mse_n = 0.0, 0
        for lo in range(0, ids.shape[0], chunk):
            c_ids, c_valid = ids[lo : lo + chunk], valid[lo : lo + chunk]
            b, paras, _ = c_ids.shape
            gold_z = jm.encode_steps(c_ids, c_valid)  # type: ignore[attr-defined]
            logits_rec = jm.decode_steps(gold_z, c_ids)  # type: ignore[attr-defined]
            ce = F.cross_entropy(
                logits_rec.reshape(-1, VOCAB).float(), c_ids.reshape(-1), reduction="none"
            ).view(c_ids.shape)
            gold_sum += float(ce[c_valid].sum())
            prompt = torch.full((b, 1), BOS, dtype=torch.long, device=dev)
            dummy_act = torch.full((b, paras - 1, 1), BOS, dtype=torch.long, device=dev)
            pred, halt = jm.rollout_sequential(prompt, dummy_act, gold_z[:, 0])  # type: ignore[attr-defined]
            logits_pdec = jm.decode_steps(pred, c_ids[:, 1:])  # type: ignore[attr-defined]
            ce_p = F.cross_entropy(
                logits_pdec.reshape(-1, VOCAB).float(), c_ids[:, 1:].reshape(-1), reduction="none"
            ).view(c_ids[:, 1:].shape)
            pred_sum += float(ce_p[c_valid[:, 1:]].sum())
            pred_tokens += int(c_valid[:, 1:].sum())
            done_tgt = torch.zeros_like(halt.float())
            done_tgt[:, -1] = 1.0
            halt_correct += int(((halt > 0).float() == done_tgt).sum())
            halt_total += int(done_tgt.numel())
            diff = pred - gold_z[:, 1:].detach()
            mse_sum += float((diff**2).sum())
            mse_n += int(diff.numel())
        out["decoder_gold_ce_sum"] = gold_sum
        out["decoder_pred_ce_sum"] = pred_sum
        out["decoder_pred_tokens"] = pred_tokens
        out["halt_acc"] = halt_correct / max(halt_total, 1)
        out["jepa_mse_eval"] = mse_sum / max(mse_n, 1)
    return out


def bpb(ce_sum_nats: float, nbytes: int) -> float:
    return ce_sum_nats / math.log(2) / max(nbytes, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("p", "h", "l"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-rows", type=int, default=16)
    ap.add_argument("--paras", type=int, default=4)
    ap.add_argument("--para-len", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval-rows", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--bin", default="data-pretrain-bound/train.bin")
    ap.add_argument("--train-max-offset", type=int, default=300_000_000)
    ap.add_argument("--heldout-offset", type=int, default=310_000_000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("tokenizer32k.json")
    byte_lens = [len(tok.decode([i]).encode("utf-8")) for i in range(VOCAB)]

    dev = torch.device(args.device)
    buf = np.memmap(args.bin, dtype=np.uint16, mode="r")
    train_segs = segment_index(buf, 0, args.train_max_offset)
    held_segs = segment_index(buf, args.heldout_offset, len(buf))
    seq_len = 1 + args.paras * args.para_len + 64
    print(
        f"arm={args.arm} seed={args.seed} steps={args.steps} device={dev} "
        f"train_segments={len(train_segs)} held_segments={len(held_segs)}",
        flush=True,
    )

    # held-out rows: first eval_rows consecutive groups of `paras` segments
    rng_eval = random.Random(424242)
    eval_ids = torch.full((args.eval_rows, args.paras, args.para_len), PAD, dtype=torch.long)
    eval_valid = torch.zeros_like(eval_ids, dtype=torch.bool)
    for i in range(args.eval_rows):
        for t in range(args.paras):
            s, ln = held_segs[i * args.paras + t]
            take = min(ln, args.para_len)
            toks = np.asarray(buf[s : s + take]).astype(np.int64)
            bad = toks >= VOCAB
            toks[bad] = PAD
            eval_ids[i, t, :take] = torch.from_numpy(toks)
            eval_valid[i, t, :take] = torch.from_numpy(~bad)
    del rng_eval

    torch.manual_seed(args.seed)
    backbone = make_backbone(args.seed, VOCAB, seq_len)
    if args.arm == "l":
        model_l: nn.Module = backbone.to(dev)
        params = list(model_l.parameters())
        jm = None
    else:
        jm = FaithfulStepJEPA(backbone).to(dev)
        model_l = jm
        params = list(jm.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.1
    )
    history: list[dict] = []
    agg: dict[str, float] = {}
    count = 0
    t0 = time.time()
    for step in range(args.steps):
        rng = random.Random(args.seed * 1_000_003 + step)
        ids, valid = make_batch(
            buf, train_segs, rng, args.batch_rows, args.paras, args.para_len, dev
        )
        lam_j = min(1.0, step / max(1, args.steps // 2)) if args.steps > 1 else 1.0
        if args.arm == "l":
            loss = lm_loss(backbone.to(dev), ids, valid)
            parts = {"total": float(loss.detach())}
        else:
            assert jm is not None
            loss, parts = train_text_step(jm, ids, valid, lam_j, cot=(args.arm == "h"))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step >= args.steps - 50:
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            count += 1
        if args.log_every and (step % args.log_every == 0 or step == args.steps - 1):
            history.append({"step": step, **parts})
            print(f"  {args.arm} seed={args.seed} step {step} " + " ".join(
                f"{k}={v:.3f}" for k, v in parts.items()
            ), flush=True)
    if count:
        agg = {k: v / count for k, v in agg.items()}
    train_seconds = round(time.time() - t0, 1)

    model_l.eval()
    ev = eval_rows(args.arm, model_l, eval_ids.to(dev), eval_valid.to(dev), byte_lens)
    nbytes = int(ev.pop("bytes"))
    tokens = int(ev.pop("tokens"))
    result: dict = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "batch_rows": args.batch_rows,
        "paras": args.paras,
        "para_len": args.para_len,
        "lr": args.lr,
        "device": str(dev),
        "params": sum(p.numel() for p in params),
        "train_seconds": train_seconds,
        "final50_losses": agg,
        "history": history,
        "heldout_tokens": tokens,
        "heldout_bytes": nbytes,
        "eval": ev,
    }
    if args.arm == "l":
        result["lm_nats_per_token"] = ev["lm_ce_sum"] / tokens
        result["lm_bpb"] = bpb(ev["lm_ce_sum"], nbytes)
    else:
        result["decoder_gold_nats_per_token"] = ev["decoder_gold_ce_sum"] / tokens
        result["decoder_gold_bpb"] = bpb(ev["decoder_gold_ce_sum"], nbytes)
        result["decoder_pred_bpb"] = bpb(ev["decoder_pred_ce_sum"], nbytes)
    print("RESULT_JSON " + json.dumps(result), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
