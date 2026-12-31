"""MTP prototype: DeepSeek-style sequential MTP modules, train benefit + speculative acceptance.

Track A (synthetic): chained arithmetic mod 64 from tools/step_jepa_proto.py, as a causal LM.
Token stream per chain: [BOS, v0, op, arg, v1, op, arg, v2, ..., vd, ANS], left-padded,
key-pad masked. Train depths 1..3 (sampled per row), test depths 2/3/6/8.
A0 = shared-block LM (the step_jepa TokenLoop backbone: one LoopBlock, 6 gate-blended
passes), next-token CE only. A1 = A0 + DeepSeek sequential MTP modules (2 modules,
horizons t+2 and t+3): module i takes concat[emb(token at s+i+1), hidden from module i-1]
through a Linear(2d->d) projection and one transformer block, shared embedding and shared
LM head; loss = CE_next + lambda*(CE_{t+2} + CE_{t+3}), lambda=0.3 unless stated.
Metrics: held-out next-token CE (overall and by target type value/op/arg), exact final-value
accuracy by depth (teacher-forced and value-rollout with true ops), and speculative
acceptance from a greedy verification loop (draft t+2/t+3 from the sequential modules
conditioned on the drafted token at t+1, verify with the main head on the drafted prefix;
tokens/forward = 1 + P(acc@2) + P(acc@2 and acc@3)).

Track B (real text): DormouseModel from configs/keystore_k0.toml (3L/384, seq 512),
data-pretrain-bound/train.bin, 800 steps by default, +/- the same sequential modules
wrapped OUTSIDE the model (not registered on it, so its state_dict/export is unchanged).
Held-out: data-pretrain-bound/heldout.bin is empty (0 bytes), so the last 2M tokens of
train.bin are held out and training windows are restricted to the preceding tokens.
BPB = CE_nats / ln2 / 3.63578 (config bytes_per_token, nominal for this slice).

CPU only, threads<=4. No production code touched. Run:
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/mtp_proto.py --track a --steps 4000 --seeds 0,1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/mtp_proto.py --track b --b-steps 800
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import sys

sys.path.insert(0, str(Path(__file__).parent))
from step_jepa_proto import TOKEN_PASSES, VOCAB, gen_batch  # noqa: E402


class FastLoopBlock(nn.Module):
    """step_jepa LoopBlock math (pre-norm, ALiBi causal attn, key-pad mask) via SDPA + cached bias."""

    def __init__(self, d: int = 160, heads: int = 4, d_ff: int = 640) -> None:
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))
        slopes = torch.tensor([2.0 ** (-8 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes)
        self._bias_cache: dict[int, torch.Tensor] = {}

    def _alibi(self, s: int, device: torch.device) -> torch.Tensor:
        hit = self._bias_cache.get(s)
        if hit is None or hit.device != device:
            idx = torch.arange(s, device=device)
            dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()
            bias = -self.slopes.view(-1, 1, 1) * dist.unsqueeze(0)
            future = idx[None, :] > idx[:, None]
            bias = bias.masked_fill(future, -1e4).unsqueeze(0)  # [1,H,S,S]
            self._bias_cache[s] = bias
            hit = bias
        return hit

    def forward(self, x: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        mask = self._alibi(s, x.device) + key_pad.view(b, 1, 1, s) * -1e4
        out = F.scaled_dot_product_attention(q, kk, v, attn_mask=mask)
        x = x + self.proj(out.transpose(1, 2).reshape(b, s, d))
        return x + self.mlp(self.ln2(x))

BOS, ANS = 0, 1
VAL_LO, VAL_HI = 2, 65  # value tokens v+2, v in Z_64
OP_LO, OP_HI = 66, 68
ARG_LO, ARG_HI = 69, 84
THREADS = 4


def tok_type(tok: int) -> str:
    if VAL_LO <= tok <= VAL_HI:
        return "value"
    if OP_LO <= tok <= OP_HI:
        return "op"
    if ARG_LO <= tok <= ARG_HI:
        return "arg"
    return "other"


def shift_ids(ids: torch.Tensor, k: int) -> torch.Tensor:
    """Token at s+k placed at s (left shift by k, BOS-filled tail)."""
    if k == 0:
        return ids
    out = torch.full_like(ids, BOS)
    out[:, :-k] = ids[:, k:]
    return out


class SeqMTPModule(nn.Module):
    """One DeepSeek sequential MTP module: proj(concat[emb(next token), prev hidden]) + 1 block."""

    def __init__(self, d: int, block: nn.Module) -> None:
        super().__init__()
        self.proj = nn.Linear(2 * d, d)
        self.block = block

    def forward(self, e_in: torch.Tensor, h_in: torch.Tensor, key_pad: torch.Tensor | None = None) -> torch.Tensor:
        x = self.proj(torch.cat([e_in, h_in], dim=-1))
        return self.block(x, key_pad) if key_pad is not None else self.block(x)


# --------------------------------------------------------------------- Track A model
class LMProto(nn.Module):
    """step_jepa TokenLoop backbone as a causal LM, optional sequential MTP modules."""

    def __init__(self, mtp_k: int = 0, d: int = 160, passes: int = TOKEN_PASSES) -> None:
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(VOCAB, d)
        self.block = FastLoopBlock(d)
        self.gates = nn.ModuleList(nn.Linear(d, 1) for _ in range(passes - 1))
        for g in self.gates:
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self.head = nn.Linear(d, VOCAB)
        self.mtp_modules = nn.ModuleList(SeqMTPModule(d, FastLoopBlock(d)) for _ in range(mtp_k))
        self.mtp_k = mtp_k

    # adapter interface shared with Track B
    def hidden(self, ids: torch.Tensor, key_pad: torch.Tensor | None = None) -> torch.Tensor:
        b, s = ids.shape
        if key_pad is None:
            key_pad = torch.zeros(b, s)
        h = self.emb(ids)
        h = self.block(h, key_pad)
        for gate in self.gates:
            beta = gate(h).clamp(0.05, 1.0)
            inner = self.block(h, key_pad)
            h = h + beta * (inner - h)
        return h

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb(ids)

    def mtp_forward(self, i: int, e_in: torch.Tensor, h_in: torch.Tensor, key_pad: torch.Tensor | None = None) -> torch.Tensor:
        return self.mtp_modules[i](e_in, h_in, key_pad)

    def forward_all(self, ids: torch.Tensor, key_pad: torch.Tensor):
        h = self.hidden(ids, key_pad)
        logits = [self.head(h)]
        prev = h
        for i, mod in enumerate(self.mtp_modules):
            g = mod(self.emb(shift_ids(ids, i + 1)), prev, key_pad)
            logits.append(self.head(g))
            prev = g
        return logits


def build_lm(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """batch -> (ids, valid, key_pad). Stream: BOS v0 (op arg v)+ ANS, left-padded."""
    b = batch["values"].shape[0]
    maxlen = 3 * int(batch["depth"].max()) + 3
    ids = torch.zeros(b, maxlen, dtype=torch.long)
    valid = torch.zeros(b, maxlen, dtype=torch.bool)
    for i in range(b):
        d = int(batch["depth"][i])
        toks = [BOS, int(batch["values"][i, 0]) + 2]
        for t in range(d):
            toks += [66 + int(batch["op_t"][i, t]), 69 + int(batch["op_a"][i, t]), int(batch["values"][i, t + 1]) + 2]
        toks.append(ANS)
        off = maxlen - len(toks)
        ids[i, off : off + len(toks)] = torch.tensor(toks)
        valid[i, off : off + len(toks)] = True
    key_pad = (~valid).float()
    return ids, valid, key_pad


def shift_mask(valid: torch.Tensor, ids: torch.Tensor, k: int) -> torch.Tensor:
    """Positions s whose (s+k)-ahead target exists, is valid, and is not ANS."""
    tgt_valid = torch.zeros_like(valid)
    tgt_tok = torch.full_like(ids, ANS)
    if k > 0:
        tgt_valid[:, :-k] = valid[:, k:]
        tgt_tok[:, :-k] = ids[:, k:]
    else:
        tgt_valid, tgt_tok = valid, ids
    return valid & tgt_valid & (tgt_tok != ANS)


def masked_ce(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    tgt = shift_ids(ids, k)
    return F.cross_entropy(logits[mask], tgt[mask])


def train_a(seed: int, steps: int, batch_n: int, lr: float, mtp_k: int, lam: float, passes: int = TOKEN_PASSES) -> LMProto:
    torch.manual_seed(seed)
    model = LMProto(mtp_k=mtp_k, passes=passes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)
        batch = gen_batch(rng, batch_n, None)
        ids, valid, key_pad = build_lm(batch)
        logits = model.forward_all(ids, key_pad)
        loss = masked_ce(logits[0], ids, shift_mask(valid, ids, 1), 1)
        for i in range(mtp_k):
            loss = loss + lam * masked_ce(logits[i + 1], ids, shift_mask(valid, ids, i + 2), i + 2)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"  A mtp_k={mtp_k} lam={lam} seed={seed} step {step} loss {float(loss.detach()):.4f}", flush=True)
    return model


# --------------------------------------------------------------------- speculative eval
@torch.no_grad()
def speculative_eval(ad, batches, key_pad_of, positions_of, exclude_ans: bool) -> dict:
    """Greedy verification loop. batches: list of [B,L] id tensors (teacher-forced history).

    draft1 = main argmax at s; draft2/draft3 from sequential modules with the drafted
    token embedding substituted at s (history positions keep true embeddings; causal
    blocks make history outputs identical to the training-time true-conditioned ones).
    Verifier = main head on the stream with draft1/draft2 written at s+1/s+2.
    """
    hits2 = joint3 = hits3_given2 = tot = 0
    by_type: dict[str, list[int]] = {"value": [0, 0], "op": [0, 0], "arg": [0, 0]}
    truth2 = truth3 = 0
    for ids in batches:
        kp = key_pad_of(ids)
        h = ad.hidden(ids, kp)
        main_arg = ad.head(h).argmax(dim=-1)
        e1 = ad.embed(shift_ids(ids, 1))
        e2 = ad.embed(shift_ids(ids, 2))
        bsz, length = ids.shape
        for s in positions_of(length):
            if exclude_ans:
                row_ok = (ids[:, s + 1] != ANS) & (ids[:, s + 2] != ANS) & (ids[:, s + 3] != ANS)
            else:
                row_ok = torch.ones(bsz, dtype=torch.bool, device=ids.device)
            if not bool(row_ok.any()):
                continue
            d1 = main_arg[:, s]
            e1s = e1.clone()
            e1s[:, s] = ad.embed(d1)
            g1 = ad.mtp_forward(0, e1s, h, kp)
            d2 = ad.head(g1[:, s]).argmax(dim=-1)
            e2s = e2.clone()
            e2s[:, s] = ad.embed(d2)
            g2 = ad.mtp_forward(1, e2s, g1, kp)
            d3 = ad.head(g2[:, s]).argmax(dim=-1)
            iv = ids.clone()
            iv[:, s + 1] = d1
            iv[:, s + 2] = d2
            hv = ad.hidden(iv, kp)
            vlog = ad.head(hv[:, s + 1 : s + 3])
            a2 = d2 == vlog[:, 0].argmax(dim=-1)
            a3 = d3 == vlog[:, 1].argmax(dim=-1)
            m = row_ok
            hits2 += int((a2 & m).sum())
            joint3 += int((a2 & a3 & m).sum())
            hits3_given2 += int((a2 & a3 & m).sum())
            tot += int(m.sum())
            truth2 += int(((d2 == ids[:, s + 2]) & m).sum())
            truth3 += int(((d3 == ids[:, s + 3]) & m).sum())
            for r in range(bsz):
                if not bool(m[r]):
                    continue
                t = tok_type(int(ids[r, s + 2]))
                if t in by_type:
                    by_type[t][1] += 1
                    by_type[t][0] += int(bool(a2[r]))
    denom2 = max(hits2, 1)
    return {
        "accept2": hits2 / tot if tot else 0.0,
        "accept3_conditional": joint3 / denom2 if tot else 0.0,
        "joint3": joint3 / tot if tot else 0.0,
        "tokens_per_forward": 1.0 + (hits2 / tot if tot else 0.0) + (joint3 / tot if tot else 0.0),
        "draft2_vs_truth": truth2 / tot if tot else 0.0,
        "draft3_vs_truth": truth3 / tot if tot else 0.0,
        "n": tot,
        "accept2_by_target_type": {k: (v[0] / v[1] if v[1] else None) for k, v in by_type.items()},
        "n_by_target_type": {k: v[1] for k, v in by_type.items()},
    }


# --------------------------------------------------------------------- Track A eval
@torch.no_grad()
def eval_a(model: LMProto, eval_n: int, accept_n: int) -> dict:
    model.eval()
    out: dict = {"ce": {}, "tf_acc": {}, "rollout_acc": {}, "acceptance": {}}
    ce_sum = {"all": 0.0, "value": 0.0, "op": 0.0, "arg": 0.0}
    ce_cnt = {"all": 0, "value": 0, "op": 0, "arg": 0}
    type_cnt: dict[str, dict[int, int]] = {"op": {}, "arg": {}}
    acc_batches: list[torch.Tensor] = []
    for depth in (2, 3, 6, 8):
        rng = random.Random(777_000 + depth)
        left, tf_hit, roll_hit = eval_n, 0, 0
        batches_self = []
        while left:
            b = min(100, left)
            batch = gen_batch(rng, b, depth)
            ids, valid, key_pad = build_lm(batch)
            batches_self.append(ids)
            h = model.hidden(ids, key_pad)
            logits = model.head(h)
            mask = shift_mask(valid, ids, 1)
            tgt = shift_ids(ids, 1)
            nll = F.cross_entropy(logits.view(-1, VOCAB), tgt.view(-1), reduction="none").view_as(ids)
            ce_sum["all"] += float(nll[mask].sum())
            ce_cnt["all"] += int(mask.sum())
            for name, lo, hi in (("value", VAL_LO, VAL_HI), ("op", OP_LO, OP_HI), ("arg", ARG_LO, ARG_HI)):
                m = mask & (tgt >= lo) & (tgt <= hi)
                ce_sum[name] += float(nll[m].sum())
                ce_cnt[name] += int(m.sum())
                if name in type_cnt:
                    for tok in tgt[m].tolist():
                        type_cnt[name][tok] = type_cnt[name].get(tok, 0) + 1
            # teacher-forced final value: read at arg_{d-1} position 3+3(d-1), unpadded offset 0 here
            arg_pos = 3 + 3 * (depth - 1)
            tf_hit += int((logits[:, arg_pos].argmax(dim=-1) == batch["values"][:, depth] + 2).sum())
            # rollout: substitute own predicted values, keep true ops/args
            work = ids.clone()
            for i in range(depth):
                hw = model.hidden(work, key_pad)
                pred = model.head(hw[:, 3 + 3 * i]).argmax(dim=-1)
                work[:, 4 + 3 * i] = pred
            roll_hit += int((work[:, 1 + 3 * depth] == batch["values"][:, depth] + 2).sum())
            left -= b
        out["tf_acc"][depth] = tf_hit / eval_n
        out["rollout_acc"][depth] = roll_hit / eval_n
        out["ce"][depth] = None
        acc_batches += batches_self[: max(1, accept_n // 100)]
    ce = {k: ce_sum[k] / ce_cnt[k] for k in ce_cnt}
    out["ce_overall"] = ce
    out["ce_counts"] = ce_cnt
    mode_share = {}
    for name, counts in type_cnt.items():
        total = sum(counts.values())
        mode_share[name] = max(counts.values()) / total if total else 0.0
    out["mode_token_share"] = mode_share
    if model.mtp_k >= 2:
        out["acceptance"] = speculative_eval(
            model,
            acc_batches,
            lambda ids: torch.zeros(ids.shape),
            lambda length: range(0, length - 3),
            exclude_ans=True,
        )
    return out


def run_track_a(args) -> dict:
    results: dict = {"steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": args.seeds,
                     "lambda": args.lam, "eval_n": args.eval_n, "passes": args.passes, "threads": THREADS, "device": "cpu", "arms": {}}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        mtp_k = 0 if arm == "a0" else 2
        results["arms"][arm] = {}
        for seed in args.seeds:
            t0 = time.time()
            print(f"[A {arm} seed={seed}] training...", flush=True)
            model = train_a(seed, args.steps, args.batch, args.lr, mtp_k, args.lam, args.passes)
            n_backbone = sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith("mtp_modules"))
            n_mtp = sum(p.numel() for p in model.mtp_modules.parameters()) if mtp_k else 0
            ev = eval_a(model, args.eval_n, args.accept_n)
            row = {"backbone_params": n_backbone, "mtp_params": n_mtp,
                   "params_total": n_backbone + n_mtp, "eval": ev, "seconds": round(time.time() - t0, 1)}
            results["arms"][arm][str(seed)] = row
            print(f"[A {arm} seed={seed}] CE all={ev['ce_overall']['all']:.4f} value={ev['ce_overall']['value']:.4f} "
                  f"tf2={ev['tf_acc'][2]:.3f} tf8={ev['tf_acc'][8]:.3f} roll8={ev['rollout_acc'][8]:.3f} {row['seconds']}s", flush=True)
            if mtp_k >= 2:
                a = ev["acceptance"]
                print(f"  acceptance@2={a['accept2']:.4f} joint3={a['joint3']:.4f} tok/fwd={a['tokens_per_forward']:.3f} n={a['n']}", flush=True)
    return results


# --------------------------------------------------------------------- Track B (text)
HELD_TOKENS = 2_097_152  # last 2M tokens of train.bin held out (heldout.bin is empty)
BYTES_PER_TOKEN = 3.63578


class CausalBlock(nn.Module):
    """Plain pre-norm causal transformer block (positions already baked into the hidden)."""

    def __init__(self, d: int, heads: int, d_ff: int) -> None:
        super().__init__()
        self.heads, self.hd = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, kk, v, is_causal=True)
        x = x + self.proj(att.transpose(1, 2).reshape(b, s, d))
        return x + self.mlp(self.ln2(x))


class TextWrap(nn.Module):
    """DormouseModel + sequential MTP modules held OUTSIDE the model (export unchanged)."""

    def __init__(self, model: nn.Module, d: int, heads: int, d_ff: int, mtp_k: int) -> None:
        super().__init__()
        self.model = model
        self.mtp_modules = nn.ModuleList(SeqMTPModule(d, CausalBlock(d, heads, d_ff)) for _ in range(mtp_k))

    def hidden(self, ids: torch.Tensor, key_pad: torch.Tensor | None = None) -> torch.Tensor:
        return self.model._hidden(ids)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed(ids)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.head(h)

    def mtp_forward(self, i: int, e_in: torch.Tensor, h_in: torch.Tensor, key_pad: torch.Tensor | None = None) -> torch.Tensor:
        return self.mtp_modules[i](e_in, h_in)


def load_train_bin(path: str) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def text_windows(buf: np.ndarray, starts: np.ndarray, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = np.stack([np.asarray(buf[s : s + seq + 1]) for s in starts]).astype(np.int64)
    t = torch.from_numpy(w)
    return t[:, :-1], t[:, 1:]


def train_b(args, mtp_k: int) -> tuple[TextWrap, dict]:
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    # Geometry copied from configs/keystore_k0.toml (3L/384, seq 512, lr 3e-4), built directly:
    # the config loader's product-mode validation refuses this dense research arm, and this
    # loop trains dense fp32 with its own AdamW regardless. Vocab widened 32768 -> 32773
    # because data-pretrain-bound/train.bin contains ids up to 32770 (measured).
    seq = args.b_seq or 512
    lr0 = 3e-4
    device = torch.device(args.b_device)
    torch.manual_seed(args.b_seed)
    mcfg = ModelConfig(layers=3, d_model=384, n_heads=6, n_kv_heads=2, head_dim=64, d_ffn=1024,
                       vocab=32773, seq_len=seq, weight_qat="none", lowbit_mode="off",
                       attn_pattern=("gqa", "gqa", "gqa"), mtp_tokens=0)
    model = DormouseModel(mcfg)
    wrap = TextWrap(model, 384, 6, 1024, mtp_k).to(device)
    buf = load_train_bin(args.b_data)
    n_train = len(buf) - HELD_TOKENS
    params = list(wrap.parameters())
    opt = torch.optim.AdamW(params, lr=lr0, weight_decay=0.0)
    warmup = 20

    def lr_at(step: int) -> float:
        base = lr0
        if step < warmup:
            return base * (step + 1) / warmup
        frac = (step - warmup) / max(args.b_steps - warmup, 1)
        return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(frac, 1.0))))

    for step in range(args.b_steps):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        rng = np.random.default_rng([args.b_seed, step])
        starts = rng.integers(0, n_train - (seq + 1) + 1, size=args.b_batch)
        x, y = text_windows(buf, starts, seq)
        x, y = x.to(device), y.to(device)
        h = wrap.hidden(x)
        logits = wrap.head(h)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if mtp_k:
            g1 = wrap.mtp_forward(0, wrap.embed(y), h)
            l2 = wrap.head(g1[:, :-1])
            loss = loss + args.lam * F.cross_entropy(l2.reshape(-1, l2.shape[-1]), y[:, 1:].reshape(-1))
            ids2 = torch.cat([y[:, 1:], y[:, -1:]], dim=1)
            g2 = wrap.mtp_forward(1, wrap.embed(ids2), g1)
            l3 = wrap.head(g2[:, :-2])
            loss = loss + args.lam * F.cross_entropy(l3.reshape(-1, l3.shape[-1]), y[:, 2:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 100 == 0 or step == args.b_steps - 1:
            print(f"  B mtp_k={mtp_k} step {step} loss {float(loss.detach()):.4f}", flush=True)
    info = {
        "backbone_params": sum(p.numel() for p in model.parameters()),
        "mtp_params": sum(p.numel() for p in wrap.mtp_modules.parameters()) if mtp_k else 0,
        "model_state_dict_tensors": len(model.state_dict()),
        "seq_len": seq, "batch": args.b_batch, "steps": args.b_steps, "lr": lr0,
    }
    return wrap, info


@torch.no_grad()
def eval_b(wrap: TextWrap, args, mtp_k: int) -> dict:
    wrap.model.eval()
    buf = load_train_bin(args.b_data)
    n_train = len(buf) - HELD_TOKENS
    seq = args.b_seq or 512
    # recover seq from wrap if override unset: windows below use stored info via cfg-free path:
    seq = wrap.model.config.seq_len
    tot_nll, tot_tok = 0.0, 0
    held_batches = []
    device = next(wrap.parameters()).device
    for idx in range(args.b_eval_batches):
        starts = n_train + np.arange(idx * args.b_batch, (idx + 1) * args.b_batch) * (seq + 1)
        x, y = text_windows(buf, starts, seq)
        x, y = x.to(device), y.to(device)
        held_batches.append(x)
        logits = wrap.head(wrap.hidden(x))
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        tot_nll += float(nll)
        tot_tok += y.numel()
    ce = tot_nll / tot_tok
    out = {"heldout_ce": ce, "heldout_bpb": ce / math.log(2) / BYTES_PER_TOKEN, "heldout_tokens": tot_tok}
    if mtp_k >= 2:
        positions = list(range(0, seq - 3, args.b_pos_stride))
        out["acceptance"] = speculative_eval(
            wrap, held_batches[:2], lambda ids: None, lambda length: positions, exclude_ans=False
        )
    return out


def run_track_b(args) -> dict:
    results: dict = {"config": args.b_config, "data": args.b_data, "seed": args.b_seed,
                     "lambda": args.lam, "threads": THREADS, "device": args.b_device, "arms": {}}
    for arm in [a.strip() for a in args.b_arms.split(",") if a.strip()]:
        mtp_k = 0 if arm == "b0" else 2
        t0 = time.time()
        print(f"[B {arm}] training {args.b_steps} steps...", flush=True)
        wrap, info = train_b(args, mtp_k)
        ev = eval_b(wrap, args, mtp_k)
        row = {**info, "eval": ev, "seconds": round(time.time() - t0, 1)}
        results["arms"][arm] = row
        print(f"[B {arm}] CE={ev['heldout_ce']:.4f} BPB={ev['heldout_bpb']:.4f} {row['seconds']}s", flush=True)
        if mtp_k >= 2:
            a = ev["acceptance"]
            print(f"  acceptance@2={a['accept2']:.4f} joint3={a['joint3']:.4f} tok/fwd={a['tokens_per_forward']:.3f} n={a['n']}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="a", choices=["a", "b"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--accept-n", type=int, default=200)
    ap.add_argument("--arms", default="a0,a1")
    ap.add_argument("--passes", type=int, default=TOKEN_PASSES)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--b-config", default="configs/keystore_k0.toml")
    ap.add_argument("--b-data", default="data-pretrain-bound/train.bin")
    ap.add_argument("--b-steps", type=int, default=800)
    ap.add_argument("--b-batch", type=int, default=4)
    ap.add_argument("--b-seq", type=int, default=0)
    ap.add_argument("--b-seed", type=int, default=7)
    ap.add_argument("--b-arms", default="b0,b1")
    ap.add_argument("--b-eval-batches", type=int, default=8)
    ap.add_argument("--b-pos-stride", type=int, default=16)
    ap.add_argument("--b-device", default="cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(THREADS)
    print(f"device=cpu threads={torch.get_num_threads()} track={args.track}", flush=True)
    results = run_track_a(args) if args.track == "a" else run_track_b(args)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
