"""StepJEPA segmentation fix: real-data latent stats + synthetic decisive test (CPU).

Failure attacked (research/JEPA-INTEGRATION.md section 10.2): turn-level
mean-pooled latents are near-identical step to step (MSE 0.050 -> 0.002,
identity predictor already optimal, JEPA term ~0.01 vs CE 2-3).

Part 1 (real): encode segments from data-posttrain two ways with one frozen
backbone (runs/cont_v1_init.pt, pre-JEPA) and one freshly seeded production
StepJepaHead encoder: (a) per-assistant-turn mean-pool (current production
segmentation, SFT-mask runs), (b) per-<tool_call>-block mean-pool only (the
6-BPE-token open pattern + JSON + close pattern, spans inside a turn).
Report latent std and consecutive-latent cosine distance for both, on raw
pooled hidden and on head slots.

Part 2 (synthetic): chained arithmetic in Z_64 reusing the harness design of
tools/step_jepa_proto.py (train depth <=3, test 6/8, exact final value),
but each step is a segment of FIXED random token embeddings mean-pooled:
  arm "turn"     long segment: 24 per-chain boilerplate context tokens +
                 3 signal tokens (value, incoming op, arg); predictor
                 output zero-init (identity at init); MSE+VICReg only.
  arm "toolcall" short segment: the 3 signal tokens only; predictor output
                 small-random init; + in-batch-negative InfoNCE on the
                 one-step predictions so identity cannot be optimal.
  arm "shortplain" (ablation) short segment, zero-init, no InfoNCE:
                 isolates segmentation from the init/contrastive package.
Both main arms share encoder/decoder/predictor sizes, decoder CE grounding
on encoder+rollout latents (the LM-loss analogue), teacher-forced + rollout
MSE, and the production VICReg weights (0.01/0.02). Token embeddings are
frozen so a long segment cannot escape dilution by inflating signal norms
(the production backbone hidden stream is norm-controlled likewise).

Verdict gate (pre-declared): toolcall beats turn by >=10 points at depth 6
and 8 AND real consecutive cosine distance (b) materially larger than (a).

CPU only. No production code touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_seg_proto.py --mode all
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

P = 64
K_SLOTS = 2
D_LAT = 64
E_DIM = 128
K_CTX = 24  # boilerplate tokens per long (turn-style) segment
# fixed token table layout: 0..63 values, ops 64..66, start-op 67, args 68..83,
# spare 84..127, context 128..383
N_CTX_TOK = 256


def _fixed_embeddings(seed: int = 4242) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(384, E_DIM, generator=g)


# --------------------------------------------------------------------- real
def _runs(mask_row: torch.Tensor) -> list[tuple[int, int]]:
    flags = mask_row.detach()
    prev = torch.cat([flags.new_zeros(1), flags[:-1]])
    starts = torch.nonzero(flags & ~prev).flatten().tolist()
    following = torch.cat([flags[1:], flags.new_zeros(1)])
    stops = (torch.nonzero(flags & ~following).flatten() + 1).tolist()
    return [(int(s), int(e)) for s, e in zip(starts, stops, strict=True)]


def _pattern_starts(row: torch.Tensor, pattern: list[int]) -> list[int]:
    pat = torch.tensor(pattern, dtype=row.dtype)
    if row.numel() < len(pattern):
        return []
    win = row.unfold(0, len(pattern), 1)
    return torch.nonzero((win == pat).all(dim=1)).flatten().tolist()


def _seg_stats(
    pooled: torch.Tensor, slots: torch.Tensor, pairs: list[tuple[int, int]], rng: random.Random
) -> dict:
    def cosdist(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(1.0 - F.cosine_similarity(a.float(), b.float(), dim=-1).mean())

    flat = slots.reshape(slots.shape[0], -1)
    out: dict = {
        "n_segments": int(pooled.shape[0]),
        "n_consecutive_pairs": len(pairs),
        "raw_std_mean_per_dim": float(pooled.std(dim=0).mean()) if pooled.shape[0] > 1 else 0.0,
        "slot_std_mean_per_dim": float(flat.std(dim=0).mean()) if flat.shape[0] > 1 else 0.0,
    }
    if pairs:
        i0 = torch.tensor([a for a, _ in pairs])
        i1 = torch.tensor([b for _, b in pairs])
        out["raw_cosdist_consecutive_mean"] = cosdist(pooled[i0], pooled[i1])
        out["slot_cosdist_consecutive_mean"] = cosdist(flat[i0], flat[i1])
        out["slot_cosdist_consecutive_median"] = float(
            (1.0 - F.cosine_similarity(flat[i0].float(), flat[i1].float(), dim=-1)).median()
        )
        out["identity_mse_slot"] = float(((flat[i0] - flat[i1]) ** 2).mean())
        # random cross-segment pairs, same rows excluded
        done = 0
        ra, rb = [], []
        while done < 1000 and pooled.shape[0] > 2:
            a = rng.randrange(pooled.shape[0])
            b = rng.randrange(pooled.shape[0])
            if a != b:
                ra.append(a)
                rb.append(b)
                done += 1
        out["raw_cosdist_random_mean"] = cosdist(pooled[ra], pooled[rb])
        out["slot_cosdist_random_mean"] = cosdist(flat[ra], flat[rb])
    return out


def run_real(max_windows: int, target_pairs: int, batch: int = 4, seq_len: int = 1024) -> dict:
    from dormouse_train.config_load import load_config
    from dormouse_train.data.sft import SFTBin
    from dormouse_train.data.tokenizer import Tokenizer
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.step_jepa import StepJepaHead

    tok = Tokenizer.from_json("tokenizer32k_special.json")
    open_pat = tok.encode("<tool_call>")
    close_pat = tok.encode("</tool_call>")
    cfg = load_config("configs/step_jepa_b2_arm.toml")
    model_cfg = dataclasses.replace(cfg.model, step_jepa_weight=0.0)
    torch.manual_seed(7)
    model = DormouseModel(model_cfg)
    ckpt = torch.load("runs/cont_v1_init.pt", map_location="cpu", weights_only=True)
    missing, _ = model.load_state_dict(ckpt["model"], strict=False)
    del ckpt
    model.eval()
    torch.manual_seed(20261211)
    head = StepJepaHead(model_cfg.d_model).eval()  # one fresh encoder both segmentations
    sb = SFTBin.from_tokenizer("data-posttrain/train.bin", "tokenizer32k_special.json")
    print(
        f"[real] backbone=cont_v1_init missing_keys={len(missing)} (head.*, unused for _hidden) "
        f"open_pat={open_pat} close_pat={close_pat}",
        flush=True,
    )

    turn_pool: list[torch.Tensor] = []
    turn_pairs: list[tuple[int, int]] = []
    turn_lens: list[int] = []
    tool_pool: list[torch.Tensor] = []
    tool_pairs: list[tuple[int, int]] = []
    tool_lens: list[int] = []
    windows = 0
    t0 = time.time()
    with torch.no_grad():
        for step in range(0, max_windows * 10, batch):
            if windows >= max_windows:
                break
            if len(turn_pairs) >= target_pairs and len(tool_pairs) >= target_pairs:
                break
            x, _y, mask = sb.batch_masked(step, batch, seq_len, 7)
            hidden = model._hidden(x)
            windows += batch
            for row in range(batch):
                spans = _runs(mask[row] > 0)
                idx: list[int] = []
                for s, e in spans:
                    turn_pool.append(hidden[row, s:e].mean(dim=0))
                    turn_lens.append(e - s)
                    idx.append(len(turn_pool) - 1)
                turn_pairs += list(itertools.pairwise(idx))
                opens = _pattern_starts(x[row], open_pat)
                closes = _pattern_starts(x[row], close_pat)
                tidx: list[int] = []
                ci = 0
                for o in opens:
                    while ci < len(closes) and closes[ci] < o:
                        ci += 1
                    if ci >= len(closes):
                        break
                    s, e = int(o), int(closes[ci]) + len(close_pat)
                    ci += 1
                    if not any(s >= ts and e <= te for ts, te in spans):
                        continue
                    tool_pool.append(hidden[row, s:e].mean(dim=0))
                    tool_lens.append(e - s)
                    tidx.append(len(tool_pool) - 1)
                tool_pairs += list(itertools.pairwise(tidx))
            print(
                f"[real] windows={windows} turns={len(turn_pool)} turn_pairs={len(turn_pairs)} "
                f"tools={len(tool_pool)} tool_pairs={len(tool_pairs)} {time.time() - t0:.0f}s",
                flush=True,
            )

    rng = random.Random(99)

    def pack(pool, pairs, lens):
        if not pool:
            return {"n_segments": 0, "n_consecutive_pairs": 0}
        p = torch.stack(pool)
        with torch.no_grad():
            slots = head.encode(p)
        s = _seg_stats(p, slots, pairs, rng)
        s["len_mean"] = float(np.mean(lens))
        s["len_median"] = float(np.median(lens))
        return s

    res = {
        "windows": windows,
        "batch": batch,
        "seq_len": seq_len,
        "seconds": round(time.time() - t0, 1),
        "turn": pack(turn_pool, turn_pairs, turn_lens),
        "toolcall": pack(tool_pool, tool_pairs, tool_lens),
        "ratio_slot_cosdist": None,
    }
    a, b = (
        res["turn"].get("slot_cosdist_consecutive_mean"),
        res["toolcall"].get("slot_cosdist_consecutive_mean"),
    )
    if a and b:
        res["ratio_slot_cosdist"] = b / a
    print("REAL_JSON " + json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------ synthetic
def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P
    if typ == 1:
        return (v * arg) % P
    return (v - arg) % P


def gen_batch(rng: random.Random, batch: int, depth: int | None) -> dict:
    rows = []
    for _ in range(batch):
        d = depth if depth is not None else rng.randint(1, 3)
        v = rng.randrange(P)
        values = [v]
        ops_t, ops_a = [], []
        for _ in range(d):
            typ = rng.randrange(3)
            arg = rng.randint(2, 5) if typ == 1 else rng.randint(1, 15)
            ops_t.append(typ)
            ops_a.append(arg)
            v = apply_op(v, typ, arg)
            values.append(v)
        ctx = [rng.randrange(N_CTX_TOK) for _ in range(K_CTX)]
        rows.append((d, values, ops_t, ops_a, ctx))
    dmax = max(r[0] for r in rows)
    vals = torch.zeros(batch, dmax + 1, dtype=torch.long)
    ot = torch.zeros(batch, dmax, dtype=torch.long)
    oa = torch.zeros(batch, dmax, dtype=torch.long)
    dep = torch.zeros(batch, dtype=torch.long)
    ctx_t = torch.zeros(batch, K_CTX, dtype=torch.long)
    for i, (d, values, ops_t, ops_a, ctx) in enumerate(rows):
        vals[i, : d + 1] = torch.tensor(values)
        dep[i] = d
        if d:
            ot[i, :d] = torch.tensor(ops_t)
            oa[i, :d] = torch.tensor(ops_a)
        ctx_t[i] = torch.tensor(ctx)
    return {"values": vals, "op_t": ot, "op_a": oa, "depth": dep, "ctx": ctx_t, "dmax": dmax}


class SegEncoder(nn.Module):
    def __init__(self, emb: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("emb", emb)
        self.mlp = nn.Sequential(nn.Linear(E_DIM, 256), nn.GELU(), nn.Linear(256, K_SLOTS * D_LAT))
        self.slot = nn.Parameter(torch.randn(K_SLOTS, D_LAT) * 0.1)

    def pooled(self, batch: dict, long_seg: bool) -> torch.Tensor:
        vals, ctx = batch["values"], batch["ctx"]
        op_in = torch.full_like(vals, 3)  # start token for step 0
        arg_in = torch.zeros_like(vals)
        if batch["op_t"].shape[1] > 0:
            op_in[:, 1:] = batch["op_t"]
            arg_in[:, 1:] = batch["op_a"]
        sig = (self.emb[vals] + self.emb[64 + op_in] + self.emb[68 + arg_in]) / 3.0
        if not long_seg:
            return sig
        ctx_mean = self.emb[128 + ctx].mean(dim=1, keepdim=True)  # [B,1,E]
        return (K_CTX * ctx_mean + 3.0 * sig) / (K_CTX + 3.0)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        z = self.mlp(pooled).view(*pooled.shape[:-1], K_SLOTS, D_LAT) + self.slot
        return F.layer_norm(z, (D_LAT,))


class Predictor(nn.Module):
    def __init__(self, random_init: bool) -> None:
        super().__init__()
        self.op_emb = nn.Embedding(3, 32)
        self.arg_emb = nn.Embedding(16, 32)
        self.cond = nn.Linear(64, 64)
        self.block = nn.Sequential(
            nn.Linear(K_SLOTS * D_LAT + 64, 384), nn.GELU(), nn.Linear(384, 192)
        )
        self.out = nn.Linear(192, K_SLOTS * D_LAT)
        if random_init:
            nn.init.normal_(self.out.weight, std=0.05)
            nn.init.zeros_(self.out.bias)
        else:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor, op_t: torch.Tensor, op_a: torch.Tensor) -> torch.Tensor:
        cond = self.cond(torch.cat([self.op_emb(op_t), self.arg_emb(op_a)], dim=-1))
        x = torch.cat([z.reshape(*z.shape[:-2], K_SLOTS * D_LAT), cond], dim=-1)
        for _ in range(2):
            x = x + self.block(x)
        delta = self.out(x).view(*z.shape)
        return F.layer_norm(z + delta, (D_LAT,))


class SegJepa(nn.Module):
    def __init__(self, long_seg: bool, random_init: bool) -> None:
        super().__init__()
        self.long_seg = long_seg
        self.encoder = SegEncoder(_fixed_embeddings())
        self.predictor = Predictor(random_init)
        self.decoder = nn.Sequential(nn.Linear(K_SLOTS * D_LAT, 256), nn.GELU(), nn.Linear(256, P))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z.reshape(*z.shape[:-2], K_SLOTS * D_LAT))

    def rollout(self, batch: dict) -> torch.Tensor:
        first = {
            **batch,
            "values": batch["values"][:, :1],
            "op_t": batch["op_t"][:, :0],
            "op_a": batch["op_a"][:, :0],
        }
        z = self.encoder(self.encoder.pooled(first, self.long_seg))[:, 0]
        outs = []
        for t in range(batch["op_t"].shape[1]):
            z = self.predictor(z, batch["op_t"][:, t], batch["op_a"][:, t])
            outs.append(z)
        return torch.stack(outs, dim=1)


def _vicreg(z_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    std = z_flat.std(dim=0)
    var = F.relu(1.0 - std).mean()
    centred = z_flat - z_flat.mean(dim=0)
    cov = (centred.T @ centred) / max(z_flat.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off**2).sum() / z_flat.shape[1]


ARMS = {
    "turn": (dict(long_seg=True, random_init=False, infonce=0.0)),
    "toolcall": (dict(long_seg=False, random_init=True, infonce=1.0)),
    "shortplain": (dict(long_seg=False, random_init=False, infonce=0.0)),
}


def train_arm(seed: int, steps: int, batch_n: int, lr: float, arm: str) -> SegJepa:
    cfg = ARMS[arm]
    torch.manual_seed(seed)
    model = SegJepa(long_seg=cfg["long_seg"], random_init=cfg["random_init"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)
        batch = gen_batch(rng, batch_n, None)
        vals, dep = batch["values"], batch["depth"]
        dmax = batch["op_t"].shape[1]
        enc = model.encoder(model.encoder.pooled(batch, cfg["long_seg"]))
        tgt = enc.detach()
        step_mask = torch.arange(dmax).unsqueeze(0) < dep.unsqueeze(1)
        z_in = enc[:, :-1].reshape(-1, K_SLOTS, D_LAT)
        pred1 = model.predictor(z_in, batch["op_t"].reshape(-1), batch["op_a"].reshape(-1)).view(
            batch_n, dmax, K_SLOTS, D_LAT
        )
        m1 = ((pred1 - tgt[:, 1:]) ** 2).mean(dim=(-1, -2))
        loss_mse1 = (m1 * step_mask).sum() / step_mask.sum().clamp(min=1)
        z = enc[:, 0]
        roll_preds = []
        for t in range(dmax):
            z = model.predictor(z, batch["op_t"][:, t], batch["op_a"][:, t])
            roll_preds.append(z)
        roll = torch.stack(roll_preds, dim=1)
        mr = ((roll - tgt[:, 1:]) ** 2).mean(dim=(-1, -2))
        loss_roll = (mr * step_mask).sum() / step_mask.sum().clamp(min=1)
        dec_enc = F.cross_entropy(model.decode(enc.reshape(-1, K_SLOTS, D_LAT)), vals.reshape(-1))
        sel = roll[step_mask]
        dec_roll = F.cross_entropy(model.decode(sel), vals[:, 1:][step_mask])
        var_l, cov_l = _vicreg(sel.reshape(sel.shape[0], -1))
        loss = loss_mse1 + loss_roll + dec_enc + dec_roll + 0.01 * var_l + 0.02 * cov_l
        loss_nce = torch.zeros(())
        if cfg["infonce"] > 0:
            q = F.normalize(pred1[step_mask].reshape(sel.shape[0], -1), dim=-1)
            k = F.normalize(tgt[:, 1:][step_mask].reshape(sel.shape[0], -1), dim=-1)
            logits = q @ k.T / 0.1
            loss_nce = F.cross_entropy(logits, torch.arange(q.shape[0]))
            loss = loss + cfg["infonce"] * loss_nce
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(
                f"  {arm} seed={seed} step {step} loss {float(loss.detach()):.3f} "
                f"mse1 {float(loss_mse1.detach()):.4f} roll {float(loss_roll.detach()):.4f} "
                f"dec_roll {float(dec_roll.detach()):.3f} nce {float(loss_nce.detach()):.3f}",
                flush=True,
            )
    return model


@torch.no_grad()
def eval_arm(model: SegJepa, depth: int, n: int = 500) -> dict:
    model.eval()
    rng = random.Random(777_000 + depth)
    correct = 0
    left = n
    cosds = []
    while left:
        b = min(250, left)
        batch = gen_batch(rng, b, depth)
        enc = model.encoder(model.encoder.pooled(batch, model.long_seg))
        f0, f1 = enc[:, :-1].reshape(-1, K_SLOTS * D_LAT), enc[:, 1:].reshape(-1, K_SLOTS * D_LAT)
        cosds.append(float((1 - F.cosine_similarity(f0, f1, dim=-1)).mean()))
        roll = model.rollout(batch)
        pred = model.decode(roll[:, -1]).argmax(dim=-1)
        correct += int((pred == batch["values"][:, -1]).sum())
        left -= b
    return {"accuracy": correct / n, "enc_consec_cosdist": sum(cosds) / len(cosds)}


def run_synth(
    steps: int,
    seeds: list[int],
    arms: list[str],
    batch_n: int = 64,
    lr: float = 3e-3,
    eval_n: int = 500,
) -> dict:
    results: dict = {
        "steps": steps,
        "seeds": seeds,
        "arms": {},
        "config": {"arms": ARMS, "k_ctx": K_CTX},
    }
    for arm in arms:
        results["arms"][arm] = {}
        for seed in seeds:
            t0 = time.time()
            print(f"[synth {arm} seed={seed}] training...", flush=True)
            model = train_arm(seed, steps, batch_n, lr, arm)
            accs = {d: eval_arm(model, d, eval_n) for d in (2, 3, 6, 8)}
            row = {
                "params": sum(p.numel() for p in model.parameters()),
                "accuracy": {d: v["accuracy"] for d, v in accs.items()},
                "enc_consec_cosdist": {
                    d: round(v["enc_consec_cosdist"], 4) for d, v in accs.items()
                },
                "seconds": round(time.time() - t0, 1),
            }
            results["arms"][arm][str(seed)] = row
            print(
                f"[synth {arm} seed={seed}] acc={row['accuracy']} "
                f"cosdist={row['enc_consec_cosdist']} {row['seconds']}s",
                flush=True,
            )
    for arm in arms:
        for d in (6, 8):
            vals = [results["arms"][arm][str(s)]["accuracy"][d] for s in seeds]
            results["arms"][arm][f"mean_depth{d}"] = float(np.mean(vals))
    print("SYNTH_JSON " + json.dumps(results), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["real", "synth", "all"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="turn,toolcall")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--real-windows", type=int, default=96)
    ap.add_argument("--real-target-pairs", type=int, default=80)
    args = ap.parse_args()
    torch.set_num_threads(min(10, torch.get_num_threads()))
    print(f"device=cpu threads={torch.get_num_threads()} mode={args.mode}", flush=True)
    out: dict = {}
    if args.mode in ("real", "all"):
        out["real"] = run_real(args.real_windows, args.real_target_pairs)
    if args.mode in ("synth", "all"):
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        out["synth"] = run_synth(args.steps, seeds, arms, args.batch, args.lr, args.eval_n)
    print("RESULT_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
