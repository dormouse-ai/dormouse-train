"""TTT-Linear vs linear attention vs KDA-like gated delta,
long-stream associative recall (CPU, research-grade).

Paper: Sun et al., "Learning to (Learn at Test Time): RNNs with Expressive Hidden
States", arXiv:2407.04620 (HTML v4 read this session; see research/TTT-LINEAR.md
for verified-vs-summary labels). Core math implemented here:

  inner loss   l(W; x) = || W (thetaK x) - thetaV x ||^2          (Eq. 4; sum scale)
  update       W_t = W_{t-1} - eta(x_t) * grad l(W_{t'}; x_t), grad = 2 (W k - v) k^T
  output       z_t = W_t (thetaQ x_t)                              (Eq. 5, update-then-read)
  mini-batch   grads inside a chunk of b=16 are taken at the chunk-start W (Sec. 2.4)
  dual form    chunk outputs/W_end via matmuls, no materialised grads (Sec. 2.5, Eq. 7-8)
  eta(x)       = eta_base * sigmoid(theta_lr . x), eta_base = 1 for TTT-Linear (Sec. 2.7)
  W0           learnable init (Sec. 2.7); f_lin(x) = W x (square)
Simplifications vs the paper (labelled, all arms share the outer shell):
  * f has NO LayerNorm+residual bolt-on (paper Sec. 2.7: f = x + LN(f_res(x));
    their Table 1 ablation ranks it the second-biggest gain). Omitted so the
    dual form stays the exact Sec. 2.5 algebra; biases against TTT.
  * views are unit-normalised instead (all arms: k, q, v on the sphere). With
    the sum-scale loss and eta_base = 1 the per-write TTT step is O(1) as in
    the paper's learned-scale regime (their MSE-mean code sketch absorbs the
    1/D differently; summary-level detail). Standing in for LN scale control;
    smoke showed unnormalised views give lin CE~56 at init vs gated ~5.8, and
    ||k||^2=D scaling makes mini-batch TTT overshoot (flat loss).
  * single head, state D x D (D=128); no Mamba short-conv backbone (the pair-token
    format below makes neighbouring-token mixing unnecessary).
  * read-only query: the probe token does not trigger an inner update (every arm
    reads with its frozen end-of-stream state). Paper decode would update first.

Task (synthetic KV stream, query after stream):
  A stream item is a PAIR (key, value): one recurrence position whose input vector
  is x = [embK(key); embV(value)] (dim 128). In LM-token accounting one pair is
  2 tokens (key token + value token), so a 32768-token stream is 16384 pairs + a
  query. Per sequence a fresh random bijection sigma: keys -> values is drawn;
  pair i is (k_i, sigma(k_i)) with k_i iid over 192 keys (repeats overwrite with a
  CONSISTENT value). Training: retrieve sigma at 16 sampled present keys after the
  stream (read-only queries) + optional pair-position CE aux (default 0.1, all arms).
  Eval: recall@1 over ALL present keys after streams of 4k/16k/32k tokens,
  stratified by last-occurrence gap. Chance = 1/192.
  Geometry note (measured in smoke): at K=256 keys / D=64 the LS readout of ANY
  D x D state is below the argmax noise floor (all arms at chance even with oracle
  projections), so K=192 / D=128 (ratio 1.5) is used: a least-squares state can
  recall, a plain accumulated sum generally cannot do so as cleanly.

Arms (matched state D x D floats = 16384; matched params up to gate vectors, printed):
  ttt    TTT-Linear above. Training/prefill = dual form (b=16); inference also run
         in sequential form (chunk-frozen grads, loop) and the two are compared.
         An online-grad sequential variant (grad at current W) is reported as a
         diagnostic of chunk semantics, not gated.
  lin    linear attention with FIXED decay: S <- alpha S + v k^T, z = S q,
         alpha = 0.999 per pair (buffer, not learned). This is the batch-GD limit
         of TTT (paper Theorem 1) plus decay.
  gated  KDA-like simplified gated delta rule (LABEL: simplification of production
         src/dormouse_train/model/kda.py): scalar per-token decay a_t=sigmoid(w_a.x)
         and write gate b_t=sigmoid(w_b.x); S <- a_t S; e = v - S k;
         S <- S + b_t * e k^T / (||k||^2 + 1e-6) (k-normalised delta write,
         DeltaNet convention); z = S q. Production KDA instead has per-head decay
         (low-rank a-projection), per-head beta, short conv, output gate+norm,
         multi-head chunkwise WY form. None of that is in this arm.

Pre-declared gates (printed by the run):
  G1 recall@1(TTT) >= recall@1(gated) + 0.10 at 16k tokens AND + 0.15 at 32k tokens
  G2 sequential-vs-dual TTT output rel err <= 1e-3 (at 4k tokens, trained weights)
  G3 inference ms/token at 32k tokens measured per arm (sequential form, batch 1;
     TTT also dual/prefill form)
Diagnostics if gates fail: least-squares oracle W* per arm (same trained views/head,
best possible linear state) bounds what any D x D state could recall; TTT ||W_t||,
inner-loss and eta traces over a 32k stream; gap-stratified recall.

No production code is touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/ttt_proto.py --steps 500 --seeds 0
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from torch import nn
from torch.nn import functional as F

N_KEYS = 192
N_VALS = 192
D_EMB = 128
D = 128  # recurrent state dim per head; state is D x D for every arm
D_IN = 2 * D_EMB
TTT_CHUNK = 16
LIN_ALPHA = 0.999


# --------------------------------------------------------------------------- data
def gen_stream(gen: torch.Generator, batch: int, pairs: int) -> dict[str, torch.Tensor]:
    """Per-sequence random bijection sigma and iid pair keys; values = sigma(key)."""
    perm = torch.argsort(torch.rand(batch, N_VALS, generator=gen), dim=1)  # sigma[b, key]
    keys = torch.randint(0, N_KEYS, (batch, pairs), generator=gen)
    vals = perm.gather(1, keys)
    return {"keys": keys, "vals": vals, "sigma": perm}


def present_and_last(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """present [B,K] bool and last occurrence position [B,K] (amax scatter)."""
    b, p = keys.shape
    pos = torch.arange(p).unsqueeze(0).expand(b, p)
    last = torch.full((b, N_KEYS), -1, dtype=torch.long)
    last.scatter_reduce_(1, keys, pos, reduce="amax", include_self=True)
    return last >= 0, last


# --------------------------------------------------------------------------- model shell
class RecallShell(nn.Module):
    """Shared embeddings/views/head; arm supplies the recurrence."""

    def __init__(self) -> None:
        super().__init__()
        self.emb_k = nn.Embedding(N_KEYS, D_EMB)
        self.emb_v = nn.Embedding(N_VALS, D_EMB)
        self.proj_k = nn.Linear(D_IN, D, bias=False)
        self.proj_v = nn.Linear(D_IN, D, bias=False)
        self.proj_q = nn.Linear(D_IN, D, bias=False)
        self.head = nn.Linear(D, N_VALS)

    def pair_x(self, keys: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.emb_k(keys), self.emb_v(vals)], dim=-1)

    def query_x(self, keys: torch.Tensor) -> torch.Tensor:
        zero = torch.zeros(*keys.shape, D_EMB, dtype=self.emb_k.weight.dtype)
        return torch.cat([self.emb_k(keys), zero.to(keys.device)], dim=-1)

    def views(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = F.normalize(self.proj_k(x), dim=-1)
        v = F.normalize(self.proj_v(x), dim=-1)
        q = F.normalize(self.proj_q(x), dim=-1)
        return k, v, q

    def read_logits(self, state: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """state [B,D,D] (v x k), q [B,...,D] -> logits [B,...,N_VALS] (last dims broadcast)."""
        z = torch.einsum("bde,b...e->b...d", state, q)
        return self.head(z)


class TTTArm(RecallShell):
    """TTT-Linear, mini-batch b=16. Dual form for training/prefill; sequential loop for decode."""

    def __init__(self) -> None:
        super().__init__()
        self.w0 = nn.Parameter(torch.randn(D, D) * 0.05)  # summary: init not stated in paper text
        self.lr_gate = nn.Linear(D_IN, 1)  # eta(x) = sigmoid(.) * eta_base(=1)

    def _eta(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.lr_gate(x).squeeze(-1))  # [B,T]

    def dual(
        self, x: torch.Tensor, chunk: int = TTT_CHUNK, trace: bool = False, detach_every: int = 0
    ):
        """Training/prefill form (Sec. 2.5). Returns (pair outputs [B,T,D], W_end, stats)."""
        b, t, _ = x.shape
        k, v, q = self.views(x)
        eta = self._eta(x)
        w = self.w0.expand(b, D, D)
        outs, stats = [], {"w_norm": [], "inner_loss": [], "eta_mean": []}
        scale = 2.0  # grad of sum-scale ||Wk - v||^2
        for ci, s0 in enumerate(range(0, t, chunk)):
            s1 = min(t, s0 + chunk)
            kc, vc, qc, ec = k[:, s0:s1], v[:, s0:s1], q[:, s0:s1], eta[:, s0:s1]
            err = torch.einsum("bde,bte->btd", w, kc) - vc  # W_start k - v
            if trace:
                stats["inner_loss"].append(float((err.pow(2).mean(dim=-1)).mean().detach()))
                stats["eta_mean"].append(float(ec.mean().detach()))
            m = qc @ kc.transpose(-1, -2)  # [B,bc,bc] q_s . k_r
            mask = torch.tril(torch.ones(s1 - s0, s1 - s0, device=x.device))
            mn = m * mask * ec.unsqueeze(1) * scale
            outs.append(torch.einsum("bde,bte->btd", w, qc) - mn @ err)
            w = w - scale * torch.einsum("btd,bte->bde", err * ec.unsqueeze(-1), kc)
            if detach_every and (ci + 1) * chunk % detach_every == 0 and s1 < t:
                w = w.detach()  # TBPTT: forward exact, gradient truncated (training only)
            if trace:
                stats["w_norm"].append(float(w.norm(dim=(-1, -2)).mean().detach()))
        return torch.cat(outs, dim=1), w, stats

    def sequential(self, x: torch.Tensor, chunk: int = TTT_CHUNK, online: bool = False):
        """Decode form, token loop. online=False replicates mini-batch semantics exactly
        (errs frozen at chunk-start W); online=True takes grads at the current W."""
        b, t, _ = x.shape
        k, v, q = self.views(x)
        eta = self._eta(x)
        w = self.w0.expand(b, D, D).clone()
        outs = []
        scale = 2.0  # grad of sum-scale ||Wk - v||^2
        if online:
            spans = [(i, i + 1) for i in range(t)]
        else:
            spans = [(s0, min(t, s0 + chunk)) for s0 in range(0, t, chunk)]
        for s0, s1 in spans:
            if not online:
                err_frozen = torch.einsum("bde,bte->btd", w, k[:, s0:s1]) - v[:, s0:s1]
            for i in range(s0, s1):
                if online:
                    err_i = torch.einsum("bde,be->bd", w, k[:, i]) - v[:, i]
                else:
                    err_i = err_frozen[:, i - s0]
                w = w - scale * eta[:, i].view(b, 1, 1) * torch.einsum("bd,be->bde", err_i, k[:, i])
                outs.append(torch.einsum("bde,be->bd", w, q[:, i]))
        return torch.stack(outs, dim=1), w

    def query_logits(self, state: torch.Tensor, qkeys: torch.Tensor) -> torch.Tensor:
        q = self.proj_q(self.query_x(qkeys))
        return self.read_logits(state, q)

    def process(
        self, x: torch.Tensor, form: str = "dual", online: bool = False, detach_every: int = 0
    ):
        if form == "dual":
            out, w, _ = self.dual(x, detach_every=detach_every)
            return out, w
        return self.sequential(x, online=online)


class LinArm(RecallShell):
    """Linear attention, fixed decay alpha (buffer). Sequential form is exact."""

    def __init__(self) -> None:
        super().__init__()
        self.s0 = nn.Parameter(torch.zeros(D, D))
        self.register_buffer("alpha", torch.tensor(LIN_ALPHA))

    def process(
        self, x: torch.Tensor, form: str = "seq", online: bool = False, detach_every: int = 0
    ):
        b, t, _ = x.shape
        k, v, q = self.views(x)
        s = self.s0.expand(b, D, D).clone()
        outs = []
        for i in range(t):
            if detach_every and i > 0 and i % detach_every == 0:
                s = s.detach()
            s = self.alpha * s + torch.einsum("bd,be->bde", v[:, i], k[:, i])
            outs.append(torch.einsum("bde,be->bd", s, q[:, i]))
        return torch.stack(outs, dim=1), s

    def query_logits(self, state: torch.Tensor, qkeys: torch.Tensor) -> torch.Tensor:
        return self.read_logits(state, self.proj_q(self.query_x(qkeys)))


class GatedArm(RecallShell):
    """Simplified gated delta rule (scalar gates, k-normalised write). See docstring."""

    def __init__(self) -> None:
        super().__init__()
        self.s0 = nn.Parameter(torch.zeros(D, D))
        self.gate_a = nn.Linear(D_IN, 1)
        self.gate_b = nn.Linear(D_IN, 1)
        nn.init.constant_(
            self.gate_a.bias, 5.0
        )  # alpha ~ 0.993 at init (horizon ~150 pairs; smoke at 2.0 forgot in ~8 pairs)
        nn.init.constant_(self.gate_b.bias, 0.0)  # beta ~ 0.5 at init

    def process(
        self, x: torch.Tensor, form: str = "seq", online: bool = False, detach_every: int = 0
    ):
        b, t, _ = x.shape
        k, v, q = self.views(x)
        a = torch.sigmoid(self.gate_a(x).squeeze(-1))  # [B,T]
        beta = torch.sigmoid(self.gate_b(x).squeeze(-1))
        s = self.s0.expand(b, D, D).clone()
        outs = []
        for i in range(t):
            if detach_every and i > 0 and i % detach_every == 0:
                s = s.detach()
            s = a[:, i].view(b, 1, 1) * s
            e = v[:, i] - torch.einsum("bde,be->bd", s, k[:, i])
            denom = k[:, i].pow(2).sum(dim=-1, keepdim=True) + 1e-6
            step = (beta[:, i] / denom.squeeze(-1)).view(b, 1, 1)
            s = s + step * torch.einsum("bd,be->bde", e, k[:, i])
            outs.append(torch.einsum("bde,be->bd", s, q[:, i]))
        self.last_ab = (float(a.detach().mean()), float(beta.detach().mean()))
        return torch.stack(outs, dim=1), s

    def query_logits(self, state: torch.Tensor, qkeys: torch.Tensor) -> torch.Tensor:
        return self.read_logits(state, self.proj_q(self.query_x(qkeys)))


ARMS = {"ttt": TTTArm, "lin": LinArm, "gated": GatedArm}


# --------------------------------------------------------------------------- training
def train_arm(
    arm: str,
    seed: int,
    steps: int,
    batch: int,
    pairs: int,
    lr: float,
    aux_weight: float,
    q_train: int = 16,
    detach_every: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    model = ARMS[arm]()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        gen = torch.Generator().manual_seed(seed * 1_000_003 + step)  # same stream all arms
        data = gen_stream(gen, batch, pairs)
        x = model.pair_x(data["keys"], data["vals"])
        out, state = model.process(
            x, form="dual" if arm == "ttt" else "seq", detach_every=detach_every
        )
        # query loss: sampled present keys (via random pair positions), read-only
        pos = torch.randint(0, pairs, (batch, q_train), generator=gen)
        qkeys = data["keys"].gather(1, pos)
        qtgt = data["sigma"].gather(1, qkeys)
        loss = F.cross_entropy(
            model.query_logits(state, qkeys).reshape(-1, N_VALS), qtgt.reshape(-1)
        )
        if aux_weight > 0:
            loss = loss + aux_weight * F.cross_entropy(
                model.head(out).reshape(-1, N_VALS), data["vals"].reshape(-1)
            )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"  {arm} seed={seed} step {step} loss {float(loss.detach()):.4f}", flush=True)
    return model


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_recall(model: nn.Module, tokens: int, n_seqs: int, batch: int, form: str = "auto") -> dict:
    """recall@1 over all present keys after a `tokens`-long stream; gap buckets in pairs."""
    pairs = tokens // 2
    gen = torch.Generator().manual_seed(777_000 + tokens)  # same eval set all arms/seeds
    correct = total = 0
    buckets: dict[str, list[int]] = {
        "gap<=512": [0, 0],
        "512<gap<=2048": [0, 0],
        "gap>2048": [0, 0],
    }
    done = 0
    while done < n_seqs:
        b = min(batch, n_seqs - done)
        data = gen_stream(gen, b, pairs)
        x = model.pair_x(data["keys"], data["vals"])
        use_form = form
        if use_form == "auto":
            use_form = "dual" if isinstance(model, TTTArm) else "seq"
        _, state = model.process(x, form=use_form)
        all_keys = torch.arange(N_KEYS).unsqueeze(0).expand(b, N_KEYS)
        logits = model.query_logits(state, all_keys)  # [B,K,V]
        pred = logits.argmax(dim=-1)
        tgt = data["sigma"]
        present, last = present_and_last(data["keys"])
        gap = (pairs - 1) - last  # pairs since last occurrence at stream end
        hit = (pred == tgt) & present
        correct += int(hit.sum())
        total += int(present.sum())
        for name, m in (
            ("gap<=512", gap <= 512),
            ("512<gap<=2048", (gap > 512) & (gap <= 2048)),
            ("gap>2048", gap > 2048),
        ):
            sel = present & m
            buckets[name][0] += int(hit[sel].sum()) if bool(sel.any()) else 0
            buckets[name][1] += int(sel.sum())
        done += b
    return {
        "recall@1": correct / max(total, 1),
        "n": total,
        "by_gap": {k: (v[0] / v[1] if v[1] else None) for k, v in buckets.items()},
        "by_gap_n": {k: v[1] for k, v in buckets.items()},
    }


@torch.no_grad()
def ttt_equivalence(model: TTTArm, tokens: int = 4096, batch: int = 8) -> dict:
    pairs = tokens // 2
    gen = torch.Generator().manual_seed(777_000 + tokens)
    data = gen_stream(gen, batch, pairs)
    x = model.pair_x(data["keys"], data["vals"])
    out_dual, w_dual, _ = model.dual(x)
    out_seq, w_seq = model.sequential(x, online=False)
    out_online, _ = model.sequential(x, online=True)

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / (b.norm() + 1e-12))

    all_keys = torch.arange(N_KEYS).unsqueeze(0).expand(batch, N_KEYS)
    q_dual = model.query_logits(w_dual, all_keys)
    q_seq = model.query_logits(w_seq, all_keys)
    return {
        "rel_err_pairs_dual_vs_seq": rel(out_dual, out_seq),
        "rel_err_querylogits_dual_vs_seq": rel(q_dual, q_seq),
        "rel_err_online_vs_dual_pairs": rel(out_online, out_dual),
        "tokens": tokens,
    }


@torch.no_grad()
def oracle_ls_recall(model: nn.Module, tokens: int = 32768, n_seqs: int = 4) -> float:
    """Best possible D x D linear state for this arm's trained views: W* = argmin sum ||Wk-v||^2."""
    pairs = tokens // 2
    gen = torch.Generator().manual_seed(777_000 + tokens)
    data = gen_stream(gen, n_seqs, pairs)
    x = model.pair_x(data["keys"], data["vals"])
    k, v, _ = model.views(x)
    correct = total = 0
    for b in range(n_seqs):
        sol = torch.linalg.lstsq(k[b], v[b]).solution  # [Dk, Dv]; K @ sol ~ V
        w_best = sol.transpose(0, 1)  # [Dv, Dk]
        all_keys = torch.arange(N_KEYS).unsqueeze(0)
        q = model.proj_q(model.query_x(all_keys))  # [1,K,D]
        logits = model.head(torch.einsum("ed,kd->ke", w_best, q[0]))
        present, _ = present_and_last(data["keys"][b : b + 1])
        hit = (logits.argmax(dim=-1) == data["sigma"][b]) & present[0]
        correct += int(hit.sum())
        total += int(present.sum())
    return correct / max(total, 1)


@torch.no_grad()
def ttt_trace(model: TTTArm, tokens: int = 32768) -> dict:
    pairs = tokens // 2
    gen = torch.Generator().manual_seed(777_000 + tokens)
    data = gen_stream(gen, 1, pairs)
    x = model.pair_x(data["keys"], data["vals"])
    _, w, stats = model.dual(x, trace=True)
    return {
        "w_norm_first_chunk": stats["w_norm"][0],
        "w_norm_last_chunk": stats["w_norm"][-1],
        "inner_loss_first": stats["inner_loss"][0],
        "inner_loss_last": stats["inner_loss"][-1],
        "eta_mean_first": stats["eta_mean"][0],
        "eta_mean_last": stats["eta_mean"][-1],
        "final_w_norm": float(w.norm(dim=(-1, -2)).mean()),
    }


@torch.no_grad()
def time_inference(
    model: nn.Module, arm: str, tokens: int = 32768, reps: int = 3, form: str = "seq"
) -> dict:
    pairs = tokens // 2
    gen = torch.Generator().manual_seed(42)
    data = gen_stream(gen, 1, pairs)
    x = model.pair_x(data["keys"], data["vals"])
    model.eval()
    model.process(x, form=("dual" if form == "dual" else "seq"))  # warmup
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model.process(x, form=("dual" if form == "dual" else "seq"))
        times.append((time.perf_counter() - t0) * 1e3)
    ms = sorted(times)[len(times) // 2]
    return {
        "ms_per_pair_position": ms / pairs,
        "ms_per_token": ms / tokens,
        "total_ms_median": ms,
        "form": form,
        "reps": reps,
    }


def param_arithmetic(arm: str, model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    state_elems = D * D
    return {
        "arm": arm,
        "params_total": total,
        "state_elems": state_elems,
        "state_bytes_fp32": state_elems * 4,
        "emb_params": 2 * N_KEYS * D_EMB,
        "view_params": 3 * D * D_IN,
        "head_params": D * N_VALS + N_VALS,
        "arm_extra_params": total - (2 * N_KEYS * D_EMB + 3 * D * D_IN + D * N_VALS + N_VALS),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument(
        "--pairs", type=int, default=256, help="training pairs per sequence (512 tokens)"
    )
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument(
        "--detach-every",
        type=int,
        default=0,
        help="TBPTT truncation in pairs (training only); 0 = exact",
    )
    ap.add_argument("--arms", default="ttt,lin,gated")
    ap.add_argument("--lengths", default="4096,16384,32768")
    ap.add_argument("--eval-seqs", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lengths = [int(s) for s in args.lengths.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    torch.set_num_threads(min(10, torch.get_num_threads()))
    print(
        f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds} "
        f"batch={args.batch} train_pairs={args.pairs} aux={args.aux_weight}",
        flush=True,
    )
    results: dict = {
        "steps": args.steps,
        "batch": args.batch,
        "train_pairs": args.pairs,
        "lr": args.lr,
        "aux_weight": args.aux_weight,
        "seeds": seeds,
        "lengths_tokens": lengths,
        "D": D,
        "n_keys": N_KEYS,
        "lin_alpha": LIN_ALPHA,
        "ttt_chunk": TTT_CHUNK,
        "detach_every": args.detach_every,
        "arms": {},
    }
    models: dict[str, nn.Module] = {}
    for arm in arms:
        results["arms"][arm] = {}
        agg: dict[str, list[float]] = {str(L): [] for L in lengths}
        for seed in seeds:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            model = train_arm(
                arm,
                seed,
                args.steps,
                args.batch,
                args.pairs,
                args.lr,
                args.aux_weight,
                detach_every=args.detach_every,
            )
            model.eval()
            if seed == seeds[0]:
                models[arm] = model
                results["arms"][arm]["param_arithmetic"] = param_arithmetic(arm, model)
                print(f"  params: {results['arms'][arm]['param_arithmetic']}", flush=True)
            ev = {}
            for L in lengths:
                r = eval_recall(model, L, args.eval_seqs, 32)
                ev[str(L)] = r
                agg[str(L)].append(r["recall@1"])
                gaps = {k: (round(v, 4) if v is not None else None) for k, v in r["by_gap"].items()}
                print(
                    f"[{arm} seed={seed}] tokens={L} recall@1={r['recall@1']:.4f} "
                    f"n={r['n']} by_gap={gaps}",
                    flush=True,
                )
            extra: dict = {}
            if arm == "ttt":
                extra["equivalence"] = ttt_equivalence(model)
                extra["trace_32k"] = ttt_trace(model)
                print(f"  equivalence: {extra['equivalence']}", flush=True)
                print(f"  trace32k: {extra['trace_32k']}", flush=True)
            if arm == "gated":
                extra["gate_means_last_train_batch"] = getattr(model, "last_ab", None)
            extra["oracle_ls_recall_32k"] = oracle_ls_recall(model, tokens=32768, n_seqs=4)
            extra["seconds"] = round(time.time() - t0, 1)
            print(
                f"  oracle-LS recall@32k={extra['oracle_ls_recall_32k']:.4f} ({extra['seconds']}s)",
                flush=True,
            )
            results["arms"][arm][str(seed)] = {"eval": ev, **extra}
        results["arms"][arm]["mean_recall"] = {L: sum(v) / len(v) for L, v in agg.items()}

    # cost (first-seed models) + gates
    costs: dict = {}
    for arm, model in models.items():
        costs[arm] = {"sequential": time_inference(model, arm, form="seq")}
        print(f"cost {arm} sequential: {costs[arm]['sequential']}", flush=True)
        if arm == "ttt":
            costs[arm]["dual"] = time_inference(model, arm, form="dual", reps=3)
            print(f"cost {arm} dual: {costs[arm]['dual']}", flush=True)
    results["cost_32k_batch1_cpu"] = costs

    def mean_rec(arm: str, L: int) -> float:
        return results["arms"][arm]["mean_recall"][str(L)]

    gates: dict = {}
    if "ttt" in models and "gated" in models:
        for L, need in ((16384, 0.10), (32768, 0.15)):
            if str(L) in results["arms"]["ttt"]["mean_recall"]:
                d = mean_rec("ttt", L) - mean_rec("gated", L)
                gates[f"G1_delta_{L}"] = {"delta": d, "need": need, "pass": bool(d >= need)}
    if "ttt" in models:
        eq = results["arms"]["ttt"][str(seeds[0])]["equivalence"]
        gates["G2_equivalence"] = {
            "rel_err_querylogits": eq["rel_err_querylogits_dual_vs_seq"],
            "need_max": 1e-3,
            "pass": bool(eq["rel_err_querylogits_dual_vs_seq"] <= 1e-3),
        }
    results["gates"] = gates
    print(f"GATES {json.dumps(gates)}", flush=True)
    print(
        "MEAN_RECALL " + json.dumps({a: results["arms"][a]["mean_recall"] for a in arms}),
        flush=True,
    )
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
