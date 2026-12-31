#!/usr/bin/env python3
"""EXP-GOODVIEWS-T1: LeJEPA good vs bad vs NTP on Flickr30k caption quintets.

Text-only screen. BERT-T 11M from scratch, LeJEPA (SIGReg per-view, 1024 slices,
lambda=.02, Epps-Pulley 17 knots on [0,3], per stable_pretraining/lejepa MINIMAL),
3 arms at equal padded tokens/step (65536) and equal steps:
  good: 8 views (2 global 50-100% + 6 local 15-50%), views from different captions
        of the same group (image).
  bad : 8 views same spans/masks, all from ONE caption of the group.
  ntp : same encoder causal + tied softmax, batch 1024 x 64, readout mean-pool and
        [SEP] hidden state (conservative: gate uses best readout).
Mask 15% of kept tokens with [MASK] (id 32773). AdamW lr 5e-4 wd .05, warmup 10%,
cosine, bf16, grad clip 1.0, batch 256 groups (JEPA) / 1024 captions (NTP).
Metric on heldout 1000 groups: query cap1 vs mean(cap2..5) R@1/R@5, mutual 10-NN
between cap1 and cap2 sets, shuffled control.
"""
import argparse, gzip, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

PAD, CLS, SEP, MASK = 0, 1, 2, 32773
VOCAB = 32774
D = 256
MAXLEN = 64
VIEWLEN = 32
N_GLOBAL, N_VIEWS = 2, 8
BATCH_GROUPS = 256
BATCH_NTP = 1024
TOKENS_PER_STEP = BATCH_GROUPS * N_VIEWS * VIEWLEN  # 65536 == 1024*64
LAMB = 0.02


def load_data(path, tok):
    groups = []
    with gzip.open(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            caps = []
            for c in d["set"]:
                ids = tok.encode(c).ids[:MAXLEN]
                if ids:
                    caps.append(ids)
            if len(caps) >= 2:
                groups.append(caps)
    return groups


class Encoder(nn.Module):
    def __init__(self, vocab=VOCAB, d=D, layers=4, heads=4, mlp=1024, max_len=MAXLEN):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d, nhead=heads, dim_feedforward=mlp, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.apply(self._init)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.tok.weight.data[PAD].zero_()
        nn.init.normal_(self.pos.weight, std=0.02)
        self._causal = {}

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def causal_mask(self, L, device):
        key = (L, device)
        if key not in self._causal:
            m = torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)
            self._causal[key] = m
        return self._causal[key]

    def forward(self, ids, causal=False):
        B, L = ids.shape
        pad = ids == PAD
        x = self.tok(ids) + self.pos(torch.arange(L, device=ids.device))[None]
        mask = self.causal_mask(L, ids.device) if causal else None
        ckpt = self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, mask, pad, use_reentrant=False)
            else:
                x = layer(x, mask, pad)
        return self.norm(x)


class Projector(nn.Module):
    def __init__(self, d=D, out=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, 2048, bias=False), nn.BatchNorm1d(2048), nn.ReLU(inplace=True),
            nn.Linear(2048, 2048, bias=False), nn.BatchNorm1d(2048), nn.ReLU(inplace=True),
            nn.Linear(2048, out, bias=False), nn.BatchNorm1d(out),
        )

    def forward(self, x):
        return self.net(x)


class SIGReg(nn.Module):
    def __init__(self, knots=17, num_slices=1024, t_max=3.0):
        super().__init__()
        t = torch.linspace(0.0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[0] = dt
        w[-1] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", w * window)
        self.num_slices = num_slices

    def forward(self, proj):
        # proj: [V, B, K] float32 -> mean over V of per-view EP statistic
        V, B, K = proj.shape
        A = torch.randn(K, self.num_slices, device=proj.device, dtype=proj.dtype)
        A = A / A.norm(p=2, dim=0, keepdim=True)
        x = proj @ A  # [V, B, M]
        x_t = x.unsqueeze(-1) * self.t  # [V, B, M, T]
        err = (x_t.cos().mean(1) - self.phi).square() + x_t.sin().mean(1).square()
        stat = (err @ self.weights) * B  # [V, M]
        return stat.mean()


def jepa_batch(groups, arm, rng):
    ids = np.zeros((len(groups), N_VIEWS, VIEWLEN), dtype=np.int64)
    for gi, caps in enumerate(groups):
        nc = len(caps)
        if arm == "good":
            order = list(range(nc))
            rng.shuffle(order)
            cap_idx = [order[k % nc] for k in range(N_VIEWS)]
            rng.shuffle(cap_idx)
        else:
            c = rng.randrange(nc)
            cap_idx = [c] * N_VIEWS
        for v in range(N_VIEWS):
            toks = caps[cap_idx[v]]
            L = len(toks)
            if v < N_GLOBAL:
                n = max(1, int(round(rng.uniform(0.5, 1.0) * L)))
                if L >= 2:
                    n = max(2, n)
            else:
                n = max(1, int(round(rng.uniform(0.15, 0.5) * L)))
            n = min(n, L, VIEWLEN - 1)
            start = rng.randrange(0, L - n + 1)
            span = toks[start:start + n]
            row = [CLS]
            for t in span:
                row.append(MASK if rng.random() < 0.15 else t)
            ids[gi, v, :len(row)] = row
    return torch.from_numpy(ids)


def ntp_batch(groups, rng):
    ids = np.zeros((BATCH_NTP, MAXLEN), dtype=np.int64)
    for i in range(BATCH_NTP):
        caps = groups[rng.randrange(len(groups))]
        toks = caps[rng.randrange(len(caps))][:MAXLEN - 2]
        ids[i, 0] = CLS
        ids[i, 1:1 + len(toks)] = toks
        ids[i, 1 + len(toks)] = SEP
    t = torch.from_numpy(ids)
    inp = t[:, :-1]
    tgt = t[:, 1:]
    return inp, tgt


def build_eval(caps_list, maxlen=MAXLEN):
    ids = np.zeros((len(caps_list), maxlen), dtype=np.int64)
    last = np.zeros(len(caps_list), dtype=np.int64)
    for i, toks in enumerate(caps_list):
        toks = toks[:maxlen - 2]
        ids[i, 0] = CLS
        ids[i, 1:1 + len(toks)] = toks
        ids[i, 1 + len(toks)] = SEP
        last[i] = 1 + len(toks)
    return torch.from_numpy(ids), torch.from_numpy(last)


@torch.no_grad()
def embed_arm(model, arm, caps_list, bs=512):
    model.eval()
    dev = next(model.parameters()).device
    ids, last = build_eval(caps_list)
    out_cls, out_mean, out_sep = [], [], []
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs].to(dev)
        l = last[i:i + bs].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            h = model(b, causal=(arm == "ntp"))
        h = h.float()
        nz = (b != PAD)
        out_cls.append(h[:, 0])
        out_mean.append((h * nz.unsqueeze(-1)).sum(1) / nz.sum(1, keepdim=True))
        idx = l.view(-1, 1, 1).expand(-1, 1, h.size(-1))
        out_sep.append(h.gather(1, idx).squeeze(1))
    return torch.cat(out_cls), torch.cat(out_mean), torch.cat(out_sep)


def metrics(q, t, seed=0):
    q = F.normalize(q, dim=1)
    t = F.normalize(t, dim=1)
    sim = q @ t.T
    n = q.size(0)
    ar = torch.arange(n, device=q.device)
    r1 = (sim.argmax(1) == ar).float().mean().item()
    top5 = sim.topk(5, dim=1).indices
    r5 = (top5 == ar[:, None]).any(1).float().mean().item()
    # shuffled control
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).to(q.device)
    r1s = (sim[:, perm].argmax(1) == ar).float().mean().item()
    return r1, r5, r1s


def mutual10(a, b):
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    s = a @ b.T
    n = a.size(0)
    ar = torch.arange(n, device=a.device)
    ta = s.topk(10, dim=1).indices
    tb = s.T.topk(10, dim=1).indices
    hit_a = (ta == ar[:, None]).any(1)
    hit_b = (tb == ar[:, None]).any(1)
    top10 = ((hit_a.float() + hit_b.float()) / 2).mean().item()
    mut = (hit_a & hit_b).float().mean().item()
    return top10, mut


def evaluate(model, arm, held):
    # held: list of 1000 groups; query = cap0, target = mean(cap1..4)
    net = model.encoder if arm in ("good", "bad") else model
    q_caps = [g[0] for g in held]
    t_caps = [g[1] for g in held]
    rest_caps = []
    for g in held:
        rest = g[1:5] if len(g) >= 5 else g[1:]
        for c in rest:
            rest_caps.append(c)
    res = {}
    readouts = {"cls": None, "mean": None, "sep": None}
    cls_q, mean_q, sep_q = embed_arm(net, arm, q_caps)
    cls_t1, mean_t1, sep_t1 = embed_arm(net, arm, t_caps)
    cls_r, mean_r, sep_r = embed_arm(net, arm, rest_caps)
    # mean target embedding over rest captions per group
    sizes = [len(g[1:5]) if len(g) >= 5 else len(g) - 1 for g in held]
    offsets = np.cumsum([0] + sizes)
    for name, qv, rv in (("cls", cls_q, cls_r), ("mean", mean_q, mean_r), ("sep", sep_q, sep_r)):
        tv = torch.stack([rv[offsets[i]:offsets[i + 1]].mean(0) for i in range(len(held))])
        r1, r5, r1s = metrics(qv, tv)
        res[name] = {"R@1": round(100 * r1, 2), "R@5": round(100 * r5, 2), "shuf_R@1": round(100 * r1s, 2)}
    for name, a, b in (("cls", cls_q, cls_t1), ("mean", mean_q, mean_t1), ("sep", sep_q, sep_t1)):
        top10, mut = mutual10(a, b)
        res[name]["nn10"] = round(100 * top10, 2)
        res[name]["mutual10"] = round(100 * mut, 2)
    model.train()
    return res


def make_opt(model):
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in n:
            nodecay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.05},
        {"params": nodecay, "weight_decay": 0.0},
    ], lr=5e-4, betas=(0.9, 0.999), eps=1e-8)


def train_arm(arm, train_groups, held, total_tokens, eval_tokens, seed, out_path, all_results, tag=""):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if arm in ("good", "bad"):
        model = nn.Module()
        model.encoder = Encoder()
        model.projector = Projector()
        sigreg = SIGReg()
        opt = make_opt(model)
    else:
        model = Encoder()
        opt = make_opt(model)
    model = model.cuda()
    if arm in ("good", "bad"):
        sigreg = sigreg.cuda()
    nparams = sum(p.numel() for p in model.parameters())
    steps = int(round(total_tokens / TOKENS_PER_STEP))
    eval_steps = sorted(set(int(round(t / TOKENS_PER_STEP)) for t in eval_tokens if t <= total_tokens))
    warmup = max(1, int(0.1 * steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(seed * 1000 + (0 if arm == "good" else 1 if arm == "bad" else 2))
    order = list(range(len(train_groups)))
    ptr = 0
    model.train()
    t0 = time.time()
    tok_seen = 0
    log = {"arm": arm, "seed": seed, "params": nparams, "steps": steps,
           "tokens_per_step": TOKENS_PER_STEP, "eval": {}, "loss": []}
    m0 = evaluate(model, arm, held)
    log["eval"]["0M"] = m0
    all_results[f"{arm}{tag}_s{seed}_0M"] = m0
    print(f"[{arm}{tag} s{seed}] EVAL init {json.dumps(m0)}", flush=True)
    acc = {"loss": 0.0, "inv": 0.0, "sig": 0.0, "n": 0}
    for step in range(steps):
        if ptr + BATCH_GROUPS > len(order):
            rng.shuffle(order)
            ptr = 0
        idx = order[ptr:ptr + BATCH_GROUPS]
        ptr += BATCH_GROUPS
        opt.zero_grad(set_to_none=True)
        if arm in ("good", "bad"):
            batch = jepa_batch([train_groups[i] for i in idx], arm, rng)
            ids = batch.cuda()  # [B, V, L]
            B, V, L = ids.shape
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.encoder(ids.reshape(B * V, L))
                emb = h[:, 0]
                proj = model.projector(emb).reshape(B, V, -1).transpose(0, 1).float()  # [V,B,K]
            inv = (proj[:N_GLOBAL].mean(0).unsqueeze(0) - proj).square().mean()
            sig = sigreg(proj)
            loss = LAMB * sig + (1.0 - LAMB) * inv
            loss.backward()
            acc["loss"] += loss.item(); acc["inv"] += inv.item(); acc["sig"] += sig.item(); acc["n"] += 1
        else:
            inp, tgt = ntp_batch(train_groups, rng)
            inp = inp.cuda(); tgt = tgt.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(inp, causal=True)
            h_flat = h.reshape(-1, D)
            tf_all = tgt.reshape(-1)
            valid = tf_all != PAD
            h_leaf = h_flat[valid].detach().requires_grad_(True)
            tf = tf_all[valid]
            npos = h_leaf.size(0)
            tot = 0.0
            w = model.tok.weight
            for ci in range(0, npos, 1024):
                hc = h_leaf[ci:ci + 1024]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = (hc @ w.T).float()
                lc = F.cross_entropy(logits, tf[ci:ci + 1024], reduction="sum") / npos
                lc.backward()
                tot += lc.item()
                del hc, logits, lc
            g = torch.zeros_like(h_flat)
            g[valid] = h_leaf.grad
            h.backward(g.reshape(h.shape))
            loss = tot
            acc["loss"] += loss; acc["inv"] += 0.0; acc["sig"] += 0.0; acc["n"] += 1
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tok_seen += TOKENS_PER_STEP
        if (step + 1) % 50 == 0 or step == steps - 1:
            dt = time.time() - t0
            el = {"step": step + 1, "tokens": tok_seen,
                  "loss": round(acc["loss"] / acc["n"], 4),
                  "inv": round(acc["inv"] / acc["n"], 4),
                  "sig": round(acc["sig"] / acc["n"], 3),
                  "grad_norm": round(float(gn), 3),
                  "tok_s": int(tok_seen / dt)}
            log["loss"].append(el)
            print(f"[{arm}{tag} s{seed}] step {step+1}/{steps} tok {tok_seen/1e6:.1f}M "
                  f"loss {el['loss']} inv {el['inv']} sig {el['sig']} gn {el['grad_norm']} "
                  f"tok/s {el['tok_s']} mem {torch.cuda.memory_allocated()/2**30:.2f}G", flush=True)
            acc = {"loss": 0.0, "inv": 0.0, "sig": 0.0, "n": 0}
        if (step + 1) in eval_steps:
            m = evaluate(model, arm, held)
            log["eval"][f"{tok_seen/1e6:.0f}M"] = m
            print(f"[{arm}{tag} s{seed}] EVAL {tok_seen/1e6:.0f}M {json.dumps(m)}", flush=True)
            torch.cuda.empty_cache()
            key = f"{arm}{tag}_s{seed}_{int(tok_seen/1e6)}M"
            all_results[key] = m
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=1)
    del model
    torch.cuda.empty_cache()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/sehaxe/dormouse2/train/data-goodviews/flickr30k_captions_quintets.jsonl.gz")
    ap.add_argument("--tok", default="/home/sehaxe/dormouse2/train/tokenizer32k_special.json")
    ap.add_argument("--arms", default="good,bad,ntp")
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--eval-tokens", default="60000000,200000000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="/home/sehaxe/dormouse2/wt-v3/research/goodviews_t1_results.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tok)
    groups = load_data(args.data, tok)
    held = groups[-1000:]
    train_groups = groups[:-1000]
    print(f"loaded {len(groups)} groups: train {len(train_groups)}, heldout {len(held)}", flush=True)
    if args.smoke:
        args.tokens = 65536 * 3
        args.eval_tokens = "65536"
    eval_tokens = [int(x) for x in args.eval_tokens.split(",")]
    all_results = {}
    if os.path.exists(args.out) and not args.smoke:
        try:
            all_results = json.load(open(args.out))
        except Exception:
            all_results = {}
    logs = {}
    for arm in args.arms.split(","):
        logs[arm] = train_arm(arm, train_groups, held, args.tokens, eval_tokens,
                              args.seed, args.out, all_results, args.tag)
    print("FINAL", json.dumps(all_results), flush=True)


if __name__ == "__main__":
    main()
