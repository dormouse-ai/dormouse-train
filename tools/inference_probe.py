"""R40 decisive inference probe (spec: RESEARCH50-inference-stack.md section 6/8).

Measures on the frozen 193.5M fix3 checkpoint, read-only imports from the
integrated wt-v3 tree (no src edits):
  1. verify cost w_hat(m), m=2..6  (dense batched forward + packed-loop stand-in)
  2. on-policy n-gram-draft acceptance alpha (heldout.bin prompts, greedy)
  3. EAGLE linear-probe headroom (PROBE only, not a trained head)

Queued command (GPU must show <2048 MiB used by others; tool polls <=10 min):
  cd /home/sehaxe/dormouse2/train && CUDA_VISIBLE_DEVICES=1 \
  PYTHONPATH=/home/sehaxe/dormouse2/wt-v3/src:/home/sehaxe/dormouse2/core/src \
  .venv/bin/python tools/inference_probe.py --gpu 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # dormouse2/
for _p in (ROOT / "core" / "src", ROOT / "wt-v3" / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

GAMMA_MAX = 5  # draft tokens per round; verify width m = gamma+1 in 2..6
S_OVERHEAD = 0.1  # conservative per-round sync (spec gate)
C_EAGLE = 0.08  # 1-layer feature draft cost (spec)
GPU_FREE_MIB = 2048


def gpu_table() -> list[tuple[int, str, int, int]]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        idx, name, used, total = [s.strip() for s in line.split(",")]
        rows.append((int(idx), name, int(used), int(total)))
    return rows


def wait_for_gpu(want: int, max_wait_s: float) -> tuple[int | None, float, list]:
    """Poll until a GPU shows <GPU_FREE_MIB MiB used. Returns (index, waited, table)."""
    t0 = time.time()
    table = gpu_table()
    candidates = [r for r in table if want < 0 or r[0] == want]
    while True:
        free = [r for r in candidates if r[2] < GPU_FREE_MIB]
        if free:
            return min(free, key=lambda r: r[2])[0], time.time() - t0, table
        if time.time() - t0 >= max_wait_s:
            return None, time.time() - t0, table
        time.sleep(20)
        table = gpu_table()
        candidates = [r for r in table if want < 0 or r[0] == want]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/sft_posttrain_fix3.toml")
    ap.add_argument("--checkpoint", default="runs/sft_posttrain_fix3/ckpt.pt")
    ap.add_argument("--heldout", default="data-posttrain-fix3/heldout.bin")
    ap.add_argument("--heldout-meta", default="data-posttrain-fix3/heldout.bin.json")
    ap.add_argument("--gpu", type=int, default=-1, help="-1 = auto least-used free GPU")
    ap.add_argument("--wait-seconds", type=float, default=600.0)
    ap.add_argument("--prompts", type=int, default=24)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=160)
    args = ap.parse_args()

    wall0 = time.time()
    phases: dict[str, float] = {}

    # ---- GPU gate (before any CUDA init): pin only a verified-free card ----
    idx, waited, table = wait_for_gpu(args.gpu, args.wait_seconds)
    print(f"GPU_TABLE {table} waited={waited:.1f}s")
    if idx is None:
        least = min(table, key=lambda r: r[2])[0]
        print("RESULT NOT_RUN no GPU with <2048MiB others within wait window")
        print(
            "QUEUED cd /home/sehaxe/dormouse2/train && "
            f"CUDA_VISIBLE_DEVICES={least} "
            "PYTHONPATH=/home/sehaxe/dormouse2/wt-v3/src:/home/sehaxe/dormouse2/core/src "
            f".venv/bin/python tools/inference_probe.py --gpu {least}"
        )
        return 3
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)

    import numpy as np
    import torch
    import torch.nn.functional as F
    from dormouse_train.config_load import load_config
    from dormouse_train.model import packed, quant
    from dormouse_train.model.decode import DecodeSession
    from dormouse_train.model.model import DormouseModel

    torch.cuda.set_device(0)
    dev_name = torch.cuda.get_device_name(0)
    print(f"PINNED gpu={idx} {dev_name}")

    # ---- load (strict report) ----
    t = time.time()
    cfg_full = load_config(Path(args.config))
    cfg = cfg_full.model
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    msd = state["model"]
    model = DormouseModel(cfg)
    mk, ck = set(model.state_dict()), set(msd)
    missing, unexpected = sorted(mk - ck), sorted(ck - mk)
    strict_ok = True
    try:
        model.load_state_dict(msd, strict=True)
    except RuntimeError:
        strict_ok = False
        model.load_state_dict(msd, strict=False)
    del state, msd
    model.to("cuda")
    model.eval()
    from dormouse_train.model.moe import MoEFFN

    for mod in model.modules():
        if isinstance(mod, MoEFFN) and mod.experts == 1 and mod.top_k == 1:

            def _exact(tokens: int, module: MoEFFN = mod) -> int:
                return max(1, tokens)

            mod._slots = _exact  # type: ignore[method-assign]
    phases["load_s"] = round(time.time() - t, 1)
    print(
        f"LOAD strict_ok={strict_ok} missing={len(missing)} unexpected={len(unexpected)}"
        f" params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M load_s={phases['load_s']}"
    )
    if missing:
        print(f"  missing[:5]={missing[:5]}")
    if unexpected:
        print(f"  unexpected[:5]={unexpected[:5]}")

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(cfg_full.data.tokenizer))

    def timed_events(fn, warmup: int = 3, iters: int = 20, reps: int = 5) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        best = float("inf")
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(reps):
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            best = min(best, s.elapsed_time(e) / iters)
        return best  # ms per call

    # ---- prompts: heldout.bin docs (held-out split, rendered chat stream) ----
    t = time.time()
    flat = np.memmap(args.heldout, dtype=np.uint16, mode="r")
    meta = json.loads(Path(args.heldout_meta).read_text())
    doc_meta = [d for d in meta.get("documents_meta", []) if int(d.get("tokens", 0)) >= 320]
    starts, off = [], 0
    offsets = []
    for d in meta.get("documents_meta", []):
        offsets.append(off)
        off += int(d["tokens"])
    # Prompt = doc prefix ending AT the first <|assistant|> marker, so the greedy
    # continuation is a real assistant turn (cutting at fixed length lands inside
    # the system preamble and the rollout degenerates into loops -- measured).
    _mid = tok.token_to_id("<|assistant|>")
    marker_ids = {_mid if _mid is not None else tok.encode("<|assistant|>").ids[0]}
    qual: list[tuple[int, int]] = []  # (start, marker_index)
    for i, d in enumerate(meta.get("documents_meta", [])):
        ln = int(d["tokens"])
        if ln < 256:
            continue
        seg = np.asarray(flat[offsets[i]: offsets[i] + min(ln, 512)])
        hit = np.flatnonzero(np.isin(seg, list(marker_ids)))
        if len(hit) and hit[0] + 1 + args.gen_len <= ln:
            qual.append((offsets[i], int(hit[0]) + 1))
    pick = qual[:: max(1, len(qual) // args.prompts)][: args.prompts] if qual else []
    prompts = [np.asarray(flat[s: s + m], dtype=np.int64) for s, m in pick]
    cand = qual
    phases["prompts_s"] = round(time.time() - t, 1)
    print(f"PROMPTS n={len(prompts)} source={args.heldout} ends_at_assistant_marker docs_pool={len(cand)}")

    # ---- 1. verify cost w_hat ----
    t = time.time()
    packed.set_packed(True)
    session = DecodeSession(model, batch=1)
    session.capture()
    p0 = torch.tensor([prompts[0][:128]], device="cuda")  # timing only; short fixed prefill
    quant.set_code_cache(False)
    session.prefill(p0)
    quant.set_code_cache(True)
    t_single_ms = timed_events(lambda: session.step(), warmup=3, iters=64, reps=5)
    gen_hub = torch.Generator(device="cuda").manual_seed(0)

    def fwd_ms(width: int) -> float:
        # full forward refuses width % 64 != 0 (KDA chunk tiling); only tiled widths timed
        x = torch.randint(0, cfg.vocab, (1, width), device="cuda", generator=gen_hub)
        with torch.no_grad():
            return timed_events(lambda: model(x), warmup=3, iters=20, reps=5)

    # DEVIATION (measured): no m=2..6 batched verify callable exists today --
    # packed read refuses m>1 (packed.py _launch) and full forward refuses
    # width%64!=0 (KDA tiling). Only existing m-token verify = m exact decode
    # steps (DecodeSession prefill tail). Hence three labelled w_hat columns:
    #   exact_steps(m)=m  MEASURED-today (timed below, linear by construction)
    #   padded64          MEASURED dense 64-wide window cost / t_single (const)
    #   linear_est(m)     ESTIMATE optimistic unpadded batched-GEMM (S1-style)
    def steps_ms(m: int) -> float:
        quant.set_code_cache(False)
        session.prefill(p0)  # zeroes states/pos so repeated timing stays in-window
        quant.set_code_cache(True)
        return timed_events(lambda: [session.step() for _ in range(m)],
                            warmup=2, iters=10, reps=5) / m

    w_steps = {m: steps_ms(m) * m / t_single_ms for m in range(1, GAMMA_MAX + 2)}
    t_fwd64 = fwd_ms(64)
    t_fwd128 = fwd_ms(128)
    w_padded64 = t_fwd64 / t_single_ms
    per_tok_best = min(t_fwd64 / 64, t_fwd128 / 128)  # optimistic batched rate (ESTIMATE)
    w_linear = {m: m * per_tok_best / t_single_ms for m in range(1, GAMMA_MAX + 2)}
    # packed-loop stand-in at kernel level (packed read refuses m>1: packed.py _launch)
    torch.manual_seed(0)
    micro = {}
    for n, k in ((3072, 768), (768, 768)):
        codes = (torch.randn(n, k, device="cuda") > 0).float() * 2 - 1
        codes = torch.round(codes.clamp(-1, 1))
        scale = torch.tensor(0.37, device="cuda")
        w = packed.pack_ternary(codes)
        for m in range(1, GAMMA_MAX + 2):
            x = torch.randn(m, k, device="cuda")
            with torch.no_grad():
                tp = timed_events(
                    lambda x=x, m=m: [packed.ternary_matmul(x[i:i + 1], w, scale)
                                      for i in range(m)], warmup=3, iters=20, reps=5)
                td = timed_events(lambda x=x: F.linear(x, codes * scale),
                                  warmup=3, iters=20, reps=5)
            micro[f"{n}x{k}_m{m}"] = {"packed_loop_us": round(tp * 1e3, 1),
                                      "dense_us": round(td * 1e3, 1),
                                      "ratio": round(tp / td, 3)}
    phases["what_s"] = round(time.time() - t, 1)
    print(f"W_HAT single_step_ms={t_single_ms:.3f} exact_steps={ {m: round(v, 3) for m, v in w_steps.items()} }"
          f" padded64={w_padded64:.3f} t_fwd64_ms={t_fwd64:.3f} t_fwd128_ms={t_fwd128:.3f}"
          f" linear_est={ {m: round(v, 3) for m, v in w_linear.items()} } what_s={phases['what_s']}")

    # ---- 2. on-policy greedy rollouts + n-gram draft acceptance ----
    t = time.time()

    def token_class(txt: str) -> str:
        if any(c in txt for c in "<>=") or "<|" in txt:
            return "code"
        if any(c in txt for c in '{}[]":'):
            return "json"
        if txt.strip() and all(ch.isalnum() or ch.isspace() for ch in txt):
            return "prose"
        return "other"

    seqs: list[list[int]] = []
    plens: list[int] = []
    ents: list[list[float]] = []  # per generated token, aligned to seqs prompt part offset
    for pr in prompts:
        plens.append(len(pr))
        ids = torch.tensor([pr], device="cuda")
        quant.set_code_cache(False)
        logits = session.prefill(ids)
        quant.set_code_cache(True)
        gen: list[int] = []
        hs: list[float] = []
        for _ in range(args.gen_len):
            with torch.no_grad():
                lp = logits[0, -1].float()
                probs = torch.softmax(lp, dim=-1)
                hs.append(float(-(probs * probs.clamp_min(1e-12).log()).sum()))
                nxt = int(lp.argmax())
                gen.append(nxt)
                tail = tok.decode(gen[-8:], skip_special_tokens=False)  # serving stop (evaluate.py)
                if "<|end|>" in tail or "<|user|>" in tail:
                    break
                session.token.copy_(torch.tensor([[nxt]], device="cuda"))
                logits = session.step()
        seqs.append([int(x) for x in pr] + gen)
        ents.append(hs)
    gen_tokens = sum(len(e) for e in ents)
    all_h = sorted(h for e in ents for h in e)
    q1, q2 = all_h[len(all_h) // 3], all_h[2 * len(all_h) // 3]

    def draft_of(ctx: list[int], i: int) -> list[int]:
        for n in (5, 4, 3):
            if i < n:
                continue
            pat = ctx[i - n: i]
            best = -1
            for j in range(i - n):
                if ctx[j: j + n] == pat:
                    best = j
            if best >= 0:
                return ctx[best + n: best + n + GAMMA_MAX]
        return []

    def simulate(idxs: list[int]) -> dict:
        tr = [0] * GAMMA_MAX
        ac = [0] * GAMMA_MAX
        bc: dict[str, list[int]] = {}
        be: dict[str, list[int]] = {"low": [0, 0], "mid": [0, 0], "high": [0, 0]}
        rd = drd = 0
        for si in idxs:
            ctx = seqs[si]
            plen = plens[si]
            i = plen
            while i < len(ctx):
                d = draft_of(ctx, i)
                rd += 1
                if not d:
                    i += 1
                    continue
                drd += 1
                acc = 0
                for k in range(min(len(d), len(ctx) - i)):
                    if d[k] != ctx[i + k]:
                        break
                    tr[k] += 1
                    ac[k] += 1
                    acc += 1
                    tc = token_class(tok.decode([ctx[i + k]], skip_special_tokens=False))
                    bc.setdefault(tc, [0, 0])
                    bc[tc][0] += 1
                    bc[tc][1] += 1
                    h = ents[si][i + k - plen]
                    b = "low" if h <= q1 else ("mid" if h <= q2 else "high")
                    be[b][0] += 1
                    be[b][1] += 1
                if acc < min(len(d), len(ctx) - i):  # rejected position = trial at its depth
                    k = acc
                    tr[k] += 1
                    tc = token_class(tok.decode([ctx[i + k]], skip_special_tokens=False))
                    bc.setdefault(tc, [0, 0])
                    bc[tc][0] += 1
                    h = ents[si][i + k - plen]
                    b = "low" if h <= q1 else ("mid" if h <= q2 else "high")
                    be[b][0] += 1
                i += acc + 1
        ak = [ac[k] / tr[k] if tr[k] else float("nan") for k in range(GAMMA_MAX)]
        return {"trials": tr, "accepts": ac, "by_class": bc, "by_ent": be,
                "rounds": rd, "draft_rounds": drd, "alpha_k": ak}

    per_seq_uniq = [len(set(s[plens[i]:])) / max(1, len(s) - plens[i]) for i, s in enumerate(seqs)]
    clean_idx = [i for i, u in enumerate(per_seq_uniq) if u >= 0.05]
    sim_all = simulate(list(range(len(seqs))))
    sim_clean = simulate(clean_idx) if clean_idx else sim_all
    trials, accepts = sim_clean["trials"], sim_clean["accepts"]
    by_class, by_ent = sim_clean["by_class"], sim_clean["by_ent"]
    rounds, draft_rounds = sim_clean["rounds"], sim_clean["draft_rounds"]
    alpha_k = sim_clean["alpha_k"]
    alpha_all_k = sim_all["alpha_k"]
    phases["gen_alpha_s"] = round(time.time() - t, 1)
    print(
        f"ALPHA(clean) prompts={len(clean_idx)}/{len(seqs)} gen_tokens={gen_tokens} "
        f"rounds={rounds} draft_rounds={draft_rounds} trials={trials} accepts={accepts}")
    print(f"ALPHA by_depth={[round(a, 4) if a == a else None for a in alpha_k]} "
          f"by_depth_all={[round(a, 4) if a == a else None for a in alpha_all_k]} "
          f"gen_alpha_s={phases['gen_alpha_s']}")
    uniq = len({t for i, s in enumerate(seqs) for t in s[plens[i]:]}) / max(1, gen_tokens)
    print(f"GEN_SAMPLE uniq_tok_ratio={uniq:.3f} clean={len(clean_idx)} :: {tok.decode(seqs[0][plens[0]:])[:300]!r}")

    # ---- 3. EAGLE linear probe (PROBE, ridge hidden->next hidden, tied head) ----
    t = time.time()
    probe_seqs = [seqs[i] for i in clean_idx] if clean_idx else seqs
    split = max(1, int(len(probe_seqs) * 0.6))
    Xtr, Ytr, Ltr, Xte, Yte, Lte = [], [], [], [], [], []
    with torch.no_grad():
        for si, ctx in enumerate(probe_seqs):
            pad = (-len(ctx)) % 64  # causal: end padding cannot affect earlier positions
            ids = torch.tensor([ctx + [0] * pad], device="cuda")
            h = model._hidden(ids)[0][: len(ctx)]      # post-tail stream head reads
            emb = model.embed(ids)[0][: len(ctx)]
            X = torch.cat([h[:-2], emb[1:-1]], dim=-1)   # [t, emb(t+1)] -> h(t+1)
            Y = h[1:-1]
            L = ids[0, 2:]
            if si < split:
                Xtr.append(X); Ytr.append(Y); Ltr.append(L)
            else:
                Xte.append(X); Yte.append(Y); Lte.append(L)
    Xtr_t, Ytr_t, Ltr_t = torch.cat(Xtr), torch.cat(Ytr), torch.cat(Ltr)
    Xte_t, Lte_t = torch.cat(Xte), torch.cat(Lte)
    lam = 10.0
    A = Xtr_t.float().T @ Xtr_t.float() + lam * torch.eye(Xtr_t.shape[1], device="cuda")
    Wm = torch.linalg.solve(A, Xtr_t.float().T @ Ytr_t.float())
    correct = total = 0
    with torch.no_grad():
        Yhat = Xte_t.float() @ Wm
        for s0 in range(0, Yhat.shape[0], 512):
            chunk = Yhat[s0: s0 + 512]
            pred = model.head(chunk).argmax(-1).cpu()
            correct += int((pred == Lte_t[s0: s0 + chunk.shape[0]].cpu()).sum())
            total += pred.shape[0]
    probe_top1 = correct / total if total else float("nan")
    maj = int(torch.bincount(Ltr_t.cpu(), minlength=cfg.vocab).argmax())
    maj_top1 = float((Lte_t.cpu() == maj).float().mean()) if total else float("nan")
    phases["probe_s"] = round(time.time() - t, 1)
    print(f"PROBE top1={probe_top1:.4f} n_test={total} majority_top1={maj_top1:.4f} "
          f"alpha1_ngram={alpha_k[0]:.4f} probe_s={phases['probe_s']}")

    # ---- nets + verdict ----
    def expected(alphas: list[float], gamma: int) -> float:
        e, prod = 1.0, 1.0
        for k in range(gamma):
            a = alphas[k] if k < len(alphas) and alphas[k] == alphas[k] else alphas[0]
            prod *= a
            e += prod
        return e

    def net_table(alphas, c: float, wmap: dict[int, float]) -> dict[int, float]:
        return {g: round(expected(alphas, g) / (wmap.get(g + 1, float(g + 1)) + g * c + S_OVERHEAD), 4)
                for g in range(1, GAMMA_MAX + 1)}

    w_opt = {m: min(w_steps[m], w_linear[m]) for m in w_steps}  # optimistic: best measured/estimated path
    net_ng = net_table(alpha_k, 0.0, {m: float(m) for m in w_steps})  # primary: exact steps
    net_ng_opt = net_table(alpha_k, 0.0, w_opt)
    net_probe = net_table([probe_top1] * GAMMA_MAX, C_EAGLE, w_opt)
    best_ng = max(net_ng.values())
    best_opt = max(net_ng_opt.values())
    a1 = alpha_k[0]
    if best_ng >= 1.30 and a1 >= 0.45:
        verdict = "BUILD"
    elif best_opt <= 1.10:
        verdict = "KILL"
    elif best_ng >= 1.15:
        verdict = "GRAY n-gram-only (S3.1)"
    else:
        verdict = "NO-BUILD gray-below-1.15"
    phases["total_wall_s"] = round(time.time() - wall0, 1)

    result = {
        "device": dev_name, "gpu_index": idx, "wall_s": phases["total_wall_s"],
        "strict_ok": strict_ok, "missing": len(missing), "unexpected": len(unexpected),
        "t_single_ms": round(t_single_ms, 3),
        "w_exact_steps": {str(k): round(v, 3) for k, v in w_steps.items()},
        "w_padded64": round(w_padded64, 3), "t_fwd64_ms": round(t_fwd64, 3),
        "t_fwd128_ms": round(t_fwd128, 3),
        "w_linear_est": {str(k): round(v, 3) for k, v in w_linear.items()},
        "w_opt": {str(k): round(v, 3) for k, v in w_opt.items()},
        "micro": micro,
        "prompt_source": args.heldout, "prompts": len(prompts), "gen_tokens": gen_tokens,
        "rounds": rounds, "draft_rounds": draft_rounds,
        "alpha_by_depth": {str(k + 1): (round(alpha_k[k], 4) if trials[k] else None)
                           for k in range(GAMMA_MAX)},
        "trials": trials, "accepts": accepts,
        "alpha1_wilson95": [round(x, 4) for x in wilson(accepts[0], trials[0])],
        "alpha_clean_prompts": len(clean_idx), "alpha_all_by_depth": {str(k + 1): (round(alpha_all_k[k], 4) if sim_all['trials'][k] else None) for k in range(GAMMA_MAX)},
        "alpha_by_class": {k: {"n": v[0], "accept": v[1],
                               "alpha": round(v[1] / v[0], 4) if v[0] else None}
                           for k, v in sorted(by_class.items())},
        "alpha_by_entropy_tercile": {k: {"n": v[0], "accept": v[1],
                                         "alpha": round(v[1] / v[0], 4) if v[0] else None}
                                     for k, v in by_ent.items()},
        "entropy_terciles": [round(q1, 3), round(q2, 3)],
        "probe_top1": round(probe_top1, 4), "probe_n_test": total,
        "majority_top1": round(maj_top1, 4),
        "net_ngram_exact_steps": net_ng, "net_ngram_optimistic_w": net_ng_opt,
        "net_probe_c0.08": net_probe,
        "best_net_ngram": best_ng, "best_net_optimistic": best_opt,
        "verdict": verdict, "phases_s": phases,
        "formula": "E=1+prod-prefix sums of conditional alpha_k; net=E/(w(gamma+1)+gamma*c+0.1)",
    }
    print("VERDICT " + verdict + f" best_net={best_ng} best_opt={best_opt} alpha1={a1:.4f}")
    print("RESULT_JSON " + json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
