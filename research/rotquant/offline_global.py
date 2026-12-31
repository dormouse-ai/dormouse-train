"""Global residual-stream rotation + block0 int4 vs nvfp4 offline MSE (650M v6)."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import torch

CKPT = "/home/sehaxe/dormouse2/train/runs/pretrain_v6_moe_latent/ckpt.pt"
OUT = Path(__file__).resolve().parent / "offline_global.json"
CKPT_STEP = None

E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]])
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


_MATS: dict[tuple[str, int], torch.Tensor] = {}


def base_mat(kind: str, b: int) -> torch.Tensor:
    key = (kind, b)
    if key not in _MATS:
        _MATS[key] = hadamard(b).transpose(-1, -2) if kind == "hadamard_T" else hadamard(b)
    return _MATS[key]


def rot_last(w: torch.Tensor, b: int) -> torch.Tensor:
    d = w.shape[-1]
    if d % b:
        return w
    nb = d // b
    m = hadamard(b).to(w.dtype)
    return torch.einsum("...nb,nbc->...nc", w.reshape(*w.shape[:-1], nb, b), m.expand(nb, b, b)).reshape(w.shape)


def rot_output(w: torch.Tensor, b: int) -> torch.Tensor:
    """M^T W along rows (leading dim d_model), block b."""
    d = w.shape[0]
    if d % b:
        return w
    nb = d // b
    m = hadamard(b).to(w.dtype).transpose(-1, -2)
    return torch.einsum("ij,njk->nik", m, w.reshape(nb, b, *w.shape[1:])).reshape(w.shape)


# ---------------- quantizers ----------------
def q_ternary(w: torch.Tensor) -> torch.Tensor:
    x = w.float()
    thresh = x.abs().mean().clamp_min(1e-8)
    code = (x / thresh).round().clamp(-1.0, 1.0)
    scale = x.square().mean().sqrt() / code.square().mean().sqrt().clamp_min(1e-8)
    return scale * code


def q_int4(w: torch.Tensor) -> torch.Tensor:
    x = w.float()
    shape = x.shape
    k = shape[-1]
    if k % 32:
        x = x.reshape(-1)
        shape_flat = x.shape
        g = x.numel() // 32
        xr = x.reshape(g, 32)
        amax = xr.abs().amax(dim=1, keepdim=True)
        s = (amax / 6.0).to(torch.bfloat16).to(torch.float32).clamp_min(1e-8)
        a = (xr / s).to(torch.bfloat16).to(torch.float32).abs()
        idx = (a.unsqueeze(-1) - E2M1_LEVELS.view(1, 1, -1)).abs().argmin(dim=-1)
        lv = E2M1_LEVELS[idx]
        sign = torch.where(xr > 0, 1.0, torch.where(xr < 0, -1.0, 0.0))
        out = (sign * lv * s).to(torch.bfloat16).to(torch.float32).reshape(shape_flat)
        return out.reshape(shape)
    groups = k // 32
    xr = x.reshape(*shape[:-1], groups, 32)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    s = (amax / 6.0).to(torch.bfloat16).to(torch.float32).clamp_min(1e-8)
    a = (xr / s).to(torch.bfloat16).to(torch.float32).abs()
    # same nearest-level with bf16 distance rounding as _int4_pack_exact
    d = (a.unsqueeze(-1) - E2M1_LEVELS.view(1, 1, 1, -1)).to(torch.bfloat16).to(torch.float32).abs()
    lv = E2M1_LEVELS[d.argmin(dim=-1)]
    sign = torch.where(xr > 0, 1.0, torch.where(xr < 0, -1.0, 0.0))
    return (sign * lv * s).to(torch.bfloat16).to(torch.float32).reshape(shape)


def q_nvfp4(w: torch.Tensor) -> torch.Tensor:
    x = w.float()
    shape = x.shape
    k = shape[-1]
    if k % 16:
        x = x.reshape(-1)
        k = x.shape[-1]
        shape_x = x.shape
    else:
        shape_x = shape
    xr = x.reshape(-1, k // 16, 16)
    amax = xr.abs().amax(dim=-1)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(2**-9)
    q = xr / sf.unsqueeze(-1)
    a = q.abs()
    idx = torch.zeros_like(a, dtype=torch.long)
    for bound in E2M1_BOUNDS:
        idx += (a > bound).long()
    lv = E2M1_LEVELS[idx] * torch.sign(q)
    out = (lv * sf.unsqueeze(-1)).reshape(shape_x)
    return out.to(torch.bfloat16).to(torch.float32).reshape(shape)


QFN = {"ternary": q_ternary, "int4": q_int4, "nvfp4": q_nvfp4}

READER_RE = re.compile(
    r"blocks\.\d+\.(attn\.(q_lat|kv_lat|a_down|beta|gate|q_proj|k_proj|v_proj)|"
    r"mlp\.(shared\.gate|shared\.up|down_proj)|mlp\.router)\.weight$"
)
WRITER_RE = re.compile(
    r"blocks\.\d+\.(attn\.(proj|o_proj)|mlp\.(shared\.down|up_proj))\.weight$"
)
EXPERT_RE = re.compile(r"blocks\.(\d+)\.mlp\.experts_list\.(\d+)\.(gate|up|down)\.weight$")
BLOCK_RE = re.compile(r"blocks\.(\d+)\.")


def role_of(key: str) -> str:
    if READER_RE.match(key):
        return "router" if key.endswith(".mlp.router.weight") else "reader_res"
    if WRITER_RE.match(key):
        return "writer_res"
    if EXPERT_RE.match(key):
        return "internal_expert"
    if key.startswith("blocks.") and ".attn." in key:
        return "internal_attn"
    if key.startswith("blocks.") and ".mlp." in key:
        return "internal_mlp"
    return "other"


def main():
    torch.set_num_threads(min(32, torch.get_num_threads()))
    d = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = d["model"]
    hi = int(d["config"]["model"].get("hi_precision_blocks", 0))
    print("ckpt step", d.get("step"), "hi_precision_blocks", hi, flush=True)
    expert_sample = 8
    items = []  # (key, tensor float, block_idx, role, quant_kind)
    for key, val in sd.items():
        if not key.endswith(".weight") or val.ndim != 2:
            continue
        m = EXPERT_RE.match(key)
        bm = BLOCK_RE.match(key)
        if not bm:
            continue
        bidx = int(bm.group(1))
        if m:
            if int(m.group(2)) >= expert_sample:
                continue
            role = "internal_expert"
            kind = "int4" if bidx < hi else "ternary"
        else:
            role = role_of(key)
            if role == "other":
                continue
            kind = "int4" if bidx < hi else "ternary"
        items.append((key, val.float(), bidx, role, kind))
    print("matrices", len(items), flush=True)

    # ---------- Task 1: ternary opposite / global residual vs per-matrix vs id ----------
    # Aggregators per method: [sum_w2, sum_err2, improved_count, count, list rels]
    methods = ["id", "permat64", "global64", "global128", "global64+offmat64", "global128+offmat64"]
    agg: dict[str, dict[str, list[float]]] = {}
    tern_rows = []
    for key, w, bidx, role, kind in items:
        if kind != "ternary":
            continue
        base = None
        for meth in methods:
            if meth == "id":
                wr = w
            elif meth == "permat64":
                wr = rot_last(w, 64)
            elif meth == "global64":
                if role == "reader_res" or role == "router":
                    wr = rot_last(w, 64)
                elif role == "writer_res":
                    wr = rot_output(w, 64)
                else:
                    wr = w
            elif meth == "global128":
                if role == "reader_res" or role == "router":
                    wr = rot_last(w, 128)
                elif role == "writer_res":
                    wr = rot_output(w, 128)
                else:
                    wr = w
            elif meth == "global64+offmat64":
                if role in ("reader_res", "router"):
                    wr = rot_last(w, 64)
                elif role == "writer_res":
                    wr = rot_output(w, 64)
                else:
                    wr = rot_last(w, 64)
            elif meth == "global128+offmat64":
                if role in ("reader_res", "router"):
                    wr = rot_last(w, 128)
                elif role == "writer_res":
                    wr = rot_output(w, 128)
                else:
                    wr = rot_last(w, 64)
            wh = QFN["ternary"](wr)
            err2 = (wr - wh).square().sum().item()
            w2 = wr.square().sum().item()
            rel = 100.0 * math.sqrt(err2 / max(w2, 1e-30))
            cat = role
            for c in (cat, "all", "all_no_router"):
                if c == "all_no_router" and role == "router":
                    continue
                rec = agg.setdefault(meth, {}).setdefault(c, [0.0, 0.0, 0, 0, []])
                rec[0] += w2
                rec[1] += err2
                rec[3] += 1
                rec[4].append(rel)
                if meth != "id" and base is not None and rel < base * 0.999:
                    rec[2] += 1
            if meth == "id":
                base = rel
        # store per-matrix for block1 linear (non-expert) comparisons
        if role != "internal_expert":
            tern_rows.append({"key": key, "block": bidx, "role": role, "rel_id": base})
    # add improved count needs base; redo counts (above base None for meth ordering)
    # recompute improved counts cleanly: only methods after id have base set if loop order id first; yes methods starts id.

    out = {"task1": {}, "task2": {}, "matrix_count": len(items)}
    for meth in methods:
        out["task1"][meth] = {}
        for cat, rec in agg[meth].items():
            w2, err2, imp, cnt, rels = rec
            out["task1"][meth][cat] = {
                "weighted_rel_pct": 100.0 * math.sqrt(err2 / max(w2, 1e-30)),
                "mean_rel_pct": sum(rels) / len(rels),
                "n": cnt,
                "improved_vs_id": imp if meth != "id" else cnt,
            }
    print("\n=== Task 1 ternary global vs per-matrix vs id (weighted rel% / improved count) ===")
    for cat in ("all_no_router", "all", "reader_res", "writer_res", "router", "internal_expert"):
        print(f"-- {cat}")
        for meth in methods:
            r = out["task1"][meth].get(cat)
            if r:
                print(f"  {meth:22s} weighted_rel={r['weighted_rel_pct']:6.2f}% mean={r['mean_rel_pct']:6.2f}% improved={r['improved_vs_id']}/{r['n']}")

    # ---------- Task 2: block0 int4_native vs nvfp4 with rotations ----------
    qmethods = ["id", "permat64", "global64", "global128", "global64+offmat64"]
    qagg: dict[str, dict[str, dict[str, list[float]]]] = {}
    b0_samples = []
    other_q = {}
    for key, w, bidx, role, kind in items:
        # evaluate int4 and nvfp4 quantizers on block0 matrices, and on block1+ non-expert linears
        qs = ["int4", "nvfp4"]
        if bidx != 0 and role == "internal_expert":
            continue  # sample linears only for other blocks to save time
        for q in qs:
            for meth in qmethods:
                if meth == "id":
                    wr = w
                elif meth == "permat64":
                    wr = rot_last(w, 64)
                elif meth == "global64":
                    if role in ("reader_res", "router"):
                        wr = rot_last(w, 64)
                    elif role == "writer_res":
                        wr = rot_output(w, 64)
                    else:
                        wr = w
                elif meth == "global128":
                    if role in ("reader_res", "router"):
                        wr = rot_last(w, 128)
                    elif role == "writer_res":
                        wr = rot_output(w, 128)
                    else:
                        wr = w
                elif meth == "global64+offmat64":
                    if role in ("reader_res", "router"):
                        wr = rot_last(w, 64)
                    elif role == "writer_res":
                        wr = rot_output(w, 64)
                    else:
                        wr = rot_last(w, 64)
                wh = QFN[q](wr)
                err2 = (wr - wh).square().sum().item()
                w2 = wr.square().sum().item()
                rel = 100.0 * math.sqrt(err2 / max(w2, 1e-30))
                bucket = "block0" if bidx == 0 else "block1plus_linears"
                cat = role if bucket == "block0" else "linears"
                if bucket == "block0":
                    rec = qagg.setdefault(q, {}).setdefault(meth, {}).setdefault(cat, [0.0, 0.0, 0])
                    rec[0] += w2
                    rec[1] += err2
                    rec[2] += 1
                    if meth == "id":
                        b0_samples.append((key, q, rel))
                else:
                    rec = other_q.setdefault(q, {}).setdefault(meth, [0.0, 0.0, 0])
                    rec[0] += w2
                    rec[1] += err2
                    rec[2] += 1
    out["task2"]["block0"] = qagg
    out["task2"]["block1plus_linears"] = other_q
    print("\n=== Task 2 block0: int4_native vs nvfp4 (weighted rel%) ===")
    for cat in ("reader_res", "writer_res", "internal_expert", "internal_attn", "internal_mlp", "router"):
        print(f"-- {cat}")
        for meth in qmethods:
            row = []
            for q in ("int4", "nvfp4"):
                rec = qagg.get(q, {}).get(meth, {}).get(cat)
                row.append(f"{q}={100*math.sqrt(rec[1]/max(rec[0],1e-30)):.2f}%" if rec else f"{q}=-")
            print(f"  {meth:22s} " + "  ".join(row))
    print("-- block0 overall")
    for meth in qmethods:
        row = []
        for q in ("int4", "nvfp4"):
            w2 = e2 = 0.0
            for cat, rec in qagg.get(q, {}).get(meth, {}).items():
                w2 += rec[0]
                e2 += rec[1]
            row.append(f"{q}={100*math.sqrt(e2/max(w2,1e-30)):.2f}%")
        print(f"  {meth:22s} " + "  ".join(row))
    print("-- block1plus linears (same 4-bit formats on ternary-trained weights)")
    for meth in qmethods:
        row = []
        for q in ("int4", "nvfp4"):
            rec = other_q.get(q, {}).get(meth)
            row.append(f"{q}={100*math.sqrt(rec[1]/max(rec[0],1e-30)):.2f}%" if rec else f"{q}=-")
        print(f"  {meth:22s} " + "  ".join(row))
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
