#!/usr/bin/env python3
"""MoE Stage0 CPU liveness+timing probe (RESEARCH50-moe-revolution.md §4 Stage 0).

PRIMARY-FG spec: L15 d768, 1 shared SwiGLU width 512 + 320 routed width 256 top-8.
The wt-v3 builder forces shared width == routed width (model/moe.py, block.py:143-154),
so PRIMARY-FG is NOT config-expressible (MOE3B.md §7 split plan, not implemented).
Method, labelled in output:
  (a) meta-build builder-true nearest (F256 E320 k8 shared=256) on CPU meta device;
      PRIMARY-FG total/active = that count + L*(3*d*512 - 3*d*256) shared-width delta.
  (b) REAL liveness analogue (meta tensors carry no grad values): 15 replica MoE
      layers built from wt-v3 SwiGLU, forward logic mirroring wt-v3 MoEFFN
      (biased softmax, topk-renorm, eager loop), shared512 routed256, E=32 k=8.
  (c) timing/vram: arithmetic only, formulas from MOE3B.md §4 / SCALING-LADDER.md §3
      and RESEARCH50-staged-moe.md §2. No GPU claim.
Load gate: 1-min loadavg >= 50 at start -> NOT RUN, exit 3. Threads capped at 4.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
TRAIN = HERE.parents[1]
DORM = HERE.parents[2]
for p in (DORM / "wt-v3" / "src", DORM / "core" / "src", TRAIN / "kernels"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(4)
except RuntimeError:
    pass

L, D, F_SHARED, F_ROUTED, E_SPEC, K_SPEC = 15, 768, 512, 256, 320, 8
E_ANALOGUE, N_LIVE = 32, 1024
GIB = 2**30
STAGE1_TOKENS = 12432 * 8192  # MOE3B.md §6 pilot_moe isoFLOP steps x tok/step
PILOT_ACTIVE_EMBED = 37_768_557  # MOE3B.md §3 (pilot_moe, +embed-full convention)


def load1() -> float:
    return float(Path("/proc/loadavg").read_text().split()[0])


def meta_total(cfg_model) -> int:
    from dormouse_train.model.model import DormouseModel

    with torch.device("meta"):
        m = DormouseModel(cfg_model)
        return sum(p.numel() for p in m.parameters())


def fg_replica_module(seed: int) -> nn.Module:
    """One PRIMARY-FG MoE layer at analogue E: wt-v3 SwiGLU parts, MoEFFN-mirror forward."""
    from dormouse_train.model.block import SwiGLU

    class FGMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self._g = g
            ws = 0.02 / (2 * L) ** 0.5  # block.py write_std
            with torch.no_grad():
                self.shared = SwiGLU(D, F_SHARED, write_std=ws)
                self.experts_list = nn.ModuleList(
                    SwiGLU(D, F_ROUTED, write_std=ws) for _ in range(E_ANALOGUE)
                )
                self.router = nn.Linear(D, E_ANALOGUE, bias=False)
                self.router.weight.normal_(0.0, 0.02, generator=g)  # moe.py:70
            self.register_buffer("balance_bias", torch.zeros(E_ANALOGUE), persistent=False)
            self.hits = torch.zeros(E_ANALOGUE)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            flat = x.reshape(-1, x.shape[-1])
            logits = self.router(flat) + self.balance_bias
            probs = torch.softmax(logits, dim=-1)
            w, chosen = probs.topk(K_SPEC, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                self.hits.add_(
                    torch.zeros(E_ANALOGUE).index_add_(
                        0, chosen.reshape(-1), torch.ones(chosen.numel())
                    )
                )
            out = self.shared(flat, None)
            for i, expert in enumerate(self.experts_list):
                match = chosen == i
                ids = torch.nonzero(match.any(dim=-1), as_tuple=False).squeeze(1)
                if ids.numel() == 0:
                    continue
                comb = (w * match).sum(dim=-1).index_select(0, ids)
                read = expert(flat.index_select(0, ids), None)
                out = out.index_add(0, ids, comb.unsqueeze(-1) * read)
            return out.reshape(x.shape)

    return FGMoE()


def liveness() -> dict:
    layers, timed_s = [], 0.0
    for li in range(L):
        mod = fg_replica_module(1000 + li)
        gen = torch.Generator().manual_seed(5000 + li)
        x = torch.randn(N_LIVE, D, generator=gen)
        out = mod(x)
        loss = out.float().pow(2).mean()
        loss.backward()
        gw = mod.router.weight.grad
        gn = float(gw.norm()) if gw is not None else 0.0
        nnz = int((gw != 0).sum()) if gw is not None else 0
        hits = mod.hits.clone()
        mean_h = float(hits.mean())
        dead = int((hits < 0.2 * mean_h).sum())
        # sensitivity: router perturbation N(0, 10^2) analogue of ROUTER-INERT test
        with torch.no_grad():
            before = out.detach().clone()
            mod.router.weight.add_(torch.randn_like(mod.router.weight, generator=gen) * 10.0)
            after = mod(x)
            sens = float((after - before).abs().max())
        # timing: one more fwd+bwd, build excluded
        for p_ in mod.parameters():
            p_.grad = None
        t0 = time.perf_counter()
        mod(x).float().pow(2).mean().backward()
        timed_s += time.perf_counter() - t0
        layers.append(
            {"layer": li, "grad_norm": gn, "grad_nnz": nnz,
             "hits_min": float(hits.min()), "hits_mean": mean_h,
             "dead": dead, "sensitivity_maxdiff": sens}
        )
        del mod, out, x
    dead_total = sum(r["dead"] for r in layers)
    return {
        "method": "REAL analogue: 15 replica layers (wt-v3 SwiGLU, MoEFFN-mirror), "
                  "shared512 routed256 E=32 k=8 d768, N=1024 tok/layer, loss=mean(out^2)",
        "grad_norm_min": min(r["grad_norm"] for r in layers),
        "grad_norms": [r["grad_norm"] for r in layers],
        "all_grad_positive": all(r["grad_norm"] > 0 and r["grad_nnz"] > 0 for r in layers),
        "dead_frac": dead_total / (L * E_ANALOGUE),
        "dead_per_layer_max": max(r["dead"] for r in layers),
        "sensitivity_min": min(r["sensitivity_maxdiff"] for r in layers),
        "all_sensitive": all(r["sensitivity_maxdiff"] > 0 for r in layers),
        "sec_per_token_cpu_analogue": timed_s / N_LIVE,
        "layers": layers,
    }


def accounting(fg_total: int, fg_active_body: int) -> dict:
    def gib(nbytes: float) -> float:
        return round(nbytes / GIB, 3)

    routed_p = L * E_SPEC * 3 * D * F_ROUTED
    core_p = fg_total - routed_p  # attn+shared+router+norms+embed
    # staged Stage B (RESEARCH50-staged-moe §2): all weights bf16 resident (2B/p),
    # trainable shard states grad2+Adam2 (4B/p, no EMA), +1.62 GiB fixed overhead.
    shard16_p = 16 * L * 3 * D * F_ROUTED
    stage_b = gib(fg_total * 2) + gib(shard16_p * 4) + 1.62
    stage_c = gib(fg_total * 2) + gib(core_p * 8) + 1.62  # core states 8B/p as-configured
    headroom_cols = (8.5 - gib(fg_total * 2) - 1.62) / gib(L * 3 * D * F_ROUTED * 4)
    return {
        "fg_total_params": fg_total,
        "fg_active_body_router": fg_active_body,
        "fg_active_plus_embed_est": fg_active_body + 128 * (32768 + D),
        "drivers_bytes_per_param": {"weights_bf16": 2, "grads": 2, "adam8bit_m_v": 2,
                                     "ema_shadow_bf16": 2, "static_no_ema": 6, "static_as_configured": 8},
        "monolithic_8B_gib": gib(fg_total * 8),
        "monolithic_8B_plus_1.62_overhead_gib": gib(fg_total * 8) + 1.62,
        "monolithic_6B_ema_off_plus_overhead_gib": gib(fg_total * 6) + 1.62,
        "usable_gib": 14.9,
        "staged_stageB_16col_gib_est": round(stage_b, 3),
        "staged_stageC_core_gib_est": round(stage_c, 3),
        "staged_max_expert_columns_under_8.5gib": int(headroom_cols),
        "staged_le_8.5gib_per_stage": bool(stage_b <= 8.5 and stage_c <= 8.5),
    }


def main() -> int:
    t_start = time.time()
    ld = load1()
    if ld >= 50:
        print(json.dumps({"status": "NOT RUN", "reason": f"load gate: load1={ld} >= 50"}))
        return 3
    from dormouse_train.config_load import load_config

    primary = load_config(TRAIN / "runs" / "moe3b" / "moe3b_primary.toml").model
    fg_approx_cfg = dataclasses.replace(primary, d_ffn=F_ROUTED, moe_experts=E_SPEC, moe_topk=K_SPEC)
    meta_builder_primary = meta_total(primary)
    meta_builder_fgapprox = meta_total(fg_approx_cfg)
    meta_builder_pilot = 586_326_125  # MOE3B.md §2 MEASURED meta-build (not rebuilt: wall budget)
    delta_shared = L * 3 * D * (F_SHARED - F_ROUTED)
    fg_total = meta_builder_fgapprox + delta_shared
    s256 = 3 * D * F_ROUTED
    fg_active = None  # filled from builder-approx buckets below if attn bucket resolves
    # active body+router of FG-approx from spec components (attn measured = residual):
    # total_approx = L*(attn + (1+320)*s256 + d*320 + 2d) + embed(128*(32768+d)) + d(final norm)
    embed_p = 128 * (32768 + D)
    attn_per_layer = (meta_builder_fgapprox - embed_p - D) // L - ((1 + E_SPEC) * s256 + D * E_SPEC + 2 * D)
    fg_active = L * (attn_per_layer + 3 * D * F_SHARED + K_SPEC * s256 + D * E_SPEC)

    live = liveness()
    acc = accounting(fg_total, fg_active)
    sec_tok = live["sec_per_token_cpu_analogue"]
    cpu_wall_h = sec_tok * STAGE1_TOKENS / 3600.0
    ladder_s = STAGE1_TOKENS * 6 * PILOT_ACTIVE_EMBED / 29.10e12  # MOE3B §6 anchor, arithmetic
    result = {
        "status": "RAN",
        "load1_at_start": ld,
        "threads": torch.get_num_threads(),
        "wall_s": round(time.time() - t_start, 1),
        "meta_build": {
            "method": "CPU meta device, wt-v3 DormouseModel; PRIMARY-FG total = builder "
                      "F256/E320/k8 meta count + L*(3*768*512-3*768*256) shared delta "
                      "(builder cannot express shared512/routed256)",
            "builder_primary_F512_E160_k4": meta_builder_primary,
            "builder_fgapprox_F256_E320_k8_shared256": meta_builder_fgapprox,
            "builder_pilot_moe_MOE3B_measured": meta_builder_pilot,
            "attn_per_layer_residual": int(attn_per_layer),
            "fg_total_est": fg_total,
            "fg_active_body_router_est": fg_active,
            "spec_claims": {"total": 2_878_303_831, "active_body_router": 113_611_095},
        },
        "liveness": live,
        "timing": {
            "cpu_analogue_sec_per_token": sec_tok,
            "stage1_tokens": STAGE1_TOKENS,
            "cpu_analogue_wall_h_ESTIMATE": round(cpu_wall_h, 2),
            "gpu_ladder_wall_s_ESTIMATE_from_MOE3B_29.10TFLOPS": round(ladder_s, 1),
            "note": "CPU analogue sec/token x pilot token count is NOT a GPU Stage1 "
                    "prediction (labelled ESTIMATE, arithmetic shown); ladder figure "
                    "recomputes MOE3B §6 13.2 min ideal-wall anchor.",
        },
        "accounting": acc,
        "gates_stage0": {
            "liveness_all_15_grad_positive": live["all_grad_positive"],
            "dead_frac_lt_0.20": live["dead_frac"] < 0.20,
            "sensitivity_all_positive": live["all_sensitive"],
            "timing_recorded": True,
        },
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
