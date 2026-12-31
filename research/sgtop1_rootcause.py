"""Root-cause diagnostics for SG-Top1 router collapse (E128, causal mean)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.trainer import Trainer


def _layer_inputs(
    model: torch.nn.Module, x: torch.Tensor, device: torch.device
) -> list[torch.Tensor]:
    captured: list[torch.Tensor] = []

    def hook(mod: torch.nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
        captured.append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float())

    handles = [b.mlp.register_forward_hook(hook) for b in model.blocks]
    was_training = model.training
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model._hidden(x.to(device))
    model.train(was_training)
    for h in handles:
        h.remove()
    return captured


def _pca_top(h: torch.Tensor, k: int = 5) -> list[float]:
    cov = (h.T @ h) / float(h.shape[0])
    vals = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    total = float(vals.sum())
    return [round(float(v) / total, 4) if total > 0 else 0.0 for v in vals[:k]]


def _pair_cosine(h: torch.Tensor, n: int = 256) -> float:
    g = torch.Generator(device=h.device).manual_seed(0)
    idx = torch.randperm(h.shape[0], device=h.device, generator=g)[: min(n, h.shape[0])]
    z = torch.nn.functional.normalize(h[idx], dim=-1)
    c = z @ z.T
    return float((c.sum() - c.diagonal().sum()) / (z.shape[0] * (z.shape[0] - 1)))


def _load_stats(chosen: torch.Tensor, experts: int) -> dict[str, float]:
    counts = torch.bincount(chosen.reshape(-1), minlength=experts).float()
    mean = float(counts.mean())
    return {
        "ratio": round(float(counts.max()) / mean, 3) if mean else 0.0,
        "dead": int((counts == 0).sum()),
    }


def _router_stats(moe: Any, h: torch.Tensor) -> dict[str, float]:
    raw = moe._router_logits(h).float()
    bias = moe.balance_bias.float()
    biased = raw + bias
    top2 = biased.topk(2, dim=-1).values
    margin = float((top2[:, 0] - top2[:, 1]).median())
    chosen = biased.argmax(dim=-1)
    raw_chosen = raw.argmax(dim=-1)
    ls = _load_stats(chosen, moe.experts)
    lr = _load_stats(raw_chosen, moe.experts)
    return {
        "logit_std_mean": round(float(raw.std(dim=0).mean()), 4),
        "margin_median": round(margin, 5),
        "load_ratio": ls["ratio"],
        "dead": ls["dead"],
        "raw_argmax_ratio": lr["ratio"],
        "raw_argmax_dead": lr["dead"],
    }


def diagnose(
    model: Any, config: Any, held: TokenBin, tag: str, device: torch.device
) -> dict[str, Any]:
    x, _ = held.batch(0, 1, 2048, config.train.seed)
    hs = _layer_inputs(model, x, device)
    rows: list[dict[str, Any]] = []
    for block, h in zip(model.blocks, hs, strict=True):
        moe = block.mlp
        mu = moe.router_mean.float()
        before = _pca_top(h)
        after = _pca_top(h - mu)
        cos_b = _pair_cosine(h)
        cos_a = _pair_cosine(h - mu)
        rs = _router_stats(moe, h)
        rows.append(
            {
                "pca_before": before,
                "pca_after": after,
                "cos_before": round(cos_b, 4),
                "cos_after": round(cos_a, 4),
                "mu_norm": round(float(mu.norm()), 4),
                "mean_ratio": round(float(h.mean(0).norm() / mu.norm().clamp_min(1e-9)), 4),
                **rs,
            }
        )

    def avg(key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 4)

    def mx(key: str) -> float:
        return max(r[key] for r in rows)

    summary = {
        "tag": tag,
        "pca1_before": round(sum(r["pca_before"][0] for r in rows) / len(rows), 4),
        "pca5_before": round(sum(sum(r["pca_before"]) for r in rows) / len(rows), 4),
        "pca1_after": round(sum(r["pca_after"][0] for r in rows) / len(rows), 4),
        "pca5_after": round(sum(sum(r["pca_after"]) for r in rows) / len(rows), 4),
        "cos_before": avg("cos_before"),
        "cos_after": avg("cos_after"),
        "mu_norm": avg("mu_norm"),
        "mean_ratio": avg("mean_ratio"),
        "logit_std_mean": avg("logit_std_mean"),
        "margin_median": avg("margin_median"),
        "load_ratio_avg": avg("load_ratio"),
        "load_ratio_max": mx("load_ratio"),
        "dead_max": int(mx("dead")),
        "raw_argmax_ratio_avg": avg("raw_argmax_ratio"),
        "raw_argmax_dead_max": int(mx("raw_argmax_dead")),
        "layers": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, ensure_ascii=False))
    return summary


def drift(
    model: Any, config: Any, held: TokenBin, tag: str, device: torch.device
) -> dict[str, Any]:
    xa, _ = held.batch(0, 1, 2048, config.train.seed)
    xb, _ = held.batch(1, 1, 2048, config.train.seed)
    ha = _layer_inputs(model, xa, device)
    hb = _layer_inputs(model, xb, device)
    rows: list[dict[str, Any]] = []
    for block, a, b in zip(model.blocks, ha, hb, strict=True):
        moe = block.mlp
        sa = torch.sigmoid(moe._router_logits(a).float())
        sb = torch.sigmoid(moe._router_logits(b).float())
        bias = moe.balance_bias.float()
        ua = sa + bias
        alpha = ua.topk(2, dim=-1).values[:, 1]
        margins = sa - alpha[:, None]
        q = torch.quantile(margins, 1.0 - 1.0 / moe.experts, dim=0)
        bhat = -q
        bhat = bhat - bhat.mean()
        b_chosen = (sb + bhat).argmax(dim=-1)
        b_cur = (sb + bias).argmax(dim=-1)
        a_chosen = (sa + bhat).argmax(dim=-1)
        std = float(a.std(dim=0).mean())
        dom_shift = float((a.mean(0) - b.mean(0)).norm()) / max(std, 1e-9)
        rows.append(
            {
                "b_ratio_bhat": _load_stats(b_chosen, moe.experts)["ratio"],
                "b_dead_bhat": _load_stats(b_chosen, moe.experts)["dead"],
                "b_ratio_cur": _load_stats(b_cur, moe.experts)["ratio"],
                "b_dead_cur": _load_stats(b_cur, moe.experts)["dead"],
                "a_ratio_bhat": _load_stats(a_chosen, moe.experts)["ratio"],
                "a_dead_bhat": _load_stats(a_chosen, moe.experts)["dead"],
                "bhat_absmax": float(bhat.abs().max()),
                "domain_shift_rel": dom_shift,
                "mean_a": a.mean(0).detach(),
            }
        )

    def avg(key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 4)

    summary = {
        "tag": tag,
        "b_ratio_bhat_avg": avg("b_ratio_bhat"),
        "b_ratio_bhat_max": max(r["b_ratio_bhat"] for r in rows),
        "b_dead_bhat_max": max(r["b_dead_bhat"] for r in rows),
        "b_ratio_cur_avg": avg("b_ratio_cur"),
        "b_dead_cur_max": max(r["b_dead_cur"] for r in rows),
        "a_ratio_bhat_avg": avg("a_ratio_bhat"),
        "a_dead_bhat_max": max(r["a_dead_bhat"] for r in rows),
        "bhat_absmax_avg": avg("bhat_absmax"),
        "domain_shift_rel_avg": avg("domain_shift_rel"),
    }
    summary["_means"] = [r["mean_a"] for r in rows]
    print(json.dumps({k: v for k, v in summary.items() if k != "_means"}, ensure_ascii=False))
    return summary


def main() -> None:
    config = load_config(Path("research/sgtop1/e128_rc.toml"))
    device = torch.device("cuda")
    held = TokenBin(config.data.heldout, config.data.dtype)
    results: dict[str, Any] = {}
    state = {"n": 0, "router_w": None, "means": None}

    orig = GraphStep.step

    def wrapped(self: Any, x: torch.Tensor, y: torch.Tensor, *, lr: float) -> Any:
        n = state["n"]
        model = self.model
        if n == 0:
            results["step0"] = diagnose(model, config, held, "step0", device)
            results["drift0"] = {
                k: v
                for k, v in drift(model, config, held, "step0", device).items()
                if k != "_means"
            }
        res = orig(self, x, y, lr=lr)
        n += 1
        state["n"] = n
        if n in (10, 50):
            results[f"step{n}"] = diagnose(model, config, held, f"step{n}", device)
        if n == 100:
            results["step100"] = diagnose(model, config, held, "step100", device)
            d100 = drift(model, config, held, "step100", device)
            state["means"] = d100.pop("_means")
            results["drift100"] = d100
            state["router_w"] = [b.mlp.router.weight.detach().float().clone() for b in model.blocks]
        if n == 101:
            results["step101"] = diagnose(model, config, held, "step101", device)
            d101 = drift(model, config, held, "step101", device)
            means101 = d101.pop("_means")
            results["drift101"] = d101
            shifts = []
            wshifts = []
            for b, m100, m101, w100 in zip(
                model.blocks, state["means"], means101, state["router_w"], strict=True
            ):
                denom = float(m101.std()) + 1e-9
                shifts.append(float((m101 - m100).norm()) / denom)
                w = b.mlp.router.weight.detach().float()
                wshifts.append(float((w - w100).norm()) / (float(w100.norm()) + 1e-9))
            results["one_step"] = {
                "hidden_mean_shift_rel_avg": round(sum(shifts) / len(shifts), 4),
                "hidden_mean_shift_rel_max": round(max(shifts), 4),
                "router_weight_shift_rel_avg": round(sum(wshifts) / len(wshifts), 4),
                "router_weight_shift_rel_max": round(max(wshifts), 4),
            }
            print(json.dumps(results["one_step"], ensure_ascii=False))
        return res

    GraphStep.step = wrapped  # type: ignore[method-assign]
    trainer_module.save = lambda *a, **k: None
    trainer = Trainer(config, device="cuda")
    trainer.run()
    out = Path("/tmp/opencode/sgtop1_rootcause.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
