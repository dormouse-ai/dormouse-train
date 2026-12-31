"""Same-batch Quantile Balancing check on real E128 S1 config (read-only)."""
from __future__ import annotations

import torch
from pathlib import Path

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.model import DormouseModel


def main() -> None:
    cfg = load_config(Path("research/sgtop1/e128_s1_qb.toml"))
    lowbit_mm.set_mode(cfg.model.lowbit_mode)
    lowbit_mm.set_backward(cfg.model.lowbit_backward)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda")
    model = DormouseModel(cfg.model, grad_checkpoint=False).to(device).to(torch.bfloat16).train()
    data = TokenBin(cfg.data.train, cfg.data.dtype)
    span = cfg.model.seq_len * cfg.train.pack_docs
    x, y = data.batch(0, 1, span, cfg.train.seed)
    x = x.to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model(x)
    print(f"tokens={x.shape[0] * x.shape[1]} experts={cfg.model.moe_experts}")
    for li, block in enumerate(model.blocks):
        moe = block.mlp
        b = moe.balance_bias.detach().float()
        margins = moe._pending_margins.detach().float()
        scores = margins.new_zeros(margins.shape)  # recover s from margins: s = m + alpha; not needed
        # Recompute exact s/alpha/check with stored margins and current b? Use margins quantile:
        qval = torch.quantile(margins, 1.0 - 1.0 / moe.experts, dim=0)
        # Empirical count above qval per expert (quantile semantics check)
        above = (margins > qval).sum(0)
        # True condition m > q (same as s + b_hat > alpha + mean(q)); centred gauge.
        b_hat = -qval
        b_hat = b_hat - b_hat.mean()
        # Recover alpha from margins: need s. Instead recompute s by re-running router input? skipped;
        # use direct count above quantile column-wise.
        counts = above.float()
        ratio = float(counts.max() / counts.mean())
        dead = int((counts == 0).sum())
        qs = torch.quantile(qval, 0.5)
        print(
            f"L{li:02d} q_above mean={counts.mean():.1f} min={int(counts.min())} "
            f"max={int(counts.max())} ratio={ratio:.3f} dead={dead} "
            f"b_hat_absmax={float(b_hat.abs().max()):.4f} b_cur_absmax={float(b.abs().max()):.4f} "
            f"q_med={float(qs):.4f}"
        )
    # Also: run one more forward to apply QB, then check chosen load on same batch.
    with torch.no_grad():
        model._update_balances()
        for block in model.blocks:
            moe = block.mlp
            moe.reset_usage()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model(x)
    print("after one QB update, same-batch chosen load:")
    for li, block in enumerate(model.blocks):
        moe = block.mlp
        hits = moe.expert_hits.double()
        mean = float(hits.sum()) / moe.experts
        print(
            f"L{li:02d} ratio={float(hits.max())/mean:.3f} dead={int((hits == 0).sum())} "
            f"ent={( -(hits.clamp_min(1)/hits.sum() * (hits.clamp_min(1)/hits.sum()).log()).sum() / torch.log(torch.tensor(float(moe.experts))) ): .3f} "
            f"b_absmax={float(moe.balance_bias.abs().max()):.4f}"
        )


if __name__ == "__main__":
    main()
