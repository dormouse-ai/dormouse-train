#!/usr/bin/env python3
"""191M-class screen: AttnRes P1 vs MSAR vs mHC (alternative residual mechanisms).

Base: research/latentmoe/e64_l192_sign_retest.toml (12L, d_model 768,
KDA/KDA/GQA x4, LatentMoE E64 ell192, ternary_native + nvfp4, paired_init),
with attnres=true, loop_passes=1 (AttnRes P1).

Arms:
  control : production AttnRes P1 (block/half-sum depth sources, single-stream
            softmax depth mix, fused attnres_mix kernel).
  msar    : AttnRes P1 + Multi-Stream Attention Residuals (arXiv 2610.13630):
            each depth source is expanded into m=4 streams (identity + causal
            depthwise convs k={4,8,12}, zero-init); per-stream depth softmax
            with own queries; sigmoid H_pre fusion (mHC-style, per sublayer).
  mhc     : Manifold-Constrained Hyper-Connections (arXiv 2512.24880,
            DeepSeek-V4.1 single-pass style): n=4 persistent streams, per
            sublayer (attention / MLP) token-wise A(1xn), B(nxn), C(nx1)
            from RMSNorm-flat streams, B = Sinkhorn-Knopp 20 iters, A=sigmoid,
            C=2*sigmoid; replaces AttnRes depth attention.

  flock /tmp/opencode/gpu_opt.lock bash -c \\
    'PYTHONPATH=/tmp/opencode/attnres_alt/snap/src:/tmp/opencode/attnres_alt/snap/core_src:/tmp/opencode/attnres_alt/snap/kernels_src \\
     .venv/bin/python research/attnres_alt_screen.py --arm msar --seed 0 --steps 4000'
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import shutil
import signal
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import attnres_mix
from dormouse_train.model.loops import AttnResLoop
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.name_seed import seeded_init
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer

BASE_CFG = "/home/sehaxe/dormouse2/wt-v3/research/latentmoe/e64_l192_sign_retest.toml"
TRAIN_BIN = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin"
HELDOUT_BIN = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/wt-v3/tokenizer32k_special.json"

ARMS = ("control", "msar", "mhc")
SCREEN_OPTS: dict[str, Any] = {"arm": "control"}

MSAR_M = 4
MSAR_KERNELS = (4, 8, 12)
MHC_N = 4
MHC_SINKHORN_ITERS = 20


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _rms_only(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm without affine (fp32 in, fp32 out)."""
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class MSARBank(nn.Module):
    """MSAR parameters for the 24 residual sublayers (12 layers x attn/mlp)."""

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        *,
        init_seed: int = 0,
        paired_init: bool = False,
    ) -> None:
        super().__init__()
        self.d = d_model
        self.m = MSAR_M
        self.kernels = MSAR_KERNELS
        self.max_k = max(self.kernels)
        self.eps = 1e-6
        self.n_sublayers = 2 * n_layers
        #: banks 0..n_sublayers-2 for sublayer outputs, last bank for embedding.
        self.n_banks = self.n_sublayers
        self.embed_bank = self.n_sublayers - 1
        self.depth_q = nn.Parameter(torch.zeros(self.n_sublayers, self.m, d_model))
        self.conv4 = nn.Parameter(torch.zeros(self.n_banks, d_model, 4))
        self.conv8 = nn.Parameter(torch.zeros(self.n_banks, d_model, 8))
        self.conv12 = nn.Parameter(torch.zeros(self.n_banks, d_model, 12))
        self.mix_w = nn.Parameter(torch.zeros(self.n_sublayers, self.m * d_model, self.m))
        self.mix_b = nn.Parameter(torch.zeros(self.n_sublayers, self.m))
        self.mix_alpha = nn.Parameter(torch.full((self.n_sublayers,), 0.01))
        #: Init stream gate to ~1 on stream 0 and ~0.02 on conv streams
        #: (their conv outputs are zero-init), so the P1 init is preserved.
        probs = torch.tensor([0.94, 0.02, 0.02, 0.02], dtype=torch.float32)
        logits = torch.log(probs / (1.0 - probs))
        with seeded_init(init_seed, "attnres_msar", enabled=paired_init):
            nn.init.normal_(self.mix_w, std=0.02)
            with torch.no_grad():
                self.mix_b.copy_(logits.unsqueeze(0).expand(self.n_sublayers, -1))

    def _padded_weight(self, bank: int) -> torch.Tensor:
        """[3*d, 1, 12] grouped-conv weight for one source bank."""
        w4 = F.pad(self.conv4[bank], (self.max_k - 4, 0))
        w8 = F.pad(self.conv8[bank], (self.max_k - 8, 0))
        w12 = self.conv12[bank]
        # [d, 3, 12] -> group-major rows [d*3, 1, 12].
        w = torch.stack((w4, w8, w12), dim=1)
        return w.reshape(self.d * 3, 1, self.max_k)

    def _banks_for(self, site: int, count: int) -> list[int | None]:
        """Source bank id per depth candidate (None = structurally zero)."""
        half = self.n_sublayers // 2
        half_start = 0 if site < half else half
        partial = None if site == half_start else site - 1
        if count == 3:
            # half 1: [v0 embed, v1 zeros, current partial]
            return [self.embed_bank, None, partial]
        # half 2: [v0 embed, v1 zeros, running2 (completed half 1), partial]
        return [self.embed_bank, None, half - 1, partial]

    def _mix_impl(self, site: int, count: int, *raw: torch.Tensor) -> torch.Tensor:
        x0 = raw[0]
        batch, seq, d = x0.shape
        banks = self._banks_for(site, count)
        with torch.autocast(device_type=x0.device.type, enabled=False):
            raw_stack = torch.stack(raw, dim=2)  # [B,S,K,d]
            convs: list[torch.Tensor] = []
            for x, bank in zip(raw, banks, strict=True):
                if bank is None:
                    convs.append(torch.zeros((batch, seq, 3, d), dtype=x.dtype, device=x.device))
                    continue
                xc = x.transpose(1, 2).contiguous()  # [B,d,S]
                xp = F.pad(xc, (self.max_k - 1, 0))
                w = self._padded_weight(bank)
                y = F.conv1d(xp, w, groups=d)  # [B, 3*d, S]
                convs.append(y.view(batch, d, 3, seq).permute(0, 3, 2, 1))
            conv_stack = torch.stack(convs, dim=2)  # [B,S,K,3,d]
            expanded = torch.cat((raw_stack.unsqueeze(3), conv_stack), dim=3)  # [B,S,K,4,d]
            xf = expanded.float()
            # Values, like the stack's AttnRes _mix, are RMS-normalized per
            # (candidate, stream) before the softmax-weighted sum.
            norms = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
            inv = torch.rsqrt(norms.square() * (1.0 / d) + self.eps)
            q = self.depth_q[site].float()  # [m,d]
            dots_all = torch.matmul(xf, q.t())  # [B,S,K,m,m]
            dots = torch.diagonal(dots_all, dim1=-2, dim2=-1)  # [B,S,K,m]
            scores = dots * inv.squeeze(-1) * (d**-0.5)
            alpha = torch.softmax(scores, dim=2)  # [B,S,K,m]
            z = torch.zeros((batch, seq, self.m, d), dtype=torch.float32, device=xf.device)
            for k in range(count):
                coef = alpha[:, :, k, :].unsqueeze(-1) * inv[:, :, k, :, :]
                z.addcmul_(xf[:, :, k], coef)
            zf = z.reshape(batch, seq, self.m * d)
            znorm = torch.linalg.vector_norm(zf, dim=-1, keepdim=True)
            zn = zf * torch.rsqrt(znorm.square() / (self.m * d) + self.eps)
            gate = torch.sigmoid(
                self.mix_alpha[site].float() * (zn @ self.mix_w[site].float())
                + self.mix_b[site].float()
            )
            out = (gate.unsqueeze(-1) * z).sum(dim=2)
        return out.to(x0.dtype)

    def _mix_entry(self, site: int, count: int, *raw: torch.Tensor) -> torch.Tensor:
        return self._mix_impl(site, count, *raw)

    def mix(
        self, attnres_layer: int, sublayer: int, candidates: list[Any]
    ) -> torch.Tensor:
        raw = attnres_mix.unwrap(candidates)
        site = attnres_layer * 2 + sublayer
        if torch.is_grad_enabled():
            return checkpoint(
                self._mix_entry, site, len(raw), *raw, use_reentrant=False
            )
        return self._mix_impl(site, len(raw), *raw)


class MSARLoop(nn.Module):
    """Wrap base AttnResLoop, replacing depth reads with MSAR."""

    def __init__(self, base: AttnResLoop, bank: MSARBank) -> None:
        super().__init__()
        self.base = base
        self.msar = bank

    def depth_input(
        self, attnres_layer: int, sublayer: int, candidates: list[Any]
    ) -> torch.Tensor:
        return self.msar.mix(attnres_layer, sublayer, candidates)

    def final_input(self, candidates: list[Any]) -> torch.Tensor:
        return self.base.final_input(candidates)

    def gated_input(
        self,
        loop_layer: int,
        sublayer: int,
        x_mix: torch.Tensor,
        prev_sums: list[torch.Tensor] | None,
        x0: torch.Tensor,
        counters: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.base.gated_input(loop_layer, sublayer, x_mix, prev_sums, x0, counters)

    def read_segment(self, *args: Any, **kwargs: Any) -> Any:
        return self.base.read_segment(*args, **kwargs)


class MHCBank(nn.Module):
    """mHC dynamic coefficients for 24 residual sublayers (n=4 streams)."""

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        *,
        init_seed: int = 0,
        paired_init: bool = False,
    ) -> None:
        super().__init__()
        self.d = d_model
        self.n = MHC_N
        self.n_sublayers = 2 * n_layers
        self.eps = 1e-6
        out_dim = self.n * self.n + 2 * self.n
        self.phi = nn.Parameter(torch.zeros(self.n_sublayers, self.n * d_model, out_dim))
        self.bias = nn.Parameter(torch.zeros(self.n_sublayers, out_dim))
        self.alpha = nn.Parameter(torch.full((self.n_sublayers, 3), 0.01))
        b_pre = math.log(1.0 / (self.n - 1))
        b_post = 0.0
        logit = 6.0
        with seeded_init(init_seed, "attnres_mhc", enabled=paired_init):
            nn.init.normal_(self.phi, std=0.02)
            with torch.no_grad():
                b = torch.zeros(out_dim)
                b[: self.n] = b_pre
                b[self.n : 2 * self.n] = b_post
                res = torch.full((self.n, self.n), -6.0)
                res.fill_diagonal_(logit)
                b[2 * self.n :] = res.reshape(-1)
                self.bias.copy_(b.unsqueeze(0).expand(self.n_sublayers, -1))

    def predict(
        self, site: int, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, d = self.n, self.d
        b, s, _, _ = x.shape
        flat = x.reshape(b, s, n * d).float()
        xn = _rms_only(flat, self.eps)
        dyn = xn @ self.phi[site].float()  # [B,S,n^2+2n]
        bias = self.bias[site].float()
        a = self.alpha[site].float()
        pre_l = bias[:n] + a[0] * dyn[..., :n]
        post_l = bias[n : 2 * n] + a[1] * dyn[..., n : 2 * n]
        res_l = bias[2 * n :] + a[2] * dyn[..., 2 * n :]
        pre = torch.sigmoid(pre_l)
        post = 2.0 * torch.sigmoid(post_l)
        logits = res_l.reshape(b, s, n, n)
        m = torch.exp(logits - logits.amax(dim=(-2, -1), keepdim=True))
        for _ in range(MHC_SINKHORN_ITERS):
            m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-12)
        return pre, post, m

    def sublayer(
        self,
        site: int,
        x: torch.Tensor,
        write_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        pre, post, m = self.predict(site, x)
        xf = x.float()
        h_in = (pre.unsqueeze(-1) * xf).sum(dim=2).to(x.dtype)
        out = write_fn(h_in)
        mixed = torch.einsum("bsij,bsjd->bsid", m, xf)
        mixed = mixed + post.unsqueeze(-1) * out.float().unsqueeze(2)
        return mixed.to(x.dtype)


class AltResModel(DormouseModel):
    """DormouseModel with the selected residual arm."""

    def __init__(
        self,
        config: Any,
        *,
        grad_checkpoint: bool = False,
        init_seed: int = 0,
        paired_init: bool = False,
    ) -> None:
        arm = SCREEN_OPTS["arm"]
        super().__init__(
            config,
            grad_checkpoint=grad_checkpoint,
            init_seed=init_seed,
            paired_init=paired_init,
        )
        self._arm = arm
        n_layers = int(config.layers)
        if arm == "msar":
            assert self.attnres_loop is not None
            bank = MSARBank(
                config.d_model,
                n_layers,
                init_seed=init_seed,
                paired_init=paired_init,
            )
            self.attnres_loop = MSARLoop(self.attnres_loop, bank)
        elif arm == "mhc":
            self.attnres_loop = MHCBank(
                config.d_model,
                n_layers,
                init_seed=init_seed,
                paired_init=paired_init,
            )

    def _mhc_sublayer(
        self,
        block: Any,
        site: int,
        x: torch.Tensor,
        sublayer: int,
        counters: Any,
    ) -> torch.Tensor:
        bank = cast(MHCBank, self.attnres_loop)
        if sublayer == 0:

            def write_fn(h: torch.Tensor) -> torch.Tensor:
                return cast(tuple[torch.Tensor, Any], block.attn_write(h, counters))[0]

        else:

            def write_fn(h: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, block.mlp_write(h, counters))

        return bank.sublayer(site, x, write_fn)

    def _mhc_block(
        self,
        x: torch.Tensor,
        block: Any,
        site0: int,
        counters: Any,
    ) -> torch.Tensor:
        x = self._mhc_sublayer(block, site0, x, 0, counters)
        x = self._mhc_sublayer(block, site0 + 1, x, 1, counters)
        return x

    def _hidden_attnres(
        self,
        embed_out: torch.Tensor,
        counters: Any,
        keys: torch.Tensor | None = None,
        state: list[Any] | None = None,
        state_out: list[Any] | None = None,
        positions: torch.Tensor | None = None,
        block_ckpt: bool = True,
    ) -> torch.Tensor:
        if self._arm != "mhc":
            params = inspect.signature(DormouseModel._hidden_attnres).parameters
            if "block_ckpt" in params:
                return cast(
                    torch.Tensor,
                    super()._hidden_attnres(
                        embed_out,
                        counters,
                        keys,
                        state,
                        state_out,
                        positions,
                        block_ckpt,
                    ),
                )
            return cast(
                torch.Tensor, super()._hidden_attnres(embed_out, counters, keys)
            )
        if state is not None or state_out is not None:
            raise ValueError("mHC screen does not carry state across sleep chunks")
        if keys is not None:
            raise ValueError("mHC screen has no ngram_ple wiring")
        n = MHC_N
        b, s, d = embed_out.shape
        x = embed_out.unsqueeze(2).expand(b, s, n, d).contiguous()
        ckpt = block_ckpt and self.grad_checkpoint and torch.is_grad_enabled()
        for index, block in enumerate(self.blocks):
            site0 = index * 2
            if ckpt:
                if counters is not None:
                    counters.count("ckpt_blocks")
                x = checkpoint(
                    self._mhc_block, x, block, site0, counters, use_reentrant=False
                )
            else:
                x = self._mhc_block(x, block, site0, counters)
        final = x.float().mean(dim=2).to(x.dtype)
        hidden = self._tail(final)
        self._pass_hiddens = [hidden]
        return hidden


def make_config(arm: str, seed: int, steps: int, out_dir: str) -> Config:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    cfg = load_config(BASE_CFG)
    m = replace(cfg.model, attnres=True, loop_passes=1)
    d = replace(
        cfg.data,
        train=Path(TRAIN_BIN),
        heldout=Path(HELDOUT_BIN),
        tokenizer=Path(TOKENIZER),
        dtype="uint16",
    )
    t = replace(
        cfg.train,
        tokens=steps * 8192,
        batch=1,
        pack_docs=4,
        lr=1e-5,
        warmup=0.02,
        schedule="wsd",
        min_lr_ratio=0.1,
        seed=seed,
        paired_init=True,
        out=Path(out_dir),
        eval_batches=16,
        eval_every=500,
        ckpt_every=10**9,
        grad_clip=1.0,
        param_clip=4.0,
        param_clip_decay=0.99,
        weight_average=0.0,
        grad_checkpoint=True,
        cuda_graph=True,
        shadow_dtype="bf16",
        optimizer="adamw8bit",
        max_file_mb=0.0,
    )
    config = Config(model=m, data=d, train=t)
    validate(config)
    return config


def _parse_journal(out_dir: Path) -> tuple[list[dict[str, Any]], list[float], float, dict[str, Any]]:
    evals: list[dict[str, Any]] = []
    steps: list[float] = []
    peak = 0.0
    counters_last: dict[str, Any] = {}
    path = out_dir / "run.jsonl"
    if not path.exists():
        return evals, steps, peak, counters_last
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get("kind")
        if kind == "eval":
            counters_last = rec.get("counters") or {}
            evals.append(
                {"step": rec.get("step"), "bpb": rec.get("bpb"), "loss": rec.get("loss")}
            )
            peak = max(peak, float(rec.get("peak_gib") or 0.0))
        elif kind == "step" and rec.get("step_s") is not None:
            steps.append(float(rec["step_s"]))
    return evals, steps, peak, counters_last


def _selftest() -> None:
    torch.manual_seed(0)
    # --- MSAR: shape, causality, gradients, checkpoint vs direct ---
    d, s, k = 32, 24, 3
    bank = MSARBank(d, n_layers=6)
    with torch.no_grad():
        for p in (bank.conv4, bank.conv8, bank.conv12):
            p.copy_(torch.randn_like(p) * 0.05)
        bank.depth_q.copy_(torch.randn_like(bank.depth_q) * 0.1)
        bank.mix_w.copy_(torch.randn_like(bank.mix_w) * 0.05)
    embed = torch.randn(2, s, d, requires_grad=True)
    zeros = torch.zeros_like(embed)
    running = torch.randn(2, s, d, requires_grad=True)
    cands = [embed, zeros, running]
    out = bank.mix(0, 0, cands)
    assert out.shape == embed.shape and out.dtype == embed.dtype
    # causality along time: perturbing future tokens must not change the past
    emb2 = embed.detach().clone()
    run2 = running.detach().clone()
    emb2[:, 10:] += 0.3
    run2[:, 10:] -= 0.2
    bank.zero_grad(set_to_none=True)
    with torch.no_grad():
        out_a = bank._mix_impl(0, 3, emb2, zeros, run2)[:, :10]
        out_b = bank._mix_impl(0, 3, embed.detach(), zeros, running.detach())[:, :10]
    assert torch.allclose(out_a, out_b, atol=1e-5), (out_a - out_b).abs().max()
    # checkpoint path vs direct forward + gradients to every MSAR parameter group
    bank.zero_grad(set_to_none=True)
    out = bank.mix(0, 0, [embed, zeros, running])
    out.float().square().mean().backward()
    for name in ("depth_q", "conv4", "conv8", "conv12", "mix_w", "mix_b", "mix_alpha"):
        g = getattr(bank, name).grad
        assert g is not None and torch.isfinite(g).all(), f"missing grad {name}"
    assert embed.grad is not None and running.grad is not None
    with torch.no_grad():
        direct = bank._mix_impl(0, 3, embed.detach(), zeros, running.detach())
    assert torch.allclose(out.detach(), direct, atol=1e-5), (out.detach() - direct).abs().max()
    # paper parameter formula on the real geometry
    real = MSARBank(768, n_layers=12)
    expected = 24 * ((MSAR_M * MSAR_M + MSAR_M + sum(MSAR_KERNELS)) * 768 + MSAR_M + 1)
    got = sum(p.numel() for p in real.parameters())
    assert got == expected == 811_128, (got, expected)

    # --- mHC: Sinkhorn doubly stochastic, init identity, gradients ---
    mh = MHCBank(32, n_layers=6)
    x0 = torch.randn(2, s, MHC_N, 32, requires_grad=True)
    bank_out = torch.zeros_like(x0[:, :, 0, :])
    with torch.no_grad():
        mh.phi.copy_(torch.randn_like(mh.phi) * 0.02)
    pre, post, m = mh.predict(0, x0)
    assert pre.shape == (2, s, MHC_N) and post.shape == (2, s, MHC_N)
    assert torch.allclose(m.sum(-1), torch.ones_like(m[..., 0]), atol=1e-4)
    assert torch.allclose(m.sum(-2), torch.ones_like(m[..., 0]), atol=1e-4)
    assert (m >= 0).all()
    # init: streams equal -> mean output equals x + write(x) within 5%
    mh_init = MHCBank(32, n_layers=6)
    h = torch.randn(2, s, 32)
    xe = h.unsqueeze(2).expand(2, s, MHC_N, 32).contiguous()
    with torch.no_grad():
        y = mh_init.sublayer(0, xe, lambda v: 0.25 * v)
    assert torch.allclose(y, (h + 0.25 * h).unsqueeze(2).expand_as(y), atol=5e-2), (
        (y - (h + 0.25 * h).unsqueeze(2)).abs().max()
    )
    # gradients reach phi/bias/alpha and input
    mh.zero_grad(set_to_none=True)
    y = mh.sublayer(0, x0, lambda v: 0.5 * v)
    y.float().square().mean().backward()
    for name in ("phi", "bias", "alpha"):
        g = getattr(mh, name).grad
        assert g is not None and torch.isfinite(g).all(), f"missing grad {name}"
    assert x0.grad is not None and torch.isfinite(x0.grad).all()
    # paper parameter formula on the real geometry
    realm = MHCBank(768, n_layers=12)
    expected_m = 24 * ((MHC_N * 768) * (MHC_N * MHC_N + 2 * MHC_N) + MHC_N * MHC_N + 2 * MHC_N + 3)
    got_m = sum(p.numel() for p in realm.parameters())
    assert got_m == expected_m == 1_770_120, (got_m, expected_m)
    print("selftest OK", flush=True)


def run(args: argparse.Namespace) -> None:
    SCREEN_OPTS["arm"] = args.arm
    out_dir = Path(args.out_dir or f"/tmp/opencode/attnres_alt/runs/{args.arm}_s{args.seed}")
    if out_dir.exists() and not args.keep_out:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args.arm, args.seed, args.steps, str(out_dir))

    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, signal.SIG_IGN)
    from dormouse_train.train import stopflag as _stopflag

    _stopflag.armed = lambda flag: None  # type: ignore[assignment]
    orig_model = trainer_module.DormouseModel
    orig_save = trainer_module.save
    orig_accum = attnres_mix.can_accumulate
    if args.arm == "msar":
        # MSAR mixes candidates with ordinary autograd ops; disable the fused
        # SharedCandidate accumulator so final reads cannot claim gradients.
        attnres_mix.can_accumulate = lambda x: False  # type: ignore[assignment]
    trainer_module.DormouseModel = lambda cfg, **kw: AltResModel(cfg, **kw)  # type: ignore[assignment]
    trainer_module.save = _skip_save  # type: ignore[assignment]
    began = time.time()
    try:
        trainer = Trainer(config, device="cuda")
        trainer.run()
    finally:
        trainer_module.DormouseModel = orig_model
        trainer_module.save = orig_save
        attnres_mix.can_accumulate = orig_accum  # type: ignore[assignment]
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None
    evals, steps, peak_gib, counters_last = _parse_journal(out_dir)
    records = [
        json.loads(line)
        for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stopped = any(rec.get("kind") == "stop" for rec in records)
    ended = any(rec.get("kind") == "end" for rec in records)
    if stopped or not ended or len(steps) < args.steps:
        raise RuntimeError(
            f"run stopped early: stop={stopped} end={ended} steps={len(steps)}/{args.steps}"
        )

    held = TokenBin(config.data.heldout, config.data.dtype)
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    max_batches = len(held) // (config.model.seq_len + 1)
    final_batches = min(args.final_eval_batches, max_batches)
    final_loss = heldout_loss(
        model,
        held,
        batches=final_batches,
        batch=1,
        seq_len=config.model.seq_len,
        seed=args.seed,
        device="cuda",
    )
    final_bpb = bpb(final_loss, bytes_per_token)
    total_params = sum(p.numel() for p in model.parameters())
    extra_params = sum(p.numel() for p in model.attnres_loop.parameters()) if model.attnres_loop is not None else 0
    tail = steps[-200:] if len(steps) >= 200 else steps
    median_step = statistics.median(tail) if tail else None
    result: dict[str, Any] = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "tokens": args.steps * 8192,
        "attnres": bool(config.model.attnres),
        "attnres_loop_params": extra_params,
        "params_total": total_params,
        "heldout": HELDOUT_BIN,
        "bytes_per_token": bytes_per_token,
        "final_eval_batches": final_batches,
        "final_eval_tokens": final_batches * config.model.seq_len,
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "evals_16": evals,
        "median_step_s_last200": round(median_step, 4) if median_step else None,
        "mean_step_s_last200": round(sum(tail) / len(tail), 4) if tail else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak_gib,
        "cuda_graph": bool(config.train.cuda_graph),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "counters_last": {
            key: counters_last.get(key)
            for key in ("graph_replay", "kda_fla", "moe_route", "ckpt_blocks")
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path(args.json_dir) / f"EXP-ATTNRES-ALT-{args.arm}-s{args.seed}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, default="control")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--final-eval-batches", type=int, default=64)
    parser.add_argument("--json-dir", default="research")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--keep-out", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        _selftest()
        return
    run(args)


if __name__ == "__main__":
    main()
