"""End-to-end rotation screen launcher (monkeypatch, no model source edits).

Rotates every ternary weight W -> W M (block orthogonal along input dim) at init,
rotates the matching activation x -> x M before the lowbit quantiser, and rotates
grouped-expert inputs the same way. Skips the MoE router by default (its shadow is
deliberately near-binary; rotation increases ternary error 11.8% -> 47% offline).

Usage:
  .venv/bin/python research/rotquant/rotquant_screen.py \
      --config research/latentmoe/e64_l192_sign_retest.toml \
      --out /tmp/opencode/rotquant/runs/rot_had64_s0 --seed 0 --steps 4000 \
      [--kind had64|had32|had16|givens2|quat4] [--no-rotate-router]
Run under `flock /tmp/opencode/gpu_opt.lock` on the shared GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import math
import sys
from pathlib import Path
from typing import Any, Iterator

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.model import block as block_mod  # noqa: E402
from dormouse_train.model import lowbit as lowbit_mod  # noqa: E402
from dormouse_train.model import moe as moe_mod  # noqa: E402
from dormouse_train.model import quant as quant_mod  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402

_BLOCKS: dict[tuple[int, str], torch.Tensor | None] = {}
_BLOCKS_DEV: dict[tuple[int, str, str, torch.dtype], torch.Tensor] = {}


def _hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]])
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def _base_blocks(dim: int, kind: str, seed: int = 0) -> torch.Tensor | None:
    block = {"had128": 128, "had64": 64, "had32": 32, "had16": 16, "had8": 8, "givens2": 2, "quat4": 4}[kind]
    if dim % block:
        return None
    key = (dim, kind)
    if key in _BLOCKS:
        return _BLOCKS[key]
    nb = dim // block
    if kind.startswith("had"):
        base = _hadamard(block).expand(nb, block, block).contiguous()
    else:
        g = torch.Generator().manual_seed(seed + 1000 * block + len(kind))
        if kind == "givens2":
            ang = torch.rand(nb, generator=g) * 2 * math.pi
            c, s = torch.cos(ang), torch.sin(ang)
            m = torch.zeros(nb, 2, 2)
            m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = c, -s, s, c
        elif kind == "quat4":
            q = torch.randn(nb, 4, generator=g)
            q = q / q.norm(dim=1, keepdim=True)
            w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            m = torch.zeros(nb, 4, 4)
            m[:, 0, 0], m[:, 0, 1], m[:, 0, 2], m[:, 0, 3] = w, -x, -y, -z
            m[:, 1, 0], m[:, 1, 1], m[:, 1, 2], m[:, 1, 3] = x, w, -z, y
            m[:, 2, 0], m[:, 2, 1], m[:, 2, 2], m[:, 2, 3] = y, z, w, -x
            m[:, 3, 0], m[:, 3, 1], m[:, 3, 2], m[:, 3, 3] = z, -y, x, w
        else:
            raise ValueError(kind)
        base = m
    _BLOCKS[key] = base
    return base


def _blocks_for(dim: int, kind: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    blocks = _base_blocks(dim, kind)
    if blocks is None:
        return None
    key = (dim, kind, str(device), dtype)
    dev = _BLOCKS_DEV.get(key)
    if dev is None:
        dev = blocks.to(device=device, dtype=dtype)
        _BLOCKS_DEV[key] = dev
    return dev


def _rotate(x: torch.Tensor, kind: str) -> torch.Tensor:
    dim = x.shape[-1]
    m = _blocks_for(dim, kind, x.device, x.dtype)
    if m is None:
        return x
    b = m.shape[-1]
    nb = dim // b
    shape = x.shape
    xb = x.reshape(*shape[:-1], nb, b)
    return torch.einsum("...nb,nbc->...nc", xb, m).reshape(shape)


#: Per-scope cache of rotated tensors. One activation tensor is often read by
#: several projections (Q/K/V, gate/up, shared gate/up + latent down), and WHT is
#: linear, so one rotation node can feed all of them and accumulate its gradient
#: at the single node. Scopes are small (one attention branch or one MoE call) so
#: nothing is retained past the forward/recompute that created it.
_CACHE: dict[int, tuple[torch.Tensor, int, torch.Tensor]] = {}
_CACHE_DEPTH = 0


@contextlib.contextmanager
def _rotation_scope() -> Iterator[None]:
    global _CACHE_DEPTH
    outer = _CACHE_DEPTH == 0
    if outer:
        _CACHE.clear()
    _CACHE_DEPTH += 1
    try:
        yield
    finally:
        _CACHE_DEPTH -= 1
        if _CACHE_DEPTH == 0:
            _CACHE.clear()


def _scoped(fn: Any) -> Any:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with _rotation_scope():
            return fn(*args, **kwargs)

    return wrapper


def _rotate_cached(x: torch.Tensor, kind: str) -> torch.Tensor:
    if _CACHE_DEPTH == 0:
        return _rotate(x, kind)
    key = id(x)
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is x and entry[1] == x._version:
        return entry[2]
    rotated = _rotate(x, kind)
    _CACHE[key] = (x, x._version, rotated)
    return rotated


def _rotate_weight(w: torch.Tensor, kind: str) -> torch.Tensor:
    """W [..., dim] -> W @ blockdiag(M) (right multiply last dim)."""
    dim = w.shape[-1]
    m = _blocks_for(dim, kind, w.device, w.dtype)
    if m is None:
        return w
    b = m.shape[-1]
    nb = dim // b
    shape = w.shape
    wb = w.reshape(*shape[:-1], nb, b)
    return torch.einsum("...nb,nbc->...nc", wb, m).reshape(shape)


def _rotate_inv(x: torch.Tensor, kind: str) -> torch.Tensor:
    dim = x.shape[-1]
    m = _blocks_for(dim, kind, x.device, x.dtype)
    if m is None:
        return x
    b = m.shape[-1]
    nb = dim // b
    m = m.transpose(-1, -2)
    shape = x.shape
    xb = x.reshape(*shape[:-1], nb, b)
    return torch.einsum("...nb,nbc->...nc", xb, m).reshape(shape)


def _rotate_output(w: torch.Tensor, kind: str) -> torch.Tensor:
    """M^T W over output rows (leading dim)."""
    dim = w.shape[0]
    blocks = _base_blocks(dim, kind)
    if blocks is None:
        return w
    b = blocks.shape[-1]
    nb = dim // b
    blocks_d = _blocks_for(dim, kind, w.device, w.dtype)
    assert blocks_d is not None
    m = blocks_d.transpose(-1, -2)
    wb = w.reshape(nb, b, *w.shape[1:])
    return torch.einsum("nij,nj...->ni...", m, wb).reshape(w.shape)


_READER_SUFFIXES = (
    "attn.q_lat",
    "attn.kv_lat",
    "attn.a_down",
    "attn.beta",
    "attn.gate",
    "attn.q_proj",
    "attn.k_proj",
    "attn.v_proj",
    "mlp.shared.gate",
    "mlp.shared.up",
    "mlp.down_proj",
)
_WRITER_SUFFIXES = (
    "attn.proj",
    "attn.o_proj",
    "mlp.shared.down",
    "mlp.up_proj",
)


def install(kind: str, rotate_router: bool, global_rot: bool = False) -> None:
    orig_init = DormouseModel.__init__
    orig_ternary_fwd = quant_mod.NativeTernaryLinear.forward
    orig_int4_fwd = lowbit_mod.NativeInt4Linear.forward
    orig_ternary_gemm = moe_mod._TernaryGroupedGemm
    orig_swiglu = moe_mod._TernarySwiGLU
    orig_router_logits = moe_mod.MoEFFN._router_logits
    orig_effective = moe_mod._StackedExperts.effective_weights
    orig_grouped_mm = moe_mod._grouped_mm

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        lin_types = (quant_mod.NativeTernaryLinear, lowbit_mod.NativeInt4Linear)
        with torch.no_grad():
            for name, mod in self.named_modules():
                is_router = name.endswith(".mlp.router")
                if isinstance(mod, lin_types):
                    if global_rot:
                        if is_router:
                            if not rotate_router:
                                # keep router weight/function unrotated: unrotate its input
                                mod._rot_unrotate_in = kind
                                mlp_name = name.rsplit(".router", 1)[0]
                                parent = self.get_submodule(mlp_name)
                                parent._rot_router_global = kind
                            else:
                                mod.weight.copy_(_rotate_weight(mod.weight, kind))
                                if isinstance(mod, quant_mod.NativeTernaryLinear):
                                    mod.scale.copy_(quant_mod.scale_for_rms(mod.weight))
                            continue
                        if any(name.endswith(s) for s in _READER_SUFFIXES):
                            mod.weight.copy_(_rotate_weight(mod.weight, kind))
                        elif any(name.endswith(s) for s in _WRITER_SUFFIXES):
                            mod.weight.copy_(_rotate_output(mod.weight, kind))
                        else:
                            continue
                        if isinstance(mod, quant_mod.NativeTernaryLinear):
                            mod.scale.copy_(quant_mod.scale_for_rms(mod.weight))
                    else:
                        if is_router and not rotate_router:
                            mod._rot_skip = True
                            continue
                        # KDA decay reads a_down/a_up shadows directly in fp32
                        # (`_decay_mlp_fp32`), never through the quantised module
                        # forward, so folding them would rotate W without x.
                        if name.endswith((".attn.a_down", ".attn.a_up")):
                            mod._rot_skip = True
                            continue
                        if _base_blocks(mod.weight.shape[-1], kind) is None:
                            continue
                        mod.weight.copy_(_rotate_weight(mod.weight, kind))
                        if isinstance(mod, quant_mod.NativeTernaryLinear):
                            new_scale = quant_mod.scale_for_rms(mod.weight)
                            if tuple(mod.scale.shape) == tuple(new_scale.shape):
                                mod.scale.copy_(new_scale)
                elif isinstance(mod, moe_mod._StackedExperts) and not global_rot:
                    if mod.kind != "ternary":
                        continue
                    rotated = False
                    for wname in ("gate_weight", "up_weight", "down_weight"):
                        w = getattr(mod, wname)
                        if _base_blocks(w.shape[-1], kind) is None:
                            continue
                        w.copy_(_rotate_weight(w, kind))
                        rotated = True
                    if not rotated:
                        continue
                    mod._rot_kind = kind
                    for sname in ("gate_scale", "up_scale", "down_scale"):
                        s = getattr(mod, sname)
                        wname = sname.replace("_scale", "_weight")
                        new_s = mod._scale_for_rms(getattr(mod, wname))
                        if tuple(s.shape) == tuple(new_s.shape):
                            s.copy_(new_s)
            if global_rot and hasattr(self.embed, "b"):
                self.embed.b.copy_(_rotate_weight(self.embed.b, kind))

    def ternary_fwd(self, x):
        if global_rot:
            k = getattr(self, "_rot_unrotate_in", None)
            if k is not None:
                x = _rotate_inv(x, k)
        elif not getattr(self, "_rot_skip", False):
            x = _rotate_cached(x, kind)
        return orig_ternary_fwd(self, x)

    def int4_fwd(self, x):
        if global_rot:
            k = getattr(self, "_rot_unrotate_in", None)
            if k is not None:
                x = _rotate_inv(x, k)
        elif not getattr(self, "_rot_skip", False):
            x = _rotate_cached(x, kind)
        return orig_int4_fwd(self, x)

    def router_logits(self, x):
        k = getattr(self, "_rot_router_global", None)
        if k is not None:
            x = _rotate_inv(x, k)
        return orig_router_logits(self, x)

    class _RotGemm:
        @staticmethod
        def apply(x, shadow, thresh, scale, offsets, tile_offsets, max_tiles, cached=None):
            if _base_blocks(x.shape[-1], kind) is not None:
                x = _rotate_cached(x, kind)
            return orig_ternary_gemm.apply(
                x, shadow, thresh, scale, offsets, tile_offsets, max_tiles, cached
            )

    class _RotSwiGLU:
        @staticmethod
        def apply(x, *args, **kwargs):
            if _base_blocks(x.shape[-1], kind) is not None:
                x = _rotate_cached(x, kind)
            return orig_swiglu.apply(x, *args, **kwargs)

    def effective_weights(self, dtype):
        weights = orig_effective(self, dtype)
        k = getattr(self, "_rot_kind", None)
        if k is not None:
            for w in weights:
                w._rotquant_kind = k  # type: ignore[attr-defined]
        return weights

    def grouped_mm(x, weight, *args, **kwargs):
        k = getattr(weight, "_rotquant_kind", None)
        if k is not None and _base_blocks(x.shape[-1], k) is not None:
            x = _rotate_cached(x, k)
        return orig_grouped_mm(x, weight, *args, **kwargs)

    DormouseModel.__init__ = init
    quant_mod.NativeTernaryLinear.forward = ternary_fwd
    lowbit_mod.NativeInt4Linear.forward = int4_fwd
    if global_rot:
        moe_mod.MoEFFN._router_logits = router_logits
    else:
        moe_mod._TernaryGroupedGemm = _RotGemm
        moe_mod._TernarySwiGLU = _RotSwiGLU
        moe_mod._StackedExperts.effective_weights = effective_weights
        moe_mod._grouped_mm = grouped_mm
        block_mod.Block._branch = _scoped(block_mod.Block._branch)
        moe_mod.MoEFFN.forward = _scoped(moe_mod.MoEFFN.forward)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--kind", default="had64")
    ap.add_argument("--rotate-router", action="store_true")
    ap.add_argument("--global-rot", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.kind != "off":
        install(args.kind, rotate_router=args.rotate_router, global_rot=args.global_rot)
    config = load_config(args.config)
    train = config.train
    if args.out is not None:
        train = dataclasses.replace(train, out=Path(args.out))
    train = dataclasses.replace(train, seed=args.seed)
    config = dataclasses.replace(config, train=train)

    from dormouse_train.train.trainer import Trainer

    Trainer(
        config,
        device=torch.device(args.device) if args.device else None,
        steps=args.steps,
        resume=False,
        reset_optimizer=False,
        init_from=None,
        allow_code_drift=False,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
