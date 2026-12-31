"""Attribute no-checkpoint 650M activation memory by module and dtype.

Runs one no-checkpoint forward/backward at a chosen window on the real 650M config
and wraps the forward in `torch.autograd.graph.saved_tensors_hooks` to count the
unique tensors autograd keeps alive for backward. Forward pre/post hooks on block
sublayers (attention, FFN, norms) and a wrapper around AttnRes read_segment label
which part saved each tensor. Read-only diagnostic; GPU-only; does not edit src.

  .venv/bin/python research/speed/saved_breakdown.py --seq-len 2048
"""

from __future__ import annotations

import argparse
import dataclasses
import types
from collections import defaultdict

import torch

DEFAULT_CONFIG = "/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml"
GIB = float(2**30)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args()

    from dormouse_train.config_load import load_config
    from dormouse_train.model import quant
    from profile_650m import _build

    device = torch.device("cuda")
    config = load_config(args.config)
    base_seq = config.model.seq_len
    window = args.seq_len
    model_seq = base_seq if window >= base_seq and window % base_seq == 0 else window
    pack_docs = window // model_seq if model_seq == base_seq else 1
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, seq_len=model_seq),
        train=dataclasses.replace(config.train, grad_checkpoint=False, pack_docs=pack_docs),
    )
    quant.set_code_cache(False)
    torch.cuda.is_current_stream_capturing = lambda *_a, **_k: True  # type: ignore[assignment]

    model, optimizer, _clip = _build(config, device)
    del optimizer
    model.train()

    saved: dict[int, int] = {}
    label_bytes: dict[str, int] = defaultdict(int)
    shape_bytes: dict[tuple[str, torch.dtype, tuple[int, ...]], int] = defaultdict(int)
    current = ["other"]

    def key_of(t: torch.Tensor) -> int:
        try:
            return int(t.untyped_storage().data_ptr())
        except Exception:
            return id(t)

    def pack(t: torch.Tensor) -> torch.Tensor:
        k = key_of(t)
        if k not in saved:
            try:
                nbytes = t.untyped_storage().nbytes()
            except Exception:
                nbytes = t.numel() * t.element_size()
            saved[k] = nbytes
            label = current[0]
            label_bytes[label] += nbytes
            shape_bytes[(label, t.dtype, tuple(t.shape))] += nbytes
        return t

    def unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    def wrap_module(mod: torch.nn.Module, label: str) -> None:
        def pre(*_a: object, _l: str = label) -> None:
            current[0] = _l

        def post(*_a: object) -> None:
            current[0] = "other"

        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

    for block in model.blocks:
        wrap_module(block.attn, "attn.kda" if not block.is_gqa else "attn.gqa")
        wrap_module(block.mlp, "ffn")
        wrap_module(block.norm1, "norm")
        wrap_module(block.norm2, "norm")
        if not block.is_gqa:
            orig_run = block.attn.run

            def kda_run(*a: object, _orig: object = orig_run, **kw: object) -> object:
                current[0] = "attn.kda"
                try:
                    return _orig(*a, **kw)  # type: ignore[operator]
                finally:
                    current[0] = "other"

            block.attn.run = kda_run  # type: ignore[method-assign]

    loop = model.attnres_loop
    for name in ("read_segment", "final_input"):
        orig = getattr(loop, name)

        def make(orig_fn: object, label: str):
            def wrapped(self: object, *a: object, **kw: object) -> object:
                current[0] = label
                try:
                    return orig_fn(*a, **kw)  # type: ignore[operator]
                finally:
                    current[0] = "other"

            return wrapped

        setattr(loop, name, types.MethodType(make(orig, "attnres." + name.replace("_input", "")), loop))

    generator = torch.Generator().manual_seed(config.train.seed + 1000)
    batch = int(config.train.batch)
    x = torch.randint(0, config.model.vocab, (batch, window), generator=generator).to(device)
    y = torch.randint(0, config.model.vocab, (batch, window), generator=generator).to(device)

    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    with (
        torch.autograd.graph.saved_tensors_hooks(pack, unpack),
        quant.deferred_scale(),
        torch.autocast(device_type="cuda", dtype=torch.bfloat16),
    ):
        loss = model.loss(x, y)
    torch.cuda.synchronize()
    after_fwd = torch.cuda.memory_allocated(device)
    peak_fwd = torch.cuda.max_memory_allocated(device)

    print(f"window={window} loss={float(loss):.4f}")
    print(
        f"allocated before={before / GIB:.3f} GiB after_fwd={after_fwd / GIB:.3f} GiB "
        f"peak_fwd={peak_fwd / GIB:.3f} GiB"
    )
    total_saved = sum(saved.values())
    print(f"saved unique tensors: {len(saved)}  total={total_saved / GIB:.3f} GiB")
    print("\nby label:")
    for label, nbytes in sorted(label_bytes.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {label:22s} {nbytes / GIB:7.3f} GiB ({100.0 * nbytes / max(1, total_saved):5.1f}%)")
    print("\nby dtype:")
    dtype_bytes: dict[str, int] = defaultdict(int)
    for (_l, dtype, _shape), nbytes in shape_bytes.items():
        dtype_bytes[str(dtype)] += nbytes
    for dtype, nbytes in sorted(dtype_bytes.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {dtype:18s} {nbytes / GIB:7.3f} GiB")
    print("\ntop shapes:")
    for (label, dtype, shape), nbytes in sorted(
        shape_bytes.items(), key=lambda kv: kv[1], reverse=True
    )[:25]:
        print(f"  {nbytes / GIB:7.3f} GiB  {label:18s} {str(dtype):15s} {shape}")

    with quant.deferred_scale():
        loss.backward()
    torch.cuda.synchronize()
    peak_bwd = torch.cuda.max_memory_allocated(device)
    print(f"\npeak_fwd={peak_fwd / GIB:.3f} GiB peak_bwd={peak_bwd / GIB:.3f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
