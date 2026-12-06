"""One packed GEMV against its dense reference: exactness first, then microseconds."""

from __future__ import annotations

import torch

from dormouse_train.model import packed


def timed(fn, inner: int = 64) -> float:
    """One kernel's device time, captured in a graph and read off CUDA events."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(5):
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) / 10 / inner * 1e3)
    return best


def main() -> None:
    torch.manual_seed(0)
    for n, k in ((768, 768), (256, 768), (3072, 256), (768, 3072), (128, 32768)):
        for m in (1, 4, 16):
            shadow = torch.randn(n, k, device="cuda")
            codes = (shadow / shadow.abs().mean()).round().clamp(-1, 1)
            scale = torch.tensor(0.37, device="cuda")
            x = torch.randn(m, k, device="cuda")
            w = packed.pack_ternary(codes)
            got = packed.ternary_matmul(x, w, scale)
            want = torch.nn.functional.linear(x, codes * scale)
            err = float((got - want).abs().max())
            t_packed = timed(lambda x=x, w=w, scale=scale: packed.ternary_matmul(x, w, scale))
            t_dense = timed(
                lambda x=x, codes=codes, scale=scale: torch.nn.functional.linear(x, codes * scale)
            )
            print(
                f"ternary {m:2d}x{k:5d}x{n:5d}: max|err| {err:.2e}  "
                f"packed {t_packed:6.1f} us  dense {t_dense:6.1f} us  "
                f"{t_dense / t_packed:5.2f}x  read {w.numel() / 1e3:6.1f} KB vs "
                f"{codes.numel() * 4 / 1e3:6.1f} KB"
            )

    for n, k in ((768, 768), (3072, 768)):
        for m in (1, 16):
            shadow = torch.randn(n, k, device="cuda")
            x = torch.randn(m, k, device="cuda")
            module = type("M", (), {"_reads": {}})()
            codes, scales = packed.int4_codes(module, "w", shadow)
            dense = packed.dense_int4(codes, scales)
            got = packed.int4_matmul(x, codes, scales)
            want = torch.nn.functional.linear(x, dense)
            err = float((got - want).abs().max())
            t_packed = timed(
                lambda x=x, codes=codes, scales=scales: packed.int4_matmul(x, codes, scales)
            )
            t_dense = timed(lambda x=x, dense=dense: torch.nn.functional.linear(x, dense))
            print(
                f"int4    {m:2d}x{k:5d}x{n:5d}: max|err| {err:.2e}  "
                f"packed {t_packed:6.1f} us  dense {t_dense:6.1f} us  "
                f"{t_dense / t_packed:5.2f}x"
            )


if __name__ == "__main__":
    main()
