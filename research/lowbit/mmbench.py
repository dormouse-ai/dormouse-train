import time

import torch


def bench(fn, n=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


M, K, N = 2048, 768, 768
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
tb = bench(lambda: a @ b)
ai = torch.randint(-127, 127, (M, K), dtype=torch.int8, device="cuda")
bi = torch.randint(-127, 127, (K, N), dtype=torch.int8, device="cuda")
ti = bench(lambda: torch._int_mm(ai, bi))
f = 2 * M * K * N
print(f"bf16 {tb * 1e6:.1f}us {f / tb / 1e12:.1f} TFLOPS")
print(f"int8 {ti * 1e6:.1f}us {f / ti / 1e12:.1f} TOPS  speedup {tb / ti:.2f}x")
M, K, N = 2048, 768, 2304
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
tb = bench(lambda: a @ b)
ai = torch.randint(-127, 127, (M, K), dtype=torch.int8, device="cuda")
bi = torch.randint(-127, 127, (K, N), dtype=torch.int8, device="cuda")
ti = bench(lambda: torch._int_mm(ai, bi))
f = 2 * M * K * N
print(f"ffn bf16 {f / tb / 1e12:.1f} TFLOPS | int8 {f / ti / 1e12:.1f} TOPS | {tb / ti:.2f}x")
