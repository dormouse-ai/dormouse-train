"""Gate measurements for prefix-cache v2 (650M latent MoE on one GPU + CPU hit-rate).

Run under the shared GPU lock:
  flock /tmp/opencode/gpu_opt.lock .venv/bin/python research/prefix_cache_v2_gate.py
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.prefix_cache import RadixPrefixCache, prefill_cached

ROOT = Path(__file__).resolve().parents[1]


def _ms(fn, reps: int = 3, warmup: int = 1) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return min(times), times


def build_650m(seq_len: int = 2048) -> tuple[DormouseModel, object]:
    cfg = load_config(ROOT / "research/speed/650m_moe_latent.toml")
    mc = replace(cfg.model, seq_len=seq_len)
    lowbit_mm.set_mode(mc.lowbit_mode)
    lowbit_mm.set_backward(mc.lowbit_backward)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(0)
    model = DormouseModel(mc).to("cuda")
    model = model.to(torch.bfloat16)
    model.eval()
    return model, mc


@torch.no_grad()
def gpu_gate() -> dict[str, object]:
    out: dict[str, object] = {}
    model, mc = build_650m(2048)
    vocab = int(mc.vocab)
    g = torch.Generator(device="cuda").manual_seed(0)
    ids2048 = torch.randint(0, vocab, (1, 2048), device="cuda", generator=g)
    ids1024 = ids2048[:, :1024].contiguous()
    ids64 = ids2048[:, :64].contiguous()
    ids_ext_1024 = ids2048
    ids_ext_64 = torch.cat(
        [ids64, torch.randint(0, vocab, (1, 2048 - 64), device="cuda", generator=g)],
        dim=1,
    )
    out["gpu"] = torch.cuda.get_device_name(0)

    # (a) cold 2048: prefill_cached miss vs plain prefill
    ref_session = DecodeSession(model, max_seq=2048)
    cold_ref_ms, _ = _ms(lambda: ref_session.prefill(ids2048), reps=3)
    out["prefill_2048_ms"] = cold_ref_ms
    cold_out = None

    def cold_once():
        nonlocal cold_out
        cache = RadixPrefixCache(max_bytes=10**9)
        session = DecodeSession(model, max_seq=2048)
        out_, hit = prefill_cached(session, ids2048, cache)
        cold_out = (out_, cache)
        return out_, hit

    cold_ms, cold_times = _ms(lambda: cold_once(), reps=3, warmup=1)
    out["cold_prefill_cached_2048_ms"] = cold_ms
    out["cold_times"] = cold_times
    assert cold_out is not None
    cold_logits, cold_cache = cold_out
    with torch.no_grad():
        ref_logits = DecodeSession(model, max_seq=2048).prefill(ids2048)
    diff = (cold_logits.float() - ref_logits.float()).abs()
    out["cold_parity"] = {
        "max_diff": float(diff.max()),
        "mean_diff": float(diff.mean()),
        "argmax_eq": float((cold_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean()),
    }
    out["cold_2048_bytes"] = cold_cache.bytes_used
    out["cold_2048_kv_bytes"] = sum(
        _bytes_of(n.kv) for n in cold_cache._nodes() if n.kv is not None
    )
    out["cold_2048_kda_bytes"] = sum(
        _bytes_of(n.kda) for n in cold_cache._nodes() if n.kda is not None
    )
    out["cold_2048_moe_bytes"] = sum(
        _bytes_of(n.moe) for n in cold_cache._nodes() if n.moe is not None
    )

    # (b) exact repeated prompt: cached logits, no forward
    cache_exact = RadixPrefixCache(max_bytes=10**9)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), ids2048, cache_exact)
        warm_out = None

        def warm_once():
            nonlocal warm_out
            sess = DecodeSession(model, max_seq=2048)
            res, hit = prefill_cached(sess, ids2048, cache_exact)
            warm_out = (res, hit, sess)
            return res, hit

        warm_ms, warm_times = _ms(lambda: warm_once(), reps=5, warmup=1)
        assert warm_out is not None
        w_res, w_hit, _ = warm_out
    out["exact_hit"] = {
        "hit": w_hit,
        "shape": list(w_res.shape),
        "wall_ms": warm_ms,
        "times": warm_times,
        "recorded_restore_ms": cache_exact.restore_ms[-1],
        "recorded_prefill_ms": cache_exact.prefill_ms[-1],
        "bit_equal": bool(torch.equal(w_res[0, 0], ref_logits[0, -1])),
        "max_diff": float((w_res[0, 0].float() - ref_logits[0, -1].float()).abs().max()),
    }

    # (a2) hit=1024 -> suffix 1024 on total 2048
    cache1024 = RadixPrefixCache(max_bytes=10**9)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), ids1024, cache1024)
        suffix1024_out = None

        def suffix1024_once():
            nonlocal suffix1024_out
            sess = DecodeSession(model, max_seq=2048)
            res, hit = prefill_cached(sess, ids_ext_1024, cache1024)
            suffix1024_out = (res, hit)
            return res, hit

        s_ms, s_times = _ms(lambda: suffix1024_once(), reps=1, warmup=0)
        assert suffix1024_out is not None
        s_res, s_hit = suffix1024_out
    out["suffix_1024_of_2048"] = {
        "hit": s_hit,
        "shape": list(s_res.shape),
        "wall_ms": s_ms,
        "times": s_times,
        "recorded_restore_ms": cache1024.restore_ms[-1],
        "recorded_prefill_ms": cache1024.prefill_ms[-1],
    }
    diff = (s_res.float() - ref_logits[:, 1024:].float()).abs()
    out["suffix_1024_parity"] = {
        "max_diff": float(diff.max()),
        "mean_diff": float(diff.mean()),
        "argmax_eq": float((s_res.argmax(-1) == ref_logits[:, 1024:].argmax(-1)).float().mean()),
    }

    # (a3) hit=64 -> suffix 1984 on total 2048
    cache64 = RadixPrefixCache(max_bytes=10**9)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), ids64, cache64)
        suffix64_out = None

        def suffix64_once():
            nonlocal suffix64_out
            sess = DecodeSession(model, max_seq=2048)
            res, hit = prefill_cached(sess, ids_ext_64, cache64)
            suffix64_out = (res, hit)
            return res, hit

        s64_ms, s64_times = _ms(lambda: suffix64_once(), reps=1, warmup=0)
        assert suffix64_out is not None
        s64_res, s64_hit = suffix64_out
    out["suffix_1984_of_2048"] = {
        "hit": s64_hit,
        "shape": list(s64_res.shape),
        "wall_ms": s64_ms,
        "times": s64_times,
        "recorded_restore_ms": cache64.restore_ms[-1],
        "recorded_prefill_ms": cache64.prefill_ms[-1],
    }
    with torch.no_grad():
        ref64 = DecodeSession(model, max_seq=2048).prefill(ids_ext_64)
    diff = (s64_res.float() - ref64[:, 64:].float()).abs()
    out["suffix_1984_parity"] = {
        "max_diff": float(diff.max()),
        "mean_diff": float(diff.mean()),
        "argmax_eq": float((s64_res.argmax(-1) == ref64[:, 64:].argmax(-1)).float().mean()),
    }

    # Memory + restore at 32k, synthetic stored pages (no 32k forward needed).
    session32 = DecodeSession(model, max_seq=32768)
    ids32_cpu = (torch.arange(32768, dtype=torch.long) * 7 + 1) % vocab
    cache32 = RadixPrefixCache(max_bytes=10**9)
    cache32.bind(model)
    from dormouse_train.model.prefix_cache import _ids_bytes

    ids_bytes = _ids_bytes(ids32_cpu)
    prev = 0
    for pos in range(1024, 32768 + 1, 1024):
        cache32.put_aligned_pages(session32, ids_bytes, prev, pos)
        logits = torch.zeros(1, 1, vocab) if pos == 32768 else None
        cache32.put_snapshot(
            session32,
            ids_bytes,
            pos,
            logits=logits,
            checkpoint=pos < 32768,
            exact=pos == 32768,
        )
        prev = pos
    out["cache32_bytes"] = cache32.bytes_used
    out["cache32_bytes_per_token"] = cache32.bytes_used / 32768
    lookup_hit, source = cache32.lookup(ids32_cpu, 32768)
    out["cache32_lookup_hit"] = lookup_hit

    def restore32_once():
        sess = DecodeSession(model, max_seq=32768)
        hit_, src = cache32.lookup(ids32_cpu, 32768)
        ok, _ = cache32.restore(sess, hit_, src)
        assert ok

    # measure restore copy only (reuse one session to avoid 84 MB alloc noise)
    sess32 = DecodeSession(model, max_seq=32768)
    hit_, src = cache32.lookup(ids32_cpu, 32768)

    def restore32_copy():
        ok, _ = cache32.restore(sess32, hit_, src)
        assert ok

    r32_ms, r32_times = _ms(restore32_copy, reps=5, warmup=2)
    out["restore32_ms"] = {"best": r32_ms, "times": r32_times}
    out["restore32_lookup_and_restore_ms"], _ = _ms(restore32_once, reps=3, warmup=1)
    # 2048 restore timing explicit
    sess2 = DecodeSession(model, max_seq=2048)
    h2, src2 = cache_exact.lookup(ids2048, 2048)

    def restore2_copy():
        ok, _ = cache_exact.restore(sess2, h2, src2)
        assert ok

    r2_ms, r2_times = _ms(restore2_copy, reps=10, warmup=2)
    out["restore2048_ms"] = {"best": r2_ms, "times": r2_times}
    out["restore2048_hit"] = h2
    return out


def _bytes_of(obj) -> int:
    from dormouse_train.model.prefix_cache import _bytes_of as fn

    return fn(obj)


@torch.no_grad()
def hit_rate_gate() -> dict[str, object]:
    """Token-hit on synthetic prefixes using a small KDA-only model (CPU)."""
    from dormouse_train.config import ModelConfig

    torch.manual_seed(0)
    cfg = ModelConfig(
        layers=1,
        d_model=8,
        n_heads=1,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=16,
        vocab=32,
        seq_len=131072,
        attn_pattern=("kda",),
        kda_chunk=64,
    )
    model = DormouseModel(cfg).eval()
    res: dict[str, object] = {}
    for P, U in ((8192, 300), (32768, 300), (100000, 100)):
        base = (torch.arange(P) % 32).view(1, -1)
        suffix = (((torch.arange(U) + 11) % 32 + 3) % 32).view(1, -1)
        query = torch.cat([base, suffix], dim=1)
        cache = RadixPrefixCache(max_bytes=10**9)
        t0 = time.perf_counter()
        prefill_cached(DecodeSession(model, max_seq=131072), base, cache)
        seed_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        out, hit = prefill_cached(DecodeSession(model, max_seq=131072), query, cache)
        query_ms = (time.perf_counter() - t1) * 1000.0
        res[f"{P}+{U}"] = {
            "hit": hit,
            "prompt": P + U,
            "request_token_hit": hit / (P + U),
            "expected_P_over_PU": P / (P + U),
            "seed_ms": seed_ms,
            "query_ms": query_ms,
            "out_shape": list(out.shape),
            "cum_token_hit_rate": cache.token_hit_rate,
            "bytes": cache.bytes_used,
        }
    return res


def main() -> None:
    t0 = time.perf_counter()
    result: dict[str, object] = {}
    if torch.cuda.is_available():
        result.update(gpu_gate())
    result["hit_rate"] = hit_rate_gate()
    result["wall_s"] = time.perf_counter() - t0
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
