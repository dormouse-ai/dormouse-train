"""Radix prefix cache (v2): chunked prefill parity, radix sharing, policy, metrics."""

from __future__ import annotations

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.prefix_cache import RadixPrefixCache, prefill_cached

VOCAB = 64


def _make_model(**kw: object) -> DormouseModel:
    torch.manual_seed(0)
    cfg: dict[str, object] = dict(
        layers=2,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=VOCAB,
        seq_len=2048,
        attn_pattern=("kda", "gqa"),
        kda_chunk=64,
    )
    cfg.update(kw)
    built = DormouseModel(ModelConfig(**cfg))  # type: ignore[arg-type]
    built.eval()
    return built


def _ids(length: int, start: int = 3) -> torch.Tensor:
    return (torch.arange(length) + start).view(1, -1) % VOCAB


def _full(model: DormouseModel, prompt: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return DecodeSession(model, max_seq=max(2048, prompt.shape[1])).prefill(prompt)


def test_cold_prefill_and_exact_hit_match_full_prefill() -> None:
    model = _make_model()
    cache = RadixPrefixCache(max_bytes=10**9)
    prompt = _ids(128)
    ref = _full(model, prompt)
    with torch.no_grad():
        cold, hit = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
        warm, hit2 = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
    assert hit == 0 and hit2 == 128
    assert torch.allclose(cold, ref, atol=1e-5)
    assert warm.shape == (1, 1, VOCAB)
    assert torch.equal(warm[0, 0], ref[0, -1])
    assert cache.hits == 1 and cache.misses == 1
    assert cache.bytes_used > 0
    # Stored snapshots are host tensors: the GPU/device session is not retained.
    node = cache._nodes()[-1]
    assert node.logits is not None and node.logits.device.type == "cpu"


def test_chunked_suffix_hit_matches_full_prefill() -> None:
    model = _make_model()
    cache = RadixPrefixCache(max_bytes=10**9)
    base = _ids(128)
    extended = torch.cat([base, _ids(64, start=40)], dim=1)
    ref = _full(model, extended)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), base, cache)
        out, hit = prefill_cached(DecodeSession(model, max_seq=2048), extended, cache)
    assert hit == 128
    assert out.shape == (1, 64, VOCAB)
    assert torch.allclose(out, ref[:, 128:], atol=1e-4, rtol=1e-4)
    assert torch.equal(out.argmax(-1), ref[:, 128:].argmax(-1))


def test_off_grid_prompt_exact_tail_and_extension() -> None:
    model = _make_model()
    cache = RadixPrefixCache(max_bytes=10**9)
    prompt = _ids(100, start=7)
    ref = _full(model, prompt)
    ext = torch.cat([prompt, _ids(60, start=20)], dim=1)
    ref_ext = _full(model, ext)
    with torch.no_grad():
        cold, _ = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
        warm, hit = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
        out, hit_ext = prefill_cached(DecodeSession(model, max_seq=2048), ext, cache)
    assert torch.allclose(cold, ref, atol=1e-5)
    assert hit == 100 and torch.equal(warm[0, 0], ref[0, -1])
    assert hit_ext == 100 and out.shape == (1, 60, VOCAB)
    assert torch.allclose(out, ref_ext[:, 100:], atol=1e-4)
    assert torch.equal(out.argmax(-1), ref_ext[:, 100:].argmax(-1))


def test_checkpoint_every_1024_is_restorable() -> None:
    model = _make_model(seq_len=2048)
    cache = RadixPrefixCache(max_bytes=10**9)
    base = _ids(2048)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), base, cache)
    assert cache.lookup(base, 2048)[0] == 2048
    # A checkpoint node at 1024 exists and a diverging prompt lands there.
    node = cache.root
    ids_bytes = base.to(torch.int64).contiguous().view(-1).numpy().tobytes()
    for pos in range(0, 1024, cache.block):
        from dormouse_train.model.prefix_cache import _hash

        h = _hash(node.hash, ids_bytes[pos * 8 : (pos + cache.block) * 8])
        node = node.children[h]
    assert node.depth == 1024 and node.kda is not None
    diverged = torch.cat([base[:, :1024], _ids(1024, start=31)], dim=1)
    with torch.no_grad():
        ref = DecodeSession(model, max_seq=2048).prefill(diverged)
        out, hit = prefill_cached(DecodeSession(model, max_seq=2048), diverged, cache)
    assert hit == 1024
    assert torch.allclose(out, ref[:, 1024:], atol=1e-4)
    assert torch.equal(out.argmax(-1), ref[:, 1024:].argmax(-1))


def test_shared_system_prompt_shares_nodes_and_bytes() -> None:
    model = _make_model(seq_len=2048)
    cache = RadixPrefixCache(max_bytes=10**9)
    system = _ids(1024)
    s1 = torch.cat([system, _ids(64, start=30)], dim=1)
    s2 = torch.cat([system, _ids(64, start=50)], dim=1)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), s1, cache)
        used1 = cache.bytes_used
        out, hit = prefill_cached(DecodeSession(model, max_seq=2048), s2, cache)
    assert hit == 1024
    assert out.shape == (1, 64, VOCAB)
    # The shared 1024-token path was not duplicated: two leaves add < one full copy.
    assert cache.bytes_used < used1 * 2
    ref = _full(model, s2)
    assert torch.allclose(out, ref[:, 1024:], atol=1e-4)


def test_pin_protects_system_prefix_during_eviction() -> None:
    model = _make_model()
    probe = RadixPrefixCache(max_bytes=10**9)
    prompt_a = _ids(128)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), prompt_a, probe)
    budget = probe.bytes_used
    cache = RadixPrefixCache(max_bytes=budget)
    prompt_b = _ids(128, start=21)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), prompt_a, cache)
        assert cache.pin(prompt_a) > 0
        prefill_cached(DecodeSession(model, max_seq=2048), prompt_b, cache)
    assert cache.bytes_used <= budget
    hit, _ = cache.lookup(prompt_a, 128)
    assert hit == 128
    miss, _ = cache.lookup(prompt_b, 128)
    assert miss == 0


def test_ttl_expires_then_recomputes() -> None:
    model = _make_model()
    now = [0.0]
    cache = RadixPrefixCache(max_bytes=10**9, ttl_s=10.0, clock=lambda: now[0])
    prompt = _ids(128)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
        now[0] = 11.0
        assert cache.lookup(prompt, 128)[0] == 0
        out, hit = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
    assert hit == 0 and out.shape == (1, 128, VOCAB)


def test_checkpoint_id_change_invalidates_cache() -> None:
    model = _make_model()
    model.checkpoint_id = "A"
    cache = RadixPrefixCache(max_bytes=10**9)
    prompt = _ids(128)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
        _, hit = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
        assert hit == 128
        model.checkpoint_id = "B"
        _, hit_b = prefill_cached(DecodeSession(model, max_seq=2048), prompt, cache)
    assert hit_b == 0
    assert cache.hits == 1


def test_metrics_token_and_request_hit_rates() -> None:
    model = _make_model()
    cache = RadixPrefixCache(max_bytes=10**9)
    base = _ids(128)
    extended = torch.cat([base, _ids(64, start=40)], dim=1)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), base, cache)
        prefill_cached(DecodeSession(model, max_seq=2048), base, cache)
        prefill_cached(DecodeSession(model, max_seq=2048), extended, cache)
    assert cache.requests == 3
    assert cache.request_hit_rate == 2 / 3
    assert cache.token_hit_rate == (128 + 128) / (128 + 128 + 192)
    assert cache.restore_ms_p50() >= 0.0
    assert cache.prefill_ms_p50() >= 0.0


def test_quantised_kv_exact_hit_returns_same_logits() -> None:
    model = _make_model(head_dim=32, d_model=64, d_ffn=64, n_heads=2)
    prompt = _ids(128)
    for mode in ("int8", "fp4", "iso3", "iso3k"):
        cache = RadixPrefixCache(max_bytes=10**9)
        with torch.no_grad():
            cold, _ = prefill_cached(
                DecodeSession(model, max_seq=2048, kv_mode=mode), prompt, cache
            )
            warm, hit = prefill_cached(
                DecodeSession(model, max_seq=2048, kv_mode=mode), prompt, cache
            )
        assert hit == 128 and warm.shape == (1, 1, VOCAB)
        assert torch.equal(warm[0, 0], cold[0, -1])


def test_iso3_kv_tail_restore_and_chunked_suffix() -> None:
    model = _make_model(head_dim=32, d_model=64, d_ffn=64, n_heads=2)
    base = _ids(100, start=7)
    ext = torch.cat([base, _ids(64, start=20)], dim=1)
    ref = _full(model, ext)
    for mode, bound in (("iso3", 5e-3), ("iso3k", 5e-4)):
        cache = RadixPrefixCache(max_bytes=10**9)
        with torch.no_grad():
            cold, hit0 = prefill_cached(
                DecodeSession(model, max_seq=2048, kv_mode=mode), base, cache
            )
            warm, hit1 = prefill_cached(
                DecodeSession(model, max_seq=2048, kv_mode=mode), base, cache
            )
            out, hit2 = prefill_cached(DecodeSession(model, max_seq=2048, kv_mode=mode), ext, cache)
        assert hit0 == 0 and hit1 == 100 and hit2 == 100
        assert torch.equal(warm[0, 0], cold[0, -1])
        assert out.shape == (1, 64, VOCAB)
        rel = float((out - ref[:, 100:]).norm() / ref[:, 100:].norm())
        assert rel <= bound
        assert torch.equal(out.argmax(-1), ref[:, 100:].argmax(-1))


def test_moe_prefix_state_survives_chunk_restore() -> None:
    model = _make_model(
        moe_experts=4,
        moe_topk=1,
        moe_shared=1,
        moe_sg_top1=True,
        moe_dispatch="eager",
        moe_capacity=256,
        moe_expert_ffn=64,
        moe_latent=16,
    )
    cache = RadixPrefixCache(max_bytes=10**9)
    base = _ids(128)
    ext = torch.cat([base, _ids(64, start=40)], dim=1)
    ref = _full(model, ext)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), base, cache)
        out, hit = prefill_cached(DecodeSession(model, max_seq=2048), ext, cache)
    assert hit == 128
    assert torch.allclose(out, ref[:, 128:], atol=1e-4)
    assert torch.equal(out.argmax(-1), ref[:, 128:].argmax(-1))


def test_attnres_chunk_restore_matches_full_prefill() -> None:
    model = _make_model(
        layers=4,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=64,
        attn_pattern=("kda", "gqa", "kda", "gqa"),
        loop_passes=1,
        attnres=True,
        loop_start_frac=0.25,
        loop_end_frac=0.75,
    )
    cache = RadixPrefixCache(max_bytes=10**9)
    base = _ids(128)
    ext = torch.cat([base, _ids(64, start=40)], dim=1)
    ref = _full(model, ext)
    with torch.no_grad():
        prefill_cached(DecodeSession(model, max_seq=2048), base, cache)
        out, hit = prefill_cached(DecodeSession(model, max_seq=2048), ext, cache)
    assert hit == 128
    assert torch.allclose(out, ref[:, 128:], atol=1e-4)
    assert torch.equal(out.argmax(-1), ref[:, 128:].argmax(-1))
