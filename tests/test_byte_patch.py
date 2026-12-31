"""CPU parity tests for the standalone byte patcher (BYTE-PATCHER-SPEC Sec. 2.1, 6.1)."""

from __future__ import annotations

import pytest
import torch

from dormouse_train.model.byte_patch import (
    BYTE_VOCAB,
    EOS,
    MAX_SYMBOL,
    N_TABLE,
    TAG_TEXT,
    BytePatcher,
)


def small_patcher(**overrides: int) -> BytePatcher:
    """A tiny patcher: same flow, fast on CPU."""
    args: dict[str, int] = {
        "d_l": 32,
        "d_model": 64,
        "d_ffn": 64,
        "n_heads": 4,
        "layers": 2,
        "window": 8,
        "max_patch_len": 8,
    }
    args.update(overrides)
    return BytePatcher(**args)


def test_causal_encoder_and_decoder_leave_earlier_logits_bitwise_equal() -> None:
    torch.manual_seed(0)
    patcher = small_patcher(window=4).eval()
    ids = torch.randint(0, N_TABLE, (1, 9))
    ids_b = ids.clone()
    ids_b[0, -1] = (ids_b[0, -1] + 1) % N_TABLE
    ids_c = ids.clone()
    ids_c[0, 0] = (ids_c[0, 0] + 1) % N_TABLE
    with torch.no_grad():
        h_a = patcher.encode(ids)
        h_b = patcher.encode(ids_b)
        h_c = patcher.encode(ids_c)
        # Future byte does not reach earlier encoder states or boundary logits.
        assert torch.equal(h_a[:, :-1], h_b[:, :-1])
        logits_b1 = patcher.boundary_logits(h_b)[:, :-1]
        assert torch.equal(patcher.boundary_logits(h_a)[:, :-1], logits_b1)
        # Two layers of window 4 have receptive radius 2*(4-1)=6: later states never see byte 0.
        assert torch.equal(h_a[:, 7:], h_c[:, 7:])
        assert not torch.equal(h_a[:, 0], h_c[:, 0])

        # Decoder: logits at position t use prefix targets[0:t].
        u = torch.randn(1, patcher.d_model)
        targets = torch.randint(0, N_TABLE, (1, 6))
        targets_b = targets.clone()
        targets_b[0, 3] = (targets_b[0, 3] + 1) % N_TABLE
        out_a = patcher.decode(u, targets)
        out_b = patcher.decode(u, targets_b)
        assert torch.equal(out_a[:, :4], out_b[:, :4])
        assert not torch.equal(out_a[:, 4], out_b[:, 4])


def test_full_patch_pool_depends_on_every_byte_and_first_byte_control_does_not() -> None:
    torch.manual_seed(1)
    patcher = small_patcher().eval()
    ids = torch.randint(0, N_TABLE, (1, 10))
    spans = [[(2, 7)]]
    with torch.no_grad():
        h = patcher.encode(ids)
        z_full, flat = patcher.pool(h, spans)
        z_first, _ = patcher.pool(h, spans, first_byte_only=True)
        emb_full, _ = patcher.patch_embeddings(ids, spans)
        assert flat == [(0, 2, 7)]
        assert z_full.shape == (1, patcher.d_l)
        assert emb_full.shape == (1, patcher.d_model)
    for offset in range(5):
        position = 2 + offset
        ids_changed = ids.clone()
        ids_changed[0, position] = (ids_changed[0, position] + 1) % N_TABLE
        with torch.no_grad():
            h_changed = patcher.encode(ids_changed)
            z_changed, _ = patcher.pool(h_changed, spans)
            z_first_changed, _ = patcher.pool(h_changed, spans, first_byte_only=True)
            emb_changed, _ = patcher.patch_embeddings(ids_changed, spans)
        full_delta = (z_changed - z_full).abs().max().item()
        emb_delta = (emb_changed - emb_full).abs().max().item()
        assert full_delta > 1e-5, f"byte offset {offset} did not move z_m: {full_delta}"
        assert emb_delta > 1e-5, f"byte offset {offset} did not move W_in z_m: {emb_delta}"
        if offset == 0:
            assert (z_first_changed - z_first).abs().max().item() > 1e-5
        else:
            # Negative control: a first-byte-only pool is blind to non-first bytes.
            assert torch.equal(z_first_changed, z_first)


def test_decoder_depends_only_on_conditioning_u_and_target_prefix() -> None:
    torch.manual_seed(2)
    patcher = small_patcher().eval()
    ids = torch.randint(0, N_TABLE, (1, 8))
    spans = [[(0, 3), (3, 8)]]
    with torch.no_grad():
        h_a = patcher.encode(ids)
        z_a, _ = patcher.pool(h_a, spans)
        ids_b = ids.clone()
        ids_b[0, 5] = (ids_b[0, 5] + 1) % N_TABLE  # perturb next patch input bytes
        h_b = patcher.encode(ids_b)
        z_b, _ = patcher.pool(h_b, spans)
        assert torch.equal(z_a[0], z_b[0])
        assert not torch.equal(z_a[1], z_b[1])

        u = torch.randn(1, patcher.d_model)
        targets = torch.tensor([[10, 20, 30, 40, 50]])
        out_a = patcher.decode(u, targets)
        # Same (u, targets) even after the next patch's encoder states moved.
        out_b = patcher.decode(u, targets)
        assert torch.equal(out_a, out_b)
        assert not torch.equal(out_a, patcher.decode(u + 0.1, targets))
        # Padded rows stay finite (no all-masked softmax rows).
        padded = patcher.decode(
            u.expand(2, -1), targets.expand(2, -1), lengths=torch.tensor([5, 2])
        )
        assert padded.shape == (2, 5, N_TABLE)
        assert torch.isfinite(padded).all()


def test_shapes_contract_and_parameter_counts() -> None:
    torch.manual_seed(3)
    patcher = BytePatcher()
    assert patcher.byte_embed.weight.shape == (N_TABLE, 256)
    assert patcher.w_in.weight.shape == (1280, 256)
    assert patcher.cond_proj.weight.shape == (256, 1280)
    assert N_TABLE == 257 and BYTE_VOCAB == 256 and EOS == 256 and MAX_SYMBOL == 260

    total = sum(parameter.numel() for parameter in patcher.parameters())
    print(
        "patcher params:",
        total,
        "byte_embed",
        patcher.byte_embed.weight.numel(),
        "encoder",
        sum(p.numel() for p in patcher.encoder.parameters()),
        "decoder",
        sum(p.numel() for p in patcher.decoder.parameters()),
    )
    assert 3_000_000 < total < 4_000_000
    # The byte table is shared: no second vocab-sized head table in state_dict.
    assert not any(key.startswith("head.") for key in patcher.state_dict())

    ids = torch.tensor([[TAG_TEXT, 65, 66, EOS, 67]])
    with torch.no_grad():
        h = patcher.encode(ids)
        assert h.shape == (1, 5, 256)
        assert patcher.next_byte_logits(h).shape == (1, 5, N_TABLE)
        assert patcher.boundary_logits(h).shape == (1, 5)
        # Tags are input-only and not scored by the byte head.
        with pytest.raises(ValueError):
            patcher.decode(torch.randn(1, 1280), torch.tensor([[TAG_TEXT]]))
        with pytest.raises(ValueError):
            patcher.encode(torch.tensor([[MAX_SYMBOL]]))


def test_eos_cuts_length_bounds_tags_and_short_last_patch() -> None:
    torch.manual_seed(4)
    patcher = small_patcher(max_patch_len=8)
    ids = torch.tensor([[10, 11, EOS, 12, 13]])
    assert patcher.make_patches(ids) == [[(0, 3), (3, 5)]]

    long_ids = (torch.arange(10, 30) % BYTE_VOCAB).unsqueeze(0)
    spans = patcher.make_patches(long_ids, max_patch_len=8)
    lengths = [end - start for start, end in spans[0]]
    assert lengths == [8, 8, 4]

    five = torch.tensor([[1, 2, 3, 4, 5]])
    cut_everywhere = torch.ones(1, 5)
    assert patcher.make_patches(five, cut_everywhere, threshold=0.5, min_patch_len=3) == [
        [(0, 3), (3, 5)]
    ]
    calibrated = patcher.make_patches(
        torch.randint(0, 256, (1, 100)),
        torch.rand(1, 100),
        target_T=4.0,
        max_patch_len=64,
    )
    mean_len = 100.0 / len(calibrated[0])
    assert 2.5 <= mean_len <= 6.5

    eos_tail = torch.tensor([[1, 2, 3, EOS, 4]])
    spans_tail = patcher.make_patches(eos_tail)
    assert spans_tail == [[(0, 4), (4, 5)]]
    targets, mask = patcher.pack_targets(eos_tail, spans_tail)
    assert target_list(targets, mask) == [[1, 2, 3, EOS], [4]]

    tagged = torch.tensor([[TAG_TEXT, 5, 6, EOS]])
    spans_tagged = patcher.make_patches(tagged)
    assert spans_tagged == [[(0, 4)]]
    target_tagged, mask_tagged = patcher.pack_targets(tagged, spans_tagged)
    assert target_list(target_tagged, mask_tagged) == [[5, 6, EOS]]


def target_list(targets: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
    return [
        [int(value) for value, keep in zip(row, keep, strict=True) if keep]
        for row, keep in zip(targets.tolist(), mask.tolist(), strict=True)
    ]


def test_boundary_targets_loss_and_next_patch_alignment() -> None:
    torch.manual_seed(5)
    patcher = small_patcher().eval()
    ids = torch.tensor([[10, 11, EOS, 12, 13, 14, 15, 16]])
    with torch.no_grad():
        h = patcher.encode(ids)
        entropy = patcher.entropy(patcher.next_byte_logits(h))
        threshold = patcher.boundary_threshold(h, target_T=4.0)
        targets = patcher.boundary_targets(h, target_T=4.0, ids=ids)
        assert entropy.shape == (1, 8)
        assert torch.isfinite(entropy).all()
        assert torch.isfinite(threshold)
        assert targets.shape == (1, 8)
        assert set(targets.unique().tolist()) <= {0.0, 1.0}
        assert targets[0, 2].item() == 1.0  # forced EOS cut
        assert abs(targets.mean().item() - 0.25) < 0.2

        spans = [[(0, 2), (2, 5)]]
        nxt_targets, nxt_mask, meta = patcher.next_patch_targets(ids, spans)
        assert meta == [(0, 0), (0, 1), (0, 2)]
        assert target_list(nxt_targets, nxt_mask) == [[10, 11], [EOS, 12, 13], [EOS]]
        assert patcher.initial_condition(2).shape == (2, patcher.d_model)

    # The entropy targets come from the causal encoder states.
    ids_b = ids.clone()
    ids_b[0, -1] = (ids_b[0, -1] + 1) % N_TABLE
    with torch.no_grad():
        entropy_b = patcher.entropy(patcher.next_byte_logits(patcher.encode(ids_b)))
        assert torch.equal(entropy[:, :-1], entropy_b[:, :-1])


def test_random_input_backward_is_finite_everywhere() -> None:
    torch.manual_seed(6)
    patcher = small_patcher()
    ids = torch.randint(0, BYTE_VOCAB, (2, 12))
    ids[0, 0] = TAG_TEXT
    ids[1, 5] = EOS
    cut_probs = torch.rand(2, 12)
    spans = patcher.make_patches(ids, cut_probs, threshold=0.5)
    h = patcher.encode(ids)
    assert torch.isfinite(h).all()
    emb, flat = patcher.pool_embeddings(h, spans)
    assert emb.shape == (len(flat), patcher.d_model)
    targets, mask = patcher.pack_targets(ids, spans)
    u = torch.randn(emb.shape[0], patcher.d_model)
    nxt_targets, nxt_mask, _ = patcher.next_patch_targets(ids, spans)
    u_next = torch.randn(nxt_targets.shape[0], patcher.d_model)
    loss = (
        emb.square().mean()
        + patcher.decode_loss(u, targets, mask=mask)
        + patcher.decode_loss(u_next, nxt_targets, mask=nxt_mask)
        + patcher.boundary_loss(h, target_T=4.5, ids=ids)
        + patcher.local_lm_loss(h, ids)
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert patcher.byte_embed.weight.grad is not None
    for name, parameter in patcher.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), f"non-finite grad in {name}"
    assert torch.count_nonzero(patcher.byte_embed.weight.grad) > 0
