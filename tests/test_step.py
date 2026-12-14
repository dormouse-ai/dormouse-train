def test_a_non_finite_loss_is_scrubbed_on_device_without_poisoning() -> None:
    """One bad batch must not poison the moments; the guard zeroes and reports.

    Phase-1 semantics: the guard is the captured graph's arithmetic scrub,
    so the step still runs on zeroed gradients (moments decay on zeros)
    instead of the old host-branch skip that froze the update. What must
    never happen is a non-finite value reaching a parameter or a moment.
    With no param_clip the loss term alone fails the mask (F2).
    """
    import torch
    from dormouse_core.counters import Counters

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.step import train_step

    config = ModelConfig(
        layers=1,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=256,
        seq_len=16,
        attn_pattern=("gqa",),
    )
    model = DormouseModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]
    counters = Counters()
    counters.enable("nan_guard", counter="nan_check", why="test")

    x = torch.zeros(1, config.seq_len, dtype=torch.long)
    y = torch.zeros(1, config.seq_len, dtype=torch.long)
    #: The loss must stay connected to the parameters, or the test passes with the guard
    #: removed: a disconnected NaN produces no gradients at all.
    original = model.loss
    model.loss = lambda *a, **k: original(*a, **k) * float("nan")
    result = train_step(model, optimizer, x, y, clip=1.0, counters=counters)
    loss_value = float(result.loss)  # the test is the boundary reader
    assert loss_value != loss_value  # nan
    assert int(result.bad_steps) == 1  # the boundary-reported nan_guard delta
    assert counters.snapshot().get("nan_check") == 1  # the check ran this step
    assert "nan_guard" not in counters.snapshot()  # reported at the boundary, not here
    #: No NaN reaches a parameter, and with zero grads and zero moments the
    #: only move AdamW makes is its decoupled decay: p *= (1 - lr * 1e-2).
    for parameter, prior in zip(model.parameters(), before, strict=True):
        assert torch.isfinite(parameter).all()
        torch.testing.assert_close(parameter, prior * (1.0 - 1e-2 * 1e-2), rtol=1e-5, atol=1e-8)
    counters.check()
    model.loss = original
    follow_up = train_step(model, optimizer, x, y, clip=1.0, counters=counters)
    assert float(follow_up.loss) == float(follow_up.loss)  # finite again: no poison


def test_accumulated_gradient_is_the_mean_over_every_supervised_token() -> None:
    """Uneven masks: each micro-batch weighs by its supervised mass, not `1/accum`."""
    import copy
    import math

    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.step import train_step

    config = ModelConfig(
        layers=1,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=256,
        seq_len=16,
        attn_pattern=("gqa",),
    )
    torch.manual_seed(3)
    model = DormouseModel(config)
    reference = copy.deepcopy(model)

    x = torch.randint(0, config.vocab, (3, 1, config.seq_len))
    y = torch.randint(0, config.vocab, (3, 1, config.seq_len))
    mask = torch.zeros(3, 1, config.seq_len, dtype=torch.bool)
    for micro, supervised in enumerate((2, 16, 4)):
        mask[micro, 0, :supervised] = True

    full = reference.loss(
        x.reshape(3, config.seq_len),
        y.reshape(3, config.seq_len),
        mask=mask.reshape(3, config.seq_len),
    )
    full.backward()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    result = train_step(model, optimizer, x, y, clip=math.inf, mask=mask)

    #: The logged loss is the mean over all 22 supervised tokens, not the mean of means.
    for name, parameter in model.named_parameters():
        expected = reference.get_parameter(name).grad
        assert parameter.grad is not None
        torch.testing.assert_close(
            parameter.grad,
            expected,
            rtol=1e-4,
            atol=1e-6,
            msg=lambda m, n=name: f"gradient of {n}: {m}",
        )
    assert math.isclose(float(result.loss), float(full.detach()), rel_tol=1e-5, abs_tol=1e-5)


def _legacy_grads_finite(grads: list) -> object:
    """The pre-fusion per-parameter loop, kept only as the parity oracle."""
    import torch

    if not grads:
        return torch.ones((), dtype=torch.bool, device="cpu")
    return torch.stack([torch.isfinite(grad).all() for grad in grads]).all()


def test_the_fused_finite_check_matches_the_per_parameter_reference() -> None:
    """Every bad-mask case: finite, NaN, inf, NaN loss, empty, and 2000 parameters."""
    import torch

    from dormouse_train.train.step import _grads_finite

    torch.manual_seed(0)
    cases = {
        "finite all": [torch.randn(4, 4), torch.randn(7)],
        "one NaN grad": [torch.randn(4), torch.tensor([1.0, float("nan")])],
        "one inf grad": [torch.randn(4), torch.tensor([float("inf"), 2.0])],
        "one -inf grad": [torch.randn(4), torch.tensor([1.0, float("-inf")])],
        "2000 finite": [torch.randn(2) for _ in range(2000)],
        "2000 with one NaN": [torch.randn(2) for _ in range(1999)]
        + [torch.tensor([float("nan"), 1.0])],
        "2000 with one inf": [torch.randn(2) for _ in range(1999)]
        + [torch.tensor([1.0, float("inf")])],
        "empty grads": [],
    }
    for name, grads in cases.items():
        for loss in (torch.tensor(1.5), torch.tensor(float("nan"))):
            legacy_bad = ~(torch.isfinite(loss) & _legacy_grads_finite(grads))
            fused_bad = ~(torch.isfinite(loss) & _grads_finite(grads))
            assert fused_bad.dtype == torch.bool
            assert bool(fused_bad) == bool(legacy_bad), (
                f"{name} with loss={float(loss)}: {bool(fused_bad)} != {bool(legacy_bad)}"
            )
    #: inv_scale=1 is an identity: the scrub still sees the original values.
    grads = [torch.randn(3), torch.tensor([float("nan"), 1.0])]
    before = [grad.clone() for grad in grads]
    _grads_finite(grads)
    for grad, prior in zip(grads, before, strict=True):
        torch.testing.assert_close(grad, prior, equal_nan=True)


def test_the_finite_check_is_one_foreach_kernel_per_step(monkeypatch) -> None:
    """The per-parameter loop was one kernel per parameter; the fused check is one.

    Counting the foreach call and the scalar isfinite calls fails if the
    per-parameter loop comes back, with or without the fused path.
    """
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.step import train_step

    config = ModelConfig(
        layers=1,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=256,
        seq_len=16,
        attn_pattern=("gqa",),
    )
    model = DormouseModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    foreach_calls: list[int] = []
    isfinite_calls: list[tuple[int, ...]] = []
    original_foreach = torch._amp_foreach_non_finite_check_and_unscale_
    original_isfinite = torch.isfinite

    def counting_foreach(grads, found_inf, inv_scale):  # type: ignore[no-untyped-def]
        foreach_calls.append(len(grads))
        return original_foreach(grads, found_inf, inv_scale)

    def counting_isfinite(value):  # type: ignore[no-untyped-def]
        isfinite_calls.append(tuple(value.shape))
        return original_isfinite(value)

    monkeypatch.setattr(torch, "_amp_foreach_non_finite_check_and_unscale_", counting_foreach)
    monkeypatch.setattr(torch, "isfinite", counting_isfinite)
    x = torch.zeros(1, config.seq_len, dtype=torch.long)
    y = torch.zeros(1, config.seq_len, dtype=torch.long)
    train_step(model, optimizer, x, y, clip=1.0)

    #: Exactly one multi-tensor call, covering every parameter that has a grad.
    assert foreach_calls == [sum(p.grad is not None for p in model.parameters())]
    #: Only the loss scalar: no per-parameter isfinite in the default path.
    assert isfinite_calls == [()]
