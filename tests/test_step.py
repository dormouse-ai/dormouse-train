def test_a_non_finite_loss_is_scrubbed_on_device_without_poisoning() -> None:
    """One bad batch must not poison the moments; the guard zeroes and reports.

    Phase-1 semantics: the guard is the captured graph's arithmetic scrub,
    so the step still runs on zeroed gradients (moments decay on zeros)
    instead of the old host-branch skip that froze the update. What must
    never happen is a non-finite value reaching a parameter or a moment.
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
    assert math.isclose(result.loss, float(full.detach()), rel_tol=1e-5, abs_tol=1e-5)


def test_an_all_zero_mask_is_refused_before_any_step() -> None:
    """A mask supervising no token divides by `total_mass == 0`: refuse it loudly.

    The refusal must land before the forward/backward, so no partial step runs:
    parameters untouched, no gradients left behind.
    """
    import pytest
    import torch
    from dormouse_core.errors import LoudError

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

    x = torch.zeros(1, config.seq_len, dtype=torch.long)
    y = torch.zeros(1, config.seq_len, dtype=torch.long)
    mask = torch.zeros(1, config.seq_len, dtype=torch.bool)
    with pytest.raises(LoudError, match="no supervised tokens"):
        train_step(model, optimizer, x, y, clip=1.0, mask=mask)

    for parameter, prior in zip(model.parameters(), before, strict=True):
        assert torch.equal(parameter.detach(), prior)
        assert parameter.grad is None
