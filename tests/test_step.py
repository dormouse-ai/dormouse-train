def test_a_non_finite_loss_skips_the_update() -> None:
    """One bad batch must not poison the moments; the guard zeroes and reports."""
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
    assert result.loss != result.loss  # nan
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before, strict=True))
    counters.check()
