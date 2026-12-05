def test_the_tape_runs_inside_the_loop_and_counts() -> None:
    """Tape cells must change the computation and report through a counter."""
    import torch
    from dormouse_core.counters import Counters

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        vocab=256,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=256,
        layers=3,
        seq_len=64,
        loop_passes=3,
        loop_no_skip=True,
        tape_cells=16,
    )
    model = DormouseModel(config)
    x = torch.randint(0, 256, (2, 64))
    counters = Counters()
    model.loss(x, x.clone(), counters=counters)
    assert counters.counts.get("tape_write", 0) > 0


def test_tape_off_is_the_plain_loop() -> None:
    """With no cells the parameter list must not grow, so an arm can be toggled."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    off = ModelConfig(
        vocab=256,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=256,
        layers=3,
        seq_len=64,
        loop_passes=3,
        loop_no_skip=True,
    )
    on = ModelConfig(
        vocab=256,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=256,
        layers=3,
        seq_len=64,
        loop_passes=3,
        loop_no_skip=True,
        tape_cells=16,
    )
    assert DormouseModel(off).tape is None
    assert DormouseModel(on).tape is not None
