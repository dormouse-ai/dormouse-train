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


def test_tape_cells_change_the_output_of_the_same_weights() -> None:
    """A write counter is not an effect: the bank must enter the forward.

    The two models are seeded identically and the untaped weights are copied over, so
    the only difference left is the tape read inside the loop.
    """
    import dataclasses

    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    off = ModelConfig(
        vocab=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=32,
        loop_passes=4,
        loop_no_skip=True,
    )
    torch.manual_seed(5)
    plain = DormouseModel(off)
    torch.manual_seed(5)
    taped = DormouseModel(dataclasses.replace(off, tape_cells=8))
    taped.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        assert not torch.allclose(plain(x), taped(x)), (
            "the tape bank was built and written but never reached the output"
        )


def test_the_tape_remembers_between_passes() -> None:
    """An empty tape between passes would make the cells a projection, not memory."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        vocab=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=32,
        loop_passes=4,
        loop_no_skip=True,
        tape_cells=8,
    )
    model = DormouseModel(config)
    x = torch.randint(0, 256, (2, 32))
    model.loss(x, x.clone())
    assert model.tape_state is not None
    assert float(model.tape_state.cells.abs().max()) > 0.0
