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


def _tiny_tape_config(**overrides):  # type: ignore[no-untyped-def]
    """The 2-layer CPU shape the golden below was captured on."""
    from dormouse_train.config import ModelConfig

    fields = {
        "vocab": 256,
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ffn": 128,
        "layers": 2,
        "seq_len": 32,
        "loop_passes": 4,
        "loop_no_skip": True,
    }
    fields.update(overrides)
    return ModelConfig(**fields)


def test_shift_mode_matches_the_pre_change_logits_bit_for_bit() -> None:
    """Default-off must be the old tape: same seed, same logits, byte for byte.

    The digest pins the stock per-position path at the current
    `weight_qat="ternary_native"` default, single-threaded, seed 5 for the
    weights and seed 123 for the input. It is identical on the pre-content-tape
    tree (including the commit before a19823e, which flipped the ModelConfig
    default from `weight_qat="none"` to `ternary_native` and changed the
    un-pinned digest); the width is pinned here so an unrelated default flip
    cannot move it again. Explicit `shift` must also land on the same bytes as
    the omitted default.
    """
    import hashlib

    import torch
    from dormouse_core.counters import Counters

    from dormouse_train.model.model import DormouseModel

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(5)
        model = DormouseModel(_tiny_tape_config(tape_cells=8, weight_qat="ternary_native"))
        model.eval()
        torch.manual_seed(123)
        x = torch.randint(0, 256, (2, 32))
        with torch.no_grad():
            logits = model(x)
        digest = hashlib.sha256(logits.numpy().tobytes()).hexdigest()
        assert digest == "6d1b988815eb548f9d18a3e6d76f1ee6196762412efdd784d52d42148f4ab55c"
        torch.manual_seed(5)
        explicit = DormouseModel(
            _tiny_tape_config(tape_cells=8, weight_qat="ternary_native", tape_address_mode="shift")
        )
        explicit.eval()
        with torch.no_grad():
            assert torch.equal(logits, explicit(x))
        counters = Counters()
        model.loss(x, x.clone(), counters=counters)
        #: Legacy counting is one write/read per pass (passes - 1 = 3), and the
        #: content counter is neither fired nor armed on the stock path.
        assert counters.counts["tape_write"] == 3
        assert counters.counts["tape_read"] == 3
        assert counters.counts.get("tape_content_reads", 0) == 0
        assert "tape_content_reads" not in counters.enabled
    finally:
        torch.set_num_threads(previous)


def test_content_mode_counts_per_token_on_one_shared_bank() -> None:
    """Content mode writes one shared bank and counts one read per token query."""
    import torch
    from dormouse_core.counters import Counters

    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(0)
    model = DormouseModel(
        _tiny_tape_config(
            loop_passes=3,
            tape_cells=32,
            tape_address_mode="content",
            tape_read_mode="unit",
        )
    )
    torch.manual_seed(1)
    x = torch.randint(0, 256, (2, 32))
    counters = Counters()
    loss = model.loss(x, x.clone(), counters=counters)
    #: Two tape steps (passes - 1) x 32 positions, per the proto's convention.
    assert counters.counts["tape_write"] == 64
    assert counters.counts["tape_read"] == 64
    assert counters.counts["tape_content_reads"] == 64
    assert "tape_content_reads" in counters.enabled
    counters.check()
    #: One bank of `tape_cells` per sequence (2, 32, 64), not the stock
    #: per-position bank (2 * 32, 32, 64).
    assert model.tape_state is not None
    assert tuple(model.tape_state.cells.shape) == (2, 32, 64)
    loss.backward()
    assert model.tape is not None
    assert float(model.tape.key.weight.grad.abs().sum()) > 0.0
    assert float(model.tape.add.weight.grad.abs().sum()) > 0.0


def test_content_read_all_never_reads_a_future_cell() -> None:
    """Changing positions 8+ must not move reads at positions 0..7, at all."""
    import torch

    from dormouse_train.model.tape import Tape

    torch.manual_seed(3)
    tape = Tape(12, 16, address_mode="content")
    with torch.no_grad():
        tape.key.weight.copy_(torch.eye(16))
        tape.add.weight.copy_(torch.eye(16))
        first = torch.randn(1, 12, 16)
        second = first.clone()
        second[:, 8:] += 5.0 * torch.randn(1, 4, 16)
        read_first = tape.read_all(tape.write_sequential(first), first)
        read_second = tape.read_all(tape.write_sequential(second), second)
    assert torch.equal(read_first[:, :8], read_second[:, :8])


def test_content_model_outputs_do_not_see_future_tokens() -> None:
    """Logits up to position t are unchanged when every token after t changes."""
    import torch

    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(0)
    model = DormouseModel(
        _tiny_tape_config(tape_cells=32, tape_address_mode="content", tape_read_mode="unit")
    )
    model.eval()
    torch.manual_seed(2)
    first = torch.randint(0, 256, (2, 32))
    second = first.clone()
    second[:, 11:] = (second[:, 11:] + 37) % 256
    with torch.no_grad():
        logits_first = model(first)
        logits_second = model(second)
    assert torch.equal(logits_first[:, :11], logits_second[:, :11])
    assert not torch.allclose(logits_first[:, 11:], logits_second[:, 11:])


def test_content_read_retrieves_the_written_cell() -> None:
    """A later query holding a written pattern must read that pattern's cell back.

    With identity `key`/`add` projections the write is a selection, so the
    read at a query position is scored by which cell the read vector is
    nearest to (cosine), not by re-running the read's own scoring formula.
    The threshold is the spec's 95%; the measured value on this seed is 16/16.
    """
    import torch

    from dormouse_train.model.tape import Tape

    torch.manual_seed(4)
    tape = Tape(32, 32, address_mode="content")
    with torch.no_grad():
        tape.key.weight.copy_(torch.eye(32))
        tape.add.weight.copy_(torch.eye(32))
        patterns = torch.randn(16, 32)
        written = torch.zeros(1, 32, 32)
        written[0, :16] = patterns
        cells = tape.write_sequential(written)
        queries = torch.zeros(1, 32, 32)
        queries[0, 16:] = patterns
        read = tape.read_all(cells, queries)
        read_norm = torch.nn.functional.normalize(read[0, 16:], dim=-1)
        cell_norm = torch.nn.functional.normalize(cells[0], dim=-1)
        picked = (read_norm @ cell_norm.T).argmax(dim=-1)
    accuracy = float((picked == torch.arange(16)).float().mean())
    assert accuracy >= 0.95, accuracy


def test_content_move_is_pure_content_addressing() -> None:
    """In content mode `move` is `content_address`: the shift head is not used."""
    import torch

    from dormouse_train.model.tape import Tape

    torch.manual_seed(6)
    tape = Tape(8, 16, address_mode="content")
    state = tape.init(2, torch.device("cpu"), torch.float32)
    query = torch.randn(2, 16)
    assert torch.equal(tape.move(state, query), tape.content_address(state, query))


def test_tape_refuses_an_unknown_address_mode() -> None:
    """A typo'd mode must refuse at construction, not fall through to shift."""
    import pytest

    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.tape import Tape

    with pytest.raises(ValueError, match="address_mode"):
        Tape(8, 16, address_mode="bogus")
    with pytest.raises(ValueError, match="address_mode"):
        DormouseModel(_tiny_tape_config(tape_cells=8, tape_address_mode="bogus"))


def test_warm_start_moves_between_shift_and_content_with_the_same_cells() -> None:
    """Content mode adds no parameters, so the two modes share one state shape.

    Warm-starting either way with the same `tape_cells` must load every tape
    tensor, and a checkpoint missing a tape tensor must still be refused:
    `tape.*` is not on the new-head allowance list.
    """
    import pytest
    import torch
    from dormouse_core.errors import LoudError

    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import warm_start

    torch.manual_seed(7)
    shift = DormouseModel(_tiny_tape_config(tape_cells=8))
    torch.manual_seed(8)
    content = DormouseModel(_tiny_tape_config(tape_cells=8, tape_address_mode="content"))
    assert set(shift.state_dict()) == set(content.state_dict())
    warm_start(content, shift.state_dict())
    assert content.tape is not None and shift.tape is not None
    assert torch.equal(content.tape.key.weight, shift.tape.key.weight)
    warm_start(shift, content.state_dict())
    assert torch.equal(shift.tape.add.weight, content.tape.add.weight)
    stripped = dict(shift.state_dict())
    del stripped["tape.key.weight"]
    with pytest.raises(LoudError, match=r"tape\.key\.weight"):
        warm_start(content, stripped)


def test_tape_address_mode_round_trips_through_a_toml(tmp_path) -> None:
    """The loader must carry the key; a dropped parser would train shift silently."""
    from dataclasses import fields

    from test_config import write_config

    from dormouse_train.config import ModelConfig
    from dormouse_train.config_load import load_config

    defaults = {field.name: field.default for field in fields(ModelConfig)}
    assert defaults["tape_address_mode"] == "shift"
    assert defaults["tape_cells"] == 0
    content = load_config(
        write_config(
            tmp_path,
            seq_len=32,
            model={
                "loop_passes": 3,
                "tape_cells": 32,
                "tape_address_mode": '"content"',
                "tape_read_mode": '"unit"',
            },
        )
    ).model
    assert content.tape_address_mode == "content"
    assert content.tape_cells == 32
    stock = load_config(write_config(tmp_path, model={"loop_passes": 3, "tape_cells": 16})).model
    assert stock.tape_address_mode == "shift"
    assert stock.tape_cells == 16


def test_invalid_tape_address_combinations_are_refused(tmp_path) -> None:
    """Content needs a bank and a known mode; both refusals name the key."""
    import pytest
    from test_config import write_config

    from dormouse_train.config_load import load_config

    cases = [
        ({"tape_address_mode": '"content"'}, "tape_cells"),
        (
            {
                "tape_address_mode": '"bogus"',
                "tape_cells": 16,
                "loop_passes": 3,
            },
            "tape_address_mode",
        ),
    ]
    for model, match in cases:
        with pytest.raises(ValueError, match=match):
            load_config(write_config(tmp_path, model=model))


def test_tape_content_reads_are_armed_only_in_content_mode(tmp_path) -> None:
    """`wire` arms the content counter exactly when the flag is on."""
    import torch
    from test_config import write_config

    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.wiring import wire

    def wired(model: dict) -> object:
        config = load_config(write_config(tmp_path, vocab=257, model=model))
        return wire(
            config,
            DormouseModel(config.model),
            engine="AdamW8Bit",
            clip=None,
            device=torch.device("cpu"),
        )

    #: Content mode needs tape_cells >= seq_len (128 here); the shift arm shares the base.
    base = {"loop_passes": 3, "tape_cells": 128}
    assert "tape_content_reads" not in wired(base).enabled  # type: ignore[attr-defined]
    armed = wired({**base, "tape_address_mode": '"content"'})
    assert "tape_content_reads" in armed.enabled  # type: ignore[attr-defined]
    assert armed.required["tape_content_reads"] == "tape_content_reads"  # type: ignore[attr-defined]


def test_content_tape_runs_under_gradient_checkpointing() -> None:
    """The checkpointed content step recomputes to the eager loss and grads flow."""
    import torch

    from dormouse_train.model.model import DormouseModel

    config = _tiny_tape_config(tape_cells=32, tape_address_mode="content", tape_read_mode="unit")
    torch.manual_seed(11)
    eager = DormouseModel(config)
    torch.manual_seed(11)
    checkpointed = DormouseModel(config, grad_checkpoint=True)
    torch.manual_seed(12)
    x = torch.randint(0, 256, (2, 32))
    eager_loss = eager.loss(x, x.clone())
    checkpointed_loss = checkpointed.loss(x, x.clone())
    assert torch.allclose(eager_loss, checkpointed_loss)
    checkpointed_loss.backward()
    assert checkpointed.tape is not None
    grad = checkpointed.tape.key.weight.grad
    assert grad is not None and float(grad.abs().sum()) > 0.0


def test_content_tape_refuses_seq_longer_than_the_bank(tmp_path) -> None:
    """Auditor probe: cells=4, seq=8 must refuse, not clamp future writes into cell 3.

    Before the fix the last cell piled positions 3..7 and a query at position 3
    read token 7's write. Both layers refuse now: `write_sequential` at runtime
    and config load when `tape_cells < seq_len` in content mode.
    """
    import pytest
    import torch
    from dormouse_core.errors import LoudError
    from test_config import write_config

    from dormouse_train.config_load import load_config
    from dormouse_train.model.tape import Tape

    tape = Tape(4, 16, address_mode="content")
    hidden = torch.randn(1, 8, 16)
    with pytest.raises(LoudError, match=r"tape_cells=4 < seq_len=8"):
        tape.write_sequential(hidden)
    with pytest.raises(ValueError, match=r"tape_cells=4 < model\.seq_len=8"):
        load_config(
            write_config(
                tmp_path,
                seq_len=8,
                model={
                    "loop_passes": 3,
                    "tape_cells": 4,
                    "tape_address_mode": '"content"',
                },
            )
        )
