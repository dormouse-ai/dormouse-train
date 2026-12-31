"""Config parsing and the refusals that run before the first step."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from dormouse_core.errors import LoudError

from dormouse_train.config import AntiHallucConfig, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import load_config


def write_config(
    tmp_path: Path,
    *,
    seq_len: int = 128,
    vocab: int = 32768,
    weight_qat: str | None = None,
    ffn_tsct_rank: int | None = None,
    loop: dict[str, object] | None = None,
    model: dict[str, object] | None = None,
    train: dict[str, object] | None = None,
    grad_checkpoint: bool = False,
) -> Path:
    """Write a complete config whose data paths exist."""
    train_path = tmp_path / "train.bin"
    heldout = tmp_path / "heldout.bin"
    tokenizer = tmp_path / "tokenizer.json"
    train_path.write_bytes(b"\0" * 16)
    heldout.write_bytes(b"\0" * 16)
    tokenizer.write_text("{}", encoding="utf-8")
    extra = ""
    if weight_qat is not None:
        extra += f'weight_qat = "{weight_qat}"\n'
    if ffn_tsct_rank is not None:
        extra += f"ffn_tsct_rank = {ffn_tsct_rank}\n"
    for key, value in (loop or {}).items():
        rendered = str(value).lower() if isinstance(value, bool) else value
        extra += f"{key} = {rendered}\n"
    for key, value in (model or {}).items():
        rendered = str(value).lower() if isinstance(value, bool) else value
        extra += f"{key} = {rendered}\n"
    train_extra = ""
    for key, value in (train or {}).items():
        rendered = str(value).lower() if isinstance(value, bool) else value
        train_extra += f"{key} = {rendered}\n"
    config = tmp_path / "config.toml"
    config.write_text(
        f"""
[model]
layers = 2
d_model = 64
n_heads = 4
n_kv_heads = 2
head_dim = 16
d_ffn = 256
vocab = {vocab}
seq_len = {seq_len}
{extra}
[data]
train = "{train_path}"
heldout = "{heldout}"
tokenizer = "{tokenizer}"
dtype = "uint16"
kind = "sft"

[train]
tokens = 1_000_000
batch = 2
lr = 1e-3
warmup = 0.01
schedule = "wsd"
seed = 7
out = "runs/test"
eval_batches = 4
eval_every = 500
ckpt_every = 500
grad_clip = 1.0
bytes_per_token = 4.5
grad_checkpoint = {str(grad_checkpoint).lower()}
{train_extra}init_from = "base.pt"
""",
        encoding="utf-8",
    )
    return config


def test_the_four_bit_activation_store_needs_the_parameter_clip(tmp_path: Path) -> None:
    """The store is what spikes `beta.scale`; without the cap it is a countdown to NaN."""
    path = write_config(
        tmp_path,
        model={"activation_store": '"fp4"'},
        train={"param_clip": 0.0},
        grad_checkpoint=True,
    )
    with pytest.raises(ValueError, match=r"needs train\.param_clip"):
        load_config(path)


def test_the_four_bit_store_is_accepted_with_the_cap(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        model={"activation_store": '"fp4"'},
        train={"param_clip": 4.0},
        grad_checkpoint=True,
    )
    assert load_config(path).model.activation_store == "fp4"


def test_the_depth_cascade_parses(tmp_path: Path) -> None:
    """The two cascade keys are read from the model table."""
    path = write_config(
        tmp_path,
        loop={
            "loop_passes": 4,
            "loop_start_frac": 0.0,
            "loop_end_frac": 1.0,
            "loop_depth_cascade": 1,
            "cascade_easy_frac": 0.85,
        },
    )
    config = load_config(path)
    assert config.model.loop_depth_cascade == 1
    assert config.model.cascade_easy_frac == 0.85


def test_the_depth_cascade_needs_an_extra_pass_to_save(tmp_path: Path) -> None:
    """A split at or past loop_passes would stop tokens after the last pass ran."""
    path = write_config(
        tmp_path,
        loop={"loop_passes": 2, "loop_depth_cascade": 2, "cascade_easy_frac": 0.85},
    )
    with pytest.raises(ValueError, match="loop_depth_cascade"):
        load_config(path)


def test_the_depth_cascade_refuses_a_fraction_of_one(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        loop={"loop_passes": 4, "loop_depth_cascade": 1, "cascade_easy_frac": 1.0},
    )
    with pytest.raises(ValueError, match="cascade_easy_frac"):
        load_config(path)


def test_the_depth_cascade_refuses_cuda_graph(tmp_path: Path) -> None:
    """The hard-token count is data-dependent; a captured step fixes every shape."""
    path = write_config(
        tmp_path,
        loop={"loop_passes": 4, "loop_depth_cascade": 1, "cascade_easy_frac": 0.85},
    )
    path.write_text(path.read_text(encoding="utf-8") + "cuda_graph = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cuda_graph"):
        load_config(path)


def test_the_window_cascade_parses(tmp_path: Path) -> None:
    """The window threshold is one float; it does not touch the per-token keys."""
    path = write_config(
        tmp_path,
        loop={"loop_passes": 4, "cascade_entropy_threshold": 5.25},
    )
    config = load_config(path)
    assert config.model.cascade_entropy_threshold == 5.25
    assert config.model.loop_depth_cascade == 0


def test_the_window_cascade_needs_a_pass_to_skip(tmp_path: Path) -> None:
    """At two passes the easy branch saves nothing, so the config is refused."""
    path = write_config(
        tmp_path,
        loop={"loop_passes": 2, "cascade_entropy_threshold": 5.0},
    )
    with pytest.raises(ValueError, match="loop_passes"):
        load_config(path)


def test_the_window_cascade_refuses_cuda_graph(tmp_path: Path) -> None:
    """The pass count is data-dependent; a captured step fixes it."""
    path = write_config(
        tmp_path,
        loop={"loop_passes": 4, "cascade_entropy_threshold": 5.0},
    )
    path.write_text(path.read_text(encoding="utf-8") + "cuda_graph = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cuda_graph"):
        load_config(path)


def test_the_fp4_dx_backward_refuses_cuda_graph(tmp_path: Path) -> None:
    """The dx backward segfaulted cuGraphLaunch on replay; refuse at load, not run."""
    for mode in ("dx", "both"):
        path = write_config(
            tmp_path,
            model={"lowbit_mode": '"nvfp4"', "lowbit_backward": f'"{mode}"'},
            train={"cuda_graph": True, "optimizer": '"adamw8bit"'},
        )
        with pytest.raises(LoudError, match=r"lowbit_backward"):
            load_config(path)


def test_the_fp4_dw_backward_loads_with_cuda_graph(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        model={"lowbit_mode": '"nvfp4"', "lowbit_backward": '"dw"'},
        train={"cuda_graph": True, "optimizer": '"adamw8bit"'},
    )
    assert load_config(path).model.lowbit_backward == "dw"


def test_load_config_parses_every_field(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path))
    assert (config.model.layers, config.model.d_model) == (2, 64)
    assert (config.model.n_heads, config.model.n_kv_heads) == (4, 2)
    assert config.model.seq_len == 128
    assert config.model.vocab == 32768
    assert config.data.train.name == "train.bin"
    assert config.data.heldout.name == "heldout.bin"
    assert config.data.tokenizer.name == "tokenizer.json"
    assert config.data.dtype == "uint16"
    assert config.data.kind == "sft"
    assert config.train.tokens == 1_000_000
    assert config.train.batch == 2
    assert config.train.lr == 1e-3
    assert config.train.schedule == "wsd"
    assert config.train.seed == 7
    assert config.train.out == Path("runs/test")
    assert config.train.eval_batches == 4
    assert config.train.eval_every == 500
    assert config.train.ckpt_every == 500
    assert config.train.grad_clip == 1.0
    assert config.train.bytes_per_token == 4.5
    assert config.train.grad_checkpoint is False
    assert config.train.init_from == Path("base.pt")


def test_compile_and_graph_flags_are_optional(tmp_path: Path) -> None:
    """Absent keys mean both accelerations are off; present keys are read as booleans."""
    path = write_config(tmp_path)
    assert (load_config(path).train.torch_compile, load_config(path).train.cuda_graph) == (
        False,
        False,
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "grad_checkpoint = false",
            "grad_checkpoint = false\ntorch_compile = true\ncuda_graph = true",
        ),
        encoding="utf-8",
    )
    config = load_config(path)
    assert (config.train.torch_compile, config.train.cuda_graph) == (True, True)


def test_seq_len_zero_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seq_len must be > 0"):
        load_config(write_config(tmp_path, seq_len=0))


def test_wrong_vocab_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vocab must be 32768"):
        load_config(write_config(tmp_path, vocab=32000))


def test_unknown_data_kind_is_refused(tmp_path: Path) -> None:
    config = write_config(tmp_path).read_text(encoding="utf-8")
    config = config.replace('kind = "sft"', 'kind = "chat"')
    path = tmp_path / "kind.toml"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError, match=r"data\.kind must be pretrain or sft"):
        load_config(path)


def test_missing_data_path_is_refused(tmp_path: Path) -> None:
    config = write_config(tmp_path).read_text(encoding="utf-8")
    config = config.replace("train.bin", "absent.bin")
    path = tmp_path / "missing.toml"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError, match=r"data\.train does not exist"):
        load_config(path)


def test_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="config does not exist"):
        load_config(tmp_path / "absent.toml")


def test_the_arch_flags_default_to_rope_and_swiglu(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path))
    assert config.model.rope is True
    assert config.model.ffn_act == "swiglu"


def test_the_arch_flags_are_parsed(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, loop={"rope": False, "ffn_act": '"situ"'}))
    assert config.model.rope is False
    assert config.model.ffn_act == "situ"


def test_an_unknown_ffn_act_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"ffn_act must be one of swiglu, situ"):
        load_config(write_config(tmp_path, loop={"ffn_act": '"gelu"'}))


def test_the_quantisation_slots_default_to_the_product_arm(tmp_path: Path) -> None:
    """There is no dense model: the product is ternary, so an omitted key means ternary."""
    config = load_config(write_config(tmp_path))
    assert config.model.weight_qat == "ternary_native"
    assert config.model.ffn_tsct_rank == 0


def test_a_dense_model_is_refused_outside_a_research_run(tmp_path: Path) -> None:
    """`none` exists only for a measurement arm, and the arm must say so in the journal."""
    with pytest.raises((ValueError, LoudError), match=r"research"):
        load_config(write_config(tmp_path, weight_qat="none"))
    config = load_config(write_config(tmp_path, weight_qat="none", train={"research": True}))
    assert config.model.weight_qat == "none"


def test_the_quantisation_slots_are_parsed(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, weight_qat="ternary_native", ffn_tsct_rank=16))
    assert config.model.weight_qat == "ternary_native"
    assert config.model.ffn_tsct_rank == 16


def test_an_unknown_weight_qat_is_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path, weight_qat="int4")
    with pytest.raises(LoudError, match=r"weight_qat='int4' is not a product mode"):
        load_config(path)


def test_a_negative_tsct_rank_is_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path, ffn_tsct_rank=-1)
    with pytest.raises(ValueError, match=r"ffn_tsct_rank must be >= 0"):
        load_config(path)


def test_a_tsct_rank_wider_than_the_short_side_is_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path, ffn_tsct_rank=65)
    with pytest.raises(ValueError, match=r"exceeds min\(d_model, d_ffn\)=64"):
        load_config(path)


def test_the_loop_slots_default_to_the_flat_stack(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path))
    assert config.model.loop_passes == 1
    assert config.model.adaptive_loop is False
    assert 0.0 <= config.model.loop_start_frac < config.model.loop_end_frac <= 1.0


def test_the_loop_slots_are_parsed(tmp_path: Path) -> None:
    config = load_config(
        write_config(
            tmp_path,
            loop={
                "loop_passes": 4,
                "loop_start_frac": 0.25,
                "loop_end_frac": 0.75,
                "adaptive_loop": True,
                "adaptive_threshold": 0.4,
                "loop_bias_start": -2.0,
                "loop_bias_end": 2.5,
                "loop_log_pass_loss": True,
            },
        )
    )
    assert config.model.loop_passes == 4
    assert config.model.adaptive_loop is True
    assert config.model.adaptive_threshold == 0.4
    assert config.model.loop_bias_start == -2.0
    assert config.model.loop_bias_end == 2.5
    assert config.model.loop_log_pass_loss is True


@pytest.mark.parametrize("loop", [{"loop_passes": 0}, {"loop_passes": 1025}])
def test_a_loop_pass_count_outside_one_to_one_thousand_twenty_four_is_refused(
    tmp_path: Path, loop: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match=r"loop_passes must be in \[1, 1024\]"):
        load_config(write_config(tmp_path, loop=loop))


@pytest.mark.parametrize(
    "loop",
    [
        {"loop_passes": 4, "loop_streams": 3},
        {"loop_passes": 6, "loop_streams": 2, "loop_depth_cascade": 1},
    ],
)
def test_a_dual_stream_config_that_cannot_run_is_refused(
    tmp_path: Path, loop: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match=r"loop_streams|not composed"):
        load_config(write_config(tmp_path, loop=loop))


@pytest.mark.parametrize(
    "loop", [{"loop_passes": 3, "loop_streams": 2}, {"loop_passes": 2, "loop_streams": 2}]
)
def test_a_dual_stream_budget_that_cannot_split_is_refused(
    tmp_path: Path, loop: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match=r"even loop_passes >= 4"):
        load_config(write_config(tmp_path, loop=loop))


def test_the_dual_stream_slots_are_parsed(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, loop={"loop_passes": 4, "loop_streams": 2}))
    assert config.model.loop_streams == 2


def test_a_256_slice_scan_config_is_accepted(tmp_path: Path) -> None:
    """262,144 tokens as 256 slices of 1,024 is the long-context target."""
    path = write_config(
        tmp_path,
        seq_len=262144,
        loop={
            "loop_passes": 256,
            "loop_scan": True,
            "attn_pattern": ["kda"],
            "loop_scan_halo": 64,
        },
    )
    config = load_config(path)
    assert config.model.seq_len // config.model.loop_passes == 1024


def test_a_scan_window_that_does_not_tile_the_passes_is_refused(tmp_path: Path) -> None:
    """The remainder would bypass every block, so it is a config error."""
    path = write_config(
        tmp_path,
        seq_len=128,
        loop={
            "loop_passes": 3,
            "loop_scan": True,
            "attn_pattern": ["kda"],
            "loop_scan_halo": 64,
        },
    )
    with pytest.raises(ValueError, match="tile loop_passes exactly"):
        load_config(path)


def test_scan_runs_with_per_pass_supervision(tmp_path: Path) -> None:
    """The combination this project needs: every pass reads its slice and gets a loss."""
    config = load_config(
        write_config(
            tmp_path,
            loop={
                "loop_passes": 4,
                "loop_scan": True,
                "kda_chunk": 16,
                "loop_loss_weight": 0.5,
                "loop_log_pass_loss": True,
            },
        )
    )
    assert config.model.loop_scan is True
    assert config.model.loop_loss_weight == 0.5
    assert config.model.loop_log_pass_loss is True


def test_scan_refuses_only_the_enabled_mechanism(tmp_path: Path) -> None:
    """`mor` is the one named, not the whole list, and the rest of the config stands."""
    with pytest.raises(ValueError, match=r"does not run mor"):
        load_config(
            write_config(
                tmp_path,
                loop={"loop_passes": 4, "loop_scan": True, "kda_chunk": 16, "mor": True},
            )
        )


def test_scan_refuses_the_four_bit_store_by_name(tmp_path: Path) -> None:
    """A per-slice store cannot replay a four-bit carry boundary as the same function."""
    with pytest.raises(ValueError, match=r"does not run activation_store"):
        load_config(
            write_config(
                tmp_path,
                grad_checkpoint=True,
                train={"param_clip": 4.0},
                model={"activation_store": '"fp4"'},
                loop={"loop_passes": 4, "loop_scan": True, "kda_chunk": 16},
            )
        )


def test_an_unknown_scan_refusal_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"not a scan refusal"):
        load_config(
            write_config(
                tmp_path,
                loop={
                    "loop_passes": 4,
                    "loop_scan": True,
                    "kda_chunk": 16,
                    "loop_scan_incompatible": ["wiggle"],
                },
            )
        )


def test_a_scan_halo_below_the_chunk_is_refused(tmp_path: Path) -> None:
    """A halo is rounded to whole chunks; 32 with chunk 64 is not the halo asked for."""
    path = write_config(
        tmp_path,
        seq_len=256,
        loop={
            "loop_passes": 2,
            "loop_scan": True,
            "attn_pattern": ["kda"],
            "loop_scan_halo": 32,
        },
    )
    with pytest.raises(ValueError, match="not a multiple of"):
        load_config(path)


def test_an_empty_loop_window_is_refused(tmp_path: Path) -> None:
    path = write_config(
        tmp_path, loop={"loop_passes": 2, "loop_start_frac": 0.8, "loop_end_frac": 0.8}
    )
    with pytest.raises(ValueError, match=r"loop_start_frac must be < loop_end_frac"):
        load_config(path)


def test_an_adaptive_threshold_outside_zero_one_is_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path, loop={"adaptive_loop": True, "adaptive_threshold": 1.0})
    with pytest.raises(ValueError, match=r"adaptive_threshold must be in \(0, 1\)"):
        load_config(path)


def test_the_vision_slots_default_to_off(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path))
    assert config.model.vision is False
    assert config.model.vision_tokens == 0


def test_the_vision_slots_are_parsed(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, loop={"vision": True, "vision_tokens": 8}))
    assert config.model.vision is True
    assert config.model.vision_tokens == 8


def test_vision_tokens_outside_the_window_are_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path, loop={"vision": True, "vision_tokens": 128})
    with pytest.raises(ValueError, match=r"vision_tokens must be in \[1, seq_len\)"):
        load_config(path)


def test_vision_tokens_without_vision_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="with vision=false"):
        load_config(write_config(tmp_path, loop={"vision_tokens": 8}))


def test_sleep_chunks_defaults_off(tmp_path: Path) -> None:
    assert load_config(write_config(tmp_path)).model.sleep_chunks == 0


def test_sleep_chunks_is_parsed(tmp_path: Path) -> None:
    config = load_config(
        write_config(
            tmp_path,
            loop={"sleep_chunks": 2, "attn_pattern": '["kda", "kda"]', "kda_chunk": 16},
        )
    )
    assert config.model.sleep_chunks == 2


def test_a_sleep_chunk_count_that_does_not_divide_the_window_is_refused(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        loop={"sleep_chunks": 3, "attn_pattern": '["kda", "kda"]', "kda_chunk": 16},
    )
    with pytest.raises(ValueError, match=r"sleep_chunks=3 does not tile seq_len=128"):
        load_config(path)


def test_a_negative_sleep_chunk_count_is_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path, loop={"sleep_chunks": -1})
    with pytest.raises(ValueError, match=r"model\.sleep_chunks must be >= 0"):
        load_config(path)


def test_sleep_needs_a_kda_layer_to_carry_the_state(tmp_path: Path) -> None:
    path = write_config(tmp_path, loop={"sleep_chunks": 2})
    with pytest.raises(ValueError, match=r"sleep_chunks needs a kda layer"):
        load_config(path)


def test_a_sleep_chunk_must_tile_the_kda_chunk(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        loop={"sleep_chunks": 4, "attn_pattern": '["kda", "kda"]', "kda_chunk": 64},
    )
    with pytest.raises(ValueError, match=r"sleep chunk 32 does not tile kda_chunk=64"):
        load_config(path)


def add_antihalluc(path: Path, **fields: object) -> Path:
    """Append a `[antihalluc]` table to a config written by `write_config`."""
    lines = ["\n[antihalluc]\n"]
    for key, value in fields.items():
        if isinstance(value, bool):
            lines.append(f"{key} = {str(value).lower()}\n")
        elif isinstance(value, str):
            lines.append(f'{key} = "{value}"\n')
        else:
            lines.append(f"{key} = {value}\n")
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(lines)
    return path


def test_the_antihalluc_switches_default_to_off(tmp_path: Path) -> None:
    anti = load_config(write_config(tmp_path)).antihalluc
    assert anti.eval is False
    assert anti.eval_set is None
    assert anti.sft_grounding is False
    assert anti.verifier is False
    assert anti.hallucination_steering is False
    assert anti.steering_strength == 1.0
    assert anti.steering_layer == -1
    assert anti.calibration is None


def test_the_antihalluc_switches_are_parsed(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    eval_set = tmp_path / "eval.jsonl"
    eval_set.write_text("{}\n", encoding="utf-8")
    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"")
    add_antihalluc(
        path,
        eval_set=str(eval_set),
        hallucination_steering=True,
        steering_strength=0.25,
        steering_layer=0,
        calibration=str(calibration),
    )
    anti = load_config(path).antihalluc
    assert anti.eval is False
    assert anti.eval_set == eval_set
    assert anti.sft_grounding is False
    assert anti.verifier is False
    assert anti.hallucination_steering is True
    assert anti.steering_strength == 0.25
    assert anti.steering_layer == 0
    assert anti.calibration == calibration


@pytest.mark.parametrize("flag", ["eval", "sft_grounding", "verifier"])
def test_an_unwired_antihalluc_switch_is_refused(tmp_path: Path, flag: str) -> None:
    """A parsed-but-unused switch would let a report claim a pipeline that never ran."""
    fields: dict[str, object] = {flag: True}
    if flag == "eval":
        eval_set = tmp_path / "eval.jsonl"
        eval_set.write_text("{}\n", encoding="utf-8")
        fields["eval_set"] = str(eval_set)
    path = add_antihalluc(write_config(tmp_path), **fields)
    with pytest.raises(LoudError, match=rf"antihalluc\.{flag} is true but it is not wired"):
        load_config(path)


def test_a_negative_steering_strength_is_refused(tmp_path: Path) -> None:
    path = add_antihalluc(write_config(tmp_path), steering_strength=-0.1)
    with pytest.raises(ValueError, match=r"steering_strength must be >= 0"):
        load_config(path)


def test_a_steering_layer_outside_the_stack_is_refused(tmp_path: Path) -> None:
    for layer in (2, -3):
        path = add_antihalluc(write_config(tmp_path), steering_layer=layer)
        with pytest.raises(ValueError, match=r"steering_layer must be in \[-2, 2\)"):
            load_config(path)


def test_eval_needs_a_set(tmp_path: Path) -> None:
    path = add_antihalluc(write_config(tmp_path), eval=True)
    with pytest.raises(ValueError, match="eval_set is missing"):
        load_config(path)


def test_a_missing_eval_set_is_refused(tmp_path: Path) -> None:
    path = add_antihalluc(
        write_config(tmp_path), eval=True, eval_set=str(tmp_path / "absent.jsonl")
    )
    with pytest.raises(ValueError, match="eval_set does not exist"):
        load_config(path)


def test_steering_needs_a_positive_strength(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"")
    path = add_antihalluc(
        write_config(tmp_path),
        hallucination_steering=True,
        steering_strength=0.0,
        calibration=str(calibration),
    )
    with pytest.raises(ValueError, match="needs a positive strength"):
        load_config(path)


def test_steering_needs_a_calibration(tmp_path: Path) -> None:
    path = add_antihalluc(write_config(tmp_path), hallucination_steering=True)
    with pytest.raises(ValueError, match=r"needs antihalluc\.calibration"):
        load_config(path)


def test_a_missing_calibration_is_refused(tmp_path: Path) -> None:
    path = add_antihalluc(
        write_config(tmp_path),
        hallucination_steering=True,
        calibration=str(tmp_path / "absent.npz"),
    )
    with pytest.raises(ValueError, match="calibration does not exist"):
        load_config(path)


@pytest.mark.parametrize("acceleration", ["torch_compile", "cuda_graph"])
def test_steering_cannot_run_inside_a_captured_or_compiled_step(
    tmp_path: Path, acceleration: str
) -> None:
    path = write_config(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "grad_checkpoint = false", f"grad_checkpoint = false\n{acceleration} = true"
    )
    path.write_text(text, encoding="utf-8")
    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"")
    add_antihalluc(path, hallucination_steering=True, calibration=str(calibration))
    with pytest.raises(ValueError, match="cannot run inside torch_compile or cuda_graph"):
        load_config(path)


def test_a_non_boolean_antihalluc_flag_is_refused(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n[antihalluc]\neval = 1\n")
    with pytest.raises(ValueError, match=r"antihalluc\.eval must be true or false"):
        load_config(path)


def test_a_key_in_the_wrong_table_is_refused(tmp_path: Path) -> None:
    """The silent bug: `cuda_graph` under `[model]` parsed as if it were on."""
    path = write_config(tmp_path, loop={"cuda_graph": True})
    with pytest.raises(LoudError, match=r"\[model\]: cuda_graph"):
        load_config(path)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("cuda_graphs = true", r"\[train\]: cuda_graphs"),
        ("\n[antihalluc]\nbogus_switch = true", r"\[antihalluc\]: bogus_switch"),
        ("\n[model2]\nlayers = 2", r"unknown table\(s\) model2"),
    ],
)
def test_every_table_refuses_an_unknown_key(tmp_path: Path, text: str, match: str) -> None:
    path = write_config(tmp_path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")
    with pytest.raises(LoudError, match=match):
        load_config(path)


def test_four_bit_weights_refuse_the_ternary_forward_gemm(tmp_path: Path) -> None:
    """`lowbit_mode` drives the ternary codes' GEMM; a four-bit body never calls it."""
    path = write_config(tmp_path, weight_qat="int4_native", model={"lowbit_mode": '"nvfp4"'})
    with pytest.raises(LoudError, match=r"lowbit_mode"):
        load_config(path)


def test_four_bit_weights_quantise_the_ffn_factor_pair(tmp_path: Path) -> None:
    """`ffn_tsct_rank` is not ternary-only: a four-bit body reads its factors at four bits.

    `configs/train_fp4_rank256.toml` is exactly this combination. `FactorLinear` is not
    an `nn.Linear`, so a test that only looks at `nn.Linear` never sees the pair; the
    factors would train on their fp32 shadows while the file anchor charges them four
    bits. Only the released head stays fp32.
    """
    import torch
    from torch import nn

    from dormouse_train.model.lowbit import NativeInt4Linear
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.tsct import NativeFactorLinear

    config = load_config(
        write_config(
            tmp_path,
            weight_qat="int4_native",
            ffn_tsct_rank=16,
            model={"factor_bits": 4},
        )
    )
    model = DormouseModel(config.model)
    mlp = model.blocks[0].mlp
    assert isinstance(mlp.gate, NativeFactorLinear), "the ffn gate factor pair stayed fp32"
    assert isinstance(mlp.up, NativeFactorLinear), "the ffn up factor pair stayed fp32"
    assert isinstance(mlp.down, NativeFactorLinear), "the ffn down factor pair stayed fp32"
    assert mlp.up.bits == 4
    #: The read is the per-row INT4 code, not the shadow: every code lies on the
    #: integer grid `round(w / (absmean(w)/√7))` inside [-8, 7].
    code = mlp.up.u_code()
    scale = mlp.up.u.detach().abs().mean(dim=-1, keepdim=True) / torch.tensor(7.0).sqrt()
    quotient = (code / scale).detach()
    assert torch.allclose(quotient, quotient.round(), atol=1e-4)
    assert quotient.abs().max() <= 8.0
    assert not torch.equal(code, mlp.up.u), "the forward read the fp32 shadow"
    stayed = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and not isinstance(module, NativeInt4Linear)
    ]
    assert stayed == ["head"], "a dense projection other than the released head stayed fp32"


def test_four_bit_weights_refuse_a_two_bit_factor_pair(tmp_path: Path) -> None:
    """A four-bit body cannot be priced at two-bit factors: the pair reads four bits."""
    path = write_config(
        tmp_path,
        weight_qat="int4_native",
        ffn_tsct_rank=16,
        model={"factor_bits": 2},
    )
    with pytest.raises(LoudError, match=r"factor_bits"):
        load_config(path)


def test_four_bit_weights_refuse_a_two_bit_declaration_without_rank(tmp_path: Path) -> None:
    """The pin is not rank-conditional: a two-bit declaration under `int4_native` lies
    about the width the body reads, and at rank 0 it declares a width nothing reads."""
    path = write_config(tmp_path, weight_qat="int4_native", model={"factor_bits": 2})
    with pytest.raises(LoudError, match=r"factor_bits"):
        load_config(path)


def test_hi_precision_blocks_keep_the_ternary_factor_declaration(tmp_path: Path) -> None:
    """`hi_precision_blocks` widens only block 0; the rest stay ternary at `factor_bits=2`,
    so the global declaration must not be forced to four."""
    config = load_config(
        write_config(
            tmp_path,
            weight_qat="ternary_native",
            ffn_tsct_rank=16,
            model={"hi_precision_blocks": 1},
        )
    )
    assert config.model.hi_precision_blocks == 1
    assert config.model.factor_bits == 2


def test_four_bit_weights_refuse_the_ternary_block_split(tmp_path: Path) -> None:
    """`hi_precision_blocks` widens some blocks beside ternary ones; all-wide is a no-op."""
    path = write_config(tmp_path, weight_qat="int4_native", model={"hi_precision_blocks": 1})
    with pytest.raises(LoudError, match=r"hi_precision_blocks"):
        load_config(path)


def test_four_bit_weights_load_alone(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, weight_qat="int4_native", model={"factor_bits": 4}))
    assert config.model.weight_qat == "int4_native"


def test_four_bit_weights_arm_no_ternary_code_cache(tmp_path: Path) -> None:
    """`code_cache` proves `quant.prepare`; a four-bit body registers no ternary slots."""
    import torch

    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.wiring import wire

    config = load_config(write_config(tmp_path, weight_qat="int4_native", model={"factor_bits": 4}))
    model = DormouseModel(config.model)
    counters = wire(config, model, engine="AdamW8Bit", clip=None, device=torch.device("cpu"))
    assert "int4_native" in counters.enabled
    assert "code_cache" not in counters.enabled


def test_ternary_weights_still_require_the_code_cache(tmp_path: Path) -> None:
    """The ternary arm builds its codes once per step, so its counter stays armed."""
    import torch

    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.wiring import wire

    config = load_config(write_config(tmp_path, weight_qat="ternary_native"))
    model = DormouseModel(config.model)
    counters = wire(config, model, engine="AdamW8Bit", clip=None, device=torch.device("cpu"))
    assert "code_cache" in counters.enabled


#: Every table the loader fills, keyed by its TOML name.
_TABLES: dict[str, type] = {
    "model": ModelConfig,
    "data": DataConfig,
    "train": TrainConfig,
    "antihalluc": AntiHallucConfig,
}


def _default_fields() -> list[tuple[str, dataclasses.Field]]:
    """Every field of every table, so a new field is covered without editing this test."""
    return [(table, field) for table, cls in _TABLES.items() for field in dataclasses.fields(cls)]


def _sentinel(field: dataclasses.Field) -> object:
    """A value of the field's own type, so the loader must parse it."""
    if field.type == "bool":
        return field.default is not True
    if field.type == "int":
        return 12345
    if field.type == "float":
        return 0.125
    if field.type == "str":
        return f"sentinel-{field.name}"
    if field.type in ("Path", "Path | None"):
        return f"/tmp/sentinel-{field.name}"
    if field.type == "tuple[str, ...]":
        return ["sentinel"]
    raise AssertionError(f"{field.name}: add a sentinel for type {field.type!r}")


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(value)


def _render_config(omit: tuple[str, str]) -> str:
    """A complete TOML with every field set, minus the one key under test."""
    blocks = []
    for table, cls in _TABLES.items():
        row = {field.name: _sentinel(field) for field in dataclasses.fields(cls)}
        if omit[0] == table:
            del row[omit[1]]
        body = "".join(f"{key} = {_toml_value(value)}\n" for key, value in row.items())
        blocks.append(f"[{table}]\n{body}")
    return "\n".join(blocks)


_DEFAULT_FIELDS = _default_fields()


@pytest.mark.parametrize(
    ("table", "field"),
    _DEFAULT_FIELDS,
    ids=[f"{table}.{field.name}" for table, field in _DEFAULT_FIELDS],
)
def test_an_absent_key_gets_the_dataclass_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str, field: dataclasses.Field
) -> None:
    """The loader and the dataclass must not disagree about an omitted key.

    `pack_docs` defaulted to 8 on `TrainConfig` and 1 through `load_config`, so a
    valid TOML and a valid `TrainConfig()` named different runs. This enumerates the
    dataclass, writes a TOML with that one key missing, and demands the value the
    dataclass would carry. A field with no default must be refused by both.
    """
    monkeypatch.setattr("dormouse_train.config_load.validate", lambda config: None)
    path = tmp_path / f"{table}-{field.name}.toml"
    path.write_text(_render_config((table, field.name)), encoding="utf-8")
    if field.default is dataclasses.MISSING:
        with pytest.raises(ValueError, match="missing"):
            load_config(path)
        return
    loaded = getattr(getattr(load_config(path), table), field.name)
    assert loaded == field.default, (
        f"{table}.{field.name}: an absent key loads as {loaded!r}, "
        f"but the dataclass default is {field.default!r}"
    )
