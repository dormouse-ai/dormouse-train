"""The production config's mechanisms are read from the built objects, not the TOML.

Four inert mechanisms shipped here before, so the flags alone are not evidence. This
test loads `configs/production.toml`, builds the model and the trainer's own gradient
cap and weight average, and then makes each mechanism report: a forward builds ternary
codes, the full-loop segment stores four-bit activations, a gradient spike is capped,
and an average update moves. The GPU test runs the same config for two steps and reads
the journal counters, including the graph replay and the projection-GEMM share.
"""

from __future__ import annotations

import dataclasses
import gc
import json
from pathlib import Path

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config_load import load_config
from dormouse_train.model import quant
from dormouse_train.model.block import RMSNorm
from dormouse_train.model.quant import NativeTernaryLinear
from dormouse_train.train.checkpoint import load
from dormouse_train.train.ema import WeightAverage
from dormouse_train.train.gradclip import PerParamClip
from dormouse_train.train.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "configs" / "production.toml"

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the graph and nvfp4 need CUDA"
)


def _built() -> tuple[object, Trainer, torch.nn.Module, PerParamClip, WeightAverage]:
    config = load_config(PRODUCTION)
    #: The model and the trainer's helpers are the objects under test; the graph and
    #: the CUDA-only matmul are exercised by the GPU test below.
    config = dataclasses.replace(
        config,
        train=dataclasses.replace(
            config.train,
            cuda_graph=False,
            weight_average_start=0.0,
            tokens=16 * config.model.seq_len,
        ),
    )
    trainer = Trainer(config, steps=2, device="cpu")
    model, _optimizer, clip, average, _engine = trainer.build(2)
    assert clip is not None and average is not None
    return config, trainer, model, clip, average


def test_the_production_config_names_every_measured_mechanism() -> None:
    config = load_config(PRODUCTION)
    assert config.model.weight_qat == "ternary_native"
    assert config.model.lowbit_mode == "off"
    assert config.model.activation_store == "fp4"
    assert config.train.param_clip == 4.0
    assert config.train.cuda_graph is True
    assert config.train.pack_docs == 4
    assert config.train.weight_average == 0.995
    # Measured, not chosen: six passes diverged under a long horizon and the pure form
    # reaches an input-independent fixed point after two, so production runs one residual
    # pass. The counter evidence is in `research/LOOP-CLOSED.md`.
    assert config.model.loop_passes == 1
    assert config.model.loop_form == "residual"
    assert config.model.loop_loss_weight == 0.0
    assert config.model.loop_pure_norm is True


def test_the_built_model_has_ternary_weights_and_the_pure_norm() -> None:
    _config, _trainer, model, _clip, _average = _built()
    ternary = [module for module in model.modules() if isinstance(module, NativeTernaryLinear)]
    assert ternary, "weight_qat=ternary_native built no NativeTernaryLinear"
    assert any(module.__class__.__name__.endswith("FactorLinear") for module in model.modules()), (
        "ffn_tsct_rank built no factorised FFN"
    )
    assert model.loop_passes == 1
    assert model.loop_end - model.loop_start == model.config.layers
    assert model.config.loop_pure_norm is True
    #: Every block application starts from an RMSNorm; that is the norm between the
    #: looped applications, and the pure map adds `model.norm` after each pass too.
    assert all(isinstance(block.norm1, RMSNorm) for block in model.blocks)
    assert all(isinstance(block.norm2, RMSNorm) for block in model.blocks)


def test_the_built_model_requests_the_full_loop_four_bit_store() -> None:
    """The mechanism, not the recipe.

    Production runs one residual pass, so a whole-loop segment is not requested there and
    asserting that it is would encode a recipe the measurements retired. The mechanism must
    still switch on when a multi-pass loop asks for it, which is what this builds.
    """
    config, _trainer, model, _clip, _average = _built()
    assert model._store_mode() == "fp4"
    multi = dataclasses.replace(
        config.model, loop_passes=6, loop_form="residual", loop_loss_weight=0.5
    )
    other = Trainer(
        dataclasses.replace(config, model=multi),
        steps=2,
        device="cpu",
    )
    built, _optimizer, _clip, _average, _engine = other.build(2)
    assert built._full_loop_requested() is True


def test_the_trainer_built_a_cap_and_an_average() -> None:
    _config, trainer, _model, clip, average = _built()
    assert isinstance(clip, PerParamClip) and clip.multiple == 4.0
    assert isinstance(average, WeightAverage) and average.decay == 0.995
    assert trainer.clip is clip
    assert trainer.average is average


def test_the_ternary_code_is_built_once_and_then_reused() -> None:
    _config, _trainer, model, _clip, _average = _built()
    #: The graph capture sets this on; the CPU build turns it off for checkpointing.
    quant.set_code_cache(True)
    x = torch.randint(0, model.config.vocab, (1, 64))
    y = torch.randint(0, model.config.vocab, (1, 64))
    model.loss(x, y)
    built = quant.prepare(model)
    assert built > 0, "the ternary code cache registered no weight to build"
    assert quant.prepare(model) == built


def test_the_four_bit_segment_reports_its_counter() -> None:
    """A multi-pass loop must report the four-bit segment counter.

    Production is one residual pass, so the whole-loop segment is not requested there;
    the counter belongs to the mechanism, and the mechanism needs a loop that has more
    than one pass to segment.
    """
    config, _trainer, _model, _clip, _average = _built()
    multi = dataclasses.replace(
        config, model=dataclasses.replace(
            config.model, loop_passes=6, loop_form="residual", loop_loss_weight=0.0
        )
    )
    built, _optimizer, _clip2, _average2, _engine = Trainer(
        multi, steps=2, device="cpu"
    ).build(2)
    assert built._full_loop_requested() is True, (
        "the segment only exists when the loop has more than one pass"
    )
    counters = Counters()
    x = torch.randint(0, built.config.vocab, (1, 64))
    y = torch.randint(0, built.config.vocab, (1, 64))
    built.loss(x, y, counters=counters)
    assert counters.counts["fp4_act_store"] > 0
    assert built.fp4_store_used is True


def test_the_gradient_cap_clips_a_spike() -> None:
    _config, _trainer, model, clip, _average = _built()
    parameter = next(model.parameters())
    small = torch.full_like(parameter, 1e-4)
    parameter.grad = small.clone()
    clip()
    spike = torch.full_like(parameter, 1e3)
    parameter.grad = spike
    clip()
    assert int(clip.scaled) > 0
    assert float(clip.worst) < 1.0
    assert float(parameter.grad.abs().max()) < 1e3


def test_the_weight_average_takes_a_step_and_moves() -> None:
    _config, _trainer, model, _clip, average = _built()
    name, parameter = next(iter(model.named_parameters()))
    before = parameter.detach().clone()
    with torch.no_grad():
        parameter.add_(1.0)
    assert average.update(model, progress=1.0) is True
    assert average.updates == 1
    assert torch.equal(average.average[name], parameter.detach())
    assert not torch.equal(average.average[name], before)


def test_packing_changes_the_step_budget() -> None:
    config, _trainer, _model, _clip, _average = _built()
    #: 16 windows of seq_len, four documents per step: four optimizer steps. The built
    #: trainer was given an explicit two-step budget, so ask a fresh one for the count.
    assert Trainer(config, device="cpu").step_budget() == 4


@needs_cuda
@pytest.mark.gpu
def test_the_production_run_reports_the_graph_the_matmul_and_the_store(
    tmp_path: Path,
) -> None:
    config = load_config(PRODUCTION)
    if not config.data.train.exists():
        pytest.skip("the production corpus is not on this machine")
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, lowbit_mode="nvfp4"),
        train=dataclasses.replace(
            config.train,
            out=tmp_path / "defaults",
            cuda_graph=True,
            pack_docs=config.train.pack_docs,
            eval_every=2,
            ckpt_every=2,
            eval_batches=1,
            weight_average_start=0.0,
        ),
    )
    Trainer(config, steps=2, device="cuda").run()
    events = [
        json.loads(line) for line in (config.train.out / "run.jsonl").read_text().splitlines()
    ]
    start = next(event for event in events if event["kind"] == "start")
    assert start["cuda_graph"] is True
    assert start["lowbit_mode"] == "nvfp4"
    assert start["activation_store"] == "fp4"
    steps = [event for event in events if event["kind"] == "step"]
    assert any(event["lowbit_calls"] for event in steps)
    assert any(event["lowbit_quantise"] for event in steps)
    evaluate = next(event for event in events if event["kind"] == "eval")
    assert evaluate["lowbit_gemm_share"] > 0.0
    assert evaluate["fp4_act_store"] > 0
    assert evaluate["param_clip_scaled"] is not None
    assert evaluate["weight_avg_updates"] == 2
    assert evaluate["counters"]["graph_replay"] == 2
    assert evaluate["counters"]["code_builds"] > 0
    assert evaluate["counters"]["param_clip"] == 2
    checkpoint = load(config.train.out / "ckpt.pt")
    assert checkpoint.model_avg is not None


@needs_cuda
@pytest.mark.gpu
def test_the_four_bit_matmul_stays_within_the_measured_bpb(tmp_path: Path) -> None:
    """The opt-in four-bit matmul stays within the measured BPB.

    Production ships the dense ternary read; this arm names `nvfp4` explicitly because
    four-bit activations are a different function. The cost at this size is still
    bounded: 200 steps, same batches. At 17.8M the measured gap is +0.0118 BPB. The gate
    is 0.02, so a future change that makes four bits more expensive fails here instead
    of shipping.
    """
    base = load_config(PRODUCTION)
    if not base.data.train.exists():
        pytest.skip("the production corpus is not on this machine")
    scores: dict[str, float] = {}
    for mode in ("off", "nvfp4"):
        model = dataclasses.replace(base.model, lowbit_mode=mode)
        train = dataclasses.replace(
            base.train,
            out=tmp_path / mode,
            cuda_graph=True,
            #: Two documents keeps both arms inside a shared 16 GB card; the comparison
            #: is the projection arithmetic, not the packing arm.
            pack_docs=2,
            eval_every=200,
            ckpt_every=200,
            eval_batches=4,
            weight_average=0.0,
        )
        Trainer(dataclasses.replace(base, model=model, train=train), steps=200, device="cuda").run()
        #: Two arms in one process: the graph's private pool and the low-bit caches must
        #: go before the next model allocates, or the second arm OOMs on a 16 GB card.
        gc.collect()
        torch.cuda.empty_cache()
        events = [
            json.loads(line) for line in (tmp_path / mode / "run.jsonl").read_text().splitlines()
        ]
        scores[mode] = float(next(event for event in events if event["kind"] == "eval")["bpb"])
        if mode == "nvfp4":
            assert any(event["kind"] == "step" and event.get("lowbit_calls") for event in events)
        else:
            assert not any(
                event["kind"] == "step" and event.get("lowbit_calls") for event in events
            )
    assert abs(scores["nvfp4"] - scores["off"]) < 0.02
