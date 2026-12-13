"""Sharded checkpoint planner: schema, determinism, aliasing and size accounting.

T1 only: the planner is pure, so nothing here writes a part file. The legacy reader is
pinned to stay on `VERSION=2` while the sharded layout carries its own versions.
"""

from __future__ import annotations

import dataclasses
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from dormouse_core.errors import LoudError
from torch import nn

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train import checkpoint as module
from dormouse_train.train.checkpoint import (
    FORMAT_VERSION,
    PAYLOAD_VERSION,
    VERSION,
    Manifest,
    config_sha256,
    load,
    plan_shards,
    save,
)

SMALL = ModelConfig(
    layers=1,
    d_model=16,
    n_heads=2,
    n_kv_heads=1,
    head_dim=8,
    d_ffn=32,
    vocab=64,
    seq_len=8,
)


@pytest.fixture(autouse=True)
def _two_cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def tiny_config(tmp_path: Path) -> Config:
    """A config whose paths exist, so `dataclasses.asdict` has real Paths to store."""
    train = tmp_path / "train.bin"
    train.write_bytes(b"\0" * 64)
    heldout = tmp_path / "heldout.bin"
    heldout.write_bytes(b"\0" * 64)
    return Config(
        model=SMALL,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=tmp_path / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=256,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
        ),
    )


def optimizer_state(
    model: nn.Module, *, tensor_step: bool = False, reverse: bool = False
) -> dict[str, Any]:
    params = list(model.parameters())
    state = {
        slot: {
            "step": torch.tensor(1.0) if tensor_step else 1,
            "exp_avg": torch.zeros_like(param),
        }
        for slot, param in enumerate(params)
    }
    if reverse:
        state = dict(reversed(list(state.items())))
    return {
        "state": state,
        "param_groups": [{"params": list(range(len(params))), "lr": 1e-3, "betas": (0.9, 0.999)}],
    }


def payload(trained: nn.Module, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "version": VERSION,
        "step": 7,
        "config": {"model": {"layers": 1}},
        "model": trained.state_dict(),
        "optimizer": optimizer_state(trained),
        "param_names": [name for name, _ in trained.named_parameters()],
    }
    data.update(overrides)
    return data


def bare(model_sd: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": model_sd,
        "optimizer": {"state": {}, "param_groups": []},
        "param_names": [],
        "step": 1,
        "config": {},
    }
    data.update(overrides)
    return data


def entries_of(plan: module.ShardPlan) -> list[dict[str, Any]]:
    return [entry for part in plan.manifest.parts for entry in part["entries"]]


def test_plan_is_deterministic() -> None:
    model = DormouseModel(SMALL)
    first = plan_shards(payload(model))
    second = plan_shards(payload(model))
    assert first == second
    assert first.manifest.json() == second.manifest.json()
    #: Optimizer state insertion order must not matter: slots are walked by name.
    reversed_state = plan_shards(payload(model, optimizer=optimizer_state(model, reverse=True)))
    assert reversed_state == first


def test_plan_covers_every_tensor_once() -> None:
    model = DormouseModel(SMALL)
    plan = plan_shards(payload(model))
    expected = {f"model:{name}" for name in model.state_dict()}
    expected |= {f"opt:{name}:exp_avg" for name, _ in model.named_parameters()}
    targets = [target for entry in entries_of(plan) for target in entry["targets"]]
    assert sorted(targets) == sorted(expected)
    assert len(targets) == len(set(targets)), "a target is stored twice"


def test_exact_aliases_are_stored_once() -> None:
    plan = plan_shards(payload(DormouseModel(SMALL)))
    tied = [entry for entry in entries_of(plan) if "model:embed.weight" in entry["targets"]]
    assert len(tied) == 1
    assert tied[0]["id"] == "model:embed.weight"
    assert tied[0]["targets"] == ["model:embed.weight", "model:head.weight"]


def test_parts_respect_size_budget() -> None:
    budget = module._PART_RESERVE + 3 * (1000 + module._ENTRY_RESERVE) + 1
    tensors = {f"t{index}": torch.zeros(250) for index in range(4)}
    tensors["huge"] = torch.zeros(4096)
    plan = plan_shards(bare(tensors), budget_bytes=budget)
    assert [len(part["entries"]) for part in plan.manifest.parts] == [3, 1, 1]
    for part in plan.manifest.parts:
        charge = module._PART_RESERVE + sum(
            entry["bytes"] + module._ENTRY_RESERVE for entry in part["entries"]
        )
        assert charge <= budget or part["oversize"]
    assert plan.manifest.parts[-1]["oversize"], "a single entry over budget gets its own part"

    nothing = plan_shards(bare({}))
    assert nothing.manifest.parts == (), "an empty state has no parts, not one empty part"


def test_shared_storage_views_clone_across_parts() -> None:
    flat = torch.arange(64, dtype=torch.float32)
    views = {f"v{index}": flat[index * 8 : (index + 1) * 8] for index in range(8)}

    whole = plan_shards(bare(views))
    assert len(whole.manifest.parts) == 1
    assert {entry["storage_key"] for entry in entries_of(whole)} == {"s0"}
    assert {entry["clone"] for entry in entries_of(whole)} == {False}, (
        "views that cover their storage stay views"
    )

    budget = module._PART_RESERVE + 2 * (32 + module._ENTRY_RESERVE) + 1
    split = plan_shards(bare(views), budget_bytes=budget)
    assert len(split.manifest.parts) > 1
    assert all(entry["clone"] for entry in entries_of(split)), "a storage spanning parts is cloned"

    lone = plan_shards(bare({"lone": flat[10:20]}))
    assert entries_of(lone)[0]["clone"], "a lone view of a larger storage is cloned"

    partial = plan_shards(bare({"a": flat[0:8], "b": flat[8:16]}))
    assert all(entry["clone"] for entry in entries_of(partial)), (
        "views that leave part of the storage unstored are cloned"
    )


def test_storage_keys_are_run_local_names() -> None:
    first = plan_shards(bare({"a": torch.zeros(4), "b": torch.zeros(4)}))
    second = plan_shards(bare({"a": torch.zeros(4), "b": torch.zeros(4)}))
    assert first.manifest.json() == second.manifest.json(), "a raw pointer must not leak"
    assert [entry["storage_key"] for entry in entries_of(first)] == ["s0", "s1"]


def test_scalar_tensor_step_split() -> None:
    model = DormouseModel(SMALL)
    params = list(model.parameters())
    names = [name for name, _ in model.named_parameters()]
    model_sd = dict(model.state_dict())
    model_sd["counter"] = 5
    optimizer_sd = {
        "state": {
            0: {"step": 3, "exp_avg": torch.zeros_like(params[0])},
            1: {"step": torch.tensor(4.0), "exp_avg": torch.zeros_like(params[1])},
        },
        "param_groups": [{"params": list(range(len(params))), "lr": 1e-3}],
        "row": {"row_from": 0, "row_cap": 16, "row_median": 0.25},
    }
    plan = plan_shards(payload(model, model=model_sd, optimizer=optimizer_sd))
    assert plan.meta["optimizer_scalars"][names[0]]["step"] == 3
    ids = {entry["id"] for entry in entries_of(plan)}
    assert f"opt:{names[1]}:step" in ids, "a tensor step is sharded verbatim"
    assert f"opt:{names[0]}:step" not in ids
    assert plan.meta["optimizer_extra"]["row"]["row_cap"] == 16
    assert plan.meta["model_scalars"]["counter"] == 5


def test_sentinel_name_is_preserved() -> None:
    plan = plan_shards(
        bare(
            {"a": torch.zeros(4)},
            param_names=["", "a"],
            optimizer={
                "state": {0: {"step": 2}, 1: {"moment": 1.5}},
                "param_groups": [{"params": [0, 1]}],
            },
        )
    )
    assert plan.meta["optimizer_scalars"][""]["step"] == 2
    assert plan.meta["optimizer_scalars"]["a"]["moment"] == 1.5

    with pytest.raises(LoudError, match="share"):
        plan_shards(
            bare(
                {"a": torch.zeros(4)},
                param_names=["", ""],
                optimizer={
                    "state": {0: {"step": 2}, 1: {"step": 3}},
                    "param_groups": [{"params": [0, 1]}],
                },
            )
        )


def test_duplicate_entry_id_is_refused() -> None:
    """Two unnamed slots with one state key would both claim `opt::exp_avg`."""
    with pytest.raises(LoudError, match="share 'opt::exp_avg'"):
        plan_shards(
            bare(
                {"a": torch.zeros(4)},
                param_names=["", ""],
                optimizer={
                    "state": {0: {"exp_avg": torch.zeros(4)}, 1: {"exp_avg": torch.zeros(4)}},
                    "param_groups": [{"params": [0, 1]}],
                },
            )
        )


def test_multi_target_alias_is_not_a_collision() -> None:
    shared = torch.zeros(4)
    plan = plan_shards(bare({"a": shared, "b": shared}))
    entries = entries_of(plan)
    assert len(entries) == 1
    assert entries[0]["targets"] == ["model:a", "model:b"]


def test_state_slot_outside_names_is_refused() -> None:
    with pytest.raises(LoudError, match="outside"):
        plan_shards(
            bare(
                {"a": torch.zeros(4)},
                param_names=["a"],
                optimizer={"state": {1: {"step": 1}}, "param_groups": [{"params": [0]}]},
            )
        )


def test_group_slot_outside_names_is_refused() -> None:
    with pytest.raises(LoudError, match="partition"):
        plan_shards(
            bare(
                {"a": torch.zeros(4)},
                param_names=["a"],
                optimizer={"state": {}, "param_groups": [{"params": [0, 1]}]},
            )
        )


def test_negative_group_slot_is_refused() -> None:
    """A negative slot would silently index from the end of `param_names`."""
    with pytest.raises(LoudError, match="partition"):
        plan_shards(
            bare(
                {"a": torch.zeros(4), "b": torch.zeros(4)},
                param_names=["a", "b"],
                optimizer={"state": {}, "param_groups": [{"params": [-1, 1]}]},
            )
        )


def test_current_pointer_names_the_step_directory() -> None:
    assert module.current_text(7, "abc") == "step-00000007\nabc\n"


def test_clip_named_entries_and_none_flags() -> None:
    model = DormouseModel(SMALL)
    model_sd = model.state_dict()
    names = [name for name, _ in model.named_parameters()][:2]
    clip = {
        "multiple": 2.0,
        "decay": 0.9,
        "average": [torch.zeros_like(model_sd[names[0]]), None],
        "scaled": 3,
        "calls": 4,
    }
    base = bare(model_sd, param_clip=clip)
    plan = plan_shards(base, clip_names=names)
    meta = plan.meta["clip_meta"]
    assert meta["average_none"] == [False, True]
    assert (meta["scaled"], meta["calls"], meta["multiple"]) == (3, 4, 2.0)
    ids = {entry["id"] for entry in entries_of(plan)}
    assert f"clip:{names[0]}" in ids
    assert f"clip:{names[1]}" not in ids, "a None average produces no entry"

    with pytest.raises(LoudError, match="clip"):
        plan_shards(base, clip_names=names[:1])
    with pytest.raises(LoudError, match="clip"):
        plan_shards(base, clip_names=["mystery", names[1]])
    with pytest.raises(LoudError, match="clip"):
        plan_shards(base, clip_names=[names[0], names[0]])


def test_average_state_is_split() -> None:
    model = DormouseModel(SMALL)
    model_sd = model.state_dict()
    average = {
        "decay": 0.9,
        "start": 0,
        "updates": 3,
        "model": {name: torch.zeros_like(value) for name, value in model_sd.items()},
    }
    plan = plan_shards(payload(model, model_average=average))
    assert plan.meta["average_meta"] == {"decay": 0.9, "start": 0, "updates": 3}
    ordered = [entry["id"] for entry in entries_of(plan) if entry["id"].startswith("avg:")]
    assert ordered == [f"avg:{name}" for name in model_sd], "average entries follow model order"

    broken = dict(average)
    broken["model"] = dict(average["model"])
    broken["model"].pop(next(iter(model_sd)))
    with pytest.raises(LoudError, match="average"):
        plan_shards(payload(model, model_average=broken))


def test_group_hyperparams_become_name_lists() -> None:
    plan = plan_shards(
        bare(
            {"a": torch.zeros(4)},
            param_names=["a"],
            optimizer={
                "state": {},
                "param_groups": [
                    {
                        "params": [0],
                        "lr": torch.tensor(0.5),
                        "betas": (0.9, 0.99),
                        "weight_decay": 0.1,
                    }
                ],
            },
        )
    )
    group = plan.meta["optimizer_param_groups"][0]
    assert group["params"] == ["a"]
    assert group["betas"] == [0.9, 0.99]
    assert group["weight_decay"] == 0.1
    assert "lr" not in group, "a tensor hyperparam is an entry, not a scalar in meta"
    assert "grp:0:lr" in {entry["id"] for entry in entries_of(plan)}


def test_plan_refusals() -> None:
    base = bare({"a": torch.zeros(4)})
    with pytest.raises(LoudError, match="not positive"):
        plan_shards(base, budget_bytes=0)
    with pytest.raises(LoudError, match="writer rank"):
        plan_shards(base, writer_rank=1)
    with pytest.raises(LoudError, match="repeat"):
        plan_shards(
            bare(
                {"a": torch.zeros(4)},
                param_names=["a", "a"],
                optimizer={"state": {}, "param_groups": [{"params": [0, 1]}]},
            )
        )
    with pytest.raises(LoudError, match="no dicts"):
        plan_shards(
            bare(
                {"a": torch.zeros(4)},
                param_names=["a"],
                optimizer={
                    "state": {0: {"exp_avg": {"nested": 1}}},
                    "param_groups": [{"params": [0]}],
                },
            )
        )


def test_manifest_schema_round_trips() -> None:
    plan = plan_shards(
        payload(
            DormouseModel(SMALL),
            code={"tree_sha256": "t" * 64, "head": "abc", "dirty": False},
            corpus={"size": 10, "digest": "d" * 64},
        )
    )
    manifest = plan.manifest
    raw = manifest.json()
    assert raw["format"] == module.SHARD_FORMAT
    assert raw["format_version"] == FORMAT_VERSION == 1
    assert raw["payload_version"] == PAYLOAD_VERSION == 3
    assert raw["meta"] == {"file": "meta.pt", "artifact_sha256": None, "bytes": None}
    assert [part["file"] for part in raw["parts"]] == ["part-000.pt"]
    assert raw["artifact_sha256"] is None, "T1 leaves the artifact digest to the writer"
    assert raw["code"]["tree_sha256"] == "t" * 64, "tree_sha256 is the code stamp only"

    assert json.loads(json.dumps(raw)) == raw, "the manifest survives JSON text"
    fields = {field.name: raw[field.name] for field in dataclasses.fields(manifest)}
    fields["parts"] = tuple(raw["parts"])
    assert Manifest(**fields) == manifest


def test_config_sha_is_canonical() -> None:
    first = config_sha256({"b": 2, "a": [1, (2, 3)], "path": Path("run")})
    second = config_sha256({"a": [1, [2, 3]], "path": "run", "b": 2})
    assert first == second, "key order and tuple/list spelling must not change the digest"
    assert first != config_sha256({"a": [1, [2, 4]], "path": "run", "b": 2})
    assert len(first) == 64


def test_meta_payload_round_trips_through_the_safe_loader() -> None:
    model = DormouseModel(SMALL)
    rng = {"torch": torch.get_rng_state()}
    optimizer = optimizer_state(model)
    optimizer["aux"] = {"where": Path("run")}
    plan = plan_shards(payload(model, optimizer=optimizer, rng=rng))
    assert plan.meta["optimizer_extra"]["aux"]["where"] == "run", "_plain converts Path"
    buffer = io.BytesIO()
    torch.save(plan.meta, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, map_location="cpu", weights_only=True)
    assert set(loaded) == set(plan.meta)
    assert loaded["version"] == PAYLOAD_VERSION
    assert torch.equal(loaded["rng"]["torch"], rng["torch"])
    assert loaded["param_names"] == plan.meta["param_names"]


def test_legacy_v2_payload_is_unchanged(tmp_path: Path) -> None:
    assert VERSION == 2, "the legacy reader and the migrate tool depend on this constant"
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    y = torch.randint(0, SMALL.vocab, (2, 8))
    model.loss(x, y).backward()
    optimizer.step()
    path = save(
        tmp_path / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=tiny_config(tmp_path),
    )
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert set(raw) == {"version", "step", "config", "model", "optimizer", "param_names", "corpus"}
    assert raw["version"] == 2
    loaded = load(path)
    assert loaded.version == VERSION
    assert len(loaded.model) == len(model.state_dict())
    assert set(loaded.optimizer["state"]) == set(range(len(list(model.parameters()))))
