#!/usr/bin/env python3
"""V4 oracle / parity probe harness (P1-P8 + patch parity), CPU-only.

Usage (from the tree under test, or pass --repo/--src):

  PU=src:../core/src:../dormouse-kernels/src
  PYTHONPATH=$PU python run_probes.py --repo /home/sehaxe/dormouse2/wt-v4-oracle --out PROBES.json

The harness prints a JSON record of the probes defined in
research/V4-REWRITE-SPEC.md §1. P2 is GPU-blocked and recorded as BLOCKED.
P1-P8 are deterministic for a fixed --workdir; compare two records with:

  python run_probes.py --compare oracle.json candidate.json [--ignore P6.tree_sha256]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

DEFAULT_WORKDIR = Path("/tmp/opencode/v4_probes_work")
VOCAB = 512
SEQ = 128
P1_MODEL = dict(
    layers=3,
    d_model=128,
    n_heads=4,
    n_kv_heads=2,
    head_dim=32,
    d_ffn=256,
    vocab=VOCAB,
    seq_len=SEQ,
    loop_passes=1,
)
RETAINED_CONFIGS = (
    "configs/production.toml",
    "configs/train600m_run.toml",
    "configs/loop_ab/a.toml",
    "configs/loop_ab/a2.toml",
    "configs/train138m.toml",
    "configs/sft_agent.toml",
)


# ----------------------------------------------------------------- helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().cpu().contiguous()
    try:
        return t.numpy().tobytes()
    except TypeError:
        if t.dtype == torch.bfloat16:
            return t.view(torch.int16).numpy().tobytes()
        return t.view(torch.uint8).numpy().tobytes()


def tensor_digest(name: str, tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    t = tensor.detach().cpu().contiguous()
    h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(tensor_bytes(t))
    return h.hexdigest()


def state_dict_rows(module_or_sd: Any) -> list[dict[str, Any]]:
    sd = (
        module_or_sd.state_dict()
        if hasattr(module_or_sd, "state_dict")
        else dict(module_or_sd)
    )
    return [
        {"key": key, "shape": list(sd[key].shape), "dtype": str(sd[key].dtype)}
        for key in sorted(sd)
    ]


def state_dict_digest(module_or_sd: Any) -> str:
    sd = (
        module_or_sd.state_dict()
        if hasattr(module_or_sd, "state_dict")
        else dict(module_or_sd)
    )
    h = hashlib.sha256()
    for key in sorted(sd):
        t = sd[key].detach().cpu().contiguous()
        h.update(f"{key}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(tensor_bytes(t))
    return h.hexdigest()


def model_param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def fp64_repr(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return repr(float(value.detach().double().cpu().item()))
    return repr(float(value))


def tiny_data(work: Path) -> tuple[Path, Path, Path]:
    data = work / "data"
    data.mkdir(parents=True, exist_ok=True)
    train = data / "train.bin"
    heldout = data / "heldout.bin"
    train_arr = (np.arange(200_000, dtype=np.int64) % VOCAB).astype(np.uint16)
    heldout_arr = (np.arange(32_768, dtype=np.int64) % VOCAB).astype(np.uint16)
    if not train.exists() or train.stat().st_size != train_arr.nbytes:
        train_arr.tofile(train)
    if not heldout.exists() or heldout.stat().st_size != heldout_arr.nbytes:
        heldout_arr.tofile(heldout)
    manifest = heldout.with_suffix(heldout.suffix + ".json")
    if not manifest.exists():
        manifest.write_text(json.dumps({"bytes_per_token": 4.0, "tokens": len(heldout_arr)}))
    return train, heldout, data / "tokenizer.json"


def make_config(
    work: Path,
    name: str,
    *,
    steps: int,
    ckpt_every: int,
    eval_every: int,
    model_overrides: dict[str, Any] | None = None,
):
    from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig

    train_path, heldout_path, tokenizer_path = tiny_data(work)
    model_kwargs = dict(P1_MODEL)
    if model_overrides:
        model_kwargs.update(model_overrides)
    model = ModelConfig(**model_kwargs)
    data = DataConfig(
        train=train_path,
        heldout=heldout_path,
        tokenizer=tokenizer_path,
        dtype="uint16",
    )
    train = TrainConfig(
        tokens=steps * 2 * model.seq_len,
        batch=2,
        lr=1e-3,
        warmup=0.0,
        schedule="wsd",
        seed=7,
        out=work / name,
        eval_batches=1,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        grad_clip=1.0,
        bytes_per_token=4.0,
        grad_checkpoint=False,
        cuda_graph=False,
        pack_docs=1,
        optimizer="adamw",
        shadow_dtype="fp32",
        param_clip=4.0,
        weight_average=0.0,
    )
    return Config(model=model, data=data, train=train)


def run_trainer(
    config: Any,
    *,
    steps: int,
    resume: bool = False,
    lose_out: Path | None = None,
) -> tuple[list[str], Any, dict[str, Any]]:
    """Run one Trainer, capture per-step fp64 loss reprs and the wired counters."""
    import dormouse_train.train.trainer as trainer_mod
    from dormouse_train.train.trainer import Trainer

    if lose_out is not None:
        shutil.rmtree(lose_out, ignore_errors=True)
    losses: list[str] = []
    counters_box: list[Any] = []
    original_step = trainer_mod.train_step
    original_wire = trainer_mod.wire

    def step_wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original_step(*args, **kwargs)
        losses.append(fp64_repr(result.loss))
        return result

    def wire_wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original_wire(*args, **kwargs)
        counters_box.append(result)
        return result

    trainer_mod.train_step = step_wrapper
    trainer_mod.wire = wire_wrapper
    try:
        trainer = Trainer(config, steps=steps, device="cpu", resume=resume)
        trainer.run()
    finally:
        trainer_mod.train_step = original_step
        trainer_mod.wire = original_wire
    counters = counters_box[-1] if counters_box else None
    return losses, trainer, {
        "counters_snapshot": counters.snapshot() if counters is not None else None,
        "counters_enabled": sorted(counters.enabled) if counters is not None else None,
    }


def journal_summary(path: Path) -> dict[str, Any]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    kinds = [record.get("kind") for record in records]
    fields_by_kind: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for record in records:
        kind = str(record.get("kind"))
        counts[kind] = counts.get(kind, 0) + 1
        fields = sorted(key for key in record if key not in ("kind", "t"))
        fields_by_kind.setdefault(kind, [])
        fields_by_kind[kind] = sorted(set(fields_by_kind[kind]) | set(fields))
    return {
        "kind_sequence": kinds,
        "kind_counts": counts,
        "fields_by_kind": fields_by_kind,
        "record_count": len(records),
    }


def canonical_config_bytes(config: Any) -> bytes:
    def canon(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if dataclasses.is_dataclass(value):
            return canon(dataclasses.asdict(value))
        if isinstance(value, dict):
            return {key: canon(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [canon(item) for item in value]
        return value

    return json.dumps(
        canon(config), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def canonical_config_sha(config: Any) -> str:
    return sha256_bytes(canonical_config_bytes(config))


def checkpoint_config_sha(config: Any) -> str | None:
    try:
        from dormouse_train.train.checkpoint import config_sha256

        mapping = dataclasses.asdict(config) if dataclasses.is_dataclass(config) else dict(config)
        return config_sha256(mapping)
    except Exception:
        return None


@contextlib.contextmanager
def fake_missing_paths() -> Iterator[None]:
    """Treat absent data paths as present for config validation only (P6 parse)."""
    original = Path.exists

    def exists(self: Path) -> bool:
        return True

    Path.exists = exists  # type: ignore[method-assign]
    try:
        yield
    finally:
        Path.exists = original  # type: ignore[method-assign]


def normalize_message(message: str, work: Path) -> str:
    text = message.replace(str(work), "<work>")
    text = re.sub(r"[0-9a-f]{64}", "<sha64>", text)
    return text


def record_refusal(name: str, func: Any, work: Path) -> dict[str, Any]:
    try:
        func()
        return {"case": name, "refused": False, "message": None}
    except Exception as error:  # noqa: BLE001 - probes record every refusal
        cls = type(error).__name__
        message = getattr(error, "message", None)
        text = message() if callable(message) else str(error)
        return {
            "case": name,
            "refused": True,
            "class": cls,
            "message": normalize_message(text, work),
        }


# ----------------------------------------------------------------- probes


def probe_p1(work: Path) -> dict[str, Any]:
    from dormouse_train.model.model import DormouseModel

    sub = work / "P1"
    shutil.rmtree(sub, ignore_errors=True)
    config = make_config(sub, "run", steps=20, ckpt_every=20, eval_every=20)
    losses, trainer, counters = run_trainer(config, steps=20)
    model = trainer.model
    model.eval()
    x = (torch.arange(2 * SEQ, dtype=torch.long).reshape(2, SEQ) % VOCAB)
    with torch.no_grad():
        logits = model(x)
    journal = journal_summary(config.train.out / "run.jsonl")
    return {
        "config": {
            "model": dataclasses.asdict(config.model),
            "train": {
                "batch": config.train.batch,
                "steps": 20,
                "seed": config.train.seed,
                "lr": config.train.lr,
                "optimizer": config.train.optimizer,
                "shadow_dtype": config.train.shadow_dtype,
                "grad_clip": config.train.grad_clip,
                "schedule": config.train.schedule,
            },
        },
        "per_step_loss_fp64": losses,
        "step_count": len(losses),
        "final_logits_sha256": tensor_digest("logits", logits),
        "final_logits_shape": list(logits.shape),
        "final_logits_dtype": str(logits.dtype),
        "final_state_dict_sha256": state_dict_digest(model),
        "final_state_dict_key_count": len(model.state_dict()),
        "param_count": model_param_count(model),
        "counters_snapshot": counters["counters_snapshot"],
        "counters_enabled": counters["counters_enabled"],
        "journal": journal,
    }


def probe_p3(work: Path, repo: Path) -> dict[str, Any]:
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.config import ModelConfig

    torch.manual_seed(7)
    small = DormouseModel(ModelConfig(**P1_MODEL))
    p1_state = state_dict_rows(small)
    p1_count = model_param_count(small)
    config_models = {}
    for rel in (
        "configs/train600m_run.toml",
        "configs/loop_ab/a2.toml",
        "configs/sft_format.toml",
    ):
        path = repo / rel
        if not path.exists():
            config_models[rel] = {"status": "absent"}
            continue
        try:
            config = load_config(path)
        except Exception as error:  # noqa: BLE001
            config_models[rel] = {
                "status": "refused",
                "class": type(error).__name__,
                "message": normalize_message(str(error), work),
            }
            continue
        with torch.device("meta"):
            built = DormouseModel(config.model)
        rows = state_dict_rows(built)
        config_models[rel] = {
            "status": "ok",
            "param_count": model_param_count(built),
            "state_key_count": len(rows),
            "state": rows,
            "expected_param_count": {
                "configs/train600m_run.toml": 649638543
            }.get(rel),
        }
    return {
        "P1_small": {
            "param_count": p1_count,
            "state_key_count": len(p1_state),
            "state": p1_state,
        },
        "configs": config_models,
    }


def probe_p4(work: Path) -> dict[str, Any]:
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import load

    sub = work / "P4"
    shutil.rmtree(sub, ignore_errors=True)
    a_cfg = make_config(sub, "a", steps=4, ckpt_every=2, eval_every=1000)
    b_cfg = make_config(sub, "b", steps=4, ckpt_every=2, eval_every=1000)
    uninterrupted, trainer_a, _ = run_trainer(a_cfg, steps=4)
    head, trainer_b, _ = run_trainer(b_cfg, steps=2)
    #: Snapshot the step-2 checkpoint before the resume overwrites the rolling file.
    snap = sub / "snap"
    snap.mkdir(parents=True, exist_ok=True)
    ckpt_path = snap / "ckpt.pt"
    shutil.copy2(b_cfg.train.out / "ckpt.pt", ckpt_path)
    if (b_cfg.train.out / "ckpt.step").exists():
        shutil.copy2(b_cfg.train.out / "ckpt.step", snap / "ckpt.step")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    checkpoint = load(ckpt_path)
    # strict model load
    torch.manual_seed(7)
    fresh = DormouseModel(b_cfg.model)
    load_result = fresh.load_state_dict(checkpoint.model, strict=True)
    load_strict_ok = not load_result.missing_keys and not load_result.unexpected_keys
    marker = snap / "ckpt.step"
    marker_text = marker.read_text().strip() if marker.exists() else None
    tail, _trainer_tail, _ = run_trainer(b_cfg, steps=4, resume=True)
    resumed_model = _trainer_tail.model
    resumed_state_sha = state_dict_digest(resumed_model)
    uninterrupted_state_sha = state_dict_digest(trainer_a.model)

    # refusal matrix
    refusals: list[dict[str, Any]] = []
    no_file = sub / "refuse" / "absent.pt"
    refusals.append(record_refusal("missing", lambda: load(no_file), work))
    empty_dir = sub / "refuse" / "empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    empty_file = empty_dir / "ckpt.pt"
    empty_file.write_bytes(b"")
    refusals.append(record_refusal("empty", lambda: load(empty_file), work))
    truncated_dir = sub / "refuse" / "truncated"
    truncated_dir.mkdir(parents=True, exist_ok=True)
    truncated = truncated_dir / "ckpt.pt"
    truncated.write_bytes(ckpt_path.read_bytes()[: max(1, ckpt_path.stat().st_size // 8)])
    refusals.append(record_refusal("truncated", lambda: load(truncated), work))

    def mutate(name: str, transform: Any) -> Path:
        target_dir = sub / "refuse" / name
        target_dir.mkdir(parents=True, exist_ok=True)
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        transform(raw)
        target = target_dir / "ckpt.pt"
        torch.save(raw, target)
        return target

    unknown = mutate(
        "unknown_version", lambda raw: raw.__setitem__("version", 99)
    )
    refusals.append(record_refusal("unknown_version", lambda: load(unknown), work))

    def feign_tree(raw: dict[str, Any]) -> None:
        raw["code"] = {"tree_sha256": "0" * 64, "head": "deadbeef", "dirty": False}

    drifted = mutate("tree_drift", feign_tree)
    refusals.append(
        record_refusal(
            "tree_drift_strict",
            lambda: load(drifted, allow_code_drift=False),
            work,
        )
    )
    marker_bad_dir = sub / "refuse" / "marker"
    marker_bad_dir.mkdir(parents=True, exist_ok=True)
    marker_ckpt = marker_bad_dir / "ckpt.pt"
    shutil.copy2(ckpt_path, marker_ckpt)
    (marker_bad_dir / "ckpt.step").write_text("99")
    refusals.append(
        record_refusal("marker_mismatch", lambda: load(marker_ckpt), work)
    )

    def fresh_over_existing() -> None:
        from dormouse_train.train.trainer import Trainer

        Trainer(b_cfg, steps=4, device="cpu").run()

    refusals.append(
        record_refusal("preflight_existing_checkpoint", fresh_over_existing, work)
    )

    def journal_without_ckpt() -> None:
        from dormouse_train.train.trainer import Trainer

        orphan = make_config(sub, "orphan", steps=2, ckpt_every=2, eval_every=1000)
        orphan.train.out.mkdir(parents=True, exist_ok=True)
        (orphan.train.out / "run.jsonl").write_text("")
        Trainer(orphan, steps=2, device="cpu").run()

    refusals.append(
        record_refusal("preflight_journal_without_checkpoint", journal_without_ckpt, work)
    )

    payload_keys = sorted(payload.keys())
    return {
        "uninterrupted_losses_fp64": uninterrupted,
        "head_losses_fp64": head,
        "resumed_losses_fp64": tail,
        "losses_bitwise_equal": head + tail == uninterrupted,
        "final_state_dict_sha_uninterrupted": uninterrupted_state_sha,
        "final_state_dict_sha_resumed": resumed_state_sha,
        "final_state_dict_equal": uninterrupted_state_sha == resumed_state_sha,
        "load_strict_ok": load_strict_ok,
        "payload_version": payload["version"],
        "payload_keys": payload_keys,
        "payload_step": payload["step"],
        "ckpt_step_file": marker_text,
        "config_sha256": checkpoint_config_sha(payload["config"]),
        "corpus_keys": sorted(payload.get("corpus", {}).keys())
        if isinstance(payload.get("corpus"), dict)
        else None,
        "corpus_stamp": payload.get("corpus"),
        "code_keys": sorted(payload["code"].keys())
        if isinstance(payload.get("code"), dict)
        else None,
        "rng_keys": sorted(payload["rng"].keys())
        if isinstance(payload.get("rng"), dict)
        else None,
        "param_clip_keys": sorted(payload["param_clip"].keys())
        if isinstance(payload.get("param_clip"), dict)
        else None,
        "param_names_count": len(payload.get("param_names", [])),
        "optimizer_keys": sorted(payload.get("optimizer", {}).keys()),
        "model_state_key_count": len(payload.get("model", {})),
        "manifest_note": "single-file payload VERSION=2; sharded Manifest classes exist but are not written by save()",
        "lock_note": "checkpoint save/load use blocking flock; no lock refusal on CPU (device claim refusal is gpulock, listed in P7)",
        "refusals": refusals,
    }


def _decode_ids(length: int) -> torch.Tensor:
    return ((torch.arange(length) + 3) % VOCAB).view(1, length)


def _full_logits_at(model: Any, history: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    n = int(history.shape[1])
    padded_len = ((n + chunk - 1) // chunk) * chunk
    padded = torch.zeros(1, padded_len, dtype=torch.long)
    padded[:, :n] = history
    with torch.no_grad():
        out = model(padded)
    return out[0, n - 1]


def probe_p5(work: Path) -> dict[str, Any]:
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.decode import DecodeSession, KV_MODES
    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(7)
    config = ModelConfig(
        layers=3,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=256,
        vocab=VOCAB,
        seq_len=2048,
        attn_pattern=("kda", "kda", "gqa"),
        kda_chunk=64,
    )
    model = DormouseModel(config)
    model.eval()
    results: dict[str, Any] = {}
    for mode in KV_MODES:
        mode_rows: dict[str, Any] = {}
        for length in (64, 128):
            prompt = _decode_ids(length)
            with torch.no_grad():
                full = model(prompt)
            session = DecodeSession(model, max_seq=2048, kv_mode=mode)
            prefill = session.prefill(prompt)
            last_prefill = prefill[0, -1]
            full_last = full[0, -1]
            prefill_row = {
                "whole_tensor_sha256": tensor_digest("prefill", prefill),
                "full_forward_whole_sha256": tensor_digest("full", full),
                "whole_equal": bool(torch.equal(prefill, full)),
                "last_logits_sha256": tensor_digest("last", last_prefill),
                "full_last_sha256": tensor_digest("full_last", full_last),
                "last_sha_equal": bool(torch.equal(last_prefill, full_last)),
                "last_argmax": int(last_prefill.argmax()),
                "full_last_argmax": int(full_last.argmax()),
                "last_argmax_equal": bool(
                    int(last_prefill.argmax()) == int(full_last.argmax())
                ),
                "last_max_abs_delta_fp64": fp64_repr((last_prefill - full_last).abs().max()),
            }
            steps = []
            fed: list[int] = []
            for index in range(8):
                tok = int(session.token)
                fed.append(tok)
                step_logits = session.step()[0, 0]
                history = torch.cat(
                    [prompt, torch.tensor([fed], dtype=torch.long)], dim=1
                )
                full_step = _full_logits_at(model, history)
                next_token = int(session.token)
                steps.append(
                    {
                        "step": index,
                        "fed_token": tok,
                        "next_token": next_token,
                        "logits_sha256": tensor_digest("step", step_logits),
                        "full_logits_sha256": tensor_digest("full_step", full_step),
                        "sha_equal": bool(torch.equal(step_logits, full_step)),
                        "argmax": int(step_logits.argmax()),
                        "full_argmax": int(full_step.argmax()),
                        "argmax_equal": bool(
                            int(step_logits.argmax()) == int(full_step.argmax())
                        ),
                        "max_abs_delta_fp64": fp64_repr(
                            (step_logits - full_step).abs().max()
                        ),
                    }
                )
            mode_rows[str(length)] = {
                "prefill": prefill_row,
                "greedy_steps": steps,
                "greedy_position": int(session.pos),
                "greedy_fed": fed,
            }
        results[mode] = mode_rows
    return {
        "model": {
            "layers": config.layers,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_kv_heads": config.n_kv_heads,
            "head_dim": config.head_dim,
            "d_ffn": config.d_ffn,
            "vocab": config.vocab,
            "seq_len": config.seq_len,
            "attn_pattern": list(config.attn_pattern),
            "kda_chunk": config.kda_chunk,
            "seed": 7,
            "max_seq": 2048,
        },
        "kv_modes": list(KV_MODES),
        "modes": results,
    }


def probe_p6(work: Path, repo: Path) -> dict[str, Any]:
    from dormouse_train.config_load import load_config
    from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig

    configs: dict[str, Any] = {}
    for rel in RETAINED_CONFIGS:
        path = repo / rel
        if not path.exists():
            configs[rel] = {"status": "absent"}
            continue
        row: dict[str, Any] = {"status": "ok", "raw_sha256": sha256_file(path)}
        try:
            config = load_config(path)
            row["load_mode"] = "normal"
        except Exception as first:
            if "does not exist" in str(first):
                try:
                    with fake_missing_paths():
                        config = load_config(path)
                    row["load_mode"] = "missing_data_paths_faked"
                except Exception as second:  # noqa: BLE001
                    row["status"] = "refused"
                    row["class"] = type(second).__name__
                    row["message"] = normalize_message(str(second), work)
                    configs[rel] = row
                    continue
            else:
                row["status"] = "refused"
                row["class"] = type(first).__name__
                row["message"] = normalize_message(str(first), work)
                configs[rel] = row
                continue
        row["canonical_sha256"] = canonical_config_sha(config)
        row["checkpoint_config_sha256"] = checkpoint_config_sha(config)
        row["canonical_equals_checkpoint"] = (
            row["canonical_sha256"] == row["checkpoint_config_sha256"]
        )
        row["fields"] = {
            "model": sorted(dataclasses.asdict(config.model)),
            "data": sorted(dataclasses.asdict(config.data)),
            "train": sorted(dataclasses.asdict(config.train)),
        }
        configs[rel] = row

    def schema_digest(cls: type[Any]) -> str:
        rows = []
        for field in dataclasses.fields(cls):
            default: Any
            if field.default is not dataclasses.MISSING:
                default = repr(field.default)
            elif field.default_factory is not dataclasses.MISSING:
                default = f"factory:{getattr(field.default_factory, '__name__', repr(field.default_factory))}"
            else:
                default = "<required>"
            rows.append(f"{field.name}:{field.type}:{default}")
        return sha256_bytes("\n".join(rows).encode())

    schema = {
        "Config": schema_digest(Config),
        "ModelConfig": schema_digest(ModelConfig),
        "DataConfig": schema_digest(DataConfig),
        "TrainConfig": schema_digest(TrainConfig),
    }
    tree_sha = None
    tree_error = None
    try:
        from dormouse_train.train.code_identity import tree_sha256

        tree_sha = tree_sha256(repo)
    except Exception as error:  # noqa: BLE001
        tree_error = f"{type(error).__name__}: {error}"
    return {
        "configs": configs,
        "dataclass_schema_sha256": schema,
        "tree_sha256": tree_sha,
        "tree_sha256_error": tree_error,
    }


def probe_p7() -> dict[str, Any]:
    import dormouse_train

    src_root = Path(dormouse_train.__file__).resolve().parent
    items: list[dict[str, Any]] = []

    def render(node: ast.AST | None) -> str | None:
        if node is None:
            return None
        return ast.unparse(node)

    for path in sorted(src_root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(src_root.parent))
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                func = node.exc.func
                name = func.id if isinstance(func, ast.Name) else ast.unparse(func)
                if name in ("LoudError", "_Refusal", "MissingReport", "DormouseError"):
                    args = node.exc.args
                    items.append(
                        {
                            "path": rel,
                            "line": node.lineno,
                            "exc": name,
                            "what": render(args[0]) if len(args) > 0 else "",
                            "escape": render(args[1]) if len(args) > 1 else None,
                        }
                    )
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else ast.unparse(func)
                if name in ("_refuse", "refuse_moved"):
                    items.append(
                        {
                            "path": rel,
                            "line": node.lineno,
                            "exc": f"{name} -> LoudError",
                            "what": render(node.args[0]) if node.args else "",
                            "escape": render(node.args[1]) if len(node.args) > 1 else None,
                        }
                    )
    items.sort(key=lambda row: (row["path"], row["line"], row["exc"], row["what"]))
    counts: dict[str, int] = {}
    for row in items:
        counts[row["exc"]] = counts.get(row["exc"], 0) + 1
    return {
        "count": len(items),
        "counts_by_kind": counts,
        "items": items,
    }


def probe_p8(work: Path) -> dict[str, Any]:
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.eval.bpb import bpb
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import load

    sub = work / "P1"
    config = make_config(sub, "run", steps=20, ckpt_every=20, eval_every=20)
    ckpt_path = config.train.out / "ckpt.pt"
    result: dict[str, Any] = {
        "status": "ok_small",
        "production_contract": {
            "status": "BLOCKED",
            "reason": (
                "production P8 needs the 650M P1 checkpoint and 64x2048 eval-contract "
                "windows; P2 (GPU 650M 20-step run) is GPU-blocked while GPU0 runs the LR ladder"
            ),
            "expected_scored_tokens": 131072,
            "expected_bpt": 4.589630127,
            "agentic_bytes_per_token": 2.911783,
            "denominator_rule": "agentic 2.911783 denominator is never mixed with pretrain",
        },
    }
    if not ckpt_path.exists():
        result["status"] = "BLOCKED"
        result["reason"] = f"P1 checkpoint absent at {ckpt_path}"
        return result
    checkpoint = load(ckpt_path, allow_code_drift=True)
    torch.manual_seed(7)
    model = DormouseModel(config.model)
    model.load_state_dict(checkpoint.model, strict=True)
    model.eval()
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    windows = 64
    batch = 2
    seq_len = SEQ
    per_window: list[str] = []
    total_loss = 0.0
    scored_tokens = 0
    for index in range(windows):
        x, y = tokens.eval_batch(index, batch, seq_len)
        with torch.no_grad():
            loss = model.loss(x, y)
        value = float(loss.double().cpu().item())
        per_window.append(repr(value))
        n_tokens = int(x.numel())
        total_loss += value * n_tokens
        scored_tokens += n_tokens
    bpt = total_loss / scored_tokens
    from dormouse_train.eval.bpb import heldout_bytes_per_token

    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    bpb_value = bpb(bpt, bytes_per_token)
    manual = bpt / math.log(2.0) / bytes_per_token
    result.update(
        {
            "checkpoint_step": checkpoint.step,
            "windows": windows,
            "batch": batch,
            "seq_len": seq_len,
            "per_window_loss_fp64": per_window,
            "scored_tokens": scored_tokens,
            "bpt_fp64": repr(bpt),
            "bytes_per_token": repr(bytes_per_token),
            "bpb_sha_formula_fp64": repr(bpb_value),
            "bpb_manual_fp64": repr(manual),
            "bpb_formula_equal": bpb_value == manual,
            "loss_sha256": sha256_bytes("\n".join(per_window).encode()),
        }
    )
    return result


def probe_patch(work: Path) -> dict[str, Any]:
    """Direct exact-value parity probe for the two selected Phase-1 hunks."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(7)
    shadow = torch.randn(64, 128)
    code = quant.ternary_codes(shadow)
    code_i8 = code.to(torch.int8)
    value_set = sorted({int(v) for v in torch.unique(code_i8).tolist()})
    code_sha = sha256_bytes(code_i8.cpu().contiguous().numpy().tobytes())

    # weight_codes on deterministic ternary int8 codes across shapes
    rng = torch.Generator().manual_seed(13)
    nibble_mismatches = 0
    weight_sha_samples: list[str] = []
    for rows, cols in ((2, 4), (12, 32), (64, 128), (128, 256)):
        t = torch.randint(-1, 2, (rows, cols), generator=rng, dtype=torch.int8)
        packed = lowbit_mm.weight_codes(t, "fp4").view(torch.uint8)
        if cols % 2 or packed.shape != (rows, cols // 2):
            nibble_mismatches += 1
            continue
        lo = (packed & 0xF).to(torch.int16)
        hi = ((packed >> 4) & 0xF).to(torch.int16)
        unpacked = torch.stack([lo, hi], dim=-1).reshape(rows, cols)
        levels = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64
        )
        magnitude = levels[(unpacked & 7).long()]
        signed = torch.where((unpacked & 8) != 0, -magnitude, magnitude)
        if not torch.equal(signed, t.to(torch.float64)):
            nibble_mismatches += 1
        weight_sha_samples.append(
            f"{rows}x{cols}:{sha256_bytes(packed.cpu().contiguous().numpy().tobytes())}"
        )

    # tiny ternary model forward/backward with seed 7 (CPU dense read, STE + scale grads)
    tiny = ModelConfig(
        layers=2,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        d_ffn=64,
        vocab=64,
        seq_len=32,
        weight_qat="ternary_native",
        activation_store="bf16",
        loop_passes=1,
    )
    torch.manual_seed(7)
    model = DormouseModel(tiny)
    gen = torch.Generator().manual_seed(11)
    x = torch.randint(0, 64, (2, 32), generator=gen)
    y = torch.randint(0, 64, (2, 32), generator=gen)
    model.train()
    quant.take_ste_backward()
    with quant.deferred_scale():
        loss = model.loss(x, y)
        loss.backward()
        quant.scale_grads(model)
    grads = {
        name: param.grad
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    grad_sha = hashlib.sha256()
    for name in sorted(grads):
        grad_sha.update(tensor_digest(name, grads[name]).encode())
    return {
        "ternary_codes_value_sha256": code_sha,
        "ternary_codes_value_set": value_set,
        "ternary_codes_shape": list(code_i8.shape),
        "ternary_codes_policy_sha256": sha256_bytes(
            ("sorted:" + ",".join(str(v) for v in value_set)).encode()
        ),
        "weight_codes_fp4_nibble_mismatches": nibble_mismatches,
        "weight_codes_fp4_sample_sha256": weight_sha_samples,
        "tiny_ternary_forward_backward": {
            "loss_fp64": fp64_repr(loss),
            "state_dict_sha256": state_dict_digest(model),
            "grad_sha256": grad_sha.hexdigest(),
            "ste_backward_count": quant.take_ste_backward(),
            "grad_param_count": len(grads),
        },
    }


# ----------------------------------------------------------------- compare


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else str(key)
            out.update(_flatten(value[key], child))
    elif isinstance(value, list):
        out[prefix] = value
    else:
        out[prefix] = value
    return out


def compare_files(left_path: Path, right_path: Path, ignores: list[str]) -> int:
    left = _flatten(json.loads(left_path.read_text()))
    right = _flatten(json.loads(right_path.read_text()))
    diffs: list[tuple[str, Any, Any]] = []
    for key in sorted(set(left) | set(right)):
        if any(key == item or key.startswith(item + ".") for item in ignores):
            continue
        a, b = left.get(key, "<missing>"), right.get(key, "<missing>")
        if a != b:
            diffs.append((key, a, b))
    print(f"compared {left_path} vs {right_path}: {len(diffs)} differences")
    for key, a, b in diffs[:25]:
        sa, sb = repr(a), repr(b)
        if len(sa) > 160:
            sa = sa[:160] + "..."
        if len(sb) > 160:
            sb = sb[:160] + "..."
        print(f"  {key}: left={sa} right={sb}")
    if len(diffs) > 25:
        print(f"  ... {len(diffs) - 25} more")
    return 1 if diffs else 0


# ----------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="oracle/candidate tree root (configs, git)")
    parser.add_argument("--src", default=None, help="override src dir for imports (clean-copy runs)")
    parser.add_argument("--out", default=None, help="write PROBES.json here")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--ignore", action="append", default=[], help="dot-path prefix to ignore")
    args = parser.parse_args(argv)

    if args.compare:
        return compare_files(Path(args.compare[0]), Path(args.compare[1]), args.ignore)

    repo = Path(args.repo).resolve()
    src = Path(args.src).resolve() if args.src else repo / "src"
    core_src = repo.parent / "core" / "src"
    kernels_src = repo.parent / "dormouse-kernels" / "src"
    for entry in (str(src), str(core_src), str(kernels_src)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    # ensure the chosen src wins over editable installs
    for entry in (str(kernels_src), str(core_src), str(src)):
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)

    torch.set_num_threads(args.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("DORMOUSE_ALLOW_SHARED", "1")

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    probes: dict[str, Any] = {}

    def guarded(name: str, func: Any) -> None:
        t0 = time.time()
        try:
            value = func()
            probes[name] = value
            print(f"[probe] {name}: ok ({time.time() - t0:.2f}s)", flush=True)
        except Exception as error:  # noqa: BLE001
            import traceback

            probes[name] = {
                "status": "ERROR",
                "class": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc().splitlines()[-12:],
            }
            print(f"[probe] {name}: ERROR {type(error).__name__}: {error}", flush=True)

    probes["P2"] = {
        "status": "BLOCKED",
        "reason": "GPU0 is occupied by the LR ladder; S0 is CPU-only and must not run CUDA/GPU tests",
    }
    print("[probe] P2: BLOCKED (GPU)", flush=True)
    guarded("P1", lambda: probe_p1(work))
    guarded("P3", lambda: probe_p3(work, repo))
    guarded("P4", lambda: probe_p4(work))
    guarded("P5", lambda: probe_p5(work))
    guarded("P6", lambda: probe_p6(work, repo))
    guarded("P7", lambda: probe_p7())
    guarded("P8", lambda: probe_p8(work))
    guarded("P_patch", lambda: probe_patch(work))

    import dormouse_train

    document = {
        "schema": "v4-oracle-probes-1",
        "generated_by": "train/v4/oracle_probes/run_probes.py",
        "repo": str(repo),
        "package_file": str(Path(dormouse_train.__file__).resolve()),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "threads": args.threads,
        "workdir": str(work),
        "elapsed_s": round(time.time() - started, 3),
        "P2": probes.pop("P2"),
        "P1": probes.get("P1"),
        "P3": probes.get("P3"),
        "P4": probes.get("P4"),
        "P5": probes.get("P5"),
        "P6": probes.get("P6"),
        "P7": probes.get("P7"),
        "P8": probes.get("P8"),
        "P_patch": probes.get("P_patch"),
    }
    text = json.dumps(document, indent=2, sort_keys=False) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
        print(f"wrote {out_path} ({len(text)} bytes)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
