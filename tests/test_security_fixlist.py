"""WAVE1B security fixlist regression tests (owned sites).

Prod/depth/fact payloads are tensors + primitives only, so every flipped
`torch.load` round-trips under `weights_only=True` and a pickle bomb is
refused. The migrate reader allowlists only `PosixPath` (v1 leaf type).
"""

from __future__ import annotations

import ast
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

FLIPPED = [
    "tools/bench.py",
    "tools/chat_eval.py",
    "tools/eval_ckpt.py",
    "tools/depth_reason.py",
    "tools/fact_store_experiment.py",
    "tools/migrate_checkpoint.py",
    # Remaining rows (STATIC AST pin via test_flipped_sites_are_weights_only_true;
    # payload round-trips below, sites import heavy/CUDA modules so no direct call):
    "tools/chat_probes.py",  # row 3, prod ckpt
    "tools/convert_tsct.py",  # row 4, prod ckpt in / own {model,step,tsct} out
    "tools/decode_ab.py",  # row 5, prod ckpt
    "tools/decode_bench.py",  # row 6, prod ckpt
    "tools/decode_regress.py",  # row 7, prod ckpt
    "tools/depth_reason_eval.py",  # row 9, depth_reason own payload
    "tools/eval_sources.py",  # row 11, prod ckpt
    "tools/evolve.py",  # row 12, prod + trainer-written ckpt
    "tools/eyes.py",  # row 13, prod ckpt incl. model_average.model
    "tools/readbill.py",  # row 16, prod ckpt
]
NP_LOAD_SITES = [
    "src/dormouse_train/train/steering.py",
    "tools/coded_facts_measure.py",
    "tools/written_weights2.py",
]


def _load_module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _keywords(path: Path, func: str) -> list[dict[str, ast.expr]]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == func
        ):
            found.append({kw.arg: kw.value for kw in node.keywords if kw.arg})
    return found


def _tiny_state() -> tuple[dict, dict]:
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss = model(torch.ones(2, 4)).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return model.state_dict(), optimizer.state_dict()


def test_flipped_sites_are_weights_only_true() -> None:
    for relative in FLIPPED:
        for keywords in _keywords(ROOT / relative, "load"):
            value = keywords.get("weights_only")
            assert isinstance(value, ast.Constant) and value.value is True, relative


def test_migrate_uses_safe_globals_posix_path() -> None:
    source = (ROOT / "tools/migrate_checkpoint.py").read_text()
    assert "safe_globals([PosixPath])" in source
    assert "weights_only=False" not in source
    assert "add_safe_globals" not in source


@pytest.mark.parametrize(
    "shape",
    [
        {
            "version": 2,
            "step": 1,
            "config": {"a": 1, "p": "/tmp/x", "lst": [1, None, True], "f": 0.5},
            "param_names": ["w"],
            "corpus": {"n": 1},
            "model_average": {"average": 0.9, "count": 3},
            "rng": {"torch": torch.ByteTensor([1, 2])},
        },
        {
            "step": 2,
            "task": "add",
            "passes": 3,
            "tape_cells": 0,
            "tape_read_mode": "add",
            "tape_read_alpha": 0.0,
            "tape_alphas": None,
            "curve": [{"step": 1, "loss": 0.5, "probe_length": 8, "probe_accuracy": 0.25}],
        },
        {"step": 2},
    ],
)
def test_payload_shapes_round_trip_weights_only_true(tmp_path: Path, shape: dict) -> None:
    model, optimizer = _tiny_state()
    shape = {**shape, "model": model, "optimizer": optimizer}
    path = tmp_path / "ckpt.pt"
    torch.save(shape, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert set(loaded) >= {"model", "optimizer", "step"}


def test_malicious_pickle_is_refused(tmp_path: Path) -> None:
    class Bomb:
        def __reduce__(self):
            return (eval, (f"open({str(tmp_path / 'pwned')!r}, 'w')",))

    path = tmp_path / "bomb.pt"
    torch.save({"model": Bomb()}, path)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, map_location="cpu", weights_only=True)
    assert not (tmp_path / "pwned").exists()


def test_migrate_v1_payload_with_posix_path(tmp_path: Path) -> None:
    module = _load_module("migrate_checkpoint", "tools/migrate_checkpoint.py")
    model, optimizer = _tiny_state()
    path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "step": 3,
            "config": {"p": Path("/tmp/x"), "n": 1},
            "model": model,
            "optimizer": optimizer,
        },
        path,
    )
    module.migrate(path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["config"] == {"p": "/tmp/x", "n": 1}
    assert loaded["step"] == 3


def test_tasks_eval_allowlist_matches_pre_change_and_refuses_imports() -> None:
    module = _load_module("agentic_tasks", "tools/agentic/tasks.py")
    globals_ = module._BUG_GLOBALS
    assert globals_["__builtins__"] == {}
    for correct, buggy, pairs in module.BUGS:
        for x, y in pairs:
            for expr in (correct, buggy):
                # Pre-change semantics: plain eval with only x/y (auto-injected builtins).
                plain = eval(expr, {"x": x, "y": y})
                gated = eval(expr, {**globals_, "x": x, "y": y})
                assert gated == plain
    assert len(module.fix_tasks()) == 26
    with pytest.raises(NameError):
        eval("__import__('os')", {**globals_, "x": 1, "y": 2})
    with pytest.raises(NameError):
        eval("open('/etc/passwd')", {**globals_, "x": 1, "y": 2})


def test_np_load_sites_pin_allow_pickle_false() -> None:
    """STATIC: AST check on the three owned np.load sites."""
    for relative in NP_LOAD_SITES:
        tree = ast.parse((ROOT / relative).read_text())
        pinned = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "np"
        ]
        assert pinned, relative
        for node in pinned:
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            value = kw.get("allow_pickle")
            assert isinstance(value, ast.Constant) and value.value is False, relative


def test_steering_from_npz_refuses_object_arrays(tmp_path: Path) -> None:
    from dormouse_train.train.steering import HallucinationSteering

    numeric = tmp_path / "ok.npz"
    np.savez(numeric, honest=np.zeros((2, 4)), hallucinated=np.ones((2, 4)))
    steering = HallucinationSteering.from_npz(numeric)
    assert steering.direction.shape == (4,)
    objecty = tmp_path / "obj.npz"
    np.savez(
        objecty,
        honest=np.array([object()], dtype=object),
        hallucinated=np.zeros((1, 4)),
    )
    with pytest.raises(ValueError):
        HallucinationSteering.from_npz(objecty)


def test_serve_content_length_cap_present_static() -> None:
    """STATIC: serve_openai defines MAX_BODY and _body refuses over it before reading."""
    source = (ROOT / "tools/serve_openai.py").read_text()
    assert "MAX_BODY = 8 * 1024 * 1024" in source
    assert "length < 0 or length > MAX_BODY" in source
    assert "self._error(413" in source


def test_remaining_rows_payload_shapes_round_trip(tmp_path: Path) -> None:
    """Rows 3-7, 9, 11-13, 16 payloads: prod (incl. eyes nested average), convert, depth."""
    model, optimizer = _tiny_state()
    prod = {
        "version": 2,
        "step": 1,
        "config": {"p": "/tmp/x"},
        "model": model,
        "model_average": {"model": model, "average": 0.9, "count": 3},
        "optimizer": optimizer,
        "param_names": ["w"],
        "corpus": {},
        "rng": {"torch": torch.ByteTensor([1])},
    }
    convert = {"model": model, "step": 5, "tsct": True}
    depth = {
        "model": model,
        "optimizer": optimizer,
        "step": 2,
        "task": "add",
        "passes": 3,
        "tape_cells": 0,
        "tape_read_mode": "add",
        "tape_read_alpha": 0.0,
        "tape_alphas": [0.1],
        "curve": [{"step": 1, "loss": 0.5}],
    }
    for name, shape in [("prod", prod), ("convert", convert), ("depth", depth)]:
        path = tmp_path / f"{name}.pt"
        torch.save(shape, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        assert set(loaded["model"]) == set(model)
    eyes_loaded = torch.load(tmp_path / "prod.pt", map_location="cpu", weights_only=True)
    assert set(eyes_loaded["model_average"]["model"]) == set(model)
