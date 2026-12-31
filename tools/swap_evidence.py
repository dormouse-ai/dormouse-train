#!/usr/bin/env python3
"""SWAP evidence producer: new-side checkpoint round-trip + per-pair green counts.

Part ckpt (checkpoint_roundtrip_new):
    On wt-v3 code (PYTHONPATH=<new>/src:<core>/src:<kernels>/src, new venv):
    tiny DormouseModel, 1 optimizer step, save via the direct checkpoint API
    stamped with the running tree digest, then in a FRESH child process load
    with allow_code_drift=False (strict), load_state_dict(strict=True),
    bitwise-compare every state tensor against the pre-save snapshot and its
    hashes, reproduce the eval loss on a fixed synthetic batch (tolerance
    0.0), then take 1 training step and require finite losses.
    Writes runs/compare/ckpt-evidence/{ckpt.pt,probe.log,manifest.json} and
    runs/compare/swap-ckpt-evidence.json {"result","side":"new","evidence":[...]}
    with absolute evidence paths. Validates via compare_engines.load_ckpt_json.

Part green (tests_green:<pair> for every pair in compare_engines.REGISTRY):
    Runs each pair's named test file on the new root (new venv) and on the old
    frozen snapshot (repo venv, PYTHONPATH=<old>/src:<core>:<kernels>), CPU
    threads <= 2, CUDA hidden. A pair whose module resolves to nothing on a
    side (journal(core) on old) is ABSENT there: not run, count null.
    Per-suite timeout default 300s (kill process group, count null, TIMEOUT);
    total wall cap default 2100s. Writes runs/compare/swap-green-counts.json
    {pair: {"old": int|null, "new": int|null}} suitable for
    compare_engines.py --green-counts, plus a sidecar .md with junit
    totals and failing test names, and per-suite logs under swap-green-logs/.

Stdlib only in the parent process; torch/model imports happen only in the
child checkpoint phases, always under the new-side venv and PYTHONPATH.

Examples:
    python3 tools/swap_evidence.py --part ckpt
    python3 tools/swap_evidence.py --part green
    python3 tools/swap_evidence.py --part all
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SIBLING = REPO_ROOT.parent
THREADS = "2"


def load_compare_engines():
    path = Path(__file__).resolve().parent / "compare_engines.py"
    spec = importlib.util.spec_from_file_location("compare_engines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_env(root: Path, core_src: Path, kernels_src: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([str(root / "src"), str(core_src), str(kernels_src)])
    env["OMP_NUM_THREADS"] = THREADS
    env["MKL_NUM_THREADS"] = THREADS
    env["OPENBLAS_NUM_THREADS"] = THREADS
    env["NUMEXPR_NUM_THREADS"] = THREADS
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_timed(
    cmd: list[str], *, cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int | None, str, bool]:
    """Run cmd in its own session; on timeout kill the group. Returns rc, output, timed_out."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        out, _ = proc.communicate()
        return None, out or "", True


# ---------------------------------------------------------------- ckpt child


def _tensor_hash(tensor, hashlib_sha256=hashlib.sha256) -> dict:
    data = tensor.detach().cpu().contiguous()
    digest = hashlib_sha256()
    digest.update(f"{tuple(data.shape)}|{data.dtype}".encode())
    digest.update(bytes(data.untyped_storage()))
    return {
        "sha256": digest.hexdigest(),
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "numel": int(data.numel()),
    }


def _tiny_config(evidence_dir: Path):
    from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig

    small = ModelConfig(
        layers=1, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ffn=32, vocab=64, seq_len=8
    )
    cfg_dir = evidence_dir / "config-files"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "train.bin").write_bytes(b"\0" * 64)
    (cfg_dir / "heldout.bin").write_bytes(b"\0" * 64)
    config = Config(
        model=small,
        data=DataConfig(
            train=cfg_dir / "train.bin",
            heldout=cfg_dir / "heldout.bin",
            tokenizer=cfg_dir / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=256,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=evidence_dir / "run",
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
    return config, small


def _fixed_batch(torch):
    gen = torch.Generator().manual_seed(12345)
    x = torch.randint(0, 64, (2, 8), generator=gen)
    y = torch.randint(0, 64, (2, 8), generator=gen)
    return x, y


def _set_threads(torch) -> None:
    torch.set_num_threads(2)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(2)


def ckpt_child_save(evidence_dir: Path) -> int:
    import torch

    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train import checkpoint as ckpt_mod

    _set_threads(torch)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    config, small = _tiny_config(evidence_dir)
    # Stamp at this exact import point: tree_sha256 includes untracked
    # imported files (the .venv under the root counts), so the load phase
    # must reach its strict load with the identical imported-module set.
    # checkpoint.load() computes its digest after its own torch.load, so
    # warm that lazy import set here first with a dummy payload round trip.
    _warm = evidence_dir / ".warm.pt"
    torch.save({"x": torch.zeros(1)}, _warm)
    torch.load(_warm, map_location="cpu", weights_only=True)
    _warm.unlink(missing_ok=True)
    code = None
    code_note = ""
    try:
        from dormouse_train.train.code_identity import tree_sha256

        code = {"tree_sha256": tree_sha256(), "head": "swap-evidence", "dirty": False}
    except Exception as exc:  # strict load then only checks version/state
        code_note = f"tree_sha256 unavailable: {exc}"
    torch.manual_seed(0)
    model = DormouseModel(small)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = _fixed_batch(torch)
    model.train()
    optimizer.zero_grad()
    loss_step0 = model.loss(x, y)
    loss_step0.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        loss_pre = float(model.loss(x, y))
    hashes = {name: _tensor_hash(t) for name, t in model.state_dict().items()}
    path = ckpt_mod.save(
        evidence_dir / "ckpt.pt",
        model=model,
        optimizer=optimizer,
        step=1,
        config=config,
        rng=ckpt_mod.rng_state(),
        code=code,
    )
    blob = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "phase": "save",
        "module_file": ckpt_mod.__file__,
        "checkpoint": str(path),
        "checkpoint_bytes": path.stat().st_size,
        "checkpoint_sha256": blob,
        "step": 1,
        "version": ckpt_mod.VERSION,
        "model_config": {
            "layers": 1,
            "d_model": 16,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 8,
            "d_ffn": 32,
            "vocab": 64,
            "seq_len": 8,
        },
        "loss_after_step1_eval": loss_pre,
        "n_state_tensors": len(hashes),
        "n_state_numel": sum(h["numel"] for h in hashes.values()),
        "hashes": hashes,
        "code_stamp": code,
        "code_note": code_note,
        "window": "synthetic fixed batch seed=12345 shape=(2,8) vocab=64",
    }
    (evidence_dir / "save-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"SAVE module={ckpt_mod.__file__}")
    print(f"SAVE ckpt={path} bytes={path.stat().st_size} sha256={blob}")
    print(
        f"SAVE step=1 loss_pre_eval={loss_pre:.10f} n_tensors={len(hashes)} "
        f"numel={manifest['n_state_numel']} code_stamped={code is not None}"
    )
    return 0


def ckpt_child_load(evidence_dir: Path) -> int:
    import torch

    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train import checkpoint as ckpt_mod

    _set_threads(torch)
    save_manifest = json.loads((evidence_dir / "save-manifest.json").read_text())
    _cfg, small = _tiny_config(evidence_dir)
    ckpt = ckpt_mod.load(evidence_dir / "ckpt.pt", allow_code_drift=False)
    torch.manual_seed(999)  # deliberately different init; load must overwrite it
    model = DormouseModel(small)
    model.load_state_dict(ckpt.model, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.load_state_dict(ckpt.optimizer)
    mismatches = [
        name for name, t in model.state_dict().items() if not torch.equal(t, ckpt.model[name])
    ]
    loaded_hashes = {name: _tensor_hash(t) for name, t in ckpt.model.items()}
    hashes_match = loaded_hashes == save_manifest["hashes"]
    x, y = _fixed_batch(torch)
    model.eval()
    with torch.no_grad():
        loss_post = float(model.loss(x, y))
    model.train()
    optimizer.zero_grad()
    loss_step = model.loss(x, y)
    loss_step.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        loss_after = float(model.loss(x, y))
    manifest = {
        "phase": "load",
        "module_file": ckpt_mod.__file__,
        "step": ckpt.step,
        "version": ckpt.version,
        "loss_pre_save_eval": save_manifest["loss_after_step1_eval"],
        "loss_post_load_eval": loss_post,
        "loss_abs_diff": abs(loss_post - save_manifest["loss_after_step1_eval"]),
        "loss_step_before": float(loss_step),
        "loss_after_1_more_step": loss_after,
        "loss_finite": bool(torch.isfinite(torch.tensor(loss_after))),
        "bitwise_equal_count": len(ckpt.model) - len(mismatches),
        "bitwise_total": len(ckpt.model),
        "bitwise_mismatches": mismatches,
        "hashes_match_pre_save": hashes_match,
        "optimizer_state_entries": len(ckpt.optimizer.get("state", {})),
        "window": save_manifest["window"],
    }
    (evidence_dir / "load-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"LOAD module={ckpt_mod.__file__} step={ckpt.step} version={ckpt.version}")
    print(
        f"LOAD loss_pre={manifest['loss_pre_save_eval']:.10f} "
        f"loss_post={loss_post:.10f} abs_diff={manifest['loss_abs_diff']:.3e}"
    )
    print(
        f"LOAD bitwise {manifest['bitwise_equal_count']}/{manifest['bitwise_total']} "
        f"hashes_match={hashes_match} mismatches={mismatches}"
    )
    print(
        f"LOAD 1_step loss_before={manifest['loss_step_before']:.10f} "
        f"loss_after={loss_after:.10f} finite={manifest['loss_finite']}"
    )
    return 0


# ---------------------------------------------------------------- ckpt parent


def part_ckpt(args, compare) -> dict:
    out_dir = Path(args.out_dir)
    evidence_dir = out_dir / "ckpt-evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    new_root = Path(args.new_root)
    new_python = new_root / ".venv" / "bin" / "python"
    if not new_python.is_file():
        new_python = REPO_ROOT / ".venv" / "bin" / "python"
    env = base_env(new_root, Path(args.core_src), Path(args.kernels_src))
    script = str(Path(__file__).resolve())
    log_parts: list[str] = []
    manifests: dict = {}
    ok = True
    for mode, name in (("--ckpt-save", "save"), ("--ckpt-load", "load")):
        mpath = evidence_dir / f"{name}-manifest.json"
        mpath.unlink(missing_ok=True)
        cmd = [str(new_python), script, mode, str(evidence_dir)]
        log_parts.append(f"$ {' '.join(cmd)}\nPYTHONPATH={env['PYTHONPATH']}\ncwd={new_root}")
        rc, out, timed_out = run_timed(cmd, cwd=new_root, env=env, timeout=float(args.ckpt_timeout))
        log_parts.append(out)
        log_parts.append(f"[rc={rc} timeout={timed_out}]")
        if timed_out or rc != 0 or not mpath.is_file():
            ok = False
            break
        manifests[name] = json.loads(mpath.read_text())
    result = "FAIL"
    load = manifests.get("load", {})
    save = manifests.get("save", {})
    if (
        ok
        and load.get("bitwise_mismatches") == []
        and load.get("hashes_match_pre_save")
        and load.get("loss_abs_diff") == 0.0
        and load.get("loss_finite")
        and (evidence_dir / "ckpt.pt").is_file()
        and (evidence_dir / "ckpt.pt").stat().st_size < 2 * 1024**3
    ):
        result = "PASS"
    manifest_final = {
        "result": result,
        "side": "new",
        "tolerance_abs_loss_diff": 0.0,
        "window": "synthetic fixed batch seed=12345 shape=(2,8) vocab=64, same x/y both phases",
        "new_root": str(new_root),
        "new_python": str(new_python),
        "pythonpath": env["PYTHONPATH"],
        "save": {
            k: save.get(k)
            for k in (
                "module_file",
                "checkpoint",
                "checkpoint_bytes",
                "checkpoint_sha256",
                "step",
                "version",
                "loss_after_step1_eval",
                "n_state_tensors",
                "n_state_numel",
                "model_config",
                "code_note",
            )
        },
        "load": {
            k: load.get(k)
            for k in (
                "module_file",
                "step",
                "version",
                "loss_pre_save_eval",
                "loss_post_load_eval",
                "loss_abs_diff",
                "loss_step_before",
                "loss_after_1_more_step",
                "loss_finite",
                "bitwise_equal_count",
                "bitwise_total",
                "bitwise_mismatches",
                "hashes_match_pre_save",
                "optimizer_state_entries",
            )
        },
        "criteria": "PASS iff strict load ok, bitwise_mismatches=[], hashes_match_pre_save, "
        "loss_abs_diff==0.0 (tol 0.0), 1-step losses finite, ckpt < 2GiB",
    }
    (evidence_dir / "manifest.json").write_text(json.dumps(manifest_final, indent=1) + "\n")
    (evidence_dir / "probe.log").write_text("\n".join(log_parts) + "\n")
    evidence = [
        str(evidence_dir / "ckpt.pt"),
        str(evidence_dir / "probe.log"),
        str(evidence_dir / "manifest.json"),
    ]
    ckpt_json = {"result": result, "side": "new", "evidence": evidence}
    ckpt_path = out_dir / "swap-ckpt-evidence.json"
    ckpt_path.write_text(json.dumps(ckpt_json, indent=1) + "\n")
    probe = compare.load_ckpt_json(ckpt_path)
    print(
        f"CKPT result={result} loss_pre={load.get('loss_pre_save_eval')} "
        f"loss_post={load.get('loss_post_load_eval')} "
        f"abs_diff={load.get('loss_abs_diff')} "
        f"bitwise={load.get('bitwise_equal_count')}/{load.get('bitwise_total')} "
        f"hashes_match={load.get('hashes_match_pre_save')} "
        f"loss_after_step={load.get('loss_after_1_more_step')}"
    )
    print(f"CKPT load_ckpt_json probe: {probe}")
    print(f"CKPT wrote {ckpt_path} evidence={evidence}")
    return {"result": result, "probe": probe, "manifest": manifest_final}


# ---------------------------------------------------------------- green part


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()


def parse_junit(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    names: list[str] = []
    for suite in suites:
        for key in totals:
            totals[key] += int(suite.get(key, 0))
        for case in suite.iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                names.append(f"{case.get('classname', '?')}::{case.get('name', '?')}")
    totals["passed"] = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    totals["failure_names"] = names
    return totals


def run_suite(
    *,
    pair_name: str,
    side: str,
    root: Path,
    python: Path,
    test_rel: str,
    timeout: float,
    logs_dir: Path,
    core_src: Path,
    kernels_src: Path,
) -> dict:
    env = base_env(root, core_src, kernels_src)
    junit = logs_dir / f"{slug(pair_name)}-{side}.xml"
    log = logs_dir / f"{slug(pair_name)}-{side}.log"
    junit.unlink(missing_ok=True)
    # Per-suite basetemp/TMPDIR under the output dir, not /tmp: the shared
    # tmpfs fills from other tenants and turned tiny tmp_path writes into
    # spurious ENOSPC failures in the config suite. Removed after the run.
    suite_tmp = logs_dir / f"tmp-{slug(pair_name)}-{side}"
    suite_tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(suite_tmp)
    cmd = [
        str(python),
        "-m",
        "pytest",
        test_rel,
        "-q",
        "-p",
        "no:cacheprovider",
        f"--junitxml={junit}",
        f"--basetemp={suite_tmp / 'pytest'}",
    ]
    started = time.monotonic()
    rc, out, timed_out = run_timed(cmd, cwd=root, env=env, timeout=timeout)
    seconds = round(time.monotonic() - started, 1)
    log.write_text(
        f"$ {' '.join(cmd)}\ncwd={root}\nPYTHONPATH={env['PYTHONPATH']}\n"
        f"threads=2 CUDA_VISIBLE_DEVICES=\n{out}\n[rc={rc} timeout={timed_out}]\n"
    )
    parsed = parse_junit(junit)
    shutil.rmtree(suite_tmp, ignore_errors=True)
    result = {
        "pair": pair_name,
        "side": side,
        "status": "OK",
        "count": None,
        "tests": None,
        "failures": None,
        "errors": None,
        "skipped": None,
        "failure_names": [],
        "seconds": seconds,
        "rc": rc,
        "python": str(python),
        "pythonpath": env["PYTHONPATH"],
        "cwd": str(root),
        "test": test_rel,
        "log": str(log),
    }
    if timed_out:
        result["status"] = "TIMEOUT"
        return result
    if parsed is not None:
        result.update(
            {
                "count": parsed["passed"],
                "tests": parsed["tests"],
                "failures": parsed["failures"],
                "errors": parsed["errors"],
                "skipped": parsed["skipped"],
                "failure_names": parsed["failure_names"],
            }
        )
        return result
    match = re.search(r"(\d+) passed", out)
    if match:
        result["count"] = int(match.group(1))
        result["status"] = "OK_NO_JUNIT"
    else:
        result["status"] = "ERROR"
    return result


def part_green(args, compare, started_wall: float) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "swap-green-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    new_root = Path(args.new_root)
    new_python = new_root / ".venv" / "bin" / "python"
    if not new_python.is_file():
        new_python = REPO_ROOT / ".venv" / "bin" / "python"
    repo_python = REPO_ROOT / ".venv" / "bin" / "python"
    old_python = repo_python if repo_python.is_file() else new_python
    old_root = compare.export_old_snapshot(Path(args.old_repo), args.old_ref)
    print(f"GREEN old_root={old_root} old_python={old_python}")
    print(f"GREEN new_root={new_root} new_python={new_python}")
    deadline = started_wall + float(args.total_cap_sec)
    counts: dict[str, dict] = {}
    details: list[dict] = []
    for pair in compare.REGISTRY:
        name = pair["name"]
        counts[name] = {"old": None, "new": None}
        for side, root, python in (("old", old_root, old_python), ("new", new_root, new_python)):
            matched_rel, matched = compare.resolve(
                root, pair["old"] if side == "old" else pair["new"]
            )
            if matched is None:
                entry = {
                    "pair": name,
                    "side": side,
                    "status": "ABSENT",
                    "count": None,
                    "tests": None,
                    "failures": None,
                    "errors": None,
                    "skipped": None,
                    "failure_names": [],
                    "seconds": 0.0,
                    "rc": None,
                    "python": str(python),
                    "pythonpath": base_env(root, Path(args.core_src), Path(args.kernels_src))[
                        "PYTHONPATH"
                    ],
                    "cwd": str(root),
                    "test": pair["test"],
                    "log": None,
                    "note": f"module candidates {pair['old'] if side == 'old' else pair['new']} "
                    f"resolve to nothing under {root}",
                }
                details.append(entry)
                print(f"GREEN {name} {side}: ABSENT count=null ({entry['note']})")
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                entry = {
                    "pair": name,
                    "side": side,
                    "status": "TIMEOUT",
                    "count": None,
                    "tests": None,
                    "failures": None,
                    "errors": None,
                    "skipped": None,
                    "failure_names": [],
                    "seconds": 0.0,
                    "rc": None,
                    "python": str(python),
                    "note": "total wall cap reached before run",
                }
                details.append(entry)
                print(f"GREEN {name} {side}: TIMEOUT count=null (total cap)")
                continue
            entry = run_suite(
                pair_name=name,
                side=side,
                root=root,
                python=python,
                test_rel=pair["test"],
                timeout=min(float(args.per_suite_timeout), remaining),
                logs_dir=logs_dir,
                core_src=Path(args.core_src),
                kernels_src=Path(args.kernels_src),
            )
            entry["matched_module"] = matched_rel
            details.append(entry)
            counts[name][side] = entry["count"]
            print(
                f"GREEN {name} {side}: status={entry['status']} passed={entry['count']} "
                f"tests={entry['tests']} failures={entry['failures']} "
                f"errors={entry['errors']} skipped={entry['skipped']} "
                f"seconds={entry['seconds']} failures={entry['failure_names']}"
            )
    counts_path = out_dir / "swap-green-counts.json"
    counts_path.write_text(json.dumps(counts, indent=1) + "\n")
    sidecar = render_green_sidecar(
        counts, details, args, old_root, new_root, old_python, new_python, started_wall
    )
    sidecar_path = out_dir / "swap-green-counts.md"
    sidecar_path.write_text(sidecar)
    print(f"GREEN wrote {counts_path} and {sidecar_path}")
    return {"counts": counts, "details": details, "path": str(counts_path)}


def render_green_sidecar(
    counts, details, args, old_root, new_root, old_python, new_python, started_wall
) -> str:
    by = {(d["pair"], d["side"]): d for d in details}
    lines = [
        "# SWAP green counts (tests_green evidence)",
        "",
        f"- generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"- old root: {old_root} (frozen ref {args.old_ref}, git-archive snapshot; "
        "exported by compare_engines.export_old_snapshot if missing)",
        f"- new root: {new_root}",
        f"- old python: {old_python}",
        f"- new python: {new_python}",
        f"- PYTHONPATH old: {old_root}/src:{args.core_src}:{args.kernels_src}",
        f"- PYTHONPATH new: {new_root}/src:{args.core_src}:{args.kernels_src}",
        "- threads: OMP/MKL/OPENBLAS/NUMEXPR=2, CUDA_VISIBLE_DEVICES= (CPU only)",
        f"- per-suite timeout: {args.per_suite_timeout}s (process-group kill, count null)",
        f"- total wall cap: {args.total_cap_sec}s; elapsed {time.monotonic() - started_wall:.1f}s",
        "- green = junit passed (tests - failures - errors - skipped). "
        "A suite with failures still reports its passed count; failures are named below.",
        "- a side whose module resolves to nothing is ABSENT (not run, null). "
        "journal(core) old is ABSENT inside the train snapshot by registry design; "
        "its test file exists but the core module is a separate repo, so no old count "
        "is claimed for it.",
        "",
        "| pair | test file | old passed | new passed | old status | new status |",
        "|---|---|---|---|---|---|",
    ]
    for name, pair_counts in counts.items():
        old, new = by.get((name, "old"), {}), by.get((name, "new"), {})
        test_rel = old.get("test") or new.get("test") or "?"
        lines.append(
            f"| {name} | {test_rel} | {pair_counts['old']} | {pair_counts['new']} "
            f"| {old.get('status')} | {new.get('status')} |"
        )
    lines += ["", "## Per-suite junit totals and failure names", ""]
    for d in details:
        lines.append(
            f"### {d['pair']} [{d['side']}] status={d['status']} "
            f"passed={d['count']} tests={d['tests']} failures={d['failures']} "
            f"errors={d['errors']} skipped={d['skipped']} seconds={d['seconds']}"
        )
        if d.get("note"):
            lines.append(f"- note: {d['note']}")
        if d.get("matched_module"):
            lines.append(f"- matched module: {d['matched_module']}")
        if d.get("log"):
            lines.append(f"- log: {d['log']}")
        if d["failure_names"]:
            lines += ["- failures/errors:"] + [f"  - `{n}`" for n in d["failure_names"]]
        else:
            lines.append("- failures/errors: none")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--ckpt-save":
        return ckpt_child_save(Path(argv[1]))
    if argv and argv[0] == "--ckpt-load":
        return ckpt_child_load(Path(argv[1]))
    started_wall = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["ckpt", "green", "all"], default="all")
    ap.add_argument("--new-root", type=Path, default=SIBLING / "wt-v3")
    ap.add_argument(
        "--old-root",
        type=Path,
        default=Path("/tmp/compare-old-f9c22f5"),
        help="default snapshot path; export_old_snapshot reuses it if src/ present",
    )
    ap.add_argument("--old-ref", default="f9c22f5")
    ap.add_argument("--old-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--core-src", type=Path, default=SIBLING / "core" / "src")
    ap.add_argument("--kernels-src", type=Path, default=SIBLING / "dormouse-kernels" / "src")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "compare")
    ap.add_argument("--ckpt-timeout", type=float, default=300)
    ap.add_argument("--per-suite-timeout", type=float, default=300)
    ap.add_argument(
        "--total-cap-sec",
        type=float,
        default=2100,
        help="total wall cap for the green part in seconds (35 min)",
    )
    args = ap.parse_args(argv)
    compare = load_compare_engines()
    # export_old_snapshot derives /tmp/compare-old-<ref> itself; honor --old-root
    # only when it is that default path or already populated.
    if args.old_root != Path("/tmp/compare-old-f9c22f5") and (args.old_root / "src").is_dir():
        compare.export_old_snapshot = lambda repo, ref: args.old_root
    if args.part in ("ckpt", "all"):
        part_ckpt(args, compare)
    if args.part in ("green", "all"):
        part_green(args, compare, started_wall)
    print(f"WALL seconds={time.monotonic() - started_wall:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
