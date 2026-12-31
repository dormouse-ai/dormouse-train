"""Run rate-distortion variants against the snapshot 650M checkpoint on CPU."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

import rdlib
from rdlib import (
    Runner,
    assign_tiles,
    kmeans,
    q_binary_absmean,
    q_int2_level4,
    q_int2_sym_absmax,
    q_int4_absmax,
    q_ternary_absmean,
    q_ternary_opt,
    sample_tiles,
    tile_norm,
    _tiles,
    _untiles,
)

RESULTS = Path("/tmp/opencode/rd_results.jsonl")
BASE_BPB = 3.213188  # emulated-CUDA 16-batch baseline (journal 3.210864)
DENSE_BPB = 3.249236


def record(r: Runner, row: dict, batches: int = 16) -> dict:
    t0 = time.time()
    loss, b = r.eval_bpb(batches)
    row = dict(row)
    row["loss"] = round(loss, 6)
    row["bpb"] = round(b, 6)
    row["delta_emu"] = round(b - BASE_BPB, 6)
    row["delta_dense"] = round(b - DENSE_BPB, 6)
    row["batches"] = batches
    row["eval_s"] = round(time.time() - t0, 1)
    with RESULTS.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    return row


UNIFORM = {
    "int4_absmax": q_int4_absmax,
    "ternary_opt": q_ternary_opt,
    "ternary_absmean": q_ternary_absmean,
    "int2_absmax": q_int2_sym_absmax,
    "int2_level4": q_int2_level4,
    "binary_absmean": q_binary_absmean,
}


def shadow_uniform(r: Runner, kind: str, group: int, batches: int = 16) -> dict:
    fnq = UNIFORM[kind]

    def fn(name, w):
        return fnq(w, group).to(torch.bfloat16)

    t0 = time.time()
    r.apply_shadow(fn)
    prep = time.time() - t0
    row = {
        "name": f"shadow/uniform/{kind}/g{group}",
        "method": f"shadow uniform {kind} group={group}",
        "bits_nominal": None,
        "prep_s": round(prep, 1),
    }
    return record(r, row, batches)


def effective_uniform(r: Runner, kind: str, group: int, batches: int = 16) -> dict:
    fnq = UNIFORM[kind]

    def fn(name, w):
        return fnq(w, group)

    t0 = time.time()
    r.apply_effective(fn)
    prep = time.time() - t0
    row = {
        "name": f"effective/uniform/{kind}/g{group}",
        "method": f"effective uniform {kind} group={group}",
        "prep_s": round(prep, 1),
    }
    return record(r, row, batches)


def _build_vq(
    weights: dict[str, torch.Tensor],
    tile: str,
    centers: int,
    norm: str,
    per_matrix: int = 1024,
    seed: int = 0,
) -> torch.Tensor:
    data = sample_tiles(weights, tile, per_matrix=per_matrix, seed=seed, norm=norm)
    if data.shape[0] > max(60000, centers * 24):
        g = torch.Generator().manual_seed(seed + 1)
        idx = torch.randperm(data.shape[0], generator=g)[: max(60000, centers * 24)]
        data = data[idx]
    print(f"  kmeans tile={tile} C={centers} data={tuple(data.shape)}", flush=True)
    t0 = time.time()
    c = kmeans(data, centers, iters=10, seed=seed)
    print(f"  kmeans done in {time.time()-t0:.1f}s", flush=True)
    return c


def shadow_vq(r: Runner, tile: str, centers: int, batches: int = 16, norm: str = "rms") -> dict:
    base = {name: mod._base_weight for name, mod in r.ternary.items()}
    t0 = time.time()
    centers_t = _build_vq(base, tile, centers, norm=norm)
    prep_cb = time.time() - t0

    def fn(name, w):
        rr, cc = w.shape
        if tile == "4x4" and (rr % 4 or cc % 4):
            return w
        s = tile_norm(w, norm)[0]
        tt = _tiles(w.float() / s, tile)
        lab = assign_tiles(tt, centers_t, chunk=65536)
        rec = _untiles(centers_t[lab] * s, (rr, cc), tile)
        return rec.to(torch.bfloat16)

    t0 = time.time()
    r.apply_shadow(fn)
    prep = prep_cb + (time.time() - t0)
    row = {
        "name": f"shadow/vq/{tile}/C{centers}/{norm}",
        "method": f"shadow VQ tile={tile} C={centers} norm={norm}",
        "bits_nominal": round(torch.tensor(float(centers)).log2().item() / (8 if tile == "1x8" else 16), 4),
        "prep_s": round(prep, 1),
    }
    return record(r, row, batches)


def effective_vq(
    r: Runner, tile: str, centers: int, batches: int = 16, norm: str = "max"
) -> dict:
    base = {name: r.base_weff[name] for name in r.ternary}
    t0 = time.time()
    centers_t = _build_vq(base, tile, centers, norm=norm)
    prep_cb = time.time() - t0

    if tile == "1x8":
        pows = torch.tensor([3**i for i in range(8)], dtype=torch.int64)
        grid = torch.arange(3**8)
        digits = ((grid[:, None] // pows[None, :]) % 3).float() - 1.0
        lut = assign_tiles(digits, centers_t, chunk=2048)
        def fn(name, w):
            rr, cc = w.shape
            s = tile_norm(w, norm)[0]
            tt = _tiles(w / s, tile)
            ci = ((tt + 1.0).round().to(torch.int64) * pows).sum(dim=1)
            return _untiles(centers_t[lut[ci]] * s, (rr, cc), tile)
    else:
        def fn(name, w):
            rr, cc = w.shape
            if tile == "4x4" and (rr % 4 or cc % 4):
                return w
            s = tile_norm(w, norm)[0]
            tt = _tiles(w / s, tile)
            lab = assign_tiles(tt, centers_t, chunk=65536)
            return _untiles(centers_t[lab] * s, (rr, cc), tile)

    t0 = time.time()
    r.apply_effective(fn)
    prep = prep_cb + (time.time() - t0)
    row = {
        "name": f"effective/vq/{tile}/C{centers}/{norm}",
        "method": f"effective VQ tile={tile} C={centers} norm={norm}",
        "bits_nominal": round(torch.tensor(float(centers)).log2().item() / (8 if tile == "1x8" else 16), 4),
        "prep_s": round(prep, 1),
    }
    return record(r, row, batches)


if __name__ == "__main__":
    stage = sys.argv[1]
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    r = Runner()
    if stage == "baseline":
        record(r, {"name": "baseline/emu", "method": "native effective weights (CUDA-path emulation)"}, batches)
    elif stage == "uniform_shadow":
        for kind, group in [
            ("int4_absmax", 32),
            ("int4_absmax", -1),
            ("int4_absmax", 0),
            ("ternary_absmean", 32),
            ("ternary_absmean", -1),
            ("ternary_opt", 32),
            ("int2_absmax", 32),
            ("int2_level4", 32),
            ("binary_absmean", 32),
        ]:
            shadow_uniform(r, kind, group, batches)
    elif stage == "uniform_effective":
        for kind, group in [
            ("int4_absmax", 32),
            ("ternary_absmean", 32),
            ("ternary_opt", 32),
            ("int2_absmax", 32),
            ("int2_level4", 32),
            ("binary_absmean", 32),
            ("binary_absmean", -1),
            ("binary_absmean", 0),
        ]:
            effective_uniform(r, kind, group, batches)
    elif stage == "vq_effective":
        for tile, C in [
            ("1x8", 16),
            ("1x8", 64),
            ("1x8", 256),
            ("1x8", 1024),
            ("1x8", 4096),
            ("4x4", 16),
            ("4x4", 64),
            ("4x4", 256),
            ("4x4", 1024),
            ("4x4", 4096),
        ]:
            effective_vq(r, tile, C, batches)
    elif stage == "vq_effective_rest":
        for tile, C in [
            ("1x8", 64),
            ("1x8", 256),
            ("1x8", 1024),
            ("1x8", 4096),
            ("4x4", 16),
            ("4x4", 64),
            ("4x4", 256),
            ("4x4", 1024),
            ("4x4", 4096),
        ]:
            effective_vq(r, tile, C, batches)
    elif stage == "vq_effective_rest2":
        for tile, C in [
            ("1x8", 512),
            ("1x8", 1024),
            ("1x8", 2048),
            ("1x8", 4096),
            ("4x4", 16),
            ("4x4", 64),
            ("4x4", 256),
        ]:
            effective_vq(r, tile, C, batches)
    elif stage == "vq_shadow":
        for tile, C in [
            ("1x8", 16),
            ("1x8", 64),
            ("1x8", 256),
            ("1x8", 1024),
            ("4x4", 64),
            ("4x4", 256),
        ]:
            shadow_vq(r, tile, C, batches)
    else:
        raise SystemExit(f"unknown stage {stage}")
