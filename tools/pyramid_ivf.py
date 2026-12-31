"""IVF (inverted-file) replacement for the max-pooled key pyramid, measured honestly.

The pyramid's coordinate-wise max parent mixes coordinates from different children,
so its dot product is a loose bound on every leaf below it (see
`max_merge_counterexample` below for a 2D case). This tool replaces that bound with
clustering: Lloyd k-means over the keys, probe only the few nearest centroids, and
score the probed leaves exactly. The only approximation is which clusters were probed.

    python tools/pyramid_ivf.py                     # real KDA q/k if present, else synthetic
    python tools/pyramid_ivf.py --mode synthetic    # Gaussian keys, d=64, N=262144
    python tools/pyramid_ivf.py --mode real --probe-mode both

NumPy + stdlib only, CPU only. The real file `runs/pyramid/qk_262144.pt` (fp16 q/k
saved by `runs/pyramid/extract.py` from checkpoint `runs/long256k/niah_sft.pt`,
KDA layer 1) is read with a small stdlib zip/pickle loader for that one artifact
format; no model code is imported or run.

Gate for "index works": recall@1 >= 0.95 at mean scanned fraction <= 0.10.
The full probe sweep is always printed, not a cherry-picked p.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QK = ROOT / "runs" / "pyramid" / "qk_262144.pt"
GATE_RECALL = 0.95
GATE_SCAN = 0.10

_STORAGE_DTYPES = {
    "HalfStorage": "<f2",
    "FloatStorage": "<f4",
    "DoubleStorage": "<f8",
    "LongStorage": "<i8",
    "IntStorage": "<i4",
    "ByteStorage": "|u1",
    "CharStorage": "|i1",
    "BoolStorage": "|b1",
    "BFloat16Storage": "<u2",
}


class _QkUnpickler(pickle.Unpickler):
    """Unpickle the one known qk_262144.pt layout (dict of contiguous fp16 tensors) to numpy.

    Only two globals are honoured: the tensor-rebuild helper and OrderedDict.
    Storage bytes come from the zip members, never from pickle code execution
    beyond those two stubs.
    """

    def __init__(self, data: bytes, storages: dict[str, bytes]) -> None:
        super().__init__(io.BytesIO(data))
        self._storages = storages

    def persistent_load(self, pid: object) -> tuple[str, str, int]:
        # pid = ("storage", <StorageClass>, "<id>", "cpu", numel)
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise ValueError(f"unsupported persistent id: {pid!r}")
        dtype = _STORAGE_DTYPES[pid[1].__name__]  # type: ignore[attr-defined]
        return (str(pid[2]), dtype, int(pid[4]))

    def find_class(self, module: str, name: str) -> object:
        if module == "torch" and name in _STORAGE_DTYPES:
            # Naming stub only: persistent_load keys the dtype off __name__.
            return type(name, (), {})
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return self._rebuild
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict

            return OrderedDict
        raise ValueError(f"refusing pickle global {module}.{name}")

    def _rebuild(
        self,
        storage: tuple[str, str, int],
        offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        *_args: object,
    ) -> np.ndarray:
        sid, dtype, numel = storage
        flat = np.frombuffer(self._storages[sid], dtype=dtype, count=numel)
        if stride == _contiguous_strides(size):
            return flat[offset:].reshape(size).copy()
        # General strided case (not expected for this file): view then copy.
        return np.lib.stride_tricks.as_strided(
            flat[offset:], shape=size, strides=tuple(s * flat.itemsize for s in stride)
        ).copy()


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out, acc = [], 1
    for dim in reversed(shape):
        out.append(acc)
        acc *= dim
    return tuple(reversed(out))


def load_real_qk(path: Path, k_head: int, q_head: int) -> tuple[np.ndarray, np.ndarray]:
    """Load (keys [N,64], queries_at_all_positions [N,64]) for one head pair, as float32."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        pkl_name = next(n for n in names if n.endswith("/data.pkl"))
        prefix = pkl_name[: -len("/data.pkl")]
        storages = {
            n.rsplit("/", 1)[-1]: zf.read(n) for n in names if n.startswith(f"{prefix}/data/")
        }
        raw = _QkUnpickler(zf.read(pkl_name), storages).load()
    keys = np.asarray(raw["k"], dtype=np.float32)[:, k_head]
    queries_all = np.asarray(raw["q"], dtype=np.float32)[:, q_head]
    return keys, queries_all


def make_synthetic(
    n: int, d: int, n_queries: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian keys; half the queries independent, half exact planted copies of a key."""
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal((n, d), dtype=np.float32)
    queries = rng.standard_normal((n_queries, d), dtype=np.float32)
    planted_at = rng.integers(0, n, size=n_queries // 2)
    queries[: len(planted_at)] = keys[planted_at]  # exact matches, as specified
    kind = np.array(["planted"] * len(planted_at) + ["indep"] * (n_queries - len(planted_at)))
    return keys, queries, kind


def assign_clusters(keys: np.ndarray, cent: np.ndarray, chunk: int) -> np.ndarray:
    """Nearest centroid (Euclidean) per key, chunked to bound the [chunk, K] buffer."""
    out = np.empty(keys.shape[0], dtype=np.int64)
    cs = np.einsum("ij,ij->i", cent, cent)
    for i in range(0, keys.shape[0], chunk):
        x = keys[i : i + chunk]
        dist = np.einsum("ij,ij->i", x, x)[:, None] + cs[None, :] - 2.0 * (x @ cent.T)
        out[i : i + chunk] = dist.argmin(axis=1)
    return out


def update_centroids(
    keys: np.ndarray, assign: np.ndarray, cent: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd means via one sorted reduceat (empty clusters keep their old centre)."""
    k = cent.shape[0]
    counts = np.bincount(assign, minlength=k)
    order = np.argsort(assign, kind="stable")
    starts = np.zeros(k, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    nonempty = counts > 0
    sums = np.add.reduceat(keys[order], starts[nonempty], axis=0)
    new = cent.copy()
    new[nonempty] = (sums / counts[nonempty][:, None]).astype(np.float32)
    return new, counts


def build_ivf(
    keys: np.ndarray, k: int, iters: int, seed: int, chunk: int
) -> tuple[np.ndarray, list[np.ndarray], dict[str, float]]:
    """Forgy-init Lloyd k-means, then inverted lists over the non-empty centroids."""
    rng = np.random.default_rng(seed)
    cent = keys[rng.choice(keys.shape[0], size=k, replace=False)].copy()
    t0 = time.perf_counter()
    counts = np.zeros(k, dtype=np.int64)
    for _ in range(iters):
        assign = assign_clusters(keys, cent, chunk)
        cent, counts = update_centroids(keys, assign, cent)
    assign = assign_clusters(keys, cent, chunk)
    counts = np.bincount(assign, minlength=k)
    build_time = time.perf_counter() - t0 + 0.0  # k-means only; lists are O(N) bookkeeping
    nonempty = counts > 0
    lists: list[np.ndarray] = []
    order = np.argsort(assign, kind="stable")
    starts = np.zeros(k, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    for c in np.flatnonzero(nonempty):
        lists.append(order[starts[c] : starts[c] + counts[c]])
    stats = {
        "build_time_s": float(build_time),
        "effective_clusters": float(len(lists)),
        "empty_centroids": float(int((~nonempty).sum())),
        "cluster_min": float(counts[nonempty].min()),
        "cluster_median": float(np.median(counts[nonempty])),
        "cluster_max": float(counts[nonempty].max()),
    }
    return cent[nonempty], lists, stats


def probe_order(queries: np.ndarray, cent: np.ndarray, mode: str) -> np.ndarray:
    """Cluster ranking per query: nearest centroid (euclidean) or highest q.centroid (ip)."""
    scores = queries @ cent.T
    if mode == "ip":
        return np.argsort(-scores, axis=1)
    dist = (
        np.einsum("ij,ij->i", queries, queries)[:, None]
        + np.einsum("ij,ij->i", cent, cent)[None, :]
        - 2.0 * scores
    )
    return np.argsort(dist, axis=1)


def ivf_search(
    keys: np.ndarray,
    queries: np.ndarray,
    lists: list[np.ndarray],
    order: np.ndarray,
    p: int,
) -> tuple[np.ndarray, float]:
    """Exact rescore inside the probed clusters; returns (top1 index, mean scanned fraction)."""
    top1 = np.empty(queries.shape[0], dtype=np.int64)
    scanned = 0
    for i in range(queries.shape[0]):
        cand = np.concatenate([lists[c] for c in order[i, :p]])
        scanned += cand.shape[0]
        top1[i] = cand[np.argmax(keys[cand] @ queries[i])]
    return top1, scanned / (queries.shape[0] * keys.shape[0])


def max_merge_counterexample() -> dict[str, float]:
    """2D: the beam keeps the loose parent and drops the true winner (bound is valid, order is not).

    q=(1,1). Block A keys (5,0),(0,5): pooled (5,5) scores 10, best leaf 5.
    Block B key (4,4): pooled (4,4) scores 8, best leaf 8 = exact winner.
    Keep-1 beam on pooled scores keeps A, loses B. The pooled parent stitches the
    best coordinate of two different children into a key that does not exist.
    """
    q = np.array([1.0, 1.0])
    a = np.array([[5.0, 0.0], [0.0, 5.0]])
    b = np.array([[4.0, 4.0]])
    pooled_a, pooled_b = a.max(axis=0), b.max(axis=0)
    out = {
        "pooled_A_score": float(q @ pooled_a),
        "best_leaf_A_score": float((a @ q).max()),
        "pooled_B_score": float(q @ pooled_b),
        "best_leaf_B_score": float((b @ q).max()),
    }
    assert out["pooled_A_score"] > out["pooled_B_score"] > out["best_leaf_A_score"]
    assert out["pooled_A_score"] >= out["best_leaf_A_score"]  # upper bound holds; ranking does not
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("auto", "real", "synthetic"), default="auto")
    ap.add_argument("--qk-path", type=Path, default=DEFAULT_QK)
    ap.add_argument("--k-head", type=int, default=0)
    ap.add_argument("--q-head", type=int, default=0)
    ap.add_argument("--n", type=int, default=262144, help="synthetic only")
    ap.add_argument("--d", type=int, default=64, help="synthetic only")
    ap.add_argument("--queries", type=int, default=256)
    ap.add_argument("--k", type=int, default=1024, help="k-means centroids")
    ap.add_argument("--iters", type=int, default=10, help="Lloyd iterations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probes", default="1,4,16,64", help="comma-separated probe counts p")
    ap.add_argument("--probe-mode", choices=("euclidean", "ip", "both"), default="euclidean")
    ap.add_argument("--chunk", type=int, default=8192)
    args = ap.parse_args()
    probes = [int(x) for x in args.probes.split(",") if x.strip()]
    modes = ("euclidean", "ip") if args.probe_mode == "both" else (args.probe_mode,)

    kind: np.ndarray | None = None
    if args.mode == "real" or (args.mode == "auto" and args.qk_path.exists()):
        keys, queries_all = load_real_qk(args.qk_path, args.k_head, args.q_head)
        source = (
            f"real KDA q/k from {args.qk_path.relative_to(ROOT)} "
            f"(extracted layer-1 fp16 q/k of runs/long256k/niah_sft.pt); "
            f"keys {keys.shape} head {args.k_head}, q-head {args.q_head}, unit-norm rows"
        )
        pick = np.linspace(0, keys.shape[0] - 1, args.queries).round().astype(int)
        queries = queries_all[pick]
    elif args.mode == "real":
        raise SystemExit(f"--mode real but {args.qk_path} does not exist")
    else:
        keys, queries, kind = make_synthetic(args.n, args.d, args.queries, args.seed)
        source = (
            f"SYNTHETIC Gaussian keys {keys.shape}; queries same distribution, "
            "first half exact planted copies of a key"
        )
    print(f"data: {source}")
    print(f"queries: {queries.shape}  k={args.k} iters={args.iters} seed={args.seed}")

    t0 = time.perf_counter()
    exact_top1 = (queries @ keys.T).argmax(axis=1)
    exact_time = time.perf_counter() - t0
    print(f"exact scan: {exact_time:.3f}s for {queries.shape[0]} queries")

    cent, lists, stats = build_ivf(keys, args.k, args.iters, args.seed, args.chunk)
    print(
        f"kmeans build: {stats['build_time_s']:.1f}s  effective clusters "
        f"{int(stats['effective_clusters'])}/{args.k} (empty {int(stats['empty_centroids'])}), "
        f" sizes min/median/max {int(stats['cluster_min'])}/{int(stats['cluster_median'])}"
        f"/{int(stats['cluster_max'])}"
    )

    rows: list[dict[str, object]] = []
    for mode in modes:
        order = probe_order(queries, cent, mode)
        for p in probes:
            p_eff = min(p, len(lists))
            t0 = time.perf_counter()
            top1, scan = ivf_search(keys, queries, lists, order, p_eff)
            elapsed = time.perf_counter() - t0
            row: dict[str, object] = {
                "probe_mode": mode,
                "p": p_eff,
                "recall@1": float((top1 == exact_top1).mean()),
                "scan_frac": float(scan),
                "time_s": float(elapsed),
                "comparisons_per_query": float(scan * keys.shape[0] + cent.shape[0]),
            }
            if kind is not None:
                for name in ("planted", "indep"):
                    m = kind == name
                    row[f"recall_{name}"] = float((top1[m] == exact_top1[m]).mean())
            rows.append(row)
            extra = (
                f" planted={row['recall_planted']:.3f} indep={row['recall_indep']:.3f}"
                if kind is not None
                else ""
            )
            print(
                f"p={p_eff:<4d} mode={mode:<9s} recall@1={row['recall@1']:.3f} "
                f"scan={100 * scan:5.2f}% time={elapsed:.3f}s{extra}"
            )

    gate_rows = [r for r in rows if r["recall@1"] >= GATE_RECALL and r["scan_frac"] <= GATE_SCAN]
    verdict = "PASS" if gate_rows else "FAIL"
    print(f"exact scan wall: {exact_time:.3f}s")
    print(
        f"gate (recall@1>={GATE_RECALL} at scan<={GATE_SCAN}): {verdict}"
        + (
            f" first at mode={gate_rows[0]['probe_mode']} p={gate_rows[0]['p']}"
            if gate_rows
            else ""
        )
    )
    ce = max_merge_counterexample()
    print(
        "max-merge counterexample (2D): pooled A=10 > pooled B=8 > best leaf A=5, "
        "exact winner B=8; keep-1 beam keeps A and misses the winner"
    )
    summary = {
        "source": source,
        "keys_shape": list(keys.shape),
        "queries_shape": list(queries.shape),
        "k": args.k,
        "iters": args.iters,
        "seed": args.seed,
        "build": stats,
        "exact_time_s": exact_time,
        "rows": rows,
        "gate": verdict,
        "max_merge_counterexample": ce,
    }
    print("JSON " + json.dumps(summary))


if __name__ == "__main__":
    main()
