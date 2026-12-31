#!/usr/bin/env python3
"""H2 Probe B from research/RESEARCH50-fp4dx-graph.md: checkpoint-context repro.

H1 (tools/fp4dx_h1_probe.py) showed the 117-GEMM cuBLASLt sequence is clean
without checkpointing, so the crash needs the checkpoint-recompute context.
This probe captures the real GraphStep body (grad checkpoint ON, fp4 dx-only)
and perturbs the allocation pool in the ways H2 names:

  mini12      (a) smaller model (same block widths, vocab 1024, 12 layers,
                  seq 3584) captured with GraphStep          -> repro?
  prod8192    (a) production config fp4dx8192 (191M, 12 layers, packed
                  8192-token window, bf16 shadow, AdamW8Bit body-only
                  graph, param clip)                        -> repro?
  prod_pool   (b) production + explicit graph pool handle instead of the
                  implicit per-capture pool (torch.cuda.graph(pool=handle))
  prod_preout (c) production + dx GEMM outputs preallocated (persistent
                  `out=` buffers keyed by shape, supplied only inside
                  _LowBitLinear.backward)
  prod_rev    (d) production + block traversal reversed after construction:
                  the recompute/dx/dw interleave order is inverted

Each arm is a fresh subprocess: a segfault in cuGraphLaunch must not take the
other arms with it. The parent records rc (-11 = SIGSEGV), wall time, the
worker's ARM_RESULT line and the first stderr lines.

No src edits: the dx refusal is monkeypatched to a no-op in the probe process
(the probe deliberately captures the refused cell), and the production config
is loaded from a temporary copy with cuda_graph=false (to pass the load-time
refusal) whose flag is then set back to true on the frozen dataclass.

Usage:
  .venv/bin/python tools/fp4dx_h2_probe.py [--gpu 0] [--timeout 900]
  .venv/bin/python tools/fp4dx_h2_probe.py --worker --arm prod8192   # one arm
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

#: (name, patch) -- patch is applied in the worker before capture.
ARMS: list[dict] = [
    {"name": "mini12", "patch": "none"},
    {"name": "prod8192", "patch": "none"},
    {"name": "prod4096", "patch": "none", "seq": 4096},
    {"name": "prod_ckptoff", "patch": "none", "ckptoff": True},
    {"name": "prod_dxoff", "patch": "none", "bwd": "off"},
    {"name": "prod_pool", "patch": "pool"},
    {"name": "prod_preout", "patch": "preout"},
    {"name": "prod_rev", "patch": "rev"},
]

PROD_TOML = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs",
    "speed100k",
    "fp4dx8192.toml",
)


def mini_config() -> object:
    from dormouse_train.config import ModelConfig

    return ModelConfig(
        layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=3072,
        vocab=1024,
        seq_len=3584,
        weight_qat="ternary_native",
        lowbit_mode="nvfp4",
        lowbit_backward="dx",
        attn_pattern=("kda", "kda", "gqa"),
        c_lat=64,
        kda_chunk=64,
        moe_experts=1,
        moe_topk=1,
        moe_shared=1,
        moe_dispatch="capacity",
    )


def prod_config() -> object:
    """The production config, loaded with the dx+cuda_graph refusal switched off."""
    from dormouse_train.config_load import load_config

    with open(PROD_TOML) as f:
        text = f.read()
    tmp = os.path.join("/tmp/opencode", "fp4dx8192_h2_nograph.toml")
    os.makedirs("/tmp/opencode", exist_ok=True)
    with open(tmp, "w") as f:
        f.write(text.replace("cuda_graph = true", "cuda_graph = false"))
    cfg = load_config(tmp)
    object.__setattr__(cfg.train, "cuda_graph", True)
    return cfg


def _patch_pool() -> None:
    """(b) hand torch.cuda.graph an explicit pool handle (documented pool path)."""
    import torch

    orig = torch.cuda.graph
    handle = torch.cuda.graph_pool_handle()

    def graph(g, **kw):  # type: ignore[no-untyped-def]
        kw.setdefault("pool", handle)
        return orig(g, **kw)

    torch.cuda.graph = graph  # type: ignore[assignment]


def _patch_preout() -> None:
    """(c) persistent dx GEMM output buffers, supplied only in the dx backward.

    The dx GEMM is identified exactly: it runs inside the module's own
    `_LowBitLinear.backward`, so the wrapper keys persistent `out=` buffers by
    (module identity, slot, M). Recompute-forward GEMMs (which also run during
    backward) are not inside that call and get no `out=`.
    """
    import torch

    from dormouse_train.model import lowbit_mm

    orig_mm = torch._scaled_mm
    bufs: dict[tuple[int, str, int, int], torch.Tensor] = {}
    dx: list[tuple[tuple[int, str, int, int], tuple[int, int]] | None] = [None]

    def mm(*args, **kw):  # type: ignore[no-untyped-def]
        live = dx[0]
        if live is not None and kw.get("out_dtype") == torch.bfloat16 and "out" not in kw:
            key, shape = live
            buf = bufs.get(key)
            if buf is None:
                buf = torch.empty(shape, device=args[0].device, dtype=torch.bfloat16)
                bufs[key] = buf
            kw["out"] = buf
        return orig_mm(*args, **kw)

    torch._scaled_mm = mm  # type: ignore[assignment]

    orig_bwd = lowbit_mm._LowBitLinear.backward
    orig_fwd = lowbit_mm._LowBitLinear.forward

    def fwd(ctx, *args, **kw):  # type: ignore[no-untyped-def]
        out = orig_fwd(ctx, *args, **kw)
        x = args[0]
        module = args[10] if len(args) > 10 else kw.get("module")
        slot = args[11] if len(args) > 11 else kw.get("slot", "w")
        ctx._h2_key = (id(module) if module is not None else id(ctx.dx_scale), slot)
        ctx._h2_width = int(x.shape[-1])
        return out

    lowbit_mm._LowBitLinear.forward = staticmethod(fwd)

    def bwd(ctx, grad):  # type: ignore[no-untyped-def]
        #: Exact dx output geometry from the forward's own inputs: rows are the
        #: (padded) token count, columns the input width. Recorded in forward to
        #: avoid touching ctx.saved_tensors (checkpoint refuses a second unpack).
        m = grad.shape[0]
        padded = m if m % 64 == 0 else m + 64 - m % 64
        key = (*ctx._h2_key, padded, ctx._h2_width)
        dx[0] = (key, (padded, ctx._h2_width))
        try:
            return orig_bwd(ctx, grad)
        finally:
            dx[0] = None

    lowbit_mm._LowBitLinear.backward = staticmethod(bwd)


def _patch_rev(model) -> None:  # type: ignore[no-untyped-def]
    """(d) invert block traversal order: recompute/dx/dw interleave sequence flips."""
    import torch

    model.blocks = torch.nn.ModuleList(list(model.blocks)[::-1])


def _prod_pieces(dev, *, ckptoff: bool = False, bwd: str | None = None):  # type: ignore[no-untyped-def]
    """Model, optimizer and clip exactly as Trainer.build makes them."""
    import torch

    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.quant import set_code_cache
    from dormouse_train.optim.muon import build_optimizer
    from dormouse_train.train.gradclip import PerParamClip

    cfg = prod_config()
    if bwd is not None:
        object.__setattr__(cfg.model, "lowbit_backward", bwd)
    lowbit_mm.set_mode(cfg.model.lowbit_mode)
    lowbit_mm.set_backward(cfg.model.lowbit_backward)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(cfg.train.seed)
    model = DormouseModel(cfg.model, grad_checkpoint=cfg.train.grad_checkpoint and not ckptoff).to(
        dev
    )
    if cfg.train.shadow_dtype == "bf16":
        model = model.to(torch.bfloat16)
    model.prepare_keystore(cfg.train.batch * cfg.train.pack_docs, cfg.model.seq_len)
    set_code_cache(False)
    total = cfg.train.tokens // (cfg.train.batch * cfg.model.seq_len * cfg.train.pack_docs)
    optimizer = build_optimizer(model, cfg, total)
    named = list(model.named_parameters())
    clip = (
        PerParamClip(
            [p for _, p in named],
            multiple=cfg.train.param_clip,
            decay=cfg.train.param_clip_decay,
            names=[n for n, _ in named],
        )
        if cfg.train.param_clip > 0.0
        else None
    )
    return cfg, model, optimizer, clip


def worker(a: argparse.Namespace) -> int:
    import torch

    from dormouse_train.train import graph as G

    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    result: dict = {
        "arm": a.arm,
        "device": torch.cuda.get_device_name(dev),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

    def emit(code: int) -> int:
        print("ARM_RESULT " + json.dumps(result), flush=True)
        return code

    try:
        if a.arm.startswith("prod"):
            overrides = next(arm for arm in ARMS if arm["name"] == a.arm)
            cfg, model, optimizer, clip = _prod_pieces(
                dev, ckptoff=overrides.get("ckptoff", False), bwd=overrides.get("bwd")
            )
            seq = overrides.get("seq", cfg.model.seq_len * cfg.train.pack_docs)
            batch = cfg.train.batch
            clip_value = cfg.train.grad_clip
            lr = cfg.train.lr
            body_only = cfg.train.optimizer == "adamw8bit"
            vocab = cfg.model.vocab
        else:
            from dormouse_train.model.model import DormouseModel

            cfg = mini_config()
            model = DormouseModel(cfg, grad_checkpoint=True).to(dev)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=torch.tensor(1e-3, device=dev),
                betas=(0.9, 0.95),
                weight_decay=0.1,
                capturable=True,
            )
            clip = None
            seq, batch, clip_value, lr, body_only = a.seq, 1, 1.0, 1e-3, False
            vocab = cfg.vocab
        result["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        result.update(seq=seq, batch=batch, body_only=body_only)
        if a.patch == "pool":
            _patch_pool()
        elif a.patch == "preout":
            _patch_preout()
        elif a.patch == "rev":
            _patch_rev(model)
        #: The dx refusal is the shipped mitigation (K10); this probe deliberately
        #: captures the refused cell, so the refusal is bypassed here, not edited.
        G._refuse = lambda _model: None
        gs = G.GraphStep(
            model,
            optimizer,
            batch=batch,
            seq_len=seq,
            clip=clip_value,
            device=dev,
            param_clip=clip,
            body_only=body_only,
        )
        result["captured"] = True
        x = torch.randint(0, vocab, (batch, seq), device=dev)
        y = torch.randint(0, vocab, (batch, seq), device=dev)
        for _ in range(2):
            gs.step(x, y, lr=lr)
        torch.cuda.synchronize()
        loss, norm, _ = gs.boundary_values()
        result.update(replays=2, loss=loss, grad_norm=norm)
        return emit(0)
    except Exception as e:
        import traceback

        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        return emit(3)


def gpu_compute_used_mib(index: int) -> int:
    """Compute-app memory on one GPU, or -1 when the query fails."""
    try:
        uuids = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        uuid = ""
        for line in uuids.splitlines():
            i, u = (part.strip() for part in line.split(",", 1))
            if int(i) == index:
                uuid = u
                break
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        total = 0
        for line in apps.splitlines():
            u, mib = (part.strip() for part in line.split(",", 1))
            if u == uuid:
                total += int(mib)
        return total
    except Exception:
        return -1


def wait_for_gpu(index: int, limit_mib: int = 2048, poll_s: int = 15, budget_s: int = 600) -> int:
    """Poll (never kill) until others' compute load is under the limit; -1 on timeout."""
    deadline = time.time() + budget_s
    used = gpu_compute_used_mib(index)
    while used < 0 or used >= limit_mib:
        if time.time() >= deadline:
            return used
        print(
            f"gpu{index}: {used} MiB compute load, waiting ({poll_s}s poll, never kill)",
            flush=True,
        )
        time.sleep(poll_s)
        used = gpu_compute_used_mib(index)
    return used


def parent(a: argparse.Namespace) -> int:
    used = wait_for_gpu(a.gpu)
    if used < 0 or used >= 2048:
        print(
            f"NOT RUN: gpu{a.gpu} has {used} MiB of others' compute load (>=2048 MiB "
            f"after 600s poll); queued, no process killed",
            flush=True,
        )
        return 2
    print(f"gpu{a.gpu}: {used} MiB others' compute load (< 2048 MiB), pinned", flush=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    #: This box has no flash-linear-attention install; the eager KDA path is the
    #: same checkpointed dx graph, only slower (the probe measures a crash, not speed).
    env["DORMOUSE_KDA_FLA"] = "0"
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    arms = [arm for arm in ARMS if a.arm in ("", arm["name"])]
    rows = []
    for arm in arms:
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            "--arm",
            arm["name"],
            "--patch",
            arm["patch"],
        ]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            rc, out, err = "timeout", "", ""
        wall = time.time() - t0
        info: dict = {}
        for line in out.splitlines():
            if line.startswith("ARM_RESULT "):
                info = json.loads(line[len("ARM_RESULT ") :])
        err_lines = [line for line in err.splitlines() if line.strip()][:5]
        rows.append(
            {"arm": arm["name"], "rc": rc, "wall_s": round(wall, 1), "stderr": err_lines, **info}
        )
        print(
            f"ARM {arm['name']:<10} rc={rc} wall={wall:6.1f}s {info.get('error', '')}",
            flush=True,
        )
        for line in err_lines:
            print(f"    | {line}", flush=True)
        if rc == "timeout":
            break
    crashed = [r for r in rows if r["rc"] != 0]
    print("\nVERDICT INPUTS")
    print(f"  crashing arms: {[r['arm'] for r in crashed]}")
    print("ROWS_JSON " + json.dumps(rows))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--arm", default="")
    ap.add_argument("--seq", type=int, default=3584)
    ap.add_argument("--patch", default="none")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    return worker(a) if a.worker else parent(a)


if __name__ == "__main__":
    raise SystemExit(main())
