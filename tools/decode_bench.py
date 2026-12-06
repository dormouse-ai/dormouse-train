"""Single-sequence decode speed: tokens/s at batch 1 for a chat checkpoint.

The number that decides whether "spend 440x more tokens per answer" is a plan or a
wish. One binary, five modes, same weights and same greedy rule:

    naive       the shipped `generate` loop: the whole 2048-token window per token
    prefill     one forward over the context, timed on its own
    incr        prefill once, then 128 incremental eager steps
    graph       the same step replayed from a captured CUDA graph
    verify      logits of the naive window against the incremental step, per token
    bandwidth   the card's read rate, so the ceiling is measured, not quoted

    PYTHONPATH=src:../core/src:../dormouse-kernels/src \
        ../app/.venv-cuda/bin/python tools/decode_bench.py --mode incr

Bytes per token come from the live parameter set, not from the config: the file size
is what a decode must read, and the three storage arms differ by 16x.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel

#: Wide enough that nothing is L2-resident: the measurement must be HBM.
COPY_MB = 2048


def build(config_path: Path, ckpt: Path, device: str) -> DormouseModel:
    config = load_config(config_path)
    #: The shipped chat config stops the loop on a per-token agreement read, which is a
    #: host sync per pass. Measured decodes run the full pass count on both paths so the
    #: comparison is the same arithmetic, not a different number of blocks.
    shaped = replace(config.model, loop_agree_stop=1.0)
    model = DormouseModel(shaped).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def roles(model: torch.nn.Module) -> dict[str, int]:
    """The bytes each forward arm reads, by role, at the live dtype."""
    md: dict[str, int] = {}
    for name, tensor in model.named_parameters():
        n = tensor.numel() * tensor.element_size()
        if ".scale" in name:
            role = "scale"
        elif name.startswith("embed."):
            role = "embed_head"
        elif name.startswith("blocks.") and name.rsplit(".", 1)[-1] in ("u", "v"):
            role = "factor"
        elif name.startswith("blocks."):
            role = "dense"
        else:
            role = "other"
        md[role] = md.get(role, 0) + n
    return md


def timed(fn, runs: int) -> float:
    """Best wall time of `runs` synchronized calls; best, because the card is shared."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def window_for(history: list[int], seq_len: int) -> torch.Tensor:
    row = history[-seq_len:]
    return torch.tensor([row], device="cuda")


@torch.no_grad()
def naive(
    model: DormouseModel, ids: torch.Tensor, tokens: int, limit: int
) -> tuple[float, list[int]]:
    """The shipped loop: full window, host argmax, full window again.

    `window_for` right-pads the real history to `seq_len`, so the window is always
    `limit` wide and the pad slots sit after the position under test.
    """
    history = ids[0].tolist()
    produced: list[int] = []

    def window() -> torch.Tensor:
        row = history[-limit:]
        return torch.tensor([row + [0] * (limit - len(row))], device=ids.device)

    model(window())
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(tokens):
        logits = model(window())
        nxt = int(logits[0, len(history) - 1].float().argmax())
        produced.append(nxt)
        history.append(nxt)
    torch.cuda.synchronize()
    return time.perf_counter() - start, produced


@torch.no_grad()
def incremental(
    model: DormouseModel, ids: torch.Tensor, tokens: int, limit: int
) -> tuple[float, list[int]]:
    """Prefill once, then one token per step, no host read in the loop."""
    session = DecodeSession(model, batch=ids.shape[0])
    session.prefill(ids)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(tokens):
        session.step()
    torch.cuda.synchronize()
    return time.perf_counter() - start, []


@torch.no_grad()
def graphed(
    model: DormouseModel, ids: torch.Tensor, tokens: int, limit: int
) -> tuple[float, list[int]]:
    """Capture the step before the prompt, prefill, then replay."""
    session = DecodeSession(model, batch=ids.shape[0])
    session.capture()
    session.prefill(ids)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(tokens):
        session.step()
    torch.cuda.synchronize()
    return time.perf_counter() - start, []


@torch.no_grad()
def verify(model: DormouseModel, ids: torch.Tensor, tokens: int) -> None:
    """The decode path must produce the window path's logits, token for token.

    The reference is the whole history, not the shipped loop's sliding window: the
    decode path keeps every position, so the comparison has to as well. The chunked
    KDA form needs a window that tiles 64, so pads go *after* the position under
    test, which causality makes free.
    """
    session = DecodeSession(model)
    history = ids[0].tolist()
    session.prefill(ids)
    worst = 0.0
    agree = 0
    for _ in range(tokens):
        nxt = int(session.token[0, 0])
        row = [*history, nxt]
        pad = (-len(row)) % 64
        window = torch.tensor([row + [0] * pad], device=ids.device)
        want = model(window)[0, len(row) - 1]
        got = session.step()[0, 0]
        worst = max(worst, float((got - want).abs().max()))
        agree += int(int(got.argmax()) == int(want.argmax()))
        history.append(nxt)
    print(f"verify {tokens} tok: max |logit diff| {worst:.2e}  argmax agree {agree}/{tokens}")


def bandwidth(device: str) -> tuple[float, float]:
    """Read-only and copy GB/s: the read rate is what a weight-bound decode lives on."""
    src = torch.empty(COPY_MB * 1024 * 1024 // 4, device=device)
    dst = torch.empty_like(src)
    read = timed(lambda: src.sum(), 5)
    copy = timed(lambda: dst.copy_(src), 5)
    gb = src.numel() * src.element_size() / 1e9
    return gb / read, 2 * gb / copy


@torch.no_grad()
def profile_step(model: DormouseModel, ids: torch.Tensor, graph: bool = False) -> None:
    """One incremental step: kernel count, kernel time, and where it goes."""
    from torch.profiler import ProfilerActivity, profile

    session = DecodeSession(model)
    if graph:
        session.capture()
    session.prefill(ids)
    session.step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        session.step()
        torch.cuda.synchronize()
    events = prof.key_averages()
    kernels = [e for e in events if e.device_time_total > 0]
    total = sum(e.device_time_total for e in kernels) / 1e3
    print(f"kernels {len(kernels)}  device time {total:.2f} ms")
    for event in sorted(kernels, key=lambda e: -e.device_time_total)[:18]:
        print(
            f"  {event.device_time_total / 1e3:7.3f} ms  {event.count:5d}x  "
            f"{event.device_time_total / max(event.count, 1):7.1f} us  {event.key[:58]}"
        )


@torch.no_grad()
def parts(model: DormouseModel, ids: torch.Tensor) -> None:
    """Where a step's milliseconds go: embedding, head, and the blocks between them.

    The head cannot be timed separately from the graph it sits in without changing
    what is measured, so the two edges are timed on their own and the blocks are the
    remainder of the captured step.
    """
    head_in = torch.randn(1, 1, model.config.d_model, device=ids.device)
    head = timed(lambda: model.head(head_in), 20)
    embed = timed(lambda: model.embed(ids[:, :1]), 20)
    session = DecodeSession(model)
    session.capture()
    session.prefill(ids)
    full = timed(lambda: session.step(), 20)
    rest = full - head - embed
    print(
        f"step {1000 * full:.3f} ms: embed {1000 * embed:.3f} ({100 * embed / full:.1f}%)  "
        f"head {1000 * head:.3f} ({100 * head / full:.1f}%)  "
        f"blocks {1000 * rest:.3f} ({100 * rest / full:.1f}%)"
    )


@torch.no_grad()
def scan(model: DormouseModel, tokens: int, context: int, batches: list[int]) -> None:
    """One captured step at several batch sizes: per-sequence against aggregate.

    The step reads the same weights whichever batch it serves, so the per-sequence
    share of that read falls with batch while the launch count does not move. The
    split between the two is what decides whether a serving lever exists.
    """
    sizes = roles(model)
    per_token = sizes["embed_head"] + sizes["scale"] + 8 * (sizes["dense"] + sizes["factor"])
    prompt = context - tokens
    gen = torch.Generator(device="cuda").manual_seed(0)
    for batch in batches:
        ids = torch.randint(0, model.config.vocab, (batch, prompt), device="cuda", generator=gen)
        wall, _ = graphed(model, ids, tokens, context)
        steps = tokens / wall
        print(
            f"batch {batch:3d}: {steps:8.1f} steps/s  per-seq {steps:8.1f} tok/s  "
            f"aggregate {batch * steps:9.1f} tok/s  "
            f"read/seq {per_token / batch / 1e6:7.2f} MB  {1000 * wall / tokens:7.3f} ms/step"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/chat_v3.toml"))
    parser.add_argument("--ckpt", type=Path, default=Path("runs/chat_v3/ckpt.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--mode", default="incr")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--batches", default="1,4,16")
    args = parser.parse_args()

    model = build(args.config, args.ckpt, args.device)
    if args.mode == "bandwidth":
        read, copy = bandwidth(args.device)
        props = torch.cuda.get_device_properties(0)
        print(
            f"{props.name}: read {read:.0f} GB/s  copy(read+write) {copy:.0f} GB/s  "
            f"L2 {props.L2_cache_size / 1e6:.0f} MB  SMs {props.multi_processor_count}"
        )
        return

    count = sum(p.numel() for p in model.parameters())
    sizes = roles(model)
    total = sum(sizes.values())
    per_token = sizes["embed_head"] + sizes["scale"] + 8 * (sizes["dense"] + sizes["factor"])
    print(
        f"params {count / 1e6:.1f}M  live {total / 1e6:.1f} MB  "
        f"role MB { {k: round(v / 1e6, 2) for k, v in sizes.items()} }  "
        f"read/token {per_token / 1e6:.1f} MB"
    )

    gen = torch.Generator(device=args.device).manual_seed(0)
    #: The window the model was built for is `context` wide, so the prompt and the
    #: generated tokens have to share it: a prefill of 2048 cannot be followed by one
    #: more position. The prompt is the rest of the window.
    prompt = args.context - args.tokens
    ids = torch.randint(
        0, model.config.vocab, (args.batch, prompt), device=args.device, generator=gen
    )

    if args.mode == "batch":
        scan(model, args.tokens, args.context, [int(b) for b in args.batches.split(",")])
        return
    if args.mode == "prefill":
        session = DecodeSession(model)
        best = timed(lambda: session.prefill(ids), 3)
        print(f"prefill {args.context}: {1000 * best:.1f} ms  {args.context / best:.0f} tok/s")
        return
    if args.mode == "verify":
        verify(model, ids, args.tokens)
        return
    if args.mode == "profile":
        profile_step(model, ids)
        return
    if args.mode == "profile-graph":
        profile_step(model, ids, graph=True)
        return
    if args.mode == "parts":
        parts(model, ids)
        return

    runner = {"naive": naive, "incr": incremental, "graph": graphed}[args.mode]
    wall, produced = runner(model, ids, args.tokens, args.context)
    rate = args.batch * args.tokens / wall
    print(
        f"{args.mode} {rate:.1f} tok/s  {1000 * wall / args.tokens:.3f} ms/token  "
        f"wall {wall:.2f}s  batch {args.batch}"
    )
    if produced:
        print(f"tail tokens {produced[-4:]}")


if __name__ == "__main__":
    main()
