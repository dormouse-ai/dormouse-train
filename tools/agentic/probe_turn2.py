"""Turn-2 probe: after a known tool result, does the model open *and close* a call?

The failure this measures: a model trained on a small corpus echoes the few call shapes it
saw instead of producing a policy, so its second turn stalls at `<tool_call>` without the
`</tool_call>` the harness needs. Nothing here executes a tool: the first assistant turn
is a call the harness would have run, and the tool result is a fixed literal rendered by
`protocol.render_tool_result`, so the prompt is byte-identical before and after a round.

    python tools/agentic/probe_turn2.py --config configs/sft_agent_v2.toml \
        --checkpoint ../train-frozen/runs/cont_v2/ckpt.pt \
        --label probe-base --out runs/sft_agent_v2_round/demo --device cuda

One JSON object per run, on stdout and in `{out}/{label}.probe.json`:

    {"closed_tool_call": true, "parsed_call": {"name": "shell", ...}, "reply": "..."}

`closed_tool_call` is the acceptance criterion: `</tool_call>` present in the reply.
`parsed_call` is stricter: the block also parses into a call the harness could run. The
probe never fails the shell, because the "before" checkpoint is expected to miss.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import AgentSession, _decode, load_model  # noqa: E402
from protocol import (  # noqa: E402
    SYSTEM,
    parse_tool_call,
    render_messages,
    render_tool_result,
    serialize_tool_call,
)
from sft import _encode as encode_chat  # noqa: E402

from dormouse_train.data.sft import render_chat  # noqa: E402
from dormouse_train.model import quant  # noqa: E402

TASKS = ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
#: One executed call and the result it produced, in the exact corpus format. A `shell`
#: call is what the runner agent uses, and `exit 0` is the code evaluation can emit.
PROBE_TOOL = ("shell", {"command": "ls"})
PROBE_BODY = "README.md\ntask.py"


def probe(
    task: dict[str, Any],
    *,
    checkpoint: Path,
    config_path: Path,
    label: str,
    out: Path,
    temperature: float,
    max_new: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    started = time.time()
    model, tokenizer, config = load_model(config_path, checkpoint, device)
    name, arguments = PROBE_TOOL
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task["prompt"]},
        {
            "role": "assistant",
            "content": "Running the command.\n" + serialize_tool_call(name, arguments),
        },
        {"role": "user", "content": render_tool_result(0, PROBE_BODY)},
    ]
    prompt = render_chat([*render_messages(messages), {"role": "assistant", "content": ""}])
    ids = encode_chat(tokenizer, prompt)
    session = AgentSession(model, max_seq=int(config.model.seq_len), batch=1)
    generator = torch.Generator(device=device).manual_seed(seed)
    quant.set_code_cache(False)
    logits = session.prefill(torch.tensor([ids], device=device))
    quant.set_code_cache(True)
    text, saw_end, produced, stopped_by = _decode(
        session,
        logits,
        tokenizer,
        temperature=temperature,
        max_new=max_new,
        generator=generator,
        graph=False,
    )
    call = parse_tool_call(text)
    record = {
        "probe": "turn2",
        "label": label,
        "task": task["id"],
        "family": task["family"],
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "seed": seed,
        "temperature": temperature,
        "prompt_tokens": len(ids),
        "closed_tool_call": "</tool_call>" in text,
        "opened_tool_call": "<tool_call>" in text,
        "parsed_call": None if call is None else {"name": call[0], "arguments": call[1]},
        "stopped_by": stopped_by,
        "saw_end": saw_end,
        "tokens_out": produced,
        "reply": text,
        "seconds": round(time.time() - started, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.probe.json").write_text(json.dumps(record, indent=1))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sft_agent_v2.toml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label", default="probe")
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--split", choices=["train", "heldout", "all"], default="heldout")
    parser.add_argument("--task-id", default="", help="default: the first task of the split")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new", type=int, default=192)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "sft_agent_v2_round" / "demo")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.split != "all":
        tasks = [task for task in tasks if task["split"] == args.split]
    if args.task_id:
        tasks = [task for task in tasks if task["id"] == args.task_id]
    if not tasks:
        raise SystemExit("no task selected for the probe")
    record = probe(
        tasks[0],
        checkpoint=args.checkpoint,
        config_path=args.config,
        label=args.label,
        out=args.out,
        temperature=args.temperature,
        max_new=args.max_new,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
