"""Attribute no-recompute memory savings to each per-block checkpoint site.

For each combo of AttnRes checkpoint boundaries (read_segment / attn_write /
mlp_write) bypassed via `recompute_probe.py --child --grad-checkpoint
--skip-checkpoint`, run one step at `--seq-len` and report peak allocated.
GPU-only; run under `flock /tmp/opencode/gpu_opt.lock`.

  .venv/bin/python research/speed/selective_probe.py --seq-len 2048
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHILD = HERE / "recompute_probe.py"
RESULT_MARK = "RECOMPUTE_PROBE_RESULT "
DEFAULT_COMBOS = [
    "",
    "read_segment",
    "attn_write",
    "mlp_write",
    "read_segment,attn_write",
    "read_segment,mlp_write",
    "attn_write,mlp_write",
    "read_segment,attn_write,mlp_write",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--combos", default="")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    combos = args.combos.split(";") if args.combos else DEFAULT_COMBOS
    out = args.out or (HERE / f"selective_probe_{args.seq_len}.json")

    runs = []
    for skip in combos:
        cmd = [
            sys.executable,
            str(CHILD),
            "--child",
            "--config",
            str(args.config),
            "--seq-len",
            str(args.seq_len),
            "--steps",
            "1",
            "--warmup",
            "1",
            "--grad-checkpoint",
            "--skip-checkpoint",
            skip,
        ]
        label = skip or "baseline(all-ckpt)"
        print(f"[combo] {label}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        report = None
        for line in proc.stdout.splitlines():
            if line.startswith(RESULT_MARK):
                report = json.loads(line[len(RESULT_MARK) :])
        if report is None:
            report = {
                "skip_checkpoint": skip.split(",") if skip else [],
                "status": "child_error",
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr[-1500:],
            }
        report["label"] = label
        runs.append(report)
        if report.get("status") == "ok":
            mem = report["memory"]
            steady = mem["steady_peak"]
            phases = report.get("timing_ms", {}).get("phases_median_ms", {})
            print(
                f"  ok peak_alloc={steady['peak_allocated_gib']} GiB "
                f"peak_res={steady['peak_reserved_gib']} GiB "
                f"fwd={phases.get('forward')} bwd={phases.get('backward')} ms",
                flush=True,
            )
        else:
            mem = report.get("memory", {})
            print(f"  {report.get('status')} stage={report.get('stage')} at_oom={mem.get('at_oom')}", flush=True)

    out.write_text(json.dumps({"seq_len": args.seq_len, "runs": runs}, indent=2) + "\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
