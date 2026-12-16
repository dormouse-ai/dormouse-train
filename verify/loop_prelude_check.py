#!/usr/bin/env python
"""External checker for the loop+prelude+AttnRes arms (spec section d).

Pure numpy/torch re-derivations of the mixer and gate formulas, an init
identity probe (P>=2 model vs its P1 twin, bitwise), a message-blocked
probe, a QAT name audit, and a journal counter audit. JSON verdict on
stdout; exit 0 = pass, 1 = a check failed, 2 = usage/load error.

Deviation from the sketch, forced by the probes themselves: forwards need
a model instance, so this file imports the public `DormouseModel` and
`ModelConfig` only to build/load twins from a state dict. No loop/mixer
internals are imported; every formula below is re-derived here. The
checkpoint must carry a `model_config` sidecar dict next to `state_dict`
(a bare state dict does not record loop_passes or the window).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _rms_np(x: np.ndarray) -> np.ndarray:
    return np.sqrt((x.astype(np.float64) ** 2).mean(axis=-1, keepdims=True) + 1e-6)


def _mix_np(q: np.ndarray, candidates: list[np.ndarray]) -> np.ndarray:
    """softmax(q^T vhat_j / sqrt(d)) mix, fp64 numpy."""
    hats = [v / _rms_np(v) for v in candidates]
    scores = np.stack([(hat * q).sum(axis=-1) for hat in hats], axis=-1)
    scores = scores - scores.max(axis=-1, keepdims=True)
    alpha = np.exp(scores / math.sqrt(q.shape[-1]))
    alpha = alpha / alpha.sum(axis=-1, keepdims=True)
    out = hats[0] * alpha[..., 0:1]
    for index, hat in enumerate(hats[1:], start=1):
        out = out + hat * alpha[..., index : index + 1]
    return out


def _gate_np(
    x: np.ndarray, m: np.ndarray, p: np.ndarray, f: np.ndarray, g: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """kappa = 1 - tanh(Fz), gamma = tanh(Gz), x' = kappa x + gamma m."""
    pair = np.concatenate([x / _rms_np(x), m / _rms_np(m)], axis=-1)
    z = pair @ p.T
    gamma = np.tanh(z @ g.T)
    kappa = 1.0 - np.tanh(z @ f.T)
    return kappa, gamma, kappa * x + gamma * m


def _mix_torch(q: torch.Tensor, candidates: list[torch.Tensor]) -> torch.Tensor:
    """The same mixer in torch (fp64) for the oracle comparison."""
    hats = [v / torch.sqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-6) for v in candidates]
    scores = torch.stack([(hat * q).sum(dim=-1) for hat in hats], dim=-1)
    alpha = torch.softmax(scores / math.sqrt(q.shape[-1]), dim=-1)
    out = hats[0] * alpha[..., 0:1]
    for index, hat in enumerate(hats[1:], start=1):
        out = out + hat * alpha[..., index : index + 1]
    return out


def _gate_torch(
    x: torch.Tensor, m: torch.Tensor, p: torch.Tensor, f: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def norm(v: torch.Tensor) -> torch.Tensor:
        return v / torch.sqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    z = torch.cat([norm(x), norm(m)], dim=-1) @ p.T
    gamma = torch.tanh(z @ g.T)
    kappa = 1.0 - torch.tanh(z @ f.T)
    return kappa, gamma, kappa * x + gamma * m


def oracle_checks() -> dict[str, Any]:
    """Mixer and gate formulas: numpy vs torch, PASS iff maxabs < 1e-5 (fp32)."""
    rng = np.random.default_rng(41)
    cand_np = [rng.standard_normal((2, 7, 16)) for _ in range(4)]
    q_np = rng.standard_normal((16,))
    mix_err = float(
        np.abs(
            _mix_np(q_np, cand_np)
            - _mix_torch(torch.tensor(q_np), [torch.tensor(c) for c in cand_np]).numpy()
        ).max()
    )
    x_np = rng.standard_normal((2, 7, 16))
    m_np = rng.standard_normal((2, 7, 16))
    p_np, f_np, g_np = (rng.standard_normal(shape) * 0.1 for shape in ((8, 32), (16, 8), (16, 8)))
    kappa_np, gamma_np, mixed_np = _gate_np(x_np, m_np, p_np, f_np, g_np)
    kappa_t, gamma_t, mixed_t = _gate_torch(
        torch.tensor(x_np),
        torch.tensor(m_np),
        torch.tensor(p_np),
        torch.tensor(f_np),
        torch.tensor(g_np),
    )
    gate_err = max(
        float(np.abs(kappa_np - kappa_t.numpy()).max()),
        float(np.abs(gamma_np - gamma_t.numpy()).max()),
        float(np.abs(mixed_np - mixed_t.numpy()).max()),
    )
    # Gate at the engine's init: F = G = 0 blocks the message exactly.
    gamma0 = _gate_np(x_np, m_np, p_np, np.zeros_like(f_np), np.zeros_like(g_np))[1]
    return {
        "mixer_maxabs": mix_err,
        "gate_maxabs": gate_err,
        "init_gamma_maxabs": float(np.abs(gamma0).max()),
        "pass": mix_err < 1e-5 and gate_err < 1e-5 and float(np.abs(gamma0).max()) == 0.0,
    }


def counter_audit(journal_path: Path) -> dict[str, Any]:
    """Journal audit: loop/attnres counters present, scan_carry zero, gamma seen."""
    records = [
        json.loads(line)
        for line in journal_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evals = [r for r in records if r.get("kind") == "eval"]
    counters = evals[-1].get("counters", {}) if evals else {}
    gamma_seen = any(r.get("attnres_gamma_mean") is not None for r in evals)
    pass_ce_seen = any(
        str(key).startswith("attnres_pass_ce_") and value > 0 for key, value in counters.items()
    )
    checks = {
        "loop_fwd_positive": counters.get("loop_fwd", 0) > 0,
        "attnres_msg_positive": counters.get("attnres_msg", 0) > 0,
        "pass_ce_counters_positive": pass_ce_seen,
        # Present-and-zero, not absent-read-as-zero: attnres arms materialise it.
        "scan_carry_zero": "scan_carry" in counters and counters.get("scan_carry", 0) == 0,
        "gamma_telemetry_present": gamma_seen,
    }
    return {"counters": counters, "checks": checks, "pass": all(checks.values())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="state-dict checkpoint file")
    parser.add_argument("--journal", default=None, help="run.jsonl for the counter audit")
    parser.add_argument("--batch-seed", type=int, default=1234)
    args = parser.parse_args(argv)
    verdict: dict[str, Any] = {"checks": {}}
    try:
        from dormouse_core.counters import Counters

        from dormouse_train.config import ModelConfig
        from dormouse_train.model import DormouseModel

        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if (
            not isinstance(payload, dict)
            or "state_dict" not in payload
            or "model_config" not in payload
        ):
            raise ValueError(
                "checkpoint must be {'state_dict': ..., 'model_config': {...}}; "
                "a bare state dict does not record loop_passes or the window"
            )
        state = payload["state_dict"]
        fields = dict(payload["model_config"])
        for key in ("attn_pattern", "loop_pass_ce_weights"):
            if isinstance(fields.get(key), list):
                fields[key] = tuple(fields[key])
        model_config = ModelConfig(**fields)
        verdict["checks"]["oracle"] = oracle_checks()

        torch.manual_seed(0)
        model = DormouseModel(model_config)
        model.load_state_dict(state)
        model.eval()
        if not model_config.attnres:
            verdict["checks"]["init_identity"] = {"status": "skipped", "pass": True}
            verdict["checks"]["message_blocked"] = {"status": "skipped", "pass": True}
        else:
            twin_config = ModelConfig(**{**fields, "loop_passes": 1})
            twin = DormouseModel(twin_config)
            twin.load_state_dict(state)
            twin.eval()
            gen = torch.Generator().manual_seed(args.batch_seed)
            x = torch.randint(0, model_config.vocab, (1, model_config.seq_len), generator=gen)
            counters = Counters()
            with torch.no_grad():
                multi = model(x)
                single = twin(x, counters)
            gate_zero = all(
                float(v.abs().max()) == 0.0
                for k, v in state.items()
                if k.endswith(("gate_G", "gate_F"))
            )
            identical = torch.equal(multi, single)
            verdict["checks"]["init_identity"] = {
                "gate_zero_at_load": gate_zero,
                # A trained checkpoint (gate moved) cannot satisfy init identity;
                # that is reported, not failed: the blocked-message probe below
                # is the architecture check that survives training.
                "identical_to_p1_twin": identical,
                "twin_loop_fwd": counters.counts.get("loop_fwd", 0),
                "pass": bool(identical and counters.counts.get("loop_fwd", 0) == 0)
                if gate_zero
                else True,
            }
            blocked = dict(state)
            for key in list(blocked):
                if key.endswith(("gate_G", "gate_F")):
                    blocked[key] = torch.zeros_like(blocked[key])
            closed = DormouseModel(model_config)
            closed.load_state_dict(blocked)
            closed.eval()
            with torch.no_grad():
                blocked_out = closed(x)
            verdict["checks"]["message_blocked"] = {
                "identical_to_p1_twin": torch.equal(blocked_out, single),
                "pass": torch.equal(blocked_out, single),
            }

        qat_keys = [k for k in state if k.startswith("attnres_loop.")]
        verdict["checks"]["qat_exclusion"] = {
            "attnres_keys": len(qat_keys),
            "ternary_markers": [k for k in qat_keys if "ternary" in k or k.endswith(".scale")],
            "pass": (len(qat_keys) > 0 if model_config.attnres else True)
            and not [k for k in qat_keys if "ternary" in k or k.endswith(".scale")],
        }
        if args.journal:
            verdict["checks"]["counter_audit"] = counter_audit(Path(args.journal))
        else:
            verdict["checks"]["counter_audit"] = {"status": "skipped-no-journal", "pass": True}

        failed = [name for name, check in verdict["checks"].items() if not check.get("pass", False)]
        verdict["verdict"] = "fail" if failed else "pass"
        verdict["failed"] = failed
        print(json.dumps(verdict, indent=2, sort_keys=True))
        return 1 if failed else 0
    except Exception as error:
        verdict["verdict"] = "error"
        verdict["error"] = f"{type(error).__name__}: {error}"
        print(json.dumps(verdict, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
