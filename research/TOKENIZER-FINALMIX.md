# Tokenizer final-mix gate (64k decision)

**Date:** 2026-12-12. CPU only, threads capped at 4
(`OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=4`).
Reproduce: `tools/tokenizer_finalmix_gate.py` (metrics:
`research/tokenizer-finalmix-metrics.json`). No shipped tokenizer overwritten.

**Verdict: ADOPT 64k stands.** Retrained candidate A on this final-mix sample
gives **−11.25% tokens vs shipped 32k** on disjoint heldout (gate ≥10.0%,
`TOKENIZER-64K-DECISION.md` §5). Candidate B (base 65,524 + 12 markers incl.
`<|video|>`/`<|audio|>`/`<|image|>` at 65524-65526) is token-identical
(+6 tokens on 5.46M): marker shrink cost is nil, adopt B's allocation when
native AV lands. No BPB claim.

## Sample (182.5 MB train + 22.3 MB heldout = 204.8 MB ≤ 300 MB)

Proportioned to `BEST-DATA.md` §4 seen-token shares. Streamed via HF
`datasets` 5.2.0 (venv, unauthenticated): FineWeb-Edu (`text`) and
Smol-SmolTalk (`messages` rendered `role: content`), sequential stream —
first docs heldout, following docs train, disjoint by construction.
**StarCoderData is gated unauthenticated (401-class refusal, probed)**:
code top-up falls back to the owned stack-dedup row (a final-mix component
itself); the 200.4M StarCoderData stream slice is NOT represented.
Owned rows from `/mnt/.../data-bytes-final` (`\x00`-separated): train windows
in first 55% of each file, heldout windows in [70%,85%] — disjoint by offset.
Disk: `/mnt` root is the `/home` fs (14G free); the mounted volume
`/mnt/e43497ab-…` is separate (349G free) — stage lived there, HF cache
redirected there, `/home` untouched. Chat/agent: decoded `data-chat` +
`data-agentic-special` bins (small; agent heldout absent).

| source | mode | train MB | heldout MB |
|---|---|---:|---:|
| fineweb-edu | hf-stream | 55.0 | 7.0 |
| smol-smoltalk | hf-stream | 14.0 | 1.8 |
| dclm (owned row) | owned | 20.0 | 2.5 |
| smollm-corpus | owned | 10.0 | 1.3 |
| wikipedia | owned | 12.0 | 1.5 |
| fw2_rus | owned | 8.1 | 0.5 |
| Nemotron-CC-Math-v1 | owned | 18.0 | 2.3 |
| OpenMathReasoning | owned | 8.1 | 1.0 |
| OpenR1-Math-220k | owned | 3.0 | 0.4 |
| stack-dedup (+StarCoder fallback) | owned | 29.4 | 3.9 |
| data-chat (decoded) | owned-bin | 2.0 | 0.06 |
| data-agentic-special (decoded) | owned-bin | 3.2 | 0 |

46,194 special-token strings in train text replaced by `\n\n` (same cleaning
as `train_tokenizer64k.py`, plus AV marker strings).

## Fertility on heldout (22,297,899 B, concatenated)

| tokenizer | tokens | bytes/tok | Δ vs shipped | Δ vs control32 | encode tok/s (batch) |
|---|---:|---:|---:|---:|---:|
| shipped 32k atomic (32,778) | 6,155,388 | 3.6225 | — | — | 821,962 |
| **A retrained (65,527+9)** | **5,463,135** | **4.0815** | **−11.25%** | −4.91% | 743,988 |
| B retrained (65,524+12) | 5,463,141 | 4.0815 | −11.25% | −4.91% | 699,397 |
| control32 same-sample (32,768) | 5,745,271 | 3.8811 | −6.66% | — | — |
| existing 64k hard15 as-is | 5,436,538 | 4.1015 | −11.68% | −5.37% | — |

Decomposition (same as hard15 measurement): pure-vocab effect A vs control32
−4.91%; corpus-match control32 vs shipped −6.66%. BPE trains: A 54.9s, B 50.1s,
control 55.9s at 4 threads. Candidate shas (stage copies deleted after
measurement; retrain reproduces): A `478ef9dd7720…`, B `9303edf687b2…`,
control `0d93a0f338d1…` (full in metrics JSON).

Per-source Δ vs shipped (A): code stack −17.7%, Nemotron-Math −14.3%,
OpenR1 −13.0%, chat −12.2%, wiki −10.3%, smollm −10.0%, OpenMath −9.7%,
SmolTalk −8.9%, DCLM −8.3%, **FineWeb-Edu −7.3%** (largest heldout slice),
fw2_rus −15.3% worse (see below). Overall passes on the mix-weighted number;
the pure web-EN slice alone would not clear 10%.

RU slice (fw2_rus heldout, 500,371 B, 80.5% Cyrillic chars): shipped wins
(73,605 tok, 6.798 b/tok) vs A 84,855 (5.897) — corpus-scale artifact, proven
same-sample: A beats control32 (99,539) by −14.8% on this slice. Production
retrain must carry RU at final-mix scale, as `TOKENIZER-64K-DECISION.md` §2
already states.

## Gate read

- A accuracy vs shipped: −11.25% ≥ 10.0% → **ADOPT stands** (also within 1pt
  of the hard15 −11.01%, in fact slightly stronger).
- B built and equal (+6 tok): marker-variant question closed — no fertility
  reason to defer the AV allocation; marker ids verified: video 65524,
  audio 65525, image 65526, existing 9 unchanged at 65527-65535.
- Caveats: StarCoderData stream absent (gated); agent slice token-sized;
  heldout is 22 MB sample-scale, not full-scale retrain. BPB remains
  unmeasured — twin-run A/B still required per DECISION §4 before any
  quality claim.

Cleanup: stage dir `/mnt/.../tok-finalmix-gate` (raw slices, HF cache,
candidate JSONs, logs) deleted after measurement; only this manifest,
`tokenizer-finalmix-metrics.json`, and `tools/tokenizer_finalmix_gate.py`
remain. Wall 383s (run 2; run 1 killed on an owned-slice sizing bug, fixed).
