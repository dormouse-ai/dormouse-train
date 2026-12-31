# v3 — numerical specs

The source of truth is OpenSpec, not this file. Each operation is a capability
with a delta spec that carries the equation, the dtype contract, the tolerance
and the acceptance scenarios:

| # | operation | capability spec | change |
|---|---|---|---|
| 1 | RMSNorm | `openspec/changes/rmsnorm-kernel/specs/rmsnorm/spec.md` | `rmsnorm-kernel` |
| 2 | ternary quantisation | `openspec/changes/ternary-quant-kernel/specs/ternary-quant/spec.md` | `ternary-quant-kernel` |
| 3 | masked softmax | `openspec/changes/masked-softmax-kernel/specs/masked-softmax/spec.md` | `masked-softmax-kernel` |
| 4 | KDA recurrence | `openspec/changes/kda-recurrence-kernel/specs/kda-recurrence/spec.md` | `kda-recurrence-kernel` |

`v3/check.sh` runs `openspec validate --all --strict` first. A spec with no
acceptance scenario fails validation and blocks the Lean build, the reference
tests and the comparison. The comparison harness parses the `TOLERANCE:` line
from these files, so a tolerance cannot be loosened in code alone.

Method: spec → reference oracle (float64 numpy) → kernel (float32 numpy) →
compare. Nothing is optimised before the oracle exists.

Status: operations 1 and 2 are implemented end to end. Operations 3 and 4 have
specs and Lean lemmas; their reference, kernel and comparison are the next
changes.
