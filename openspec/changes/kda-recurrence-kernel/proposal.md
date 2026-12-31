# Proposal

## Why

The KDA state dtype is where the two previous paths diverged. v3 states the state arithmetic before a kernel exists, so a bf16 state cannot appear as an optimisation detail.

## What Changes

- Add `v3/reference/kda.py`: a float64 oracle for `S_t = a_t S_{t-1} + k_t v_t^T`, `y_t = q_t^T S_t`.
- Add `v3/kernel/kda.py`: a float32 kernel.
- Add a comparison over random sequences and decay schedules.
- Add a core-Lean lemma that the update is affine in the state, with a linear homogeneous part.

## Capabilities

### New Capabilities

- `kda-recurrence`: the linear KDA state recurrence with a float32 state, a float32 update and an initial zero state.

### Modified Capabilities

## Impact

- New tree only; no existing module is changed.
- CPU only.
