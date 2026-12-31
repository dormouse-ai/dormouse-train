# Spec Delta

## Purpose

The linear KDA recurrence: a per-token decay, an outer-product write and a read of the resulting state, with a float32 state and a float32 update.

## ADDED Requirements

### Requirement: Recurrence value

The implementation SHALL compute `S_t = a_t * S_{t-1} + k_t v_t^T` with `S_{-1} = 0`, and `y_t = q_t^T S_t`. The state `S` SHALL be float32 and the update SHALL be evaluated in float32. The reference SHALL accumulate in float64.

REQUIREMENTS: dtype=fp32; TOLERANCE: atol=1e-5 rtol=1e-4

#### Scenario: Kernel matches the oracle

- **WHEN** the kernel runs on a finite sequence of keys, values, queries and decays
- **THEN** every output is within `atol=1e-5` and `rtol=1e-4` of the float64 reference

#### Scenario: The state never leaves float32

- **WHEN** the kernel consumes a bf16 or float16 input
- **THEN** the internal state and the update are float32

### Requirement: Initial state

The recurrence SHALL start from the zero state, so `S_0 = k_0 v_0^T`.

#### Scenario: First token

- **WHEN** `t = 0`
- **THEN** the state equals the outer product `k_0 v_0^T` and the read is `q_0^T S_0`

### Requirement: Zero decay

A decay of `a_t = 0` SHALL discard the previous state and leave `S_t = k_t v_t^T`.

#### Scenario: Decay resets the state

- **WHEN** `a_t = 0`
- **THEN** the state equals `k_t v_t^T` regardless of `S_{t-1}`

### Requirement: Affinity in the state

The update SHALL be affine in the state: `step(S1 + S2) = step(S1) + a * S2`. The homogeneous part SHALL be linear.

#### Scenario: Linearity of the homogeneous part

- **WHEN** the state is a sum of two states
- **THEN** the decayed part of the update is the sum of the decayed parts

### Requirement: Historical bug classes

The spec SHALL state the three historical bug classes. Zero scale: not applicable; the analogous reset is a zero decay, covered by Zero decay. All-masked row: not applicable, the recurrence has no mask. Tie rounding: not applicable, the recurrence does not round.

#### Scenario: The three bug classes are accounted for

- **WHEN** the spec is read against the historical defect list
- **THEN** zero decay has an explicit rule and the other two classes are named as not applicable
