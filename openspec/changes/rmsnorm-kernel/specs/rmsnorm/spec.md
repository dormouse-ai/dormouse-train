# Spec Delta

## Purpose

Root-mean-square normalisation over the last axis, with a dtype, an epsilon floor and a comparison tolerance that the reference and the kernel must share.

## ADDED Requirements

### Requirement: RMSNorm value

The implementation SHALL return `y = x / sqrt(mean(x^2) + eps) * w`, with the mean over the last axis and `eps = 1e-6` by default. The reference SHALL accumulate in float64; the kernel SHALL accumulate in float32.

REQUIREMENTS: dtype=fp32; TOLERANCE: atol=1e-5 rtol=1e-5

#### Scenario: Kernel matches the oracle

- **WHEN** the kernel runs on a finite float32 tensor and gain
- **THEN** every element is within `atol=1e-5` and `rtol=1e-5` of the float64 reference

### Requirement: Zero row

An all-zero input row SHALL produce an all-zero output row, because the numerator is zero even though the denominator is `sqrt(eps)`.

#### Scenario: All-zero row stays zero

- **WHEN** every element of a row is zero
- **THEN** every element of the output row is exactly zero and no element is NaN

### Requirement: Positive epsilon

`eps` SHALL be strictly positive. A call with `eps <= 0` MUST raise `ValueError` instead of returning a value.

#### Scenario: Zero epsilon is refused

- **WHEN** `eps = 0` is passed to the reference or the kernel
- **THEN** the call raises `ValueError`

### Requirement: Output dtype

The kernel SHALL return float32 when its input is float32. The reference SHALL return float64.

#### Scenario: float32 in, float32 out

- **WHEN** the kernel input and gain are float32
- **THEN** the output dtype is float32

### Requirement: Historical bug classes

The spec SHALL state the three historical bug classes. Zero scale: not applicable, because RMSNorm divides by `sqrt(mean(x^2) + eps)` and the zero *row* is covered above. All-masked row: not applicable, RMSNorm has no mask. Tie rounding: not applicable, RMSNorm does not round.

#### Scenario: The three bug classes are accounted for

- **WHEN** the spec is read against the historical defect list
- **THEN** zero scale, all-masked row and tie rounding each have an explicit rule or an explicit not-applicable note
