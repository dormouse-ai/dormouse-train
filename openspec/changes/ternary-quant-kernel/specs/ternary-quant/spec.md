# Spec Delta

## Purpose

Symmetric ternary quantisation of a weight matrix, with an abs-mean scale, half-even tie rounding, a clamp to `{-1, 0, 1}` and an explicit zero-scale rule.

## ADDED Requirements

### Requirement: Quantisation value

The implementation SHALL compute `s = mean(|w|)`, `q = clamp(round_half_even(w / s), -1, 1)` and `w_hat = q * s`. The reference SHALL accumulate in float64; the kernel SHALL accumulate in float32.

REQUIREMENTS: dtype=fp32; TOLERANCE: atol=1e-6 rtol=1e-5

#### Scenario: Kernel matches the oracle

- **WHEN** the kernel quantises a finite float32 weight tensor
- **THEN** every code is exactly equal and every dequantised element is within `atol=1e-6` and `rtol=1e-5` of the float64 reference

### Requirement: Zero scale

When every weight is zero the scale is zero. The implementation SHALL emit code `0` for every element and dequantise to `0`, without dividing by the scale.

#### Scenario: All-zero weight

- **WHEN** the weight tensor is all zeros
- **THEN** the scale is `0`, every code is `0`, every dequantised value is `0`, and no NaN appears

#### Scenario: A zero weight with a nonzero scale

- **WHEN** the weight is `0` and the scale is positive
- **THEN** its code is `0` and its dequantised value is `0`

### Requirement: Tie rounding

Rounding SHALL be round-half-to-even, matching IEEE 754 and `numpy.rint`. The exact ratio `0.5` maps to `0`, `1.5` to `2`, `2.5` to `2`, `-0.5` to `0`, `-1.5` to `-2` and `-2.5` to `-2`.

#### Scenario: Exact ties

- **WHEN** the rounding step receives ratios `[0.5, 1.5, 2.5, -0.5, -1.5, -2.5]`
- **THEN** the nearest-even integers are `[0, 2, 2, 0, -2, -2]`

### Requirement: Clamp

The code SHALL be clamped to `{-1, 0, 1}` after rounding, and clamping SHALL be idempotent.

#### Scenario: Codes outside the alphabet

- **WHEN** the rounded ratios are `[-3, -2, -1, 0, 1, 2, 3]`
- **THEN** the codes are `[-1, -1, -1, 0, 1, 1, 1]`

#### Scenario: Clamp twice

- **WHEN** an integer is clamped twice
- **THEN** the second clamp returns the first result unchanged

### Requirement: Dequantisation

The dequantised value SHALL be `q * s`. A zero scale SHALL dequantise every code to zero.

#### Scenario: Zero scale dequantises to zero

- **WHEN** the scale is zero and the code is any integer in `{-1, 0, 1}`
- **THEN** the dequantised value is zero

### Requirement: Historical bug classes

The spec SHALL state the three historical bug classes. Zero scale: applies, an all-zero weight gives scale `0`, code `0` and value `0`. All-masked row: not applicable, ternary quantisation has no mask. Tie rounding: applies, an exact tie rounds half to even.

#### Scenario: The three bug classes are accounted for

- **WHEN** the spec is read against the historical defect list
- **THEN** zero scale and tie rounding have explicit rules and the all-masked row is named as not applicable
