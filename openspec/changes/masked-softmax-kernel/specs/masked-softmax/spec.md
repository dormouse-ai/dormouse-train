# Spec Delta

## Purpose

Row-wise softmax over a boolean mask, with exactly-zero masked entries, a max shift for stability and an explicit refusal for an all-masked row.

## ADDED Requirements

### Requirement: Masked softmax value

The implementation SHALL compute `m = max` over the unmasked entries, `p_i = exp(x_i - m) / sum_j exp(x_j - m)` for unmasked `i`, and `p_i = 0` exactly for masked `i`. The reference SHALL accumulate in float64; the kernel SHALL accumulate in float32.

REQUIREMENTS: dtype=fp32; TOLERANCE: atol=1e-6 rtol=1e-5

#### Scenario: Kernel matches the oracle

- **WHEN** the kernel runs on a finite float32 row with at least one unmasked entry
- **THEN** every unmasked probability is within `atol=1e-6` and `rtol=1e-5` of the float64 reference and every masked probability is exactly zero

### Requirement: All-masked row

A row with no unmasked entry SHALL be undefined, not zero. The implementation MUST raise `ValueError` rather than return a zero or NaN vector.

#### Scenario: All-masked row is refused

- **WHEN** every mask entry of a row is false
- **THEN** the call raises `ValueError` and no probability vector is returned

#### Scenario: The denominator is zero

- **WHEN** the mask is all false
- **THEN** the masked exponential sum is `0` and no normalisation by zero is attempted

### Requirement: Row normalisation

For a row with at least one unmasked entry, the unmasked probabilities SHALL sum to `1` within the comparison tolerance.

#### Scenario: Probabilities sum to one

- **WHEN** the row has at least one unmasked entry and the inputs are finite
- **THEN** the sum of the returned probabilities is within `1e-6` of `1`

### Requirement: Max shift

The implementation SHALL subtract the maximum unmasked value before exponentiation, so a large input cannot overflow the exponential.

#### Scenario: Large logits stay finite

- **WHEN** an unmasked entry is `1000`
- **THEN** the output contains no infinity

### Requirement: Historical bug classes

The spec SHALL state the three historical bug classes. Zero scale: not applicable, the normaliser is a sum of exponentials. All-masked row: applies, the row is undefined and refused rather than returned as zero. Tie rounding: not applicable, softmax does not round.

#### Scenario: The three bug classes are accounted for

- **WHEN** the spec is read against the historical defect list
- **THEN** the all-masked row has an explicit refusal and the other two classes are named as not applicable
