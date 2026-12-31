# Spec Delta

## Purpose

Content-addressable tape read: read weights over all tape cells by cosine
key against cell content, instead of reaching a cell by shifting a head
position. Shift addressing measured reverse 0/200 exact at length 32.

## ADDED Requirements

### Requirement: Default-off gate

`model.tape_cells = 0` SHALL build no tape. With `tape_cells > 0`,
`model.tape_address_mode` SHALL default to `"shift"` (current behaviour)
and `"content"` SHALL be refused when `tape_cells = 0`.

#### Scenario: Shift remains the default

- **WHEN** a config sets `tape_cells = 64` and no address mode
- **THEN** addressing is shift-based and no `tape_content_read` is counted

### Requirement: Counters fire and grow with length

`tape_read` and `tape_write` SHALL be counted in `apply_tape` as today;
`tape_content_read` SHALL be counted once per content-addressed read and
armed in MissingReport when the mode is `"content"`. Per-sequence counts
SHALL be non-decreasing in sequence length in the probe test.

#### Scenario: Content reads counted per sequence

- **WHEN** the probe runs lengths 8, 16 and 32 in content mode
- **THEN** `tape_content_read` per sequence is > 0 at each length and does
  not decrease as length grows

### Requirement: Reverse and copy at length 32

In content mode on the synthetic probe (same seeds as the shift baseline):
reverse32 exact-match SHALL be >= 0.50 and copy32 exact-match SHALL be
>= 0.80. NOT-YET-MEASURED: shift baseline reverse32 is 0/200; the
content-read prototype is running and no verdict file has landed.

#### Scenario: Length-32 gate

- **WHEN** the copy/reverse probe runs at length 32 in content mode
- **THEN** reverse exact >= 0.50 and copy exact >= 0.80
