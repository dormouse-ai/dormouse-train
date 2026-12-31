# Design

Source of truth: `research/CLIP-REDESIGN.md` (equations, journal
trajectories, gates G0-G5, rejected alternatives). This file is the
change-local summary; it does not duplicate the research document.

## Mechanism (single path)

Per parameter tensor, with `ceiling = multiple * ref` (multiple default
4.0) and `factor = min(1, ceiling / max(peak, 1e-30))`:

```
alpha_t = 0.10        if factor_t < 1 and min(peak_t, ceiling_t) > ref_{t-1}
          1 - decay   otherwise        (0.01 at the default decay 0.99)
ref_t   = ref_{t-1} + alpha_t * (min(peak_t, ceiling_t) - ref_{t-1})
```

The upward guard is load-bearing only when `multiple < 1` (a clipped
target can then sit below the reference); at `multiple >= 1` a clipped
step always has `target = ceiling >= ref`, so the plain design rule and
the guarded rule coincide. Bounds at the default multiple: growth
`ref_t <= 1.30 * ref_{t-1}`, decay `ref_t >= 0.99 * ref_{t-1}`, and
`ref_t` never exceeds the largest peak seen (convex combination).
Release times under sustained overload: J=10 -> 4 steps, J=100 -> 13,
J=1000 -> 22 (was 31 / 109 / 187 at 1.03x per step).

## Reporting (boundary only, zero per-step sync)

Transient per-row accumulators beside the existing `scaled` counter:
`clip_count` (int16, incremented when `factor < 1`) and `clip_min_bits`
(int32, integer min over the factor bit pattern). Both paths update them
(loop at the `scaled` increment; `factor_kernel` beside its atomic).
`PerParamClip.capture()` includes both plus the window-step counter, so
graph capture undo stays exact. `snapshot_window()` copies and zeroes
them; the trainer calls it only at the eval journal site, where it
already syncs `int(clip.scaled)`. No per-step host reads are added.
Groups are classified host-side by dot segment of the parameter name:
`embed` -> embedding, `attn`/`attention` -> attn, `mlp`/`ffn` -> mlp,
`norm` segment (or a trailing `beta...scale`) -> norm_scale, else other;
attn outranks norm_scale, so `blocks.0.attn.beta.scale` counts as attn.

## Resume compatibility

Zero new persistent state. `state()` still writes exactly
`multiple/decay/average/scaled/calls`; `load_state` reads exactly those
and resets the transient window accumulators. Old checkpoints load with
references intact; the new rate applies from the resume step.
