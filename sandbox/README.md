# Sandbox

Sandbox code is experimental: mechanisms the engine no longer ships live here, and the
engine never imports them. Each module is kept, not deleted, so an arm can be measured
again without resurrecting it from git history.

Kept mechanisms: MoD routing, MoR recursion, the tape, the lag-one scratchpad, the vision
interface, slot memory, the cost-gated FFN, addressed/memory FFNs and the hybrid gate,
token merging, byte patching with its local encoder/decoder, the coded-facts tables, the
key store with its two-level pyramid index, Parallax attention, multi-token prediction,
per-pass signals, the loop arms beyond the
plain pass loop (pass attention, dual streams, self-distillation, cascade, stagger,
halting, spectral bound, and the frozen full pre-variant loop), and the abstention eval.

Config fields these mechanisms owned were removed from the engine schema. A config that
still sets one is refused by name from `config_validate.MOVED_TO_SANDBOX`:
`<mechanism> was moved to sandbox; the engine no longer ships it`. Archive configs are
expected to refuse this way; shipped configs under `configs/` no longer set them.

Layout: `sandbox/dormouse_sandbox/` holds the modules, `sandbox/tests/` their tests. Run
them separately with `PYTHONPATH=sandbox pytest sandbox/tests`, so the engine suite
neither collects nor depends on them. Sandbox modules may import the engine
(`dormouse_train`) for shared primitives such as `Block`, `RMSNorm`, quantisation and
`Counters`; the dependency never runs the other way.
