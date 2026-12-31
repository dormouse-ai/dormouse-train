# IDEAL-WAVE claims audit — M1–M10 (read-only, report only)

Date: 2026-12-13. Sources: `train/research/V3-M*-OPTIMIZER.md`, `M*-DEBUGGER-*.md`,
`M*-FIX.md` (M3/M7/M9 debugger+optimizer canonical copies also in
`/home/sehaxe/dormouse2/research/`; M3 has no `V3-M3-OPTIMIZER.md` in `train/research/`),
PR bodies via `gh pr view --repo dormouse-ai/dormouse-train`.
Code basis: committed `HEAD` of each module worktree (`git show HEAD:<path>` recount),
**not** dirty trees. Dirty post-report edits excluded and noted where seen:
M5 `actstore.py` +103 lines uncommitted, M8 `cli.py` modified, M9 `decode.py` −1 code line.
Counting at dirty trees would change M5/M8/M9 totals; claims below are judged at HEAD or at
the base commit the report itself cites (stated per row).

Method: MINIMAL counter = non-blank, non-`#`-only lines
(`train/research/MINIMAL-ENGINE.md:12-14`); `wc -l` physical where the claim says raw/wc.
Sync recounts use the harness regex from the reports. Test-passed claims are **not rerun**
except three named collect-only probes: P1 `test_config_m8 --collect-only`,
P2 M1 five-file subset `--collect-only`, P3 M4 `test_v3_m4_stack+test_model --collect-only`
(all CPU, CUDA hidden, threads=2). Passed/split claims therefore stay INDIRECT.

## PR visit status (gh, max one retry per PR; TLS handshake timeouts observed)

| PR | result |
|---|---|
| 7 | VISITED — v3 M3: attention/KDA module rewrite |
| 8 | VISITED — v3 M4: model stack module rewrite |
| 9 | **UNVISITED** — TLS timeout on initial attempt and on the one allowed retry |
| 10 | VISITED — v3 M2: data module rewrite |
| 11 | VISITED — v3 M6: optim module rewrite |
| 12 | VISITED on retry — v3 M1: step/graph/eightbit zero-sync module |
| 13 | VISITED on retry — v3 M8: config/cli module rewrite |
| 14 | **UNVISITED** — TLS timeout on initial attempt and on the one allowed retry |
| 15 | **UNVISITED** — TLS timeout on initial attempt and on the one allowed retry |
| 16 | VISITED — v3 M5: quant module rewrite + F1/F2 fixes |

No claim below is sourced to PR9/PR14/PR15 bodies. (PR12's body cross-refs "M7 PR #9";
that is PR12's assertion, not a visited body.)

## Claim table (40 sampled claims, ≥2 per module)

Verdict key: VERIFIED = directly recounted/grepped/arithmetically checked or artifact-backed
at the stated basis. OVERSTATED = correct value differs (value given). UNVERIFIABLE = not
rerun/probed here; evidence is INDIRECT (def/collect counts, debugger rerun, or no artifact).

| # | Module / source claim | Verdict | Evidence |
|---|---|---|---|
| 1 | M1 sync_total 39→27; step 7→1, graph 8→1, eightbit 13→13 (V3-M1-OPTIMIZER, PR12) | VERIFIED | Own grep, harness regex on wt-v3 HEAD: step 1, graph 1, eightbit 13. Artifact `/tmp/opencode/v3m1-compare/out3.md:6,70` (39→27 paired total, tok/s NOT_RUN). Note: 27 is the paired-registry total, not step+graph+eightbit (=15). |
| 2 | M1 code LOC step 178, graph 400, eightbit 583 (PR12, optimizer) | VERIFIED | MINIMAL recount at wt-v3 HEAD 6502ac9: 178 / 400 / 583 (phys 215/459/707). |
| 3 | M1 tests 17 passed, 2 skipped (optimizer, PR12) | UNVERIFIABLE (INDIRECT) | P2 collect-only: 19 collected over module1+step+syncs+eightbit+arms = 17+2skips arithmetically; passed split not rerun. |
| 4 | M1 implementer prose "module1 alone 9 tests" (via M1-DEBUGGER-A) | OVERSTATED | Correct: 10 `def test_` in `test_module1_zero_sync.py` (debugger A line list; own def count 10). Total 17/2 reconciles only with 10. |
| 5 | M2 scope bin+sft code 383 after optimizer edit (V3-M2-OPTIMIZER edit pass) | VERIFIED | HEAD recount: bin 116 + sft 267 = 383 (phys 141+302); tokenizer 35. |
| 6 | M2 package data/ code 1023 (PR10, M2-FIX table) | OVERSTATED (at current HEAD) | Correct at HEAD 5cac29f: **1031 code / 1266 phys** (9 files recounted). 1023 was exact pre-optimizer (9527568); bin +8 postopt not reflected in PR10 text. |
| 7 | M2 escapes "0 additive lines" (M2-FIX itemization) | OVERSTATED | Correct: ≤8 dedicated escape lines exist (sft ×7 listed + bin ×1, per M2-DEBUGGER-A re-debug). Fix doc hedges; literal 0 is false. |
| 8 | M2 tests 44 passed; adjacent 27p/4s (M2-FIX, PR10) | UNVERIFIABLE (INDIRECT) | Files exist; def counts: suite1 13+6+2+21=42 defs (44 collected plausible via parametrize), adjacent 5+2+5+18=30 defs (31 collected plausible). Passes not rerun. |
| 9 | M3 kda code 319 vs budget 320 (margin 1); gqa 215, kda_fla 33 (V3-M3-OPTIMIZER in `research/`, PR7) | VERIFIED | HEAD recount ebc9f94: 319/356phys, 215/242, 33/43 — exact. |
| 10 | M3 sync exactly 1 (`bool(self._alpha_floor_hit)`), all other patterns 0 | VERIFIED | Grep HEAD: bool( =1 in kda.py (now at line 180 post-edit, not :185 as in pre-edit audit text), 0 elsewhere in kda/gqa/kda_fla. |
| 11 | M3 optimizer footnote "MINIMAL counter differs slightly" from crude counter | OVERSTATED | Correct: identical definition (non-blank non-`#`); M3-DEBUGGER-B:4 recount shows crude == MINIMAL reproduce counter. |
| 12 | M3 KDA slot state 147,456 B @H=9,D=64 (`H*K*V*4` fp32); Kimi shape 2,097,152 B | VERIFIED | Arithmetic spot: 9·64·64·4=147,456; 32·128·128·4=2,097,152. ✓ |
| 13 | M4 model code 727 vs MINIMAL budget 480 (+247) at base 2b8b4ec (optimizer baseline, PR8) | VERIFIED (at cited base) | `git show 2b8b4ec:model.py` recount: 727 code / 830 phys. +247 arithmetic ✓. (REPO-STRUCTURE budgets 460, not 480 — debugger-B LOW; miss is +252 at final HEAD, see #14.) |
| 14 | M4 post-optimizer model code 729 / phys 833 "claim exact" (M4-DEBUGGER-B postopt) | OVERSTATED | Correct at final HEAD 7489d51: **732 code / 838 phys** (sentinel property fix commit, +13/−5 vs 2b8b4ec). Over-budget is +252, not +247, at HEAD. |
| 15 | M4 block 228 ≤230 budget; embed 54 =54 (optimizer, PR8) | VERIFIED | HEAD recount: block 228/272phys, embed 54/73phys — exact, unchanged. |
| 16 | M4 sync census model.py float( =11, bool( =5, `.item/.cpu/.tolist/synchronize` =0; block.py all zero | VERIFIED | Own grep HEAD: exactly 11/5/0/0/0/0, `os.environ` 2 in model.py, block.py all zero. |
| 17 | M5 LOC total 2031, per-file table quant354 lowbit124 lowbit_mm526 fp4_bwd343 actstore119 tsct149 packed271 bits145 (M5-FIX F3, PR16) | VERIFIED | HEAD 67f60cc recount per file — every cell exact, total 2031 (phys 2426). Pre-fix 2030 in optimizer audit is the explained −1 (F2 +7, F1 +5, dead-def −11). Dirty actstore (+52 code) excluded. |
| 18 | M5 host-sync hits 0 across 8 files (optimizer §1, FIX) | VERIFIED | Grep HEAD: `.item(/.cpu(/.tolist(/synchronize` = 0 in all 8 files. |
| 19 | M5 `.float()` sites 9; bf16 tokens 3; fp16 tokens 0 (optimizer baseline table) | VERIFIED | Grep HEAD: `.float()` = 9 (actstore 6, lowbit_mm 2, fp4_bwd 1); `\bbfloat16\b` = 3; no standalone fp16 token sites in census. |
| 20 | M5 ex-fp4 1688 vs MINIMAL share 1220 (+468) (M5-FIX, debugger B-re) | VERIFIED | Arithmetic: 2031−343=1688; 1688−1220=+468 ✓. |
| 21 | M5 CPU sweep counts: 77p/3f (M5-FIX) vs 75p/5s re-debug rerun (PR16) | UNVERIFIABLE (INDIRECT) | Both sum to 80 collected; def counts over the 7 named files = 73 (parametrize-plausible). Pass/skip/fail split depends on busy-GPU env; not rerun. The two texts disagree on classification, not total. |
| 22 | M6 cumulative MINIMAL code 744 (adana171+flip165+muon219+gradclip189) (V3-M6-OPTIMIZER edit pass) | VERIFIED | HEAD 90b8173 recount: exactly 171/165/219/189 = 744, phys 838 (claim raw 891→838 ✓). |
| 23 | M6 five-file MINIMAL 674 / raw 765 (PR11, debugger B) | OVERSTATED (at current HEAD) | Correct at HEAD: adana171+flip165+muon219+rowlr90+init18 = **663 code** (phys 758). 674 was exact pre-postopt (eb34394 files); PR11 text predates the postopt −11. |
| 24 | M6 state formula spot: all-AdamW-arm 8·N bytes = 1.10e9 B at N=138M (optimizer) | VERIFIED | Arithmetic: 8·138,000,000 = 1.104e9 ✓ (formula only; production partition explicitly unmeasured in source). |
| 25 | M6 tests 52 passed (PR11, optimizer gates) | UNVERIFIABLE (INDIRECT) | Six named files exist; def sum = 48 (8+11+14+6+5+4), 52 collected plausible via parametrize. Not rerun. |
| 26 | M7 checkpoint `VERSION = 2` at checkpoint.py:54 (M7-DEBUGGER-A/B) | VERIFIED | Grep HEAD def16da: line 54 `VERSION = 2`; used at :187/:403. |
| 27 | M7 code total 1537 = trainer866+checkpoint450+resume221 (V3-M7-OPTIMIZER, debugger B) | VERIFIED | HEAD recount: 866/1048phys, 450/574, 221/289 = 1537 code — exact. |
| 28 | M7 tests 55 passed = 49 base + 6 new (debugger A) | UNVERIFIABLE (INDIRECT) | Strongest indirect case in sample: def counts trainer21+checkpoint30+code_identity4 = **55 exactly**; passes themselves not rerun. |
| 29 | M8 raw LOC 2188 / code 2051, 5 files (V3-M8-OPTIMIZER baseline, PR13) | OVERSTATED (at current HEAD) | Correct at HEAD b88fc36: **2203 raw / 2056 code**. Delta is the preflight byte-identical restore (+15 raw/+5 code vs f932a78); PR13/optimizer texts predate it. |
| 30 | M8 PR13: preflight "NOT byte-identical to dirty main (65ff2002… vs 19eb0844…); manager accepts inlines" | OVERSTATED (superseded, false at HEAD) | At HEAD all three trees hash to `19eb08441dac…` (own sha256: wt/v3-m8-config == wt-v3 == train). M8-FIX restore section records "Manager revoked the accept: parity-first, exact bytes" — PR13 body was not updated. |
| 31 | M8 tests: `test_config_m8` 193 passed (PR13); M8-FIX "193 deselected" | OVERSTATED | P1 collect-only at HEAD: **194 tests collected**, no skip/xfail markers in file. 193 matches neither collected count nor the deselected arithmetic (8+193≠8+194). Passed count itself UNVERIFIABLE (not rerun). |
| 32 | M8 per-file code config305, load162, validate1081, cli176 (optimizer table, PR13) | VERIFIED | HEAD recount: 305/336, 162/201, 1081/1092, 176/196 — exact (preflight is the delta in #29: 332/378 at HEAD vs 327/363 claimed). |
| 33 | M9 total code 616 ≤617 (M9-FIX table, debugger B-re) | VERIFIED | HEAD 72acf1c recount: decode409+serve56+bpb114+sft37 = **616** — exact. (Optimizer's 608 was the pre-fix recount, debugger-verified at that time; superseded by F1/F2 +8 net.) |
| 34 | M9 budget 617 = serve 450 + eval 167 derived, never printed in blueprint | VERIFIED (arithmetic/INDIRECT source) | 450+167=617 ✓; components traced to blueprint lines by M9-DEBUGGER-B. Margin at HEAD is exactly 1 line. |
| 35 | M9 suites 27 passed (f9 test_decode 8 + bpb17 + sft_bpb2) + serve_openai 37 (M9-FIX verification) | UNVERIFIABLE (INDIRECT, with coverage caveat) | `test_decode.py` absent in wt (8 comes from f9c extraction — disclosed in FIX); bpb def14→17 plausible via parametrize; serve def37=37 but that suite loads the `tools/` duplicate, never src `chat_completion` (debugger-A coverage minor). Passes not rerun. |
| 36 | M9 optimizer baseline decode393+serve57+bpb119+sft39=608, "serve 450, total ≤617 ✓" | VERIFIED (historical, superseded) | Recounts by debuggers A/B at audit time agree (393/57/119/39); FIX #33 supersedes the total. Not a current-code claim. |
| 37 | M10 package 899 wc LOC ≤900 (core464+manifest294+__main__108+__init__33) (optimizer edit pass, debugger B-postopt) | VERIFIED | HEAD 5cffe14 `wc`-equivalent recount: 464+294+108+33 = **899 phys** — exact, 1-line margin (code-counter total is 799; claim is explicitly wc). |
| 38 | M10 tests 313 phys; suite 15 passed (optimizer edit pass, M10-FIX evolution 10→14→15) | VERIFIED (phys) / INDIRECT (passed) | HEAD: test_conveyor.py 313 phys ✓; `def test_` = 15 exactly. Passed split not rerun. |
| 39 | M10 dry-run 1.74 s and validate_run 0.007 s (optimizer baseline) | UNVERIFIABLE | No artifact/journal path named (CLI in /tmp); load-labelled (39.75–41.89/20 cores) and plausible for stubs, but not reproducible from the report. Not a GPU/tok/s claim. |
| 40 | Cross-module benchmark labelling: no own measured GPU/tok/s claim in sampled reports or visited PRs | VERIFIED (scan) | Grep of all sampled reports: every own timing is labelled CPU proxy / NOT tok/s / NOT_RUN / DEFERRED (M1 −30% prepare ms, M2 gather ms, M5 tiny-shape µs, M9 2.4× CPU ratio, M4/M6 DEFERRED). Quoted externals are flagged as such: M5 Q8 "483 TFLOP/s reference, SPEED-100K" (doc citation, protocol NOT_RUN), M3/PR7 Kimi 6.3× TPOT / 3.98× RULER (flagged not-kernel-rows). Compare artifact cells are NOT_RUN (out3 + runs/compare). Own CPU timing numbers (#39 class) have no repo artifact path — honest labels, unverifiable magnitudes. |

## Tally

40 sampled claims: **24 VERIFIED · 9 OVERSTATED · 7 UNVERIFIABLE.**

Overstated list (correct value at HEAD unless noted):
#4 M1 module1 tests 9 → **10**. #6 M2 package 1023 → **1031 code**. #7 M2 escapes 0 additive → **≤8 dedicated lines**.
#11 M3 "MINIMAL counter differs" → **identical counter**. #14 M4 model 729/833 → **732/838** (+252 over 480).
#23 M6 five-file 674 → **663**. #29 M8 raw/code 2188/2051 → **2203/2056**. #30 M8 PR13 preflight not-identical → **byte-identical (sha 19eb0844…)**.
#31 M8 test_config_m8 193 → **194 collected**.

Unverifiable list: #3, #8, #21, #25, #28, #35 (all test-pass splits — INDIRECT only, by design),
#39 (M10 timings, no artifact).

## Worst item

**PR13 (M8) body vs HEAD b88fc36 is the worst finding** — an externally visible PR text whose
three checkable numbers are all superseded/false at HEAD: preflight "NOT byte-identical …
manager accepts inlines" (now byte-identical, sha verified in three trees), raw total 2188
(now 2203), and `test_config_m8` 193 passed (194 collected, P1). The correction lives only in
`M8-FIX.md`; the PR body was never updated. Runner-up: M4 final model.py 732 vs the
729 "exact" debugger claim (+252 over the 480 budget at HEAD, #14).

## Benchmark / GPU flag section

No report or visited PR body claims measured GPU tok/s (or step-ms/VRAM/BPB) without an
artifact path — the scan in #40 found only NOT_RUN/CPU-proxy labelling for own numbers, and
the two harness artifacts (`/tmp/opencode/v3m1-compare/out3.md`, `train/runs/compare/…swap.md`)
both record `bench:tok/s NOT_RUN`. Two residual labelling notes, neither a measured claim:
M1's "GPU1 free (30 MiB)" line is an assertion with no artifact (debugger-B LOW, unverifiable);
M5's 483 TFLOP/s figure is a cited doc reference inside a NOT_RUN protocol, not a measurement.
Own CPU-proxy magnitudes (M1 prepare −30%, M9 prefill ratio, M10 dry-run seconds) are honestly
labelled but carry no repo artifact path, so their magnitudes are UNVERIFIABLE from the reports.
