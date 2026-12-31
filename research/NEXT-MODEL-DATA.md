# Next model: corpus + tokenizer recipe (parameter 191M class)

**Date:** 2026-12-11. Design only; no corpus built, no training run. Every number below is
either recomputed this session from a manifest/journal/binary or labelled unverified.

**Recommendation up front.** Fresh pretrain on `tokenizer32k_atomic.json` (vocab **32,778**),
**3.83B tokens seen** (Chinchilla for 191,351,292 params), mix **web/base 72% / code 18% /
chat 6% / agent 4%**, marker supervision from step 0 in every component, loop passes = 1 for
the base run (loop cost table in §3). Fallback budget 2.5B seen tokens if the unique-supply
audit in §2 fails. Bare wall time **44.3 h at the nominal 24,000 tok/s (42.0 h at the verified
median 25,344 tok/s)**.

---

## 1. Tokenizer: atomic structural markers, final list

Decision: **`tokenizer32k_atomic.json` is the next pretrain's vocabulary.** The live
`tokenizer32k_special.json` (vocab 32,773, sha256
`0eaa43c92f155dde…c9ba77`) stays byte-identical for tonight's SFT and existing checkpoints
(`research/TOKENIZER-ATOMIC.md:3`).

### 1.1 Final marker list (ids are a checkpoint contract; never reorder)

Single source: **`STRUCTURAL_MARKERS` in `tools/agentic/protocol.py:48-58`** (already exists;
no new module needed). `tools/build_tokenizer.py` generates the tokenizer file from it.
Live ids 32768-32772 are carried over; the five new markers append at 32773-32777.

| id | marker | status | measured count in `data-agentic-special-atomic/train.bin` (236,401 tok) |
|---:|---|---|---:|
| 0 | `<pad>` | base | — |
| 1, 2 | `<s>`, `</s>` | base | — |
| 32768 | `<\|user\|>` | live | 1,562 |
| 32769 | `<\|assistant\|>` | live | 1,562 |
| 32770 | `<\|end\|>` | live, 1 token (was 5 BPE tokens for most of history) | 3,601 |
| 32771 | `<\|tool\|>` | live, enters protocol as tool-result role | **0** |
| 32772 | `<\|result\|>` | **retired, dead row, id never reused** | 0 |
| 32773 | `<tool_call>` | new, was 6 BPE tokens | 1,562 |
| 32774 | `</tool_call>` | new, was 6 BPE tokens | 1,562 |
| 32775 | `<\|system\|>` | new, was 5 BPE tokens | 477 |
| 32776 | `<\|think\|>` | new | **0** |
| 32777 | `<\|/think\|>` | new | **0** |

Vocab = **32,778** (max id 32,777 + 1). Note the file's BPE `model.vocab` still has 32,768
rows; the ten added tokens extend past it, so the load gate (§1.2) must use
`max(added ids, vocab ids) + 1`, not `len(model.vocab)`.

Two honesty flags from the counts: `<|tool|>` and both think markers occur **0 times** in the
current atomic agentic corpus. Adopting the tokenizer without the §2 corpus changes ships three
dead rows, exactly the defect `research/SPECIAL-TOKENS.md:7-9` warns about (a token exists only
if the corpus contains it ≥1,000 times). The §2 mix therefore mandates tool-result-role turns
and think spans in the chat/agent components (§2.3).

### 1.2 Test invariants (gates, not wishes)

1. **One marker, one id.** `tests/test_structural_tokens.py::test_atomic_has_each_marker_as_exactly_one_id`
   (parametrized over `protocol.STRUCTURAL_MARKERS`) must pass on the shipped file: encode →
   exactly 1 id, `token_to_id == id`, decode round-trips. Already exists; keep it mandatory.
2. **Pinned ids.** `test_atomic_new_ids_are_exactly_the_five_reserved` asserts new markers land
   on 32773-32777 and `get_vocab_size(with_added_tokens=True) == 32778`. Keep.
3. **Tokenizer sha in every manifest.** `check_manifest` (`src/dormouse_train/data/manifest.py:140`)
   already verifies `tokenizer_sha` against the file's digest; atomic sha256 is
   `6ee1e4002d62bbf5e68173428e4ee4dc3de95bbebe17bcb4887098002534091a` (recomputed this session).
   The trainer must call `check_manifest` at load (audit finding: it currently does not,
   `research/ANOMALY-AUDIT.md:22`).
4. **Vocab gate at load.** Config `model.vocab == max_token_id + 1 == 32778`; a corpus or
   config built for 32,773 (`configs/sft_posttrain_full.toml:26,59`) must fail loud, not load
   half a table. Fresh pretrain needs no `grow_vocab.py` (that tool is for checkpoint surgery).
5. **Marker occurrence floor per corpus.** Builder writes `marker_token_counts` per component
   manifest (§5); gate: every adopted marker ≥1,000 occurrences in the shipped corpus
   (`research/SPECIAL-TOKENS.md:7`), and think/tool markers ≥100,000 at the §2 scale.

### 1.3 Corpus re-encode cost (measured this session, CPU, single process)

Benchmark: decode+encode of the first 2,000,000 ids of `data-pretrain-bound/train.bin` with
`tokenizer32k_atomic.json` — decode **1.59M tok/s**, encode **152,442 tok/s** (13.12 s).

- **Plain-text ids need no re-encode.** Atomic keeps BPE ids 0-32767 identical and appends
  markers, so existing base streams stay valid byte-for-byte: `data-token-hard15/train.bin`
  (2,000,767,675 tokens per its manifest) and `data-pretrain-bound/train.bin`
  (319,775,678 tokens; recomputed). Only text containing literal marker strings changes.
- **Structured streams to transcode:** posttrain-fix2 (898,674 + 230,195 heldout),
  agentic-special (1,112,516 + 230,195), chat (480,205 + 19,550) ≈ **3.0M tokens ≈ 20 s of
  encode** single-threaded. Measured delta on the 477-doc agentic subset: 253,929 → 236,401
  tokens (**−17,528, −6.9%**; 1,562 calls × 10 ids + 477 system prompts × 4 ids,
  `research/TOKENIZER-ATOMIC.md:29`).
- **Building the new 3.83B-token corpus from raw text:** encode-bound,
  3.83e9 / 152,442 ≈ 25,100 s ≈ **7.0 h single-threaded**; `encode_batch` sharding cuts this
  linearly with cores. This is build time, not training time, and is paid once per corpus.

---

## 2. Pretrain mix

Tokens **seen** (training tokens drawn), shares of the 3.83B primary budget. Unique-pool and
epoch caps are stated separately because conflating them is how the cont_v1 56-pass corner
happened (`configs/cont_v1.toml:20-26`).

| component | share | tokens @3.83B | tokens @2.5B | tokens @1.9B |
|---|---:|---:|---:|---:|
| web/base text (incl. math/reasoning prose) | 72% | 2,757.6M | 1,800M | 1,368M |
| code | 18% | 689.4M | 450M | 342M |
| chat (teacher) | 6% | 229.8M | 150M | 114M |
| agent trajectories + oracle synthetic | 4% | 153.2M | 100M | 76M |

### 2.1 Web/base text (72%)

Sources, inherited from the corpus that actually trained the current base
(`data-token-hard15/train.bin.json`, 2,000,767,675 tokens): DCLM, FineWeb-2 RU,
`bigcode/the-stack-dedup` (code row below), Nemotron-CC-Math-v1, OpenR1-Math-220k,
OpenMathReasoning, Wikipedia, SmolLM-corpus (Cosmopedia), synth. `tools/build_byte_mix.py:31-86`
carries the same source list with shares (FineWeb-Edu 32%, math 50%, code 15%, Wikipedia 9%,
Cosmopedia 9%, RU 8%) for the byte-stream variant. Sub-shares for the new build are **not**
copied from either file: hard15's manifest `share` values do not all reconcile with its token
counts (e.g. synth share 0.08 vs 23,357,437/2.0B = 1.2% of tokens; Nemotron 0.19 vs 25.2%) —
recompute sub-shares from written token counts at build time (gate G2, §5).

**Dedup method (named):** exact-hash dedup, then MinHash/LSH near-dedup via
`src/dormouse_train/data/minhash.py` (`MinHashDeduper`, 9-char shingles, bands=8 × rows=8,
inflection near Jaccard 0.8), applied per source before mixing, with the kept/dropped counts
written to the manifest. The_stack-dedup source is already deduped upstream.

**The ×1.52 claim: labelled UNVERIFIED for this corpus.** `research/FEWER-TOKENS-BETTER.md:31-35`
asserts dedup+quality filter measured ×1.52 effective tokens (−0.161 BPB claimed in
`research/BEST-CONFIG.md:32`), repeated in CHEAP-PRETRAIN/CHEAP-TOKENS. No primary measurement
artifact (run journal, manifest pair) was found in-repo this session, and that note's parameter
count was later corrected (138.4M → 191,351,292, its own correction block). Treat ×1.52 as a
hypothesis to re-measure on the new build (dedup on/off BPB at fixed tokens), **not** as budget
credit. The 3.83B recommendation in §3 does not depend on it.

### 2.2 Code (18%)

`bigcode/the-stack-dedup` (`content` column), the hard15 code row (488,986,542 tokens there).
At 689.4M seen against a ≥489M-token unique pool this is ≤1.5 epochs if the pool is extended
to match — the audit gate in §2.5 requires unique ≥ seen/2 per component.

### 2.3 Chat (6%) and agent (4%): supervision from step 0

**Rule: every component, from step 0, is rendered through the one protocol**
(`tools/agentic/protocol.py:render_chat` via `tools/agentic/sft.py`), so `<|end|>` (32770)
terminates every turn and every document in every component; web/code documents end with
`<|end|>` as the separator (the current base stream already does this: 396,724 occurrences of
id 32770 in `data-pretrain-bound/train.bin`, 0 occurrences of 32768/32769 — base text has the
stop but no roles; the new mix adds roles everywhere).

- **Chat share (teacher):** SmolTalk-style teacher replies. Current pool: `data-chat/train.bin`
  480,205 tokens / 535 docs (manifest `data-chat/train.bin.json`, teacher "OpenHermes/GPT-4 style
  synthetic replies in SmolTalk"), i.e. a small filtered slice of a much larger source dataset.
  Bonsai-distil variant exists but is tiny (3,476 tokens). Target unique pool ≥57.5M tokens
  (229.8M seen ÷ 4-epoch cap) by building from the full source, not by repeating the 535 docs.
- **Agent share:** real + oracle trajectories, all checker-verified in a workspace before
  entering the stream (the fix2 builder's rule, `tools/build_sft_posttrain_fix2.py` docstring):
  - Bonsai/round teacher rollouts. Current unique pools: agentic-special train 1,112,516 tokens
    / 2,062 docs (round teacher; note `data-posttrain` consumed only a 477-doc / 253,929-token
    subset of it), bonsai-clean 284,466 tokens / 483 docs.
  - Oracle synthetic families (programmatic, cheap to scale): descending-sort and
    edit-completion from fix2 — 160 docs / 63,980 tokens and 160 docs / 100,560 tokens,
    seeds 99173/55111, `checker_passed: 320`, `heldout_collisions: 0`
    (`data-posttrain-fix2/train.bin.json`). These exist because the natural pool starved two
    classes: descending-sort had **18 documents** in the posttrain stream (fix1 oversampled
    them ×4; `tools/build_sft_posttrain_fix.py:12-16,49`, `EXPECTED_DESC = 18`) and late-edit
    binding had 71. (The brief's "18 vs 31" was not reproduced: the builder's counted figure
    is 18 agentic-stream docs; treat 31 as unverified.) Fix2's answer — generate 160
    checker-verified docs per starved class — is the template: **per-family minimum counts are
    a build gate**, not a hope. Scale the same generators (sort templates in
    `tasks.sort_tasks`, edit families) plus the other harness families (csv/json/regex/create/
    rename/shell/fix_test) to reach the unique-pool target.
  - Tool-result turns use `<|tool|>` (32771) as the role marker (today: 0 occurrences, results
    are user turns with a `Tool result` text header). Ratio target: ≥1 tool-role turn per
    tool_call block.
  - Think spans: a stated sub-share of chat/agent documents carry
    `<|think|>…<|/think|>` reasoning (from OpenMathReasoning/OpenR1 CoT and teacher traces),
    ≥20M think-span tokens so each think marker occurs ≥100k times at mix scale. Today: 0.
- **Mask rule for the pretrain mix:** next-token loss on all tokens (mask = 1 everywhere,
  pretrain-style), *including* chat/agent prompts — this is pretraining, not SFT, so prompts
  are language too. (Contrast SFT, where only assistant spans are supervised; the replay
  zero-gradient bug — mask zeroed on replay rows, leaving no loss term at all,
  `src/dormouse_train/data/replay.py:6-10` — is the cautionary tale: any masked stream must
  prove its supervised mass by counter, §2.4.)

**Epoch caps (hard rule):** web/code ≤2 epochs over the unique pool; chat/agent ≤4 epochs.
**Pre-registered fallback:** if a component's unique pool misses its target, its share is cut
to `pool × cap` and the freed tokens go to web/base — recorded in the manifest before launch.
Silent repetition (the cont_v1 35M-seen-over-623k-corpus = 56 passes corner) is a refused
configuration. Memorization watch: base heldout eval every 2,000 steps; two consecutive rises
= run is wrong, stop (`configs/cont_v1.toml:23-26`).

Unique-pool targets at 3.83B: web ≥1.38B unique tokens (hard15 already holds 2.0B across
web+code+math — extension audit required, not assumption), code ≥345M unique, chat ≥57.5M
unique, agent ≥38.3M unique (~76k trajectories at ~500 tok/doc; current real+synthetic unique
≈1.6M tokens, so generation is the binding constraint and the schedule risk of this recipe).

### 2.4 How marker supervision from step 0 is verified (by counter, not by manifest text)

1. **Builder counters:** each component manifest carries `marker_token_counts` (per-id counts
   recomputed from the written `.bin`, §5 gate G5) and `supervised_tokens`.
2. **Training counters:** per-step `marker_target_mass.<id>` = Σ mask·[target==id] over the
   batch, counted beside the existing `sft_tokens` counter (`src/dormouse_train/train/step.py:186`,
   `int(mask.sum())`) and the `replay_loss_mass` pattern (`data/replay.py:94-95`: "the counter
   moves only when the gradient does"). A 200-step mixed smoke must show every adopted marker
   id with target mass > 0 in **each component stream separately** (run the smoke per component
   bin), and `<|end|>` mass consistent with the manifest's doc count. Zero mass for any marker
   = refuse launch (the KDA-at-0-backward lesson: flag on, counter at zero, tests green).
3. **Stop behaviour probe:** greedy continuation on a fixed mixed prompt set at the 2,000-step
   cadence (the cont_v1 chat probe pattern) — parse rate of `<tool_call>…</tool_call>` spans and
   stop-at-`<|end|>` rate reported per checkpoint.

---

## 3. Token budget and wall time

### 3.1 Throughput, verified from run journals

`runs/train138m/run.jsonl` step rows (145,486 rows with step > 1,000, recomputed this session):
**median 25,343.9 tok/s, mean 24,186.9 tok/s, p10 18,831.8, p90 25,964.0** at 8,192 tok/step.
`configs/cont_v1.toml:13` cites 24,700 tok/s measured (23,618 task figure). The table below uses
the task's nominal **24,000 tok/s**; at the verified median, hours shrink by 5.3% (3.83B bare:
42.0 h instead of 44.3 h). Loop multipliers are mean-pass compute multipliers: a run whose loop
averages 2.0 passes per token costs 2.0× the bare wall time for the same tokens seen.

### 3.2 Arithmetic (hours = tokens ÷ tok/s ÷ 3600)

| tokens seen | tok/param (191.35M) | ×Chinchilla | bare @24k | loop ×2.0 | loop ×2.5 |
|---:|---:|---:|---:|---:|---:|
| 1.9B | 9.93 | 0.50× | 22.0 h | 44.0 h | 55.0 h |
| 2.5B | 13.06 | 0.65× | 28.9 h | 57.9 h | 72.3 h |
| **3.83B (recommended)** | **20.02** | **1.00×** | **44.3 h** | **88.7 h** | **110.8 h** |

Chinchilla-optimal for this size: 20 × 191,351,292 = **3,827,025,840 ≈ 3.83B**
(`configs/train138m.toml:9-14`, `configs/cont_v1.toml:10-11`).

### 3.3 Recommendation and justification

**Primary: 3.83B tokens seen, loop_passes = 1.** Owner constraint is quality per parameter with
no wall-time limit, so the budget should sit at the Chinchilla point for 191M rather than below
it to save hours. 1.9B (9.9 tok/param) is the cont_v1 endpoint arithmetic (1.2B base + 0.7B
continuation), not a fresh-run optimum; 2.5B (13.1 tok/param) leaves a third of the
compute-optimal data on the table and only reaches Chinchilla-equivalence if the unverified
×1.52 dedup claim (§2.1) holds in full. Do not bank a budget on an unverified multiplier.

Conditions and fallbacks, pre-registered:

- **Unique-supply audit gate:** before launch, per-component unique counts must meet §2.3
  targets (web/code ≥ seen/2, chat ≥57.5M, agent ≥38.3M unique tokens, with MinHash dedup
  counts in the manifest). If the audit fails, run the **2.5B fallback** (28.9 h bare) at the
  same shares — not 3.83B tokens drawn by repeating a short pool.
- **Loops:** the ×2.0/×2.5 columns are the price of mean loop passes over all tokens. Pay it
  only if the depth/loop ablations gate it in (§4.4); the base run at loop_passes=1 keeps the
  44.3 h figure and a clean comparison against train138m/cont_v1. If loops are adopted, the
  honest comparison is tokens-seen held fixed (wall time ×multiplier), shown above.
- If the dedup re-measurement (§2.1) later reproduces ≥×1.3 effective tokens on this corpus,
  the *next* run's budget can be revisited; it does not retroactively shrink this one.

---

## 4. Heldout protocol

Each set: frozen before training, disjoint by document identity (and MinHash cluster for base
text), own manifest, denominator recomputed from its own stream (§5). Proposed homes are new
directories `data-next/` (pretrain) and `data-next-sft/`; existing files named are the starting
material.

### 4.1 Base heldout (language)

- **Starting material:** `data-token-hard15/heldout.bin`, 3,141,973 tokens, manifest
  `bytes_per_token = 3.63578` — but that denominator was measured over the whole 3.14M-token
  stream while eval reads the first 16,384 tokens (3.08972 bpt there; 17.7% discrepancy,
  `research/BENCHMARKS.md:22`). The new heldout must ship with **both** a whole-stream bpt and
  the exact eval-slice bpt, and BPB must divide by the slice actually scored.
- **New set:** ~8M tokens (0.2% of budget) drawn from the same sources as train, disjoint by
  doc hash + MinHash cluster, stratified by source with per-source bpt in the manifest.
  Home: `data-next/heldout.bin` (+ `.bin.json` via `check_manifest`).
- **Eval:** mean CE over fixed windows + BPB with denominator = bytes of the scored windows
  divided by scored tokens (`src/dormouse_train/eval/bpb.py`, after removing the
  missing-manifest fallback, §5 G3).

### 4.2 SFT heldout per family

Rebuild from `data-posttrain-fix2/heldout.bin` (435 docs, 230,195 tokens, 76,376 supervised,
bpt 2.911783 whole-stream) under the atomic tokenizer, **split into per-family bins** so no
family's regression hides inside the average: `data-next-sft/heldout-<family>.bin` for
csv, json, sort, regex, create, rename, shell, fix_test. Current fix2 heldout doc counts by
family: shell 126, regex 71, create 66, sort 47, fix_test 45, rename 34, csv 28, json 18.
Each bin's manifest reports tokens, supervised tokens, and **bytes per supervised token**
(the correct BPB denominator for SFT: whole-stream bpt overstates it — chat 3.13 whole vs
2.96 supervised, merged 2.82 vs 2.29, measured in `research/ANOMALY-AUDIT.md:16`).
Chat heldout likewise per source: existing `data-chat/heldout.bin` (19,550 tok, 50 docs).

### 4.3 Agent cells: frozen heldout task list

Identity-disjoint from every train trajectory and synthetic identity (fix2 proven:
`heldout_identity_overlap: 0`, `heldout_collisions: 0`). Current fix2 heldout task ids
(recomputed from `documents_meta` this session; manifest claims 50 tasks, meta yields **49**
unique — another copied-number discrepancy to fix at rebuild):

`create-002, create-008, create-016, create-019, create-022, csv-007, csv-014, csv-020,
csv-021, fix-005, fix-007, fix-021, fix-023, json-007, json-020, regex-003, regex-017,
regex-018, regex-020, regex-023, rename-002, rename-012, rename-021, rename-026, rename-038,
rename-040, rename-052, rename-065, shell-004, shell-007, shell-010, shell-016, shell-017,
shell-022, shell-034, shell-039, shell-041, shell-048, shell-051, shell-061, shell-062,
shell-063, shell-064, shell-065, shell-066, sort-001, sort-014, sort-016, sort-020` (49 ids; the full recomputed list is in the
session record and must be regenerated from `documents_meta` at build — that manifest is
the authoritative list, and the eval cell set
(csv-007 / json-020 / sort-001 style, `runs/sft_posttrain_full_r2/*_at1.jsonl`) must be a
subset traced to ids in that manifest. Plus 50 reserved synthetic heldout identities
(fix2: seeds 99173/55111 families) regenerated under atomic rendering.
Home: `data-next-sft/heldout.bin.json` (`documents_meta` section) + eval via
`tools/agentic/evaluate.py`. Success metric per cell: checker exit 0, valid closed
`<tool_call>` span, stop by model (not budget) — the fields already in the run journals.

### 4.4 Synthetic depth test (JEPA / loops) and tape copy/reverse

- **Depth generalisation:** `tools/depth_reason.py` — six procedural tasks (copy, reverse, add,
  sort, brackets, palindrome), train lengths 4-16 items, eval at 32/64/128 items, exact-match
  by greedy decoding. This is the loop/tape ablation harness, unchanged.
- **Chained-step depth:** `tools/step_jepa_proto.py` protocol (`research/JEPA-STEP-PROTO.md`):
  Z_64 chained arithmetic, train depths 1-3, test depths 6/8 exact-match (current reference:
  token-loop 0.033/0.027 vs step-JEPA 0.852/0.667, with confounds named there). Results file:
  `research/jepa-step-results.json`.
- **Tape:** copy/reverse length generalisation 16→32/64/128 exact-match (current truth:
  0% at 32 and 64 after training on 16, `research/TAPE-TURING-TRUTH.md:41`). Any tape claim
  for the next model must beat that on this protocol, reported separately from LM loss.
- **IVF recall:** frozen key set with planted needles, recall@leaf vs brute-force scan
  (`tests/test_pyramid.py` planted-peak/needle tests; real-key baseline in
  `research/PYRAMID-IVF.md`: k=1024, sizes 37/235/897, build 37.0 s). Home:
  `research/ivf-recall-set.json` (to create at build time) + the pyramid tests as gates.

All four are **capability probes on the trained checkpoint**, not training loss terms; none of
them may be reported as BPB.

---

## 5. Manifest / denominator gates (each tied to a shipped bug)

Run at corpus build **and** at trainer load. `check_manifest` + `SFTBin.from_tokenizer` is the
existing proof path (`tools/build_sft_posttrain_fix.py:19-22,108-110`); the trainer must call
it (`research/ANOMALY-AUDIT.md:22`: trainer never calls it, stale manifests accepted).

- **G1 Tokenizer sha.** Manifest `tokenizer_sha` == sha256 of the tokenizer file actually
  used (atomic: `6ee1e400…4091a`); mismatch = refuse. (Hard15 heldout manifest has
  `tokenizer_sha: None` and a relative `../app/...` path — refused under this gate.)
- **G2 Bytes/token recomputed, never copied.** `bytes_per_token` = (UTF-8 bytes of decoded
  written stream) / (tokens in written stream), computed by the builder that wrote the bin.
  No config may hardcode it: `configs/sft_posttrain_full.toml:79` hardcodes 2.90629 (neither
  the agentic-special train 2.904402 nor heldout 2.911783 it sits next to);
  `configs/cont_v1.toml:96` hardcodes hard15's whole-stream 3.63578, wrong by 17.7% for the
  scored slice (`research/BENCHMARKS.md:22`). Config field deleted; trainer reads the manifest.
- **G3 No cross-stream denominators.** Heldout BPB divides by heldout's own recomputed bpt;
  `heldout_bytes_per_token` must fail loud on a missing/stale manifest instead of falling back
  to the train stream's bpt (`src/dormouse_train/eval/bpb.py:44-53`, audit row 22). Token count
  in manifest must equal bin size on disk.
- **G4 Supervised mass = mask sum.** Builder recomputes `mask.sum()` from the written bin
  (assistant-span mask for SFT bins; all-ones count for pretrain bins) and asserts equality
  with manifest `supervised_tokens` (pattern: `tools/build_sft_posttrain_fix.py:108-110`).
  SFT BPB denominator = bytes of supervised tokens only (audit row 16: 18.6% error otherwise).
  Replay rows, if any SFT stage uses them, carry mask=1 and `replay_loss_mass` counter proof
  (`data/replay.py:88-95`) — the zeroed-mask first version is the bug this gate exists to kill.
- **G5 Marker counts from the written bin.** `marker_token_counts` per id, recomputed by
  scanning the written `.bin` (not from builder-side tallies): every adopted marker ≥1,000
  (think/tool-role ≥100k at mix scale), `<|result|>` (32772) == 0, no id ≥ vocab.
- **G6 Vocab gate.** `model.vocab == 32778 == max_id + 1` across tokenizer file, config, and
  every corpus manifest (tokenizer_sha ties them together). BPE-row count (32,768) is not the
  vocab; added tokens count.
- **G7 pack_docs single source.** Default is `pack_docs = 1` in exactly one place
  (`src/dormouse_train/config.py:556`, loaded at `config_load.py:520`). The next pretrain
  config states `pack_docs = 1` explicitly. `pack_docs > 1` stays refused for `data.kind=sft`
  (`config_validate.py:163-167`: mask is per-window, not per-document) and, if ever used for
  pretrain, requires re-verifying doc-boundary `<|end|>` supervision inside packed windows
  (cont_v1 ran pack_docs=4; the new run does not inherit that silently).
- **G8 Heldout disjointness proof.** Builder asserts zero task/doc-identity overlap and zero
  MinHash-cluster overlap between train and heldout (fix2 precedent:
  `heldout_identity_overlap: 0`, `heldout_collisions: 0`, checker-verified synthetic docs),
  and recomputes summary counts (tasks, docs) from `documents_meta` rather than copying them
  (fix2 manifest says 50 heldout tasks; meta yields 49 unique — gate would have caught it).
- **G9 Per-family minima.** Agent/synthetic build asserts per-family document counts ≥ the
  pre-registered minima (descending-sort and edit-binding must not re-starve: fix1's 18 docs
  at ×4 oversampling was the symptom, fix2's 160+160 generated the cure).

---

## 6. Risks and open items

1. **Agent/chat unique supply is the binding constraint** (§2.3): 38.3M unique agent tokens is
   ~24× the current pool. Generation (harness families + teacher rollouts) is a program, not a
   script run; if it slips, the pre-registered fallback cuts shares — it must not silently
   become epoch repetition.
2. **Three markers start at zero** (`<|tool|>`, think pair). Rows learn only from their own
   occurrences; pretraining exposure (§2.3 sub-shares) is the fix, SFT-after is not
   (`research/TOKENIZER-ATOMIC.md:36-39`).
3. **×1.52 dedup claim unverified** (§2.1) — re-measure at build; budget does not depend on it.
4. **hard15 reuse audit:** 2.0B existing tokens could cover much of the web/code unique pool,
   but its manifest's share/token mismatches and missing tokenizer_sha (G1/G2) mean the pool
   must be re-audited (or rebuilt) before it counts toward §2.3 targets. `data-pretrain-bound/`
   has no manifest at all and a 0-byte heldout — usable as replay bytes, not as a governed corpus.
5. **Loop multiplier is a cost decision, not a free quality knob** (§3.3): ×2.0 on 3.83B tokens
   is an 88.7 h run. Gate it on §4.4 probes from ablations, not on hope.
6. **Throughput variance:** p10 of the train138m journal is 18,832 tok/s (59.4 h bare for
   3.83B at p10). The 24,000 nominal is a mean-of-medians planning figure, not a promise.

## Appendix: evidence index

- Tokenizer design + atomic delta: `research/SPECIAL-TOKENS.md`, `research/TOKENIZER-ATOMIC.md`,
  `tools/agentic/protocol.py:29-58`, `tools/build_tokenizer.py`, `tests/test_structural_tokens.py`.
- Corpora: `data-posttrain-fix2/{train,heldout}.bin.json` (898,674 tok train =
  agentic-special 253,929 + chat 480,205 + synth-desc 63,980 + synth-edit 100,560; heldout
  230,195 tok / 435 docs), `data-agentic-special/` (1,112,516 tok), `data-agentic-special-atomic/`
  (236,401 tok), `data-chat/` (480,205 tok), `data-token-hard15/` (2,000,767,675 tok train,
  3,141,973 tok heldout), `data-pretrain-bound/train.bin` (319,775,678 tok, no manifest).
- Configs: `configs/sft_posttrain_full.toml` (vocab 32773, replay 0.25, hardcoded bpt),
  `configs/sft_posttrain_fix2.toml`, `configs/cont_v1.toml` (1.9B = 9.9 tok/param, chat
  56-pass corner, 24,700 tok/s claim), `configs/train138m.toml` (Chinchilla 3.83B derivation).
- Journals: `runs/train138m/run.jsonl` (145,486 step rows >1,000: median 25,343.9 tok/s).
- Bugs: `src/dormouse_train/data/replay.py:6-10` (zeroed replay mask), `research/ANOMALY-AUDIT.md:16,22`
  (denominators), `research/BENCHMARKS.md:22` (3.63578 vs 3.08972), `tools/build_sft_posttrain_fix.py:12-16`
  (18 descending-sort docs), `tools/build_sft_posttrain_fix2.py` (160+160 oracle synthetic).
- Probes: `tools/depth_reason.py`, `tools/step_jepa_proto.py`, `research/JEPA-STEP-PROTO.md`,
  `research/TAPE-TURING-TRUTH.md`, `research/PYRAMID-IVF.md`, `tests/test_pyramid.py`.

---

## Addendum 2026-12-11: vocab decision measured (64k candidate)

Supersedes the §1 recommendation **conditionally**; see
`research/TOKENIZER-64K-DECISION.md` for the full measurement
(`tools/train_tokenizer64k.py`, `research/tokenizer64k-measurement.json`).

- **Candidate:** BPE base 65,527 rows + the nine `STRUCTURAL_MARKERS`
  at ids 65527-65535 = **vocab 65,536** (`tokenizer64k_atomic.json`,
  sha256 `bf7a585a…26d4997`). The base is 65527, not 65536, because
  corpus bins are uint16 (`MAX_VOCAB = 65_536`,
  `app/src/dormouse/data/tokenizer.py:79`): 65536 BPE rows + markers on
  top does not fit. No dead `<|result|>` row in the fresh vocabulary.
- **Fertility (hard15 heldout, 11.42 MB, clean for both):** −11.01%
  tokens vs shipped 32k atomic (bytes/token 3.6358 → 4.0858, +12.38%).
  Decomposition via a same-sample 32k control: −4.52% pure-vocab on
  that EN/math slice, −13.33% on a reserved RU slice; the shipped
  32k's RU-slice win (+8.45% vs candidate) is a training-data artifact
  (it trained on that zone at full scale; the candidate on 210 MB
  excluding it). Cost: +4,193,024 embed params (**+2.19%** total →
  195,545,596), export +1.14 MB at 2.17 bits, Chinchilla point 3.91B.
  Pre-registered gate (fertility ≥5%, cost ≤3%): **pass → adopt 64k.**
- **Binding condition:** retrain on the FINAL mix (BEST-DATA track)
  at full scale and re-measure fertility; the ≥10.0% token reduction
  vs shipped 32k must hold (within 1pt of −11.01%) or the decision
  reopens. Update the sha pin in `tests/test_tokenizer64k.py` at
  retrain. §1's G6 becomes `model.vocab == 65536`, marker ids
  65527-65535, for the 64k corpus; §1 gates otherwise unchanged.
- **Owned-assets ceiling (no external sourcing):** hard15 unique
  2.0B old tokens ≈ 1.78B at 64k; ×2 epochs ≈ 3.56B seen, and the
  §2 shares are infeasible from owned chat/agent pools (480,205 and
  1,277,056 unique tokens cap the mix at 32M/128M seen total). From
  owned assets alone the ceiling is a ≈99.8% web/code run at ≈3.57B
  seen (×2 epochs) — synthetic generation, not sourcing, raises the
  chat/agent side. `data-pretrain-bound` is a repackaging of the
  hard15 pool, not additive unique tokens.
- **Re-encode cost (measured):** hard15 train ≈1.78B new tokens:
  2.52 h single-process (decode 0.32 h + encode 2.20 h at 225k tok/s),
  0.31 h encode via `encode_batch`; a fresh 3.91B-token build encodes
  in 4.83 h single-process / 0.68 h batched.
- **BPB:** no claim. The −0.086/−0.18 figures remain unverified
  estimates (no in-repo artifact found); fertility ≠ BPB. Proof
  requires twin runs at fixed bytes/compute — out of scope here.
