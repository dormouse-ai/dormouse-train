# Best data for the next 191M pretrain

**Date:** 2026-12-11. Research only: local inventory from manifests and bins, primary
dataset pages and papers, small measured probes. No training, no bulk download (one
5 MB range request for a bandwidth measurement). Every number is labelled:
**M** = measured this session, **P** = published by the dataset authors,
**U** = unverified this session, do not budget on it.

**Decision up front.** Keep the draft shares from `research/NEXT-MODEL-DATA.md`
(web+math 72% / code 18% / chat 6% / agent 4% of **3,827,025,840** seen tokens,
Chinchilla for 191,351,292 params), but change what fills them. Web becomes
FineWeb-Edu plus DCLM-baseline streamed new, topped with owned hard15 rows; math
(12% of total, inside the web umbrella) reuses owned Nemotron-CC-Math /
OpenMathReasoning rows; code is owned Stack-dedup plus a StarCoderData top-up;
chat is Smol-SmolTalk (Apache-2.0, built for 135M/360M models); agent stays
conditional on a MinHash-effective unique pool, with a pre-registered cut to web.

**Disk headline (M).** `/home` has **28 GB free** of 464 GB (95% used) on
`/dev/nvme0n1p2`. A second disk at `/mnt/e43497ab-...` has 349 GB free of 1.8 TB
and already holds the hard15 corpora (all current configs point there). The plan
below needs ~14.5 GB unique raw text and a 7.65 GB uint16 token bin. It fits
`/home` only with stream-delete staging (raw shard deleted after encode, peak
temp capped at 2 GB). Primary bin home can be `/mnt`; a `/home` copy still fits
with ~18 GB to spare before new-run checkpoints, which are a separate budget.

---

## 1. Owned inventory (exact, from manifests/bins)

All token counts below are read from `*.bin.json` manifests or recomputed from
bin file sizes (uint16, 2 bytes/token) this session. Pools overlap each other;
rows must not be summed across corpora without a dedup pass.

### 1.1 On `/mnt` (not in this repo, referenced by configs)

| asset | exact tokens | source rows (manifest) |
|---|---:|---|
| `data-token-hard15/train.bin` (v1) | 2,000,767,675 (manifest `tokens`) | dclm 304,906,921; fw2_rus 73,087,956; synth 23,357,437; `bigcode/the-stack-dedup` 488,986,542; Nemotron-CC-Math-v1 503,601,498; OpenR1-Math-220k 33,318,587; OpenMathReasoning 148,860,056; wikipedia 258,007,500; smollm-corpus 169,015,476 |
| `data-token-hard15-v2/train.bin` | 2,000,000,000 | same 9 sources, different allocation (code 381,945,848; synth 23,195,455) |
| `data-token-hard15-v3/train.bin` | 2,000,000,000 | same 9 sources (code 320,103,742; synth 159,982,459) |
| `data-bytes-final/*.bytes` raw text | 10,148,988,322 bytes total in 9 files (manifest `bytes` sum, recomputed) | dclm 1,799,991,628 B; stack-dedup 1,917,062,101 B; Nemotron-Math 2,280,715,968 B; wikipedia 1,440,334,819 B; smollm-corpus 1,198,646,315 B; fw2_rus 720,072,316 B; OpenMathReasoning 600,024,212 B; synth 109,547,124 B; OpenR1 82,593,839 B |
| `data-token-hard15/heldout.bin` | 3,141,973 (6,283,946 B / 2) | math/web mix, see probe caveat in §2 |

Caveats, recomputed (M):

- hard15-v1 source rows sum to **2,003,141,973**, not the manifest total
  2,000,767,675 (diff 2,374,298, 0.12%). v2 and v3 row sums match their totals
  exactly. Use v1 row counts per source, not its `share` fields
  (`research/NEXT-MODEL-DATA.md` §2.1 flagged the same mismatch).
- v1/v2/v3 overlap heavily (same byte sources, different shares). Pick **one**
  version as the owned pool. This plan uses v1 rows.
- The `synth` row has no documented provenance or license in any manifest read
  this session (**U**). Excluded from the primary mix (§8).
- `fw2_rus` is Russian web (73,087,956 tok). Excluded from primary on an
  English-priority decision; reinstate only if Russian eval is a goal.
- `smollm-corpus` row composition is named only at corpus level in the manifest.
  SmolLM-Corpus upstream has 3 subsets (FineWeb-Edu-dedup, Cosmopedia-v2,
  Python-Edu); which subset(s) the 1.20 GB byte file holds is **U**.

### 1.2 In this repo (`train/`)

| asset | train tokens / docs (manifest) | heldout tokens / docs | notes |
|---|---:|---:|---|
| `data-pretrain-bound/train.bin` | 319,775,678 (639,551,356 B / 2, recomputed; **no manifest**) | 0 B file | replay stream for all SFT configs; overlap with hard15 **U** |
| `data-chat/` (smoltalk-all slice) | 480,205 / 535 | 19,550 / 50 | source record: `smoltalk-all`, license apache-2.0, bpt 4.169767 |
| `data-chat-distil/` | 3,476 / 40 | 1,893 / 20 | negligible |
| `data-agentic-special/` (round teacher) | 1,112,516 / 2,062 | 230,195 / 435 | teacher rollouts on 288 harness tasks |
| `data-agentic-clean/` (Bonsai) | 284,466 / 483 | 44,065 / 74 | subset-style pool, same task set |
| `data-agentic-special-atomic/` | 236,401 / 477 | 37,283 / 74 | atomic-tokenizer rendering of a 477-doc subset |
| `data-posttrain-fix2/` | 898,674 / 1,332 | 230,195 / 435 | = agentic-special subset 253,929/477 + chat 480,205/535 + oracle sort 63,980/160 + oracle edit 100,560/160 |
| `data-posttrain-fix3/` | 1,054,420 / 1,572 | 230,195 / 435 | fix2 + oracle json-binding-v3 155,746/240 |

Owned chat+agent unique union is at most ~1.91M tokens (agentic-special full
1,112,516 + chat 480,205 + fix2 oracle 164,540 + fix3 json-binding 155,746,
minus unknown overlaps between the Bonsai/round pools on the same 238 train task
identities). That is an upper bound from manifest arithmetic, not a deduped
count. Against §4 agent/chat targets it is 2 orders of magnitude short, which is
why §3.3/§3.4 source chat and agent externally/by generation.

Harness task supply (M): `data-agentic/tasks/tasks.jsonl` = 288 tasks
(238 train / 50 heldout; families rename 66, shell 66, sort/create/regex/json/
fix_test/csv 26 each). Teacher rollouts are bounded by these 238 identities
until the task set grows.

---

## 2. Quality probe (measured, and why it does not rank candidates)

Method (M): checkpoint `runs/sft_posttrain_full_r2/ckpt.pt` (step 3584, loaded
strict via `checkpoint.load(...).model`, config `sft_posttrain_full.toml`),
CPU, 20 threads, seq 512, batch 4, **8,192 scored tokens per source** from one
600 KB offset slice (200 MB into each file) of the owned `/mnt` byte files,
encoded with `tokenizer32k_special.json`. Tokenizer parity checked: plain and
special tokenizer files give identical id sequences on a test sentence (M).
Sanity: hard15 heldout tokens scored 3.19 nats at seq 4096 (outside the trained
1024 length, so inflated) (M). Total probe wall across crashed and fixed runs
~390 s of the 600 s budget. First run crashed at batch 4 (window slice 8192 vs
513-token windows); numbers below are from the fixed rerun.

| slice (owned, offset 200 MB) | CE nats/tok | PPL | bytes/tok (scored) | BPB |
|---|---:|---:|---:|---:|
| stack-dedup-v1 code | 1.9870 | 7.3 | 3.341 | 0.8579 |
| smollm-corpus | 5.4205 | 226.0 | 4.859 | 1.6093 |
| dclm | 5.9707 | 391.8 | 3.899 | 2.2094 |
| wikipedia | 5.9013 | 365.5 | 3.896 | 2.1851 |

**Verdict: failed as a discriminator, do not use for ranking.** Three reasons:

1. The checkpoint is an SFT model (cont_v1 init + posttrain), not the base.
   Its journal records base-heldout loss only at step 0 (2.377 nats, gate);
   post-SFT web prose loss is unrecorded there. Prose CE of 5.4-6.0 next to a
   heldout reading of 3.19 (at 4x trained length) says these offset slices, the
   SFT drift, or both, dominate the signal.
2. Every slice overlaps the checkpoint's own training ancestry (hard15 and
   pretrain-bound derive from these same byte files). Loss here measures
   familiarity with the slice segment, not intrinsic dataset quality for a
   fresh model.
3. One 8,192-token window per source from a single file offset is segment
   noise, not a corpus estimate (the 50 MB sample in the brief is not reachable
   in 600 s CPU at ~120 tok/s single-batch forward; measured batch-4 fwd
   ~13 s per 2,048 tokens).

Ranking in §3 therefore rests on published controlled ablations (labelled **P**),
which is the honest substitute the brief allows.

One more published constraint matters: `research/TERNARY-COST.md` puts ternary
parity at >=1.3B params / 100B tokens in the cited works, with <600M models
paying +0.23-0.33 nats even at 100-300B tokens. A 191M ternary model at 3.83B
tokens is far below ternary-optimal. That argues for spending the budget on
1-epoch high-quality tokens, not on repetition or low-quality bulk, and against
cutting below Chinchilla to save hours.

---

## 3. Candidates per component

### 3.1 Web/base (plus math, §3.1b)

| candidate | size | license + training verdict | filtering / dedup already applied | access / pinning | quality evidence |
|---|---|---|---|---|---|
| **FineWeb-Edu** `HuggingFaceFW/fineweb-edu` | 1.3T tok (score>=3); 5.4T at score>=2; 1.53B rows; 5.84 TB files (P, card) | **ODC-By 1.0 + CommonCrawl Terms. Training use permitted on card terms.** Pin sha prefix `87f09149ef47` (resolve full sha at freeze) | Llama3-70B educational classifier, threshold 3 removed 92% of FineWeb (P). Parent FineWeb: per-crawl MinHash dedup, 5-gram shingles, 112 hashes, 14 buckets x 8, ~75% similarity target (P, paper §3.4) | Parquet per CC dump + `sample-10BT/100BT/350BT` configs; streamable per shard. Ungated (M, API) | SmolLM2 350B ablation (1.7B): MMLU 37.5, ARC 57.5, OBQA 41.9, HellaSwag 60.1, CSQA 36.2, PIQA 76.2 (P). Best on educational benchmarks of the open sets tested |
| **DCLM-baseline** `mlfoundations/dclm-baseline-1.0` / `dclm-baseline-2.6t-pool` | Card: 4T tok / ~3B docs pool subset; trained model used 2.6T (P). Pool: 240T tok raw CC | **CC-BY-4.0, but card says research use only, "not intended for training production-ready models" (P).** Acceptable for internal research pretrain; a blocker for a production/commercial release claim. CommonCrawl Terms also apply | RefinedWeb heuristics + Bloom-filter exact dedup + fastText classifier trained on OpenHermes-2.5 + r/ELI5 high-score posts (P). Paper notes after exact dedup ~2T tok, after near-dedup ~1T | Zstd JSONL on CommonCrawl S3 (6.6 TiB baseline) + HF. **Access risk (M): `dclm-baseline-2.6t-pool` returned 401 unauthenticated; HF API calls timed out repeatedly.** Auth/s3 path must be proven before build | 7B/2.6T: MMLU 63.7, CORE 57.1, Extended 45.4 (P, card). SmolLM2 350B ablation: MMLU 35.5, ARC 53.5, HellaSwag 62.3 (best), CSQA 40.1 (best), PIQA 76.9 (P). Complementary to FineWeb-Edu; SmolLM2 chose 60/40 FW-Edu/DCLM by mass after ablations (40/60 and 60/40 both tested) (P) |
| **Nemotron-CC** (v1 via CommonCrawl; v2/v2.1 on HF) | 6.3T tok = 4.4T globally deduped real + 1.9T synthetic rephrases; 31,279 objects, 10.4 TiB JSONL.zstd (P) | **Version-split trap (P): v1 under CommonCrawl Terms; v2/v2.1 under NVIDIA Data Agreement for Model Training (internal training only, no redistribution/sublicensing, termination on 30 days' notice, no rights granted in underlying copyrighted text).** v2 family excluded (§8); v1 usable but not needed | Global fuzzy + exact substring dedup; classifier ensemble incl. DCLM and FineWeb-Edu filters; perplexity/heuristic filters (P) | Per-shard JSONL.zstd streamable; parquet "coming soon" on card (P). HF repos gated `auto` for Math sibling (M, API) | 8B/1T on HQ subset: +5.6 MMLU over DCLM at same tokens; full set matches DCLM with 4x unique real tokens (P, abstract). Strongest long-horizon evidence, worst license friction for our use |
| **RedPajama-V2** `togethercomputer/RedPajama-Data-V2` | >100B docs raw; ~30T tok deduplicated head/middle; 20.8B dedup docs (P, card) | **No data license grant: card refers to CommonCrawl Terms; Apache-2.0 covers code only (P).** Weakest legal footing in this table | CCNet pipeline, perplexity head/middle/tail buckets; Bloom dedup with duplicates marked, not removed; 40+ quality annotations on 30B docs (P) | HF parquet, ungated (M, API: license field empty) | No controlled ablation vs FineWeb-Edu/DCLM found this session (**U**). Scale is irrelevant at our 2.3B-token slice |
| **RefinedWeb** public extract `tiiuae/falcon-refinedweb` | 600B tok public extract (5T internal); 968M rows; ~500 GB download, 2.8 TB unpacked (P, card) | **ODC-By 1.0 + CommonCrawl Terms (P).** RefinedWeb *dataset* is ODC-By; do not confuse with Falcon model Apache card | Stringent heuristic filtering + large-scale dedup of CommonCrawl to 2023-06 (P) | HF streaming per shard needed; unpacked size alone rules out bulk download here | Falcon-RW 1B/7B trained on RefinedWeb alone (350B tok) beat Pile-trained comparators in paper (P). Superseded: FineWeb/DCLM classifiers are strictly later filtering generations on the same crawl |
| **SmolLM-Corpus** `HuggingFaceTB/smollm-corpus` | fineweb-edu-dedup 220B tok / 190M rows; cosmopedia-v2 39.1M docs (212 GB dataset size); python-edu 7.68M rows, blob_ids only (P/M, API dataset_info) | **ODC-By (M, API)** for the corpus repo; python-edu content follows Stack v2 per-file licenses via Software Heritage | FineWeb-Edu-dedup is classifier-filtered then deduplicated upstream (P, card) | fineweb-edu-dedup and cosmopedia-v2 stream as parquet; **python-edu needs per-file S3 fetch from Software Heritage (card example: ~6 h on 16-core us-east-1 for the full subset)** (P) | SmolLM (135M-1.7B) trained on 600B-1T tok of exactly these three subsets (P). Our owned 169.0M-token smollm-corpus row already comes from this family (subset mix U, §1.1) |

**Pick:** FineWeb-Edu + DCLM-baseline at roughly 70/30 by mass inside the new
stream, because the 350B ablation shows the two are complementary (educational
vs conversational) and a 60/40 or 40/60 mix nearly matches the better of the two
on every task (P). Fallback if DCLM access fails is in §6; it already failed
once unauthenticated (M).

#### 3.1b Math/reasoning rows (owned, inside the web umbrella)

| candidate | owned pool (M) | license | notes |
|---|---:|---|---|
| Nemotron-CC-Math-v1 (owned row) | 503,601,498 tok; 2.28 GB raw | HF: gated `auto`, license `other` (M, API). NVIDIA agreement terms for this repo **U** this session: verify internal-training clause before use | Largest owned math row. Primary mix subsamples 320.0M (§4) |
| OpenMathReasoning (owned row) | 148,860,056 tok; 0.60 GB raw | **CC-BY-4.0** (M, API) | Cleanest math license in the pool; fallback anchor if Nemotron-Math verification fails |
| OpenR1-Math-220k (owned row) | 33,318,587 tok; 0.083 GB raw | **U** this session (HF API timed out) | Small; take in full, verify license at build freeze |

SmolLM2 staged math at 0% (stage 1) to 5% (stage 2) to 10% (stage 3) to 14%
(anneal), with math gains concentrated in the anneal (P). A flat 12% math share
in a single-stage run is inside that published envelope's top end. If a staged
schedule is ever adopted, math should move late, not vanish.

### 3.2 Code

| candidate | size | license + training verdict | filtering / dedup | access | quality evidence |
|---|---|---|---|---|---|
| Owned `bigcode/the-stack-dedup` slice (hard15 row) | 488,986,542 tok; 1.92 GB raw on /mnt (M) | Stack v1 terms: per-file permissive licenses, attribution via provenance, opt-out honored (P). Already downloaded and tokenized; zero marginal access cost | Upstream Stack v1 dedup (exact + near-dedup in the `-dedup` repo) (P) | On disk now | Trained the current base (hard15). Probe §2: lowest CE slice, uninterpretable as quality (contaminated) |
| **StarCoderData** `bigcode/starcoderdata` (Stack v1 train) | 783 GB code, 86 languages + 54 GB issues + 13 GB notebooks + 32 GB commits, ~250B tok (P, card) | Gated `auto` (accept terms) (M, API). Permissive-licensed repos only; per-file licenses + attribution (P) | Heuristic filters + PII redaction lineage from Stack v1 (P); dedup state per-language shards **U** at slice level | **Parquet with content on HF: streamable shard by shard. This is the decisive advantage over Stack v2** | SmolLM2 stage 1: StarCoderData at 10% of mix, ~4 epochs over 11T, then raised to 20% in stage 2 when code lagged (P). Stage 3 replaced it with Stack-Edu (below) |
| **The Stack v2 (dedup)** `bigcode/the-stack-v2-dedup` | 32.1 TB dedup (67.5 TB full), 3.28B files, 619 languages; train-smol 525B tok / train-full 775B tok as ID lists (P) | Per-file permissive or no-license only; copyleft and commercial licenses excluded (P). **Bulk download requires an agreement with Software Heritage + INRIA; must follow SWH principles for LM training; must track opt-out updates (P, HF terms)** | MinHash LSH dedup, 5-grams, Jaccard 0.7, repo-context tie-breaking (P, paper §3.1) | **HF repo contains SWHIDs/blob_ids, not content.** Content = per-file fetch from SWH S3. At 200M-token top-up scale (~0.8 GB text, order 1M files) this is a fetcher program, not a download (M reasoning from card structure) | StarCoder2 3B/7B/15B on 3.3-4.3T tok (P). Best code corpus by scale; worst access friction at our slice size |
| **Python-Edu / Stack-Edu** (SmolLM family) | Python-Edu 4B tok (score>=4 from 40B Python tok); Stack-Edu ~125B tok multi-language (P) | Python-Edu inherits Stack v2 per-file terms via SWH (P, smollm-corpus card) | Educational classifier (Llama3 annotations, 500k samples) per language (P) | Python-Edu subset in smollm-corpus is blob_id-only (SWH fetch, §3.1). Stack-Edu repo access **U** this session | Python-Edu converged >3x faster than unfiltered Python in SmolLM ablation, 16% pass@1 at 12B tok (P, SmolLM blog). SmolLM2 anneal: Stack-Edu at 24% of mix, code gains validated (P) |

**Pick:** owned slice (489.0M, full) + StarCoderData stream top-up (200.4M).
That reaches 689.4M unique at 1 epoch with only parquet streaming. Stack v2
proper is deferred until a SWH agreement and a batched content fetcher exist;
its ID-list train splits do not remove that work.

### 3.3 Chat text inside pretrain (not SFT-after)

Purpose here is narrow: multi-turn text in our marker protocol from step 0, plus
general instruction-register language modeling at 191M scale. Evidence for
small-model chat is dominated by one result: HF built **Smol-SmolTalk**
specifically for SmolLM2-135M/360M-Instruct (shorter conversations, no advanced
math, less function-calling) (P, card).

| candidate | size | license + training verdict | filtering | access / pinning | fit at 191M |
|---|---|---|---|---|---|
| **Smol-SmolTalk** `HuggingFaceTB/smol-smoltalk` | 460,341 train + 24,229 test conversations; dataset_size 1.91 GB text, download 971 MB (P/M, card + API). Token pool at our bpt: **~450-530M tok (estimate, count exactly at build)** | **Apache-2.0 (P, card). Training use permitted.** Note: generated with Llama-3.1-405B / Qwen2.5-72B teachers per SmolLM2 paper; card license discussion exists but HF marks Apache-2.0 | Subset of SmolTalk filtered for <1B models: shorter Magpie-Ultra conversations, task-specific slices reduced, advanced math excluded (P, card) | Single parquet set, 971 MB download. Stream or download whole; pin revision at freeze | **Best available evidence at our exact scale (135M/360M). Primary pick.** Truncate conversations >1024 tok at render (seq_len=1024) |
| SmolTalk (full) `HuggingFaceTB/smoltalk` | 1M samples by design; 2,197,730 rows in `all` config (P, card) | **Mixed: Apache-2.0 only for new subsets (Smol-Magpie-Ultra, Smol-constraints, Smol-rewrite, Smol-summarize); included public sets keep their own licenses (P, card). Repo-level license field empty (M, API)** | Per-subset; SmolLM2 ablations chose tuned ratios per subset (P) | Per-subset configs streamable | Full mix includes 100k OpenHermes samples (see below) and advanced math: wrong slice for 191M. Use smol-smoltalk instead |
| **Tulu-3-SFT-mixture** `allenai/tulu-3-sft-mixture` | 939,343 samples; 2.91 GB dataset_size, 1.41 GB download (M, API) | **ODC-By declared, but card states some portions are non-commercial and calls the mixture a research artifact; No Robots subset is CC-BY-NC-4.0 (9,500 samples) (P, card). Wholesale use excluded (§8); per-`source` filtering to permissive subsets is possible but error-prone in a pretrain stream** | Ai2 decontamination + per-source curation (P) | Parquet, ungated (M, API) | Proven at 8B (Tulu 3). At 191M: longer/harder (Persona-MATH 150k, NuminaMath) than our 1024-token window wants. Not primary |
| UltraChat-200k `HuggingFaceH4/ultrachat_200k` | train_sft 207,865 + train_gen 256,032; ~2.75 GB text (M, API) | **MIT tag on HF** (M, API). Underlying dialogues are ChatGPT-generated (UltraChat); MIT is the HF team's tag for their filtered release. Flag as tag-permissive, provenance-synthetic | Heavily filtered subset of 1.4M UltraChat dialogues; used for Zephyr-7B-beta (P, card) | Parquet, ungated, sha prefix `8049631c405a` (M, API) | Viable fallback chat source. Longer multi-turn than smol-smoltalk; no small-model filtering evidence |
| OpenHermes-2.5 `teknium/OpenHermes-2.5` | ~1M samples, single 1.94 GB JSON (P, card; M bandwidth probe §5) | **EXCLUDE. No license field on card, API, or repo (M). Owner discussion: cannot be commercial due to OpenAI-output terms, "CC-BY-NC would probably be appropriate", maintainer: "FAFO license" (P, HF discussions 9/15). Treat as non-commercial/unclear** | Compilation of ~20 sources, mostly GPT-4 outputs (P, card) | Ungated download (M) | SmolLM2 used 100k samples in the 1.7B SFT mix and reports MMLU/WinoGrande benefit (P). Evidence does not cure the license void at our scale |
| WildChat-1M `allenai/WildChat-1M` | 1M human-ChatGPT conversations, non-toxic version (P, card) | **ODC-By, retroactively relicensed 2024-06-26 (P, card).** `-1M-Full` (toxic-flagged) is gated/approval: excluded. Neither grants rights in individual contents beyond the database layer (P, license text) | Toxicity-filtered (OpenAI Moderation + Detoxify); PII removals in 2024-10 and 2026-12 content updates (P, card): revision pinning is load-bearing | HF parquet; content changes between revisions (M, card changelog) | Real user prompts, multilingual, variable response quality. Distribution mismatch for teaching chat format at 191M. Optional realism slice only (§8) |

**Pick:** Smol-SmolTalk, 229.8M seen at 1 epoch over a seeded subset (hash of
conversation id), rendered through `protocol.render_chat`. Owned data-chat
(480,205 tok) is inside this family already and is negligible either way.

### 3.4 Agent + synthetic (owned generators)

Three distinct owned mechanisms, assessed separately because their constraints
differ.

| generator family | existing verified pool (M) | generatable volume (M, this session) | binding constraint |
|---|---|---|---|
| **Oracle programmatic** (`tools/build_sft_posttrain_fix2.py` sort/edit, `fix3` json-binding; templates over `tools/agentic/tasks.py` families) | sort 63,980 tok/160 docs; edit 100,560/160; json-binding 155,746/240. Checker-verified in workspace, heldout-disjoint by identity assert (manifests) | Task generation: 320 docs in 0.01 s (pure Python). **Render+workspace-exec+checker: 9.4 docs/s sort (3,633 tok/s submitted), 9.2 docs/s edit (5,788 tok/s), single-stream, measured while the §2 probe competed for CPU.** But MinHash-effective keep rate on fresh seeds (200 docs each): **sort kept 35/200 docs (15,075/79,603 tok = 18.9% of submitted tokens); edit kept 6/200 (3,762/125,720 = 3.0%)** | **Template/skeleton diversity, not throughput.** Single-stream effective-unique rate: sort ~650 tok/s, edit ~170 tok/s kept. 38.3M unique agent tokens needs ~1 day (sort-like families) to ~2.5 days (edit-like) single-stream, hours sharded by seed across cores. Kept docs still share 5 prompt templates (sort) or one config-edit skeleton family (edit). Expanding all 8 harness families with seeded value/skeleton randomization is new builder code: schedule risk, gate in §4 |
| **Teacher rollouts** (round/Bonsai on 288 harness tasks) | agentic-special 1,112,516/2,062; agentic-clean 284,466/483; atomic subset 236,401/477 (manifests) | **U: rollout generation rate not measured this session** (local 27B teacher inference bound; do not budget a number) | Only 238 train task identities. More rollouts per task are near-duplicates (same prompt/files, different trajectories). Pool grows only if the task set grows first |
| **Procedural depth/step generators** (`tools/depth_reason.py` copy/reverse/add/sort/brackets/palindrome lengths 4-16; `step_jepa_proto` chained arithmetic) | Eval suites, not corpora | Tiny docs by construction; volume per doc ~10-100 tok | These are length-generalization probes (`research/NEXT-MODEL-DATA.md` §4.4). As pretrain bulk they are boilerplate. **Eval only, not a mix component.** Arithmetic traces belong in the math row if anywhere |

External agent/function-calling corpora were not adopted: the one integrated
candidate (APIGen function-calling inside SmolTalk, 80k samples in SmolLM2's mix
(P)) is chat-format SFT data for a different tool protocol, mixed-license via
the SmolTalk `all` config, and unneeded while checker-verified oracle data in
our own protocol can be generated at measured rates above. That is a fit
decision, not a quality claim about APIGen.

---

## 4. Recommended mix (3,827,025,840 seen tokens)

Shares retained from the draft (72/18/6/4 with math inside web); composition
revised per §3. Every line is **1 epoch over its unique pool** except agent
(conditional, cap 4). "Owned" means already on disk under `/mnt` or this repo;
"stream" means shard-streamed from HF and encoded without retaining raw shards;
"generate" means built by §3.4 generators.

| component / source | seen tokens | unique tokens | epochs | obtained by |
|---|---:|---:|---:|---|
| FineWeb-Edu (score>=3, pinned dumps/config) | 1,100.0M | 1,100.0M | 1 | stream |
| DCLM-baseline (pinned revision/shards) | 463.4M | 463.4M | 1 | stream |
| Owned hard15-v1 dclm row | 304.9M | 304.9M | 1 | owned `/mnt` |
| Owned hard15-v1 smollm-corpus row | 169.0M | 169.0M | 1 | owned `/mnt` |
| Owned hard15-v1 wikipedia row | 258.0M | 258.0M | 1 | owned `/mnt` |
| **Web subtotal** | **2,295.3M** | 2,295.3M | 1 | |
| Owned Nemotron-CC-Math-v1 (seeded subsample of 503.6M pool) | 320.0M | 320.0M | 1 | owned `/mnt` |
| Owned OpenMathReasoning (subsample of 148.9M pool) | 106.0M | 106.0M | 1 | owned `/mnt` |
| Owned OpenR1-Math-220k (full pool) | 33.3M | 33.3M | 1 | owned `/mnt` |
| **Math subtotal (12.0% of total)** | **459.3M** | 459.3M | 1 | |
| Owned Stack-dedup row (full pool) | 489.0M | 489.0M | 1 | owned `/mnt` |
| StarCoderData (per-language shards, pinned) | 200.4M | 200.4M | 1 | stream |
| **Code subtotal (18.0%)** | **689.4M** | 689.4M | 1 | |
| Smol-SmolTalk (seeded subset, <=1024 tok/doc rendered) | 229.8M | 229.8M | 1 | download (971 MB file) |
| **Chat subtotal (6.0%)** | **229.8M** | 229.8M | 1 | |
| Oracle families expanded (all 8 harness families) + existing teacher/oracle pools | 153.2M | >=38.3M | <=4 | generate |
| **Agent subtotal (4.0%, conditional)** | **153.2M** | >=38.3M | <=4 | |
| **Total** | **3,827.0M** (= 3,827,025,840 at full precision; table rounded to 0.1M) | ~3,712M | | |

Ownership split (M arithmetic on the table): owned rows supply
731.9M web + 459.3M math + 489.0M code = **1,680.2M unique (43.9% of seen)**.
New streams supply 1,100.0 + 463.4 + 200.4 = **1,763.8M (46.1%)**. Generated/
downloaded chat+agent supply 383.0M seen (10.0%), of which agent unique is
>=38.3M. No component relies on repetition beyond the agent cap.

**Agent gate (pre-registered, from NEXT §2.3):** agent seen =
min(153.2M, 4 x effective-unique pool after exact-hash + MinHash dedup).
Freed tokens go to FineWeb-Edu in the same build. Per-family minima: each of
the 8 harness families must contribute >=2M effective-unique tokens or its
share is cut and reallocated to families that pass (descending-sort starvation
at 18 docs in fix1, `tools/build_sft_posttrain_fix.py`, is the failure this
gate exists to prevent). Marker floors from NEXT §1.2/§5 G5 apply: every
adopted marker >=1,000 occurrences in the shipped corpus, tool/think markers
>=100,000. At 38.3M unique agent tokens (~76k docs at ~500 tok/doc, ~2 tool
calls/doc in harness rendering) tool markers clear 100k; at a gated-down pool
they must be recomputed, not assumed.

**Heldout (reserve before mixing, NEXT §4):** ~8M tokens base heldout drawn
from the same web/math/code sources, disjoint by doc hash + MinHash cluster,
per-source bpt in manifest; chat/agent heldout per family from the existing
fix2 heldout identities (49 unique task ids in meta, manifest says 50: rebuild
counts from `documents_meta`, NEXT §4.3). Heldout tokens are drawn from the
pools above, not added on top: build pools 3,827M + ~8M and hold the 8M out.

---

## 5. Build pipeline

1. **Stream/extract per source, doc-separated.** HF parquet per dump/config
   (FineWeb-Edu, DCLM-baseline shards, StarCoderData per-language shards,
   Smol-SmolTalk). Owned rows: split `/mnt` byte files on the `\x00` doc
   separator already present in `data-bytes-final`. Seeded subsampling where a
   pool exceeds its row (hash of doc text), never head slices.
2. **Exact dedup** by sha256 of normalized doc text (builder precedent:
   fix2 asserts no duplicate rendered document).
3. **Near-dedup** with the existing `MinHashDeduper`
   (`src/dormouse_train/data/minhash.py`: 9-char shingles, 64 permutations,
   bands=8 x rows=8, inflection near Jaccard 0.8, 20k-char cap), applied
   per-source then cross-source against owned rows and heldout. Kept/dropped
   counts in the manifest (NEXT G8). Measured cost (M): signature 2.8 ms per
   3,000-char doc, so ~4M web docs ≈ 3.1 h single-thread for signatures alone;
   shard by source across 20 cores (band-key merge is the unmeasured part,
   **U**). Upstream dedup (FineWeb per-crawl MinHash, DCLM Bloom, Stack LSH)
   does not replace the cross-source pass: owned-vs-new overlap is exactly
   what upstream passes cannot see.
4. **Render** chat/agent through the one protocol
   (`tools/agentic/protocol.py`); web/code/math docs terminated with
   `<|end|>` (NEXT §2.3). Re-encode everything with
   `tokenizer32k_atomic.json` from raw text; do not reuse hard15 token ids
   where doc boundaries or subsampling change (plain rows' BPE ids 0-32767 are
   unchanged between special and atomic tokenizers, NEXT §1.3, but a rebuild
   from raw bytes is the auditable path and costs the same encode).
5. **Encode** uint16, sharded. Measured encode rate 152k tok/s single-thread
   (NEXT §1.3, M there): 3.83B tok ≈ 7.0 h single-stream, ~21 min sharded over
   20 cores (estimate). Delete each raw shard after its encode commits.
6. **Manifest gates** NEXT §5 G1-G9 at build and at trainer load: tokenizer sha,
   recomputed bytes/token per component (never copied), no cross-stream
   denominators, supervised mass = mask sum (all-ones for pretrain), marker
   counts recomputed from the written bin, vocab 32778, pack_docs=1 stated.

---

## 6. Fallbacks (pre-registered)

| failure | fallback mix change | consequence |
|---|---|---|
| DCLM-baseline access fails (already observed: 401 unauthenticated, M) | FineWeb-Edu 1,100.0M -> 1,563.4M (pool 1.3T, no epoch change); owned dclm row stays | Loses the conversational complementarity in SmolLM2 Table 1 (CSQA/HellaSwag side). Acceptable, documented loss |
| StarCoderData terms refused | Code seen 689.4M -> 489.0M (owned only, still 1 epoch); freed 200.4M -> FineWeb-Edu (code 18.0% -> 12.8%, web 60.0% -> 65.2%) | Preserves the 1-epoch rule. Rejected alternative: 1.41 epochs over owned code (inside NEXT's <=2 hard cap but outside the owner's <=1 preference) |
| Agent effective-unique pool < 38.3M at gate | Agent seen = 4 x pool; remainder -> FineWeb-Edu, adjusted in manifest before launch (NEXT §2.3 rule) | Worked example at measured keep rates (§3.4): sort-like families yield ~19% of submitted tokens, edit-like ~3%. A 10M effective pool -> agent 40M seen (1.0%), web +113.2M |
| Nemotron-CC-Math license verification fails | Math = OpenMathReasoning 148.9M (full pool) + OpenR1 33.3M = 182.2M seen (12.0% -> 4.8%); freed 277.1M -> FineWeb-Edu | Math becomes a stage-2-style 5% slice (P, SmolLM2). FineMath is a candidate replacement but unverified this session: do not assume it |
| Smol-SmolTalk access fails | UltraChat-200k subset (MIT tag, §3.3) at same 229.8M budget, truncated to <=1024 tok | Loses small-model filtering evidence; keeps license-tag-clean chat |
| HF throughput collapses (see §7) | Order streams by value: owned rows encode first (no network), then FineWeb-Edu, then chat file, then DCLM/StarCoderData top-ups; launch at 2.5B seen (NEXT fallback budget) with pools truncated proportionally, epochs still 1 | Never backfill a shortfall with repetition |

---

## 7. Disk and wall arithmetic

- `/home` free: **28 GB** (M, `df -h`). `/mnt` free: **349 GB** (M).
- Unique raw text for the full mix: **~14.5 GB** (M arithmetic: per-component
  bytes/token from manifests where available: chat 4.17, agent ~3.0 rendered;
  web/code/math assumed 3.85/3.9/3.3 from owned byte-file/token ratios).
  If all raw were retained plus the 7.65 GB bin: 22.2 GB, inside 28 GB but with
  new-run checkpoints (existing `runs/` already 51.8 GB on `/home`) it does not
  stay inside. Hence stream-delete (§5 step 5): peak `/home` temp = one raw
  shard (cap 2 GB) + final bin 7.65 GB if homed locally.
- New downloads: FineWeb-Edu 1,100M tok + DCLM 463.4M + StarCoderData 200.4M
  ≈ 6.8 GB raw text, ≈ **1.9 GB as parquet** (3.5x compression assumed, **U**
  per-source), plus SmolTalk file 0.97 GB: **~2.9 GB total**.
- Measured HF bandwidth (M): one 5,000,000-byte range request to
  `teknium/OpenHermes-2.5/resolve/main/openhermes2_5.json` returned 206 with
  5,000,000 bytes in 4.23 s = **1.18 MB/s (9.5 Mbps), single connection**,
  handshake included. Wall for 2.9 GB: 41 min at that rate; 10 min at 5 MB/s;
  2.4 min at 20 MB/s (parallel shards unmeasured, **U**). Even the measured
  worst case is noise against a 44.3 h training run (NEXT §3: 3.83B at
  24,000 tok/s nominal, 42.0 h at the journal median 25,344 tok/s).
- Agent generation wall (M rates, §3.4): 38.3M effective-unique tokens costs
  ~1-2.5 days single-stream depending on family mix, or single-digit hours
  sharded by seed across 20 cores (parallel efficiency **U**, workspace exec is
  subprocess-bound and embarrassingly shardable by task id).
- Encode wall: ~7.0 h single-thread, ~21 min at 20-way sharding (NEXT §1.3
  rate, M there; sharding factor is the estimate).

Training wall itself is out of scope here; NEXT §3 carries it (44.3 h bare at
3.83B, loop multipliers tabled there).

---

## 8. Will NOT use, and why

- **OpenHermes-2.5**: no license anywhere on card/API/repo; maintainer calls it
  FAFO and non-commercial-grade due to OpenAI-output terms (P). A license void
  is a blocker regardless of SmolLM2's positive ablation at 1.7B.
- **Tulu-3-SFT-mixture wholesale**: contains a CC-BY-NC subset (No Robots) and
  third-party-model outputs under separate terms; card frames it as a research
  artifact (P). Permissive subsets could be filtered by `source`, but the
  NC-contamination risk in a pretrain stream plus 8B-scale length mismatch
  makes it not worth it when Smol-SmolTalk exists.
- **SmolTalk `all` wholesale**: mixed licenses, empty repo-level license field
  (M/P). Use the Apache-2.0 small-model subset instead.
- **Nemotron-CC v2/v2.1 downloads**: NVIDIA Data Agreement restricts to
  internal training, bans redistribution, allows 30-day termination, grants no
  rights in underlying text (P). FineWeb-Edu/DCLM cover the same crawl without
  the agreement. (Owned Nemotron-CC-Math row is a different repo; verify its
  own terms per §6 before use.)
- **RedPajama-V2**: no data license grant (CommonCrawl Terms only, Apache for
  code) and no demonstrated quality edge at our scale (P/U).
- **The Stack v2 bulk/content fetch as primary**: HF holds IDs not content;
  bulk requires SWH/INRIA agreement and per-file S3 fetch (P). Deferred, not
  rejected on quality.
- **WildChat-1M-Full**: gated approval, toxic-flagged content (P). WildChat-1M
  non-toxic: not in primary (revision churn with PII removals, multilingual
  dilution, response-quality variance, P). Optional <=20M realism slice only
  if the owner asks; pin the exact revision if so.
- **RefinedWeb bulk**: superseded filtering generation and 2.8 TB unpacked
  footprint (P). Fallback only.
- **hard15 `synth` row and `fw2_rus` row**: synth provenance/license
  undocumented (**U**); fw2_rus excluded on the English-priority decision (§1.1).
- **depth_reason / step-JEPA procedural generators as pretrain bulk**:
  eval probes (NEXT §4.4), boilerplate at corpus scale (M, §3.4).
- **Anything gated-auto whose terms cannot be read before the build freeze**
  (StarCoderData, Stack-dedup v1, Nemotron-CC-Math): acceptance is a build
  gate, not an assumption. If terms refuse, §6 fallbacks fire.

---

## 9. Risks and open items

1. **Agent family expansion is unbuilt code.** The gate in §4 needs seeded
   generators for create/csv/regex/rename/shell/fix_test/json/sort with
   per-family MinHash keep-rate measurement. Rates for sort/edit exist (M);
   the other six families' keep rates are **U** until the builders land.
   This is the schedule risk of the whole recipe (NEXT §6 item 1, confirmed
   with numbers here).
2. **DCLM access is unproven** (401 + repeated SSL timeouts, M). Prove the
   auth/S3 path with a one-shard fetch before committing the build order;
   §6 fallback is ready either way.
3. **Owned-row provenance gaps**: synth (excluded), smollm-corpus subset mix
   (**U**), Nemotron-CC-Math license text (**U**), OpenR1-Math license (**U**).
   Each is a freeze-time verification with a §6 fallback.
4. **Probe failure is informative, not ignorable.** The current SFT checkpoint
   reads 5.4-6.0 nats on owned web slices (§2). Before the next pretrain
   launches, the base-heldout gate should be re-run on the *base* checkpoint
   (cont_v1 init line) with the NEXT §4.1 slice-correct denominator, so the
   new run has a trustworthy before/after. That measurement is cheap (heldout
   bin exists on `/mnt`) and was not in this session's probe budget.
5. **MinHash cross-source merge cost** at ~4M docs is unmeasured (**U**);
   signature cost is measured (M). Budget one sharded trial shard at build.

---

## Appendix: primary sources

- FineWeb-Edu card + FineWeb paper (dedup §3.4): https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu , https://arxiv.org/abs/2406.17557
- DCLM-baseline card, paper, CommonCrawl distribution: https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0 , https://arxiv.org/abs/2406.11794 , https://data.commoncrawl.org/contrib/datacomp/DCLM-baseline/index.html
- Nemotron-CC paper + CommonCrawl distribution + v2.1 license: https://arxiv.org/abs/2412.02595 , https://data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/index.html , https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1
- RedPajama-V2 card: https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2
- RefinedWeb card + paper: https://huggingface.co/datasets/tiiuae/falcon-refinedweb , https://arxiv.org/abs/2306.01116
- SmolLM-Corpus card (fineweb-edu-dedup, cosmopedia-v2, python-edu): https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus
- The Stack v2 card + StarCoder2 paper (dedup, train splits, terms): https://huggingface.co/datasets/bigcode/the-stack-v2-dedup , https://arxiv.org/abs/2402.19173
- StarCoderData card: https://huggingface.co/datasets/bigcode/starcoderdata
- SmolLM2 paper (web ablations Table 1, staged mixes, SmolTalk recipe): https://arxiv.org/abs/2502.02737
- Smol-SmolTalk / SmolTalk cards: https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk , https://huggingface.co/datasets/HuggingFaceTB/smoltalk
- Tulu-3-SFT-mixture card (license note, per-source table): https://huggingface.co/datasets/allenai/tulu-3-sft-mixture
- UltraChat-200k API record (MIT, splits): https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
- OpenHermes-2.5 card + license discussions 9/15: https://huggingface.co/datasets/teknium/OpenHermes-2.5
- WildChat card (ODC-By relicense, content-update changelog): https://huggingface.co/datasets/allenai/WildChat-1M
- SmolLM blog (Python-Edu ablation): https://huggingface.co/blog/smollm
- Local: `research/NEXT-MODEL-DATA.md`, `research/TERNARY-COST.md`,
  `src/dormouse_train/data/minhash.py`, `tools/build_sft_posttrain_fix2.py`,
  `tools/build_sft_posttrain_fix3.py`, `tools/agentic/tasks.py`, owned manifests
  listed in §1, HF API records (license/gated/sha-prefix) fetched 2026-12-11.
