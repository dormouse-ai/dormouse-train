# NARROW-MODELS-PORTFOLIO: what else one 16 GB card can build with an honest edge

Date: 2026-12-18. Read-only design; this file is the only artifact written. No GPU, no code edit, no git.
Tags: **MEASURED** = repo artifact/journal this lab; **ESTIMATE** = arithmetic from measured inputs;
**PAPER** = cited primary, not reproduced; **DESIGN** = proposal or unbuilt.
Card: RTX 5070 Ti 16 GB (729 GB/s), EPYC 7443 48 threads, 125 GiB RAM (106-115 free), 59 GB disk free
(58 avail). Sibling `IMAGE-GEN-16GB.md` was searched for in the repo and /tmp/opencode and is absent;
section (g) is written from local evidence only.

## 0. Shared constants used for every estimate

| quantity | value | tag |
|---|---:|---|
| 650M train | 9,146 tok/s, 8,192 tok/step, 0.895 s/step, 790M tok/day, 32.9M tok/GPU-h, peak 10.07 GiB | MEASURED |
| 400M / 191M train | 19,137 tok/s / 25,340 tok/s = 68.9M / 91.2M tok/GPU-h | MEASURED |
| memory law | static 7 B/param, peak ~16.6 B/param at 8,192 tok/step: 16 GB ceiling ~0.96B; 59 GB disk holds ~2 checkpoints + 10B-token bin | MEASURED |
| 650M decode | batch-1 180-450 tok/s (0.4 GB weights / 729 GB/s at 10-25% lowbit eff); 400M graph 241.8 tok/s; batched aggregate 2-5k tok/s (anchor 3k) | ESTIMATE / MEASURED |
| host wall | tokenizer 152,442 tok/s single-core; 10B tokens 30-60 min at 24-48 workers; network 1.18 MB/s/HF connection (1 GB = 14 min, 10 GB = 2.4 h) | MEASURED / ESTIMATE |
| local text | 0.32B-token bin; heldout 230,195 tokens; 288 agent tasks (238 train/50 heldout); 4,320 round + 1,018 bonsai-clean trajectories; 200-item bench slices (GSM8K/MMLU/ARC/HellaSwag); exact arithmetic verifier; 323 .py / 109k lines of owned code | MEASURED |
| local image | 1.6 GB OCR page smoke (6,000+500, 512x512); 542 MB OCR strips (16k train + 512 seen + 512 unseen, 512x64); ~338 owned PNGs total, no natural-image corpus | MEASURED |
| local facts | CodedFacts synthetic ladder to 1M facts (3.80 B/fact; store 3.61 MB at 1M, dim32); no real-text triples corpus | MEASURED |
| absent | audio files (0), TTS binaries/libs, natural images/captions, SWE-bench, real linker corpus, 10B pretrain corpus | MEASURED |

## 1. Portfolio (a)-(h)

### (a) Verifier / reward model for math and code

- **Data:** local exact checkers: `train/tools/verified/verify.py` (arithmetic/sort/string/program mutation-tested), agent oracle+checker on 288 tasks, 200 GSM8K items; public full GSM8K (8,792, MIT), HumanEval/MBPP (MIT/Apache) are small downloads; synthetic corrupted traces cost CPU only. Exact checker labels are 100% correct by construction.
- **Params / share:** shared frozen 650M features + 1-5M scorer/PRM head, or standalone 20-50M classifier. Current policy forbids a learned judge/PRM in the loop: exact checkers only, biased verifier 1% vs 71% [PAPER arXiv:2612.10167]; RLVR entry gate failed (pass@8-pass@1 = 0 pts; pass@1 6% legacy, 34% fix3) [MEASURED].
- **Data build / GPU-h:** 100k traces x 256-512 tok = 26-51M tok at oracle 9.2-9.4 docs/s = ~1-3 h single-stream CPU [MEASURED/ESTIMATE]. Frozen-feature head 0.5-2 GPU-h; standalone 50M on 1B tokens ~2.8-5.6 GPU-h at 50-100k tok/s [ESTIMATE].
- **Gate / kill:** if ever built, rerank 500 held-out (1 correct + 4 checker-mutated) pairs at AUROC >= 0.95 AND beat exact checker at equal or lower wall (impossible for outcome accuracy). Kill before start: exact checker is output-exact and ~ms CPU; learned judge/PRM banned in AGENT-MODEL-PROGRAM §6; process reward has no live group to learn from while gap = 0.
- **Expected value:** negative/low. The verifier already exists and is free; a neural reward model adds exploit surface and bias. Only revisit as a step-credit head if RL-1 passes (train pass@1 >=20% AND gap >=10 pts), which is currently false [MEASURED].
- **Verdict:** NOT worth doing.

### (b) Embedding / entity-linking / retrieval model (LBS, CodedFacts)

- **Data:** local synthetic CodedFacts ladder (1k/20k/200k/1M facts; `tools/memory_link_probe.py`, `model/coded_facts.py`); no real-text corpus. Real arm needs >=100k Wikidata triples (CC0; download small, extraction/linking pipeline dominates) only after G1+G2 [MEASURED/DESIGN].
- **Measured linking:** IDF char 3-5gram centroid: canonical/reversed/middle 1.000, typo 0.993-0.999, abbreviation 0.041 (1M) to 0.074 (200k), paraphrase 0.678-0.690; abbreviation ceiling ~1/21 shared `F. Last` at 100k entities, not linker capacity; controls shuffled 0.0005, leak 0/2000 [MEASURED]. Gradient dual encoder 3.67M params: typo 0.9995 (+0.5 pt), abbreviation 0.012 (-6.2 pt), paraphrase 0.670 (-2.0 pt), 1,002 s CPU for one point -> rejected [MEASURED].
- **Params / share:** IDF inverted index = 0 learned params (standalone); optional decoder-side scorer/pointer head 1-5M on frozen 650M features (Stage 2, not a new embedding net). No standalone embedding model justified.
- **Data build / GPU-h:** Stage 1 store+index+4k mentions x 4 classes x K sweep = minutes CPU, **0 GPU-h** [MEASURED 94 s full ladder]. Stage 2 <=10 GPU-h (cap 50) to cache frozen 650M features and train a small head; prior synthetic 17x sweep 0.10 GPU-h [MEASURED/DESIGN].
- **Gate / kill:** G1 candidate recall@K >=0.99 on canonical/typo/abbrev/paraphrase at K<=32 (abbrev cap 64, nonzero coverage >=0.99); G2 exact-read end accuracy >=0.95 canon/typo, >=0.90 abbrev, >=0.85 paraphrase, within 5 pts of oracle, accepted wrong-link <=0.02; G3 break-even <=2,000 canonical and <=7,000 paraphrase words, >=10x token-to-50% at 200k; G4 lookup+rerank <=1% block FLOPs and <=5% wall; G5 multi-token >=90% of one-token. Kill: K1 paraphrase K<=64 or abbrev K<=32 fails (stop before any GPU); K2 abbrev <0.50 at 200k or gain over top-1 <+0.30 (kill general linker); K3 >20% block wall or >10% throughput loss; K4 seed-2/controls fail.
- **Expected value:** only measured positive line. Break-even 1,745 canonical facts / 5,682 paraphrase facts (5,822 with gradient p=0.670) [ESTIMATE from measured curves]; 17-26x token reduction at 20k facts; keyed/canonical memory is near-exact, paraphrase fails the 0.85 gate without context cues, abbreviation has no break-even (p<=0.5 ceiling). It buys knowledge storage, not reasoning or code/math. Worth the cheap CPU gate; not a broad capability claim.
- **Verdict:** CPU-gate now; optional small scorer head only after G1 (and G2).

### (c) OCR / document-parsing specialist

- **Data:** local synthetic only: `train/data-ocr-smoke` (1.6 GB, 6k train + 500 val, 512x512 grayscale pages, file-disjoint) and `train/runs/ocr_specialist/data` (542 MB, 16k train + 512 seen + 512 unseen lines 512x64, 26 train fonts / 9 unseen fonts); generators local; owned code text renders source lines. No external scan corpus; public IAM etc. licences vary and were not bought. Native page generator: 39.6 img/s; strip lines ~117-219 img/s [MEASURED].
- **Params / share:** OCR v6 strip8 shared-stack 2.08M params, ckpt 8.3 MB, standalone (not 650M). Native 650M route would add 3.15M bf16 tower + 256 tokens/image, gated separately (P1/P2 in MULTIMODAL-V1-SPEC); page tower v2 failed (real 3.807 vs blank 3.808 / shuffled 3.807, exact 0 at 2000 steps) and patch16 smoke 0/500 exact, TF delta 0.01 nat [MEASURED].
- **Data build / GPU-h:** 100k lines 10-15 min render, ~3.2 GB; 20k pages 8.4 min, 4.9 GiB [MEASURED arithmetic]. v6 25,600 steps ~20 min GPU (0.33 GPU-h); larger 10-20M conv-stem encoder 2-5 GPU-h estimated, data path exists.
- **Gate / kill:** v6 unseen CTC exact 9.57%, CER 0.434; AR 20.7% / 0.413; stripCE seen/unseen frozen 90.1% / 80.2% across 6,400->25,600 steps (CER exponent -0.028) [MEASURED]. External bar Tesseract unseen 38.7% exact / 0.213 CER at 0 GPU-h, zero training [MEASURED]. Gate must be: unseen-font val500 exact >=80% AND CER <0.40 to beat own v6, and to claim a product edge exact >=39% AND CER <0.213 to beat Tesseract. Kill: if after 2x steps/CER slope <=0.05 per doubling, or unseen CER >=0.30 after 2-5 GPU-h, or never beats Tesseract. Representation limit is the strip8 linear encoder at 2.08M; next lever is a larger conv-stem encoder, not more steps.
- **Expected value:** negative for general OCR; Tesseract is 4x better exact on unseen fonts and free on CPU. Narrow edge only for a specific rendered-page domain where Tesseract underperforms (Tesseract seen 57.8%/0.121 still above v6), and only after an architecture change passes the external bar.
- **Verdict:** NOT worth doing as a general OCR model; use Tesseract for parsing, keep synthetic OCR renderers for data.

### (d) Code repair / fix_test specialist

- **Data:** local 288 agent tasks: fix_test 26 train / 4 heldout; measured fix3 baseline resolves 0/4 heldout fix_test (n=4 is uninformative: 95% upper ~49%) and shell 0/18; core50 17/50 = 34% legacy fix3 [MEASURED]. Owned code 323 .py / 109k lines; own-oracle scripted solver 9.2-9.4 docs/s single-stream (effective unique 0.3-1.8 docs/s). Planned repo-scale 2-10 file generator (40 heldout) does not exist yet; no SWE-bench locally; public SWE-smith 50k instances cost $1,360 or procedural free [MEASURED/PAPER].
- **Params / share:** SHARES the 650M backbone via SFT/adapter (v3 base re-baseline mandatory; legacy numbers are 12L d768). Standalone 20-100M code specialist rejected: local code is ~1M tokens, public StarCoderData needs HF token (401 unauthenticated measured), and 7B SWE-smith gets 15.2% / 8B Nemotron 13% -> at 650M expect low single digits [PAPER].
- **Data build / GPU-h:** build AST bug generator + hidden tests (CPU engineering, largest cost) then 10k instances ~1.5-9 h single-stream CPU, parallel on 48 threads; store ~0.1-1 GB. Train 2M-token pilot arm ~0.1 GPU-h pure (2-5 with eval/rollouts); 10M tokens 0.3 GPU-h/epoch; 2-3 rejection rounds cap 12 GPU-h; total ~10-20 GPU-h [ESTIMATE from AGENT-MODEL-PROGRAM S2/S3].
- **Gate / kill:** pre-register n>=100 heldout fix_test/repo tasks with hidden tests exit 0 (SE <=5 pts); pass fix_test >=50%, repo-scale >=30%, and >=+10 pts over base/fix3 with paired McNemar; base BPB delta <=+0.02. Kill: <+10 pts, format >=85% but resolved <20/50 (composition thesis dead), rejection accept <5%, or gains only on train identities.
- **Expected value:** medium, narrow. Single-file or 2-10-file test-driven repair with execution-verified data is the strongest agent skill bet, but it is an SFT/adapter on the 650M backbone, not a separate narrow model; general SWE is out of reach at 650M.
- **Verdict:** worth doing only as a shared-backbone skill arm inside the 650M program.

### (e) Tool-use router / small skill heads

- **Data:** local 288 tasks + oracle metadata; 7-tool protocol {shell, read, write, edit, glob, grep, list}; shell failures measured: 14/18 repeat-loop guard, 16/18 never read the task's named input, 14/18 hallucinated paths, 0/18 used ls/glob/list; valid calls 90.3% pre-fix3 (format, not agency); tool-selection stratum (30) is planned, not built; optimal-tool labels can be synthesized by rules/oracle on CPU [MEASURED/DESIGN].
- **Params / share:** rule-based router first = 0 params; learned option standalone 1-10M classifier (hashed ngram/linear baseline) or small head on 650M features.
- **Data build / GPU-h:** <1 CPU-h for 10k-100k synthetic (prompt -> optimal tool) pairs; need >=100 heldout tool-selection tasks. Train 5-10M model <=0.5-2 GPU-h; eval CPU.
- **Gate / kill:** heldout n>=100 optimal-tool agreement >=85%, first productive action <=2 calls, valid call+schema >=99%, repeat identical <=5%; must beat rule-based router by >=5 pts paired. Kill: rule baseline already >=85% (do not train), or learned router <+5 pts over rules, or no heldout gain. Never gate on valid-call rate alone.
- **Expected value:** low. Measured failures are prompt grounding, missing input reads and zero error recovery, which a router cannot fix; harness hints (repeat-call hint, schema error turn, forced list/glob before write) are free and should be tried first. A tiny learned router only earns a slot if rules leave >=5 pts on the table.
- **Verdict:** rule baseline first; learned router conditional, low EV.

### (f) Audio ASR / TTS

- **Data:** zero local audio files; no TTS installed (espeak/espeak-ng/festival/flite/piper/pico2wave absent; torchaudio/librosa/soundfile/scipy/whisper/encodec absent); ffmpeg present; numpy DTMF tone synthesis 2,878 utt/s measured. Public speech: LibriSpeech train-clean-100 ~6.3 GB, 100 h, CC-BY-4.0 -> 1.5 h download at 1.18 MB/s; Common Voice tens of GB (does not fit 59 GB disk easily); LJSpeech 2.6 GB public domain for TTS -> 37 min download, but needs forced-alignment tooling/install. Audio design: 16 kHz mono log-mel 80 bins, 25 ms/10 ms hop, patch 10 frames x 16 bins = 50 tok/s (180k tok/h, 4.5% of 4M stream; 2048 window = 40.96 s) [MEASURED/DESIGN].
- **Params / share:** standalone small streaming CTC/encoder 10-50M, or mel-patch stream into the shared 650M only after image gates (MULTIMODAL decision); TTS acoustic model + vocoder 20-100M standalone. No pretrained weights vendored.
- **Data build / GPU-h:** DTMF 12k triples = 36k tones in ~4-14 s render; mel extraction unmeasured. LibriSpeech 100 h = 18M mel tokens; 20M CTC model train ~0.5-2 GPU-h [ESTIMATE], WER gate unmeasured. TTS 5-20 GPU-h estimate and quality far below pretrained.
- **Gate / kill:** DTMF triple exact >=95% (pitch jitter diagnostic) is only a mechanism smoke, not speech. Honest speech gate: held-out LibriSpeech test-clean WER <=10% without external pretrained model, or TTS ASR-roundtrip WER <=5% plus MOS, both need installs/data. Kill now: no local audio, no TTS, no audio libs; a DTMF-only pass cannot license ASR/TTS claims; no GPU spend before tier-1 speech corpus exists.
- **Expected value:** zero now. Use external pretrained ASR/TTS (Whisper/Piper) as tooling, not training targets.
- **Verdict:** NOT worth doing.

### (g) Image generators

- **Data:** no natural-image dataset, no image-caption pairs, no local diffusion code/weights; owned images are ~338 PNGs total (wt/site 23, train/docs 5, root decks/demos 10), diagnostic only. Public Openverse CC0/CC-BY requires multi-GB downloads and licence audit on 59 GB free disk; sibling `IMAGE-GEN-16GB.md` was not found in repo or /tmp/opencode [MEASURED].
- **Params / share:** standalone DiT/UNet 100M-1B + external frozen VAE/text encoder; or LoRA/fine-tune 10-100M over a downloaded open base (base weights 2-7 GB, 0.5-1.7 h at 1.18 MB/s, disk tight).
- **Data build / GPU-h:** natural stream 10 GB = 2.4 h download, but 59 GB holds only a few thousand raw images plus latents; from-scratch training needs 10^3-10^5 GPU-h depending on target and 100M+ images [PAPER/ESTIMATE], far beyond 720 GPU-h in 30 days on one card. LoRA on 5k images 5-20 GPU-h but cannot beat its own base model.
- **Gate / kill:** no honest gate passable from local data; a LoRA arm must beat its free pretrained base on held-out FID/CLIP alignment on a real domain set, otherwise kill before start. Synthetic pages/charts are already rendered by PIL at 39.6 img/s, no ML needed.
- **Expected value:** negative. Not a training target on this card; use PIL/matplotlib for synthetic images and external open weights for generation if ever needed.
- **Verdict:** NOT worth doing.

### (h) Others found

**h1. Speculative-decode draft model (standalone 30-60M).**
- Data: same frozen tokenizer/bin; local 0.32B tokens now, 10B corpus planned; 0 extra licence/build if tokenizer freeze (32k vs 64k unresolved) is shared [MEASURED/DESIGN].
- Params/share: standalone 30-60M draft with same vocab (not weight-shared; optional early-exit is an alternative); estimated 60-100k tok/s training.
- GPU-h: 0.32B tokens/epoch = 0.9-1.8 h at 60-100k tok/s, 3 epochs 2-5 GPU-h [ESTIMATE]; on 10B tokens 28-46 h/epoch, so train on 2-3B subset or after corpus is built.
- Gate/kill: greedy exact match with 650M target 100% on 256 prompts; at k=4 and draft cost c<=0.15 target steps, alpha>=0.65 gives accepted 2.53 tokens / 1.6 cost = 1.58x arithmetic; require measured end-to-end >=1.3x tok/s at batch-1 and >=1.2x at batch-8. Kill alpha<0.55 (arithmetic 1.32x ceiling) or measured <1.15x or any output mismatch.
- EV: medium/conditional. 650M batch-1 decode 180-450 tok/s [ESTIMATE], batch aggregate 2-5k tok/s; agent turns are short (192 new tokens), so gains matter mostly for batch-1 interactive/long generation; cheap test if 10B corpus exists. Standalone, shares data only.

**h2. Safety/refusal classifier (standalone 1-50M).**
- Data: none local; public WildGuard/ToxicChat licences/contents not audited here, synthetic jailbreak/policy pairs cheap CPU but weak. Params 1-50M, GPU-h <1, data build ~1 CPU-day.
- Gate/kill: on >=500 held-out real prompts recall unsafe >=0.90, precision >=0.95, false refusal <=2%, must beat deterministic deny-list+bwrap policy. Kill if rules match or no real harm benchmark; current harness uses bwrap/allowlist (exact policy, not a model). EV low; skip unless a measured harm failure names it. Standalone.

**h3. Episodic-memory embedding model (subset of b).**
- Local KeyStore in-window only: unweighted mean-pool keys recall@1/@5 = 0.000; IDF-weighted stand-in 1.000 @3.79% scan p=64; IVF on isotropic Gaussian 0.766; pretrain BPB gain -0.0216 (1 seed, 0.0016 margin); cross-session gate not run [MEASURED]. No multi-session trajectory corpus. Gate: recall@1>=0.99 at <=5% wedge AND heldout task pass@1 +>=5 pts paired; kill if lexical IDF matches or no task gain. EV low until trajectory corpus exists; standalone or reuse (b) index.

**h4. GUI grounding pointer head (R45 synthetic).**
- Data local synthetic 20k train/2k val/2k test scenes at 512, regenerate 4x pixels; params ~1.99M encoder + cross-attn/heatmap/offset head, standalone; ~1-4 GPU-h. Prior 256/p16 probe label 0.187, zone-only text 0.094, center prior 0.011 [MEASURED]. Gates: label >=0.65, overall >=0.80, relational >=0.60, color >=0.90, guard covered hit >=0.90 / wrong click <=0.05; kill on G1 fail after 2000 steps or no beat of T1 OCR dump. EV low: synthetic-only, real screenshots absent. Standalone.

## 2. Top 4 ranked (what to actually test)

1. **(b) LBS / retrieval layer, CPU-first.** Only line with positive local measurements (1.000 canonical/typo; break-even 1,745 canonical / 5,682 paraphrase facts; 17-26x tokens at 20k facts). Spend 0 GPU-h on G1; only a G1 pass earns <=10 GPU-h Stage 2 for a small scorer head on frozen 650M features. Do not train a gradient embedding model; expected edge is narrow keyed memory, paraphrase/abbreviation gated out. Standalone index + optional head.
2. **(d) Code-repair skill on the shared 650M backbone.** Measured 0/4 fix_test and shell 0/18 make it the biggest agent gap; local oracle + AST generator + hidden tests fit CPU and ~10-20 GPU-h. Build AGENT-SUITE-v2 repo-scale (>=40 heldout) and n>=100 fix_test first. Gate fix_test >=50% / repo >=30% and >=+10 pts paired; kill on no lift. This is a backbone SFT/adapter, not a standalone narrow model.
3. **(h1) Speculative-decode draft, 30-60M standalone.** Cheap, independent speed line with an arithmetic gate (alpha>=0.65 at k=4 -> 1.58x; kill alpha<0.55 or <1.15x measured). Needs tokenizer freeze and a larger training slice than 0.32B to train properly; run after corpus build, 2-5 GPU-h pilot. Shared data/tokenizer only.
4. **(e) Tool router / harness skill head, rule baseline first.** Measured failure modes justify adding deterministic hints (repeat hint, schema error turn, forced list/glob) at 0 GPU-h. Train a tiny 1-10M router only if a frozen n>=100 tool-selection split shows rule agreement <85% and a >=5 pt learned gain; kill otherwise. Standalone or small head; low EV.

Conditional fifth: **(a) step-level verifier head** only if RL-1 passes (train pass@1>=20% AND gap>=10 pts); not now. **(c) OCR** only if a domain-specific Tesseract failure is measured and a conv-stem 10-20M encoder clears the 38.7%/0.213 external bar.

## 3. Explicitly NOT worth doing

- **A neural verifier/reward model for math/code:** exact checkers are output-exact and ~ms CPU; learned judges are policy-banned and measured biased (1% vs 71% [PAPER]); RL-1 gate failed (gap 0). Zero accepted loop, negative EV.
- **A standalone/new gradient embedding or linker model:** 3.67M dual encoder measured worse than IDF on abbreviation (-6.2 pts) and paraphrase (-2.0 pts) at 1,002 s CPU for one point; keep IDF/index + optional tiny head only.
- **A general OCR specialist:** v6 plateaus at 9.57% exact / 0.434 CER vs Tesseract 38.7% / 0.213 on unseen fonts; page tower failed mechanism at 0 exact; 2.08M strip8 is representation-limited. Use Tesseract.
- **A standalone code-repair LM:** local code 109k lines, 0/4 fix_test at 650M, 7B SWE-smith 15.2% / 8B Nemotron 13%; share the 650M backbone instead.
- **Audio ASR/TTS now:** zero local audio, no TTS/libs, only DTMF tones (which prove pitch binding, not speech); external pretrained tools only.
- **Image generators:** no natural images/captions/weights; 59 GB disk; from-scratch needs 10^3-10^5 GPU-h and 100M+ images; PIL already renders synthetic pages at 39.6 img/s.
- **Safety/refusal classifier:** harness bwrap/allowlists are exact; no local harm benchmark; low EV.
- **GUI grounding model:** synthetic-only prior label 0.187; no real screenshots; low EV.
- **Standalone draft model at large scale before corpus/tokenizer:** 0.32B local tokens under-train a 30-60M draft; do not spend GPU before tokenizer freeze and >=2B training tokens exist.
