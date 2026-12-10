# The 10k engine: the shipping stack fits, bloat does not

Date: 2026-12-10. Status: **decision, for approval**. Scope: `train/src` (`dormouse-train`).
**The engine is capped at 10,000 code lines because fewer lines means fewer places for a claim to diverge from the code, which is the failure this project has hit nine times this month. The cap is not a style rule; it is a correctness rule.** The ledger itemises seven broken measurements (`NEGATIVE_RESULTS.md:7-20`) and 14 buried mechanisms with no journal (`research/09-negative-results.md:15-18`).

## 0. The route

| | code lines |
|---|---:|
| `train/src` today (measured, 107 files; owner's snapshot 20,951) | **21,054** |
| shipping stack, budgeted in §1 | **9,806** |
| deleted: non-shipping modules + trims (§2) | 11,248 |
| headroom under the cap | 194 |

10k is `train/src` only. With `core/src` 616 and `kernels/src` 5,800 (after the kernel-line collapse) the shipped engine is ≈16.2k, not 10k. Say that in the deck.

## 1. The shipping stack fits in 9,806

Every item below ships; none is cut. Budget per file, sum per capability.

| capability | files and budgets | lines |
|---|---|---:|
| KDA/KDA/GQA attention + stack | `model` 460, `block` 230, `kda` 320, `gqa` 220, `projections` 99, `scalars` 18, `kda_fla` 36, `embed` 54, `fused` 150, `clamp` 30, `loss` 118 | 1,735 |
| ternary 2-bit weights + TSCT FFN | `quant` 300, `hbit` 85, `lowbit_mm` 320, `lowbit` 120, `packed` 180, `tsct` 150, `hybrid_ffn` 75 | 1,230 |
| delta experts | `delta` 62 | 62 |
| one pass | `loops` 170 | 170 |
| nvfp4 activation store | `actstore` 140 | 140 |
| CUDA graph | `graph` 310 | 310 |
| Muon + 8-bit Adam + per-param clip | `muon` 280, `eightbit` 520, `eightbit_triton` 108, `step` 135, `gradclip` 170, `paramtail` 150, `paramtail_triton` 150, `optim/__init__` 18 | 1,531 |
| BPB eval | `bpb` 120, `eval/sft` 46 | 166 |
| checkpoint/resume + code identity | `checkpoint` 320, `resume` 160, `code_identity` 160 | 640 |
| SFT: frozen table + replay | `sft` 220, `replay` 75, `eos` 110, `bin` 110, `manifest` 200, `tokenizer` 32, `format_head` 40 | 787 |
| one serve path | `serve_openai` 120, `decode` 270, `generate` 75 | 465 |
| config + CLI + preflight | `config` 190, `config_load` 240, `config_validate` 280, `preflight` 180, `cli` 140 | 1,030 |
| trainer loop | `trainer` 450, `schedule` 120, `ema` 110, `wiring` 140, `gate` 120, `health` 60, `freeze` 55, `stopflag` 45, `rate` 25, `gpulock` 100, `bits` 50, `model_loss` 240 | 1,515 |
| plumbing | `model/__init__` 21 + 4 `__init__` | 25 |
| **sum** | | **9,806** |

A file over budget is split only if the split deletes a branch; otherwise the feature is cut. Budgets trim duplication and dead state inside a capability; the capability's path stays. Examples: `config_validate` 982→280, `trainer` 804→450, `model` 745→460, `loops` 610→170, `config_load` 507→240.

## 2. What is cut is bloat, not capability

These mechanisms do not ship. Deleting their code removes lines, not functions. The cut is 11,248, not the previous draft's 11,137: 8-bit Adam (661) and SFT replay (75) were wrongly counted as arms, and they ship in §1.

### A. Whole modules, 7,023 lines

| what it is | files (lines) | why it is not the stack |
|---|---|---|
| addressable memory bank | `slots` 392, `keystore` 557, `coded_facts` 502, `memory_ffn` 203, `memory_rows` 124, `memory` 70 = **1,848** | the NIAH baseline was self-copy: with the answer appended the model scored 6/8; with the fact sentence deleted, still 6/8; answer removed, 0/8 (`train/research/NIAH-FIX-RESULTS.md:1-20`). No production key. |
| FP4 compute arms | `fp4_bwd` 407, `ivf` 137, `patch` 199, `pyramid` 153, `parallax` 101, `local` 84, `scan` 85, `vision` 32 = **1,198** | 4-bit compute is a different function: 11.5% L2 per projection, 3.42 nats on the diverged 100M checkpoint; `lowbit_mode = "off"` (`production.toml:23-26`). The nvfp4 *store* ships and is in §1. |
| adaptive compute | `selfcost` 304, `passes` 184, `passsignals` 138, `mtp` 154, `mod` 118, `mor` 174, `token_merge` 110, `tape` 151, `scratchpad` 40 = **1,373** | 100M adaptive compute gives no training-FLOP win (`eff-arch/10-adaptive.md:45-53`); "Не брать: MoR …, token merging …, cascades"; none has a journal. |
| self-modification, steering, spectral | `selfmod` 463, `steering` 154, `spectral` 172 = **789** | not in the shipping stack; `loop_spectral = 0.0` because "the bound is what made the loop blind" (`production.toml:41`). |
| optimizer arms | `adana` 175, `flip` 247, `rowlr` 107 = **529** | Muon + 8-bit Adam ship; Adana, FlipOpt and row-LR are experiment arms. |
| eval / post-train extras | `abstention` 402, `verifier` 157, `es` 160, `reward` 59 = **778** | production eval imports only `eval/bpb.py` (`trainer.py:32`); EGGROLL and abstention are not in the stack. |
| data dedup / grounding | `minhash` 87, `grounding` 82 = **169** | the 2B corpus is built; these are one-off batch builders. |
| MoE arm | `moe` 164 | not the shipping capacity mechanism; its quality A/B is blocked (`09-negative-results.md:43`). Delta experts are the shipping arm. |
| dev tools | `turing` 119, `pass_sweep` 55, `posttrain/__init__` 1 = **175** | no importer, no Makefile target. |

**7,023.**

### B. Trims of shipping files, 4,225 lines

| file | today → budget | cut | file | today → budget | cut |
|---|---:|---:|---|---:|---:|
| `config_validate.py` | 982 → 280 | 702 | `decode.py` | 384 → 270 | 114 |
| `loops.py` | 610 → 170 | 440 | `config.py` | 298 → 190 | 108 |
| `trainer.py` | 804 → 450 | 354 | `model_loss.py` | 340 → 240 | 100 |
| `model.py` | 745 → 460 | 285 | `graph.py` | 409 → 310 | 99 |
| `config_load.py` | 507 → 240 | 267 | `quant.py` | 390 → 300 | 90 |
| `lowbit_mm.py` | 568 → 320 | 248 | `bits.py` | 137 → 50 | 87 |
| `preflight.py` | 332 → 180 | 152 | `kda.py` | 395 → 320 | 75 |
| `packed.py` | 311 → 180 | 131 | `data/sft.py` | 287 → 220 | 67 |
| `checkpoint.py` | 443 → 320 | 123 | `resume.py` | 221 → 160 | 61 |
| 31 smaller trims (`gradclip` 38, `code_identity` 49, `gpulock` 39, `paramtail_triton` 46, `muon` 45, `fused` 41, `gate` 24, `wiring` 26, `schedule` 25, `ema` 28, `actstore` 21, `bpb` 22, …) | 5,037 → 4,315 | 722 | — | — | — |

**4,225.**

## 3. What the cut costs

**Nothing that ships.** The shipping stack is 9,806 lines, all of it kept. The 11,248 deleted lines are code for mechanisms that are off (`lowbit_mode`, `loop_spectral`, the memory keys), dead (the NIAH echo, the unbuilt arms), or measured not to pay (eight passes: six saturate at two and diverge at six, `production.toml:4-6`). Deleting them removes code for things that do not ship, which is the definition of bloat.

The only stack item whose feature shrinks is the loop runner, 610 → 170. That is not a lost capability: one pass is the shipping value, and the multi-pass machinery only serves a config value measured not to pay. If eight passes are wanted again, the runner takes the branch back; the config is refused by name until then.

**Honest caveat**: ~2,900 of the 11,248 lines (the memory bank, FP4 compute, the spectral bound, the 8-pass path) rest on a measurement this repo made; the other ~8,400 rest on owner authority. They are still code for things that do not ship; if a use appears, those mechanisms return as branches, not flags.

**Three deck claims are already false and must be corrected either way**: "A4" (production: off, 3.42 nats), "KDA/DSA 3:1" (production: `["kda","kda","gqa"]`), "1,775 BPB" (an old `app/` run; the new engine has no 2B journal). A 10k engine that repeats them is not measurable; the deck must match the code.

## 4. Order

| class | what | why |
|---|---|---|
| **Safe today** — key off or no importer | §2A in full; §2B for `bits`, `packed`, `config_validate`, `config_load` | no production key, no importer; a production logit cannot move |
| **Compare logits first** | `loops.py` 610→170, `lowbit_mm` 568→320, `quant` 390→300, `model` 745→460 | arithmetic or dispatch is touched; require a 20-step logits diff of 0 on `production.toml` |
| **Changes behaviour** | removing config keys from the schema | an old config with `slots`, `keystore`, `loop_passes > 1`, `lowbit_mode = "nvfp4"` must be **refused by name** (`LoudError`, `core/src/dormouse_core/errors.py:32`), not silently ignored |

## 5. References, compressed

| practice | artifact | buys | costs |
|---|---|---|---|
| Library split by role | `libavutil/Makefile:4` (`HEADERS`), `MAINTAINERS:77-100`; libavcodec 1,021,212 lines vs libavutil 111,160 | installable surface, one owner | six version streams for 1.8M lines |
| CLI as the only shipped consumer | `fftools/Makefile:1-5`; 32 `fftools/*.c` + 25 `tools/*.c` include `libav*` | CLI changes without ABI risk | "only consumer" is false: dev tools use it too |
| ABI policy | `doc/developer.texi:627-771`; one line per change in `doc/APIchanges` | callers never break inside a major | deprecation cycles |
| Targeted fuzzing | `tools/target_{dec,dem,enc,bsf,swr,sws}_fuzzer.c` | hostile input is a bug, not a CVE | one target here (`.bin`), not six |
| MAINTAINERS + review | FFmpeg 665 lines/19 sections; kernel `MAINTAINERS` 31,011 lines/4,499 `M:`; `submitting-patches.rst`; `2.Process.rst:256-303` | written owner and rules | needs many humans; `-next` is impossible for one |
| checkpatch / dead code | `scripts/checkpatch.pl` v0.32, `IF_0` at `:6494`; `coding-style.rst:1179-1183` "if … *always* goes unused, delete it" | style and dead code are mechanical | nothing semantic. No "no dead code" heading exists; cite these two lines |
| AnomalyCo: Rust parity + credential split | `psychoscript/.github/workflows/ci.yml:34-40`; `release.yml:1-14` | the port cannot drift; a compromised build cannot publish | a generator per port; hosted env, OIDC |
| Agent scope per package | `psychoscript/AGENTS.md:3-5,19`; `opentui/AGENTS.md:15-18` | scope without a meeting | prose that must stay true |

Does not transfer: mail review, sign-off, `-next`, Kconfig, six fuzzers, a 665-line MAINTAINERS.

## 6. Tree and gates

```
dormouse2/                 container
├── core/       dormouse-core     config, counters, errors, registry. stdlib only.
├── kernels/    dormouse-kernels  Triton + anchors + one adapter (engine/ collapsed, −2,000 PROJ).
├── train/      dormouse-train    the 10k engine: data, model, optim, train, eval, corpus, harness, api.py, cli.py.
├── runtime/    dorm-runtime      Rust: loader, packed kernels, thread pool. No Python, no torch.
├── research/   evidence          one dated file per question; 730 → ≤40.
├── lab/        publication       deck, site, contest. No imports, no tests.
└── app/        archive           frozen reference + `dorm` CLI until parity.
```

MAINTAINERS, 11 lines: `core/`, `*/api*.txt`, `.github/` human-only Frozen; `kernels/src/` Frozen; `train/src/{data,model,optim,train,eval}/` Maintained; `train/src/{corpus,harness}/` Maintained, imports `api.py` only; `runtime/` Maintained; `app/` Obsolete; `research/`, `lab/` Odd fixes.

Gates already mechanical: 660-line ratchet (`train/tools/file-size.sh:34-35`, only falls), ruff/mypy, host-sync ban (`anti_slop.py`), frozen API (`core/.github/workflows/ci.yml:119-140`), counters or the run refuses. Three new: import edges (40-line AST test), `Verified:` commit trailer (FFmpeg `check_commit_msg.sh:25-40`), dead-code ratchet (`if False:` banned, `# type: ignore` only falls; `checkpatch.pl:6494`).

## 7. Language, in lines

| part | language | lines | why fewest |
|---|---|---:|---|
| runtime | Rust | 1,079 C++ today | Python would be ~300 lines but needs torch and is 10-50× slower; Rust is the only one-binary option. Port 1,100-1,400 `PROJ` |
| train engine | Python | 21,054 → 9,806 | a Rust trainer is 2-3× the lines and loses autograd |
| kernels | Python + Triton | 7,817 → 5,800 | a Rust/CUDA port adds ~15k lines and loses `custom_op`/autograd |
| core | Python | 616 | frozen |

Rust must beat 2,503.9 tok/s, hash-identical greedy output (3 prompts × 128 tokens), and fuzz the `.bin` clean for 10 min. It buys safety in the loader and one toolchain, not speed: 7,409,664 bytes/token (`RELEASE_NOTES.md:27`) = 18.55 GB/s at 2,503.9 tok/s, and 8 threads buy 19% over 4.

## 8. Migration

| # | step | proves it | h |
|---|---|---|---:|
| 1 | Maintenance sentence into `AGENTS.md`; import-edge test; `Verified:` trailer | `make check` green; a planted violation fails | 3 |
| 2 | Cut §2A | each name gone; `dorm plan` unchanged; 20-step logits diff 0 | 12 |
| 3 | Trim §2B | 20-step logits diff 0 on `production.toml`; BPB ±0.01 | 16 |
| 4 | One kernel line | 16 seeded steps diff 0; counters equal; `api-freeze.txt` unchanged | 8 |
| 5 | Config refusal for removed keys | old configs fail with `LoudError`, not a silent default | 4 |
| 6 | Tools → `corpus/`, `harness/` modules | `python -m … --help` per kept job; no `tools/` string in Makefile/CI | 12 |
| 7 | Delete `app/` | 404M heldout BPB and regression band match | 2 |
| 8 | Rust runtime | tok/s ≥ 2,503.9; sha256 parity 3×128; fuzz clean | 40 |

97 h. Nothing here touches the training path before the demo except step 1.

## 9. Open questions

1. **Is the cap met? Yes: 9,806, with 194 lines of headroom.** Every shipping item in §1 is inside that number; the 11,248 deleted lines are bloat, not capability.
2. **Do the cuts hold?** The owner owns the call for the ~8,400 lines without a passing measurement (§3). The safe class is defined by `production.toml` keys and importers, so a wrong cut shows up as a refused config or a red logits diff, not a silent change.
3. **The deck must change three claims** (§3) before the engine does; otherwise the 10k engine is measurable and the deck is not.
