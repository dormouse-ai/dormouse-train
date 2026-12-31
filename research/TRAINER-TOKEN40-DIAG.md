# TRAINER-TOKEN40-DIAG: M2 `token_bytes` refusal vs trainer SFT fixtures

Date: 2026-12-13. Scope: read-only trace on `wt-v3` (`origin/v3` = 2d9a17f, past the
7683cb8 in INTEGRATION-REPORT.md; the 3 failures are unchanged there). No code edits,
no probe run: load average was 34 rising to 40 on 20 cores, above the 35 threshold,
so this is trace-only per instructions. Disk guard (report-only): `df -h /home`
73G free of 464G (85% used); floor never approached, nothing cleaned.

## 1. The 3 failing tests and where token 40 comes from

INTEGRATION-REPORT.md:81,88-103: `tests/test_trainer.py` 18 passed, 3 FAILED, all with
`token 40 is not in the vocabulary` at `src/dormouse_train/data/sft.py:63`, via
`trainer.py:515` `_run_loop` -> `SFTBin.eval_bytes_per_token` (`sft.py:223`).

| test | file:line | entry |
|---|---|---|
| `test_mtp_trains_through_the_assistant_mask` | tests/test_trainer.py:126 | `sft_config` + `mtp_tokens=2`, `Trainer(...).run()` |
| `test_sft_run_masks_assistant_tokens_and_warm_starts` | tests/test_trainer.py:342 | `sft_config`, `Trainer(...).run()` |
| `test_an_sft_journal_bpb_divides_by_supervised_bytes` | tests/test_trainer.py:370 | `sft_config`, `Trainer(...).run()`, then calls `eval_bytes_per_token` itself at :376 |

All three share one fixture pair. `sft_config` (tests/test_trainer.py:309) hand-writes
the stream, it is not tokenized from text:

```python
pattern = np.asarray([6, 30, 7, 40, 41, 4], dtype=np.uint16)
np.tile(pattern, 100).tofile(data / "train.bin")
np.tile(pattern, 20).tofile(data / "heldout.bin")
```

`write_sft_tokenizer` (tests/test_trainer.py:291-300) builds a WordLevel tokenizer
with vocab `{"<|end|>": 4, "<|assistant|>": 7, "[UNK]": 0}` only. So 7 and 4 are the
marker ids the mask needs, and 6, 30, 40, 41 are unnamed filler ids. Token 40 is the
first supervised id: the assistant span supervised by the mask is `[40, 41, 4]`
(content after id 7 up to and including the end id 4). `eval_bytes_per_token` collects
exactly those supervised targets from `eval_batch` and hands them to `token_bytes`,
which looks up 40, gets `None`, and refuses.

## 2. Refusal logic, integrated and at f9c22f5

Integrated `token_bytes` (src/dormouse_train/data/sft.py:50-70, from M2 branch tip
5cac29f, commit 9527568):

- `:56-58` refuses if the tokenizer exposes no `id_to_token`.
- `:61-63` refuses when `id_to_token(int(token))` returns `None`:
  `_Refusal(f"token {token} is not in the vocabulary", "encode with it")`.
  `_Refusal` is `class _Refusal(LoudError, ValueError)` (data/bin.py:21), so it is
  both the loud error and the old `ValueError`.
- `:64-68` refuses when a stored piece contains a character outside the GPT-2
  byte-level alphabet. Otherwise it sums `len(piece)`, the exact byte count.

f9c22f5 version (`git show f9c22f5:src/dormouse_train/data/sft.py`): identical
semantics, plain `ValueError`. Unknown id: `raise ValueError(f"token {token} is not
in the vocabulary")`. No byte fallback, no skip, no UTF-8 invention. The comment in
f9c is explicit: a character outside the alphabet means the vocab does not store
bytes, and silently skipping it would undercount.

## 3. History: the tests passed at 2baf6a3, and why

Trace, no suite run:

1. At base 2baf6a3 there is no `token_bytes` in sft.py at all. `eval_bytes_per_token`
   computes `sum(len(self._tokenizer.decode([int(token)]).encode()) for token in
   tokens)`. The decode path has no refusal branch for an unknown id, so the minimal
   fixture vocab was silently absorbed. The fixture at 2baf6a3 is byte-identical to
   integrated (same pattern, same 3-entry vocab, verified via `git show`).
2. Commit a19823e (only 7 commits after 2baf6a3, on the f9c22f5 lineage; NOT an
   ancestor of 2baf6a3 or origin/v3) introduces `token_bytes` into the 2baf lineage,
   replacing the decode-sum, and in the same commit expands the trainer fixture vocab
   to `{"[UNK]": 0, "a": 6, "b": 30, "c": 40, "d": 41, "<|end|>": 4,
   "<|assistant|>": 7}`. Its message records the full suite green (1388 collected,
   0 failed). This is the canonical paired fix: prod refusal plus fixture vocab.
3. f9c22f5 descends from a19823e, so its fixture covers every pattern id and its
   `token_bytes` never sees an unknown id in these tests.
4. M7 (def16da) did not touch `sft_config` or `write_sft_tokenizer` (diff vs 2baf6a3:
   only 2 unrelated tests appended). M2 commit 9527568 says it preserves f9c22f5 APIs
   "incl. restored token_bytes" and restores `id_to_token` (data/tokenizer.py:46-48),
   but its file set (bin/sft/tokenizer + test_m2_data + test_sft_bpb) excludes
   tests/test_trainer.py. The pairwise-disjoint integration check in
   INTEGRATION-REPORT.md:40-41 therefore never flagged the cross-module fixture
   coupling: M2 assumed the f9c fixture, M7 assumed the 2baf fixture.

Conclusion: the 3 tests passed at 2baf6a3 (decode-sum, no refusal) and at f9c22f5
(token_bytes plus full fixture vocab). They fail only on the integrated tree, which
combines M2's restored refusal with 2baf's minimal fixture.

## 4. Options, ranked

### (a) Enlarge the fixture vocab in tests/test_trainer.py [CHOSEN]

Restore the a19823e vocab verbatim. Test-only, zero production change, zero BPB
denominator risk: production bins are encoded with the real tokenizer, every id is
in vocab by construction, and the identity `token_bytes == len(text.encode())` is
already pinned against tokenizer32k.json in tests/test_m2_data.py:138-142 and
tests/test_sft_bpb.py:35. This is exactly what upstream did when it introduced the
same refusal.

### (b) Fall back to UTF-8 bytes for unknown ids in `token_bytes` [REJECTED]

An unknown id has no stored string, so it has no UTF-8 bytes. Any fallback (0 bytes,
3-byte replacement char, len("[UNK]")=5) is an invented denominator. Callers of the
denominator on the integrated tree: `Trainer._run_loop`
(train/trainer.py:516-521) and CLI heldout eval (cli.py:183-189), both through
`SFTBin.eval_bytes_per_token`; M9's `heldout_bytes_per_token` (eval/bpb.py:25-33) is
the manifest/fallback path and does not call `token_bytes`, so it is unaffected
either way. Option (b) would silently rewrite supervised BPB denominators in trainer
and CLI whenever a bin and its tokenizer disagree, which is precisely the mismatch
the refusal exists to catch. It also contradicts f9c, a19823e, M2, and the repo rule
that a BPB denominator must never be silently wrong.

### (c) Use the real tokenizer32k.json in the trainer fixture [REJECTED]

`SFTBin.from_tokenizer` encodes the marker spellings with the fixture tokenizer
(data/sft.py:194-195), so swapping in the real BPE changes the marker id sequences
away from `[7]`/`[4]`, and the hand-written pattern `[6,30,7,40,41,4]` would no
longer form turns. Fixing that means generating the stream via
`encode_chat(render_chat(...))`, a larger rewrite of the fixture, slower, and it
duplicates coverage that tests/test_sft_bpb.py and tests/test_m2_data.py already
provide against the real tokenizer. Strictly worse than (a).

## 5. Patch sketch (integrated tree, test-only)

File: `tests/test_trainer.py`, symbol `write_sft_tokenizer`, lines 291-300.
Replace the 3-entry vocab with the a19823e dict (8 lines added, net):

```python
def write_sft_tokenizer(path: Path) -> Path:
    """A minimal vocabulary that names the two role ids the SFT stream uses."""
    inner = HFTokenizer(
        models.WordLevel(
            {
                "[UNK]": 0,
                "a": 6,
                "b": 30,
                "c": 40,
                "d": 41,
                "<|end|>": 4,
                "<|assistant|>": 7,
            },
            unk_token="[UNK]",
        )
    )
    path.write_text(inner.to_str(), encoding="utf-8")
    return path
```

Regression tests to run (and one to add):

- Run the 3 named tests plus the rest of the file:
  `pytest tests/test_trainer.py -q` (expect 21 passed; baseline was 18 passed, 3 failed).
- Add a refusal pin so option (b) cannot creep back, in tests/test_m2_data.py next to
  `test_wt_tokenizer_restores_id_to_token_and_token_bytes_uses_it` (:169):
  `test_token_bytes_refuses_an_id_outside_the_vocabulary` asserting
  `pytest.raises(LoudError, match="not in the vocabulary")` for an id past the real
  vocab (e.g. `token_bytes(wrapper, [2**20])`). No such pin exists today
  (`git grep "not in the vocabulary"` hits only sft.py:63).
- Optional exactness pin in `test_an_sft_journal_bpb_divides_by_supervised_bytes`:
  with single-char pieces, supervised bytes per token should be
  `(len("c") + len("d") + len("<|end|>")) / 3 = 3.0`, distinct from the 4.0 stream
  fallback the test already asserts against. Verify by running before keeping it.

Separate, orthogonal: the mypy arg-type error at data/sft.py:223 noted in
INTEGRATION-REPORT.md:112 (`tokens` is an ndarray passed as `Sequence[int]`). The
one-line cure is `tokens.tolist()`, matching tests/test_sft_bpb.py:35. Not required
for token 40; do not bundle it silently.

## 6. BPB denominator risk

Option (a): none in production. Denominators at train/trainer.py:516 and cli.py:183
are unchanged. Inside the one affected test, the denominator changes from whatever
the 2baf decode path absorbed for unknown ids to the exact stored lengths
(supervised = 3.0 bytes/token under the restored fixture), but the test recomputes
the denominator through the same `eval_bytes_per_token` and asserts journal equality
plus inequality with the 4.0 fallback, so it stays meaningful and passes either way.

## Verdict

Root cause: M2 restored f9c's loud `token_bytes` refusal (9527568) without porting
a19823e's paired trainer-fixture vocab, so supervised id 40 (hand-written pattern,
tests/test_trainer.py:309) is absent from the 3-entry fixture vocab (:295).
Fix: option (a), test-only vocab enlargement in `write_sft_tokenizer`; reject the
UTF-8 fallback (invented denominators at trainer.py:516/cli.py:183) and the
real-tokenizer fixture (breaks the hand-written marker ids).

## integrated fix note

Date: 2026-12-13. Applied on INTEGRATED tree `/home/sehaxe/dormouse2/wt-v3` only
(`tests/test_trainer.py`, `write_sft_tokenizer`, no commit). Verified before edit:
3-entry vocab `{"<|end|>": 4, "<|assistant|>": 7, "[UNK]": 0}` at :295. After:
a19823e vocab `{"[UNK]": 0, "a": 6, "b": 30, "c": 40, "d": 41, "<|end|>": 4,
"<|assistant|>": 7}` at :295-303 (multiline form). No other test edits.
Ruff: `ruff check tests/test_trainer.py` + `ruff format --check` clean (exit 0).
Env: `CUDA_VISIBLE_DEVICES= OMP/MKL/OPENBLAS_NUM_THREADS=2`,
`PYTHONPATH=wt-v3/src:core/src`, `train/.venv/bin/python`, cwd `wt-v3`.

3 previously failing tests by name: `test_mtp_trains_through_the_assistant_mask`
passed, `test_sft_run_masks_assistant_tokens_and_warm_starts` passed,
`test_an_sft_journal_bpb_divides_by_supervised_bytes` FAILED (not token 40):
`assert 3.23944 == 3.239439` at `tests/test_trainer.py:391`
(`bpb(6.736225, 3.0)`), i.e. journal-bpb rounding vs `round(..., 6)`.
Token-40 refusal is gone; supervised denominator is exact 3.0.

Full `tests/test_trainer.py`: **20 passed, 1 failed** in 40.06s (baseline
18 passed / 3 failed in INTEGRATION-REPORT.md). Expectation 21p/0F not met
solely by the rounding failure above; left unfixed per test-only-fixture scope.

## rounding fix note

Date: 2026-12-13. Applied on INTEGRATED tree `/home/sehaxe/dormouse2/wt-v3` only
(`tests/test_trainer.py:391-397`, no commit, no production edit).

Derivation (fixture: SFT pattern `[6,30,7,40,41,4]`, lr 1e-12, 1 step):
supervised eval windows hold 12 supervised tokens `[40,41,4] x4`; exact
`token_bytes` = c(1) + d(1) + `<|end|>`(7) = 9 bytes/turn, 36/12 = 3.0
bytes/supervised-token. Captured raw held-out loss (spy on `trainer.bpb`):
6.736225128173828; raw bpb = 6.736225128173828/ln2/3.0 =
3.239439528909335 -> round6 = 3.23944 (journal value, correct). Journal loss
round6 = 6.736225. The test recomputed bpb from that rounded loss:
6.736225/ln2/3.0 = 3.2394394672707527 -> round6 = 3.239439 (threshold loss
for round-up = 6.736225068...). Off by 1ulp at 6dp.

Decision: production rounding is correct, not a bug. `trainer.py:917-918`
rounds loss and bpb independently to 6dp, both from the raw loss, so the
journal contract itself is double-rounded when recomputed from journal
fields; approx is therefore justified (evidence above). Fix is test-only:
replaced the exact recompute assert with
`pytest.approx(round(bpb(evaluated["loss"], supervised), 6), abs=2e-6)`
plus a derivation comment. Tolerance bound: loss rounding shifts bpb by
<= 0.5e-6/ln2/3.0 = 2.4e-7, two 6dp roundings add <= 1e-6, total < 2e-6;
stream denominator (4.0) bpb differs by ~0.81, so the unchanged second
assert still discriminates supervised vs stream bytes. Exact-constant
pinning rejected: raw bpb sits 2.9e-8 above the 3.2394395 rounding
threshold, so a constant would be boundary-fragile.

Verified (threads=2, `PYTHONPATH=wt-v3/src:core/src`, `train/.venv`,
cwd `wt-v3`): named test 1 passed; full `tests/test_trainer.py` final run
21 passed / 0 failed in 20.92s. Ruff `check` + `format --check` on the
touched file clean. Note: two earlier full-file runs showed flaky
code-drift failures (`tree_sha256` mismatch in resume tests, 19p/2F and
20p/1F); the same pair passes isolated (2 passed) and the final full run
is 21p/0F, so the flake is pre-existing import-set timing in
`code_identity`, unrelated to this change. Production untouched.

## rounding derivation verify (independent, read-only)
Verdict: PASS rounding-derivation. Threads=2, wt-v3 untouched/no commit; spy probe in /tmp only.
Fixture recount (pure python, pattern `[6,30,7,40,41,4]`x20, seq16/batch2/need17, starts 0,17): supervised `[40,41,4]`x4 = 12 tok, bytes 4*(1+1+7)=36, 36/12=3.0.
Raw loss reproduced spy `trainer.bpb`: `(6.736225128173828, 3.0) -> 3.239439528909335`; journal round6 loss 6.736225, bpb 3.23944; rounded-loss recompute `6.736225/ln2/3=3.2394394672707527 -> 3.239439`.
Tolerance recomputed: `0.5e-6/ln2/3=2.404e-7`; + two 6dp roundings (`<=1e-6`) = `1.240e-6 < 2e-6`; threshold loss `3.2394395*ln2*3=6.736225068058557`, raw_bpb-thr=`2.89e-8`.
Stream discrimination: wrong denominator is fallback `bytes_per_token=4.0` (test config, no manifest -> `eval/bpb.py:25-28`); bpb4=2.429580, `|delta|=0.809860` ~0.81, still >>2e-6.
Journal: `trainer.py:917-918` rounds loss,bpb independently from raw loss via `eval/bpb.py:54` `loss/ln2/bytes`; test `wt-v3/tests/test_trainer.py:397` `approx(abs=2e-6)` correct, not masking stream error.
Runs (threads=2, cwd wt-v3): named test isolated 1 passed in 8.30s; full `tests/test_trainer.py` 21 passed/0 failed in 35.01s; `tree_sha256` resume flake did not recur, isolated-resume classification not triggered.
Wt-v3 diff remains pre-existing vocab+rounding test edits only; no production edit made by this verify.
