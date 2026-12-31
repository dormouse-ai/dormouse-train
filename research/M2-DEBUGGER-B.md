# M2 Debugger B (scope/budget/claims) — wt/v3-m2-data worktree @2baf6a3, read-only audit
Counter: MINIMAL `train/research/MINIMAL-ENGINE.md:12-14` code = lines with `strip()` non-empty and not `#`-only; raw `wc -l` also recorded.
Scope (worktree vs HEAD `2baf6a3`): `M src/dormouse_train/data/bin.py`, `M src/dormouse_train/data/sft.py`, `M tests/test_sft_bpb.py`, `?? tests/test_m2_data.py` — nothing else; no engine/model/train file touched (no HIGH).
LOC code (raw in parens) vs f9c22f5: bin 113(139)->108(133), sft 329(384)->269(304), scope 442->377, package 1093->1022 — all exact vs f9c under MINIMAL counter.
LOC at HEAD `2baf6a3` already: bin 113, sft 287, tokenizer 32, package 1045 — so worktree rewrite delta is bin -5, sft -18, scope 400->377, package -23, not the vs-f9c -65/-71.
MEDIUM attribution: vs-f9c deltas conflate base-branch trims (sft -42, tokenizer -6 landed before HEAD) with M2 worktree edits; numbers true vs stated f9c baseline, misleading as rewrite delta.
Out-of-scope (wt code): manifest 258 + eos 110 + minhash 87 + grounding 82 + replay 75 + tokenizer 32 + init 1 = 645 exact; package 1022 > blueprint 650 NOT met confirmed; scope 377 > MINIMAL itemized 330 (`MINIMAL-ENGINE.md:255` bin110+sft220) by 47.
Freshness: `np.stack` 0 hits in new bin/sft (HEAD had bin:105,120, sft:276,320); gather-index `_shifted` single def `bin.py:34-38`, reused `bin.py:116,133`, `sft.py:257,294`; `_span` single def `bin.py:25`, reused via import `sft.py:16` at `bin.py:73,124`, `sft.py:237,280`.
Spans->mask: `SFTBin.__init__` calls `_turn_spans` once (`sft.py:155`) then `_mask_from` on those spans (`sft.py:160`); no `assistant_mask` rescan in `__init__` (HEAD `sft.py:167` rescanned via `assistant_mask`).
API: `bin.py:18` `__all__=["TokenBin"]` unchanged; `sft.py:20` restores f9c list incl. `token_bytes` (`sft.py:50`, absent at HEAD, present f9c); all HEAD public methods retained, +public `window_starts` (`bin.py:66`), -private `_window_need` -> `_span`; `_Refusal(LoudError, ValueError)` verified `bin.py:21`.
Prefetch hook-only: `bin.py:80-109` `posix_fadvise(WILLNEED)` daemon thread, returns None, no data change; starts computed `bin.py:88` before `os.open` `bin.py:90` (HEAD open:59 before `_starts`:62), fd closed in `finally` `bin.py:103-104` (fd probe left to Debugger A).
NanoGPT ref: headerless/native `uint16` confirmed in code `bin.py:3-5,44,48-49` (`np.dtype("uint16")`+whole-file `memmap(mode="r")`, no header skip, `byteswap` 0 hits), `sft.py:152,190`; path caller-supplied (`bin.py:44`, `sft.py:148`), no hardcoded config path — naming-difference claim trivially true.
Branch D/F: verified — `refs/heads/v3` exists @2baf6a3 (`git show-ref`), so `v3/m2-data` would D/F-conflict; branch is `v3-m2-data`, claim correct.
Ruff: clean — `/home/sehaxe/dormouse2/train/.venv/bin/ruff` 0.17.6 check on 4 touched files: All checks passed, exit 0 (wt has no ruff binary; stray ignored `.venv` from probe removed, status unchanged).
LOW: "scope>330 due token_bytes restored+escapes" only partly itemized — `token_bytes`+`_BYTE_CHARS` is ~28 code lines (`sft.py:28-32,50-72`) of the 47 overage; presence verified, full attribution not demonstrated in audited files.
Verdict: ISSUES (MEDIUM claims-attribution vs f9c only; scope, freshness, API, NanoGPT, branch, ruff all PASS — no code finding at HIGH).

## Re-debug B after fix — scope/attribution (wt @2baf6a3 uncommitted)
Scope: M bin.py/sft.py/tokenizer.py + M tests/test_sft_bpb.py + ?? tests/test_m2_data.py; tokenizer vs HEAD only +id_to_token (`tokenizer.py:46-48`, +3 code/+4 physical), nothing else engine touched.
Recount MINIMAL (non-blank non-#): bin 113/113/108, sft 329/287/267, tok 38/32/35, scope 442/400/375, pkg 1093/1045/1023 for f9c22f5/HEAD/now — exact match to M2-FIX table.
AGREE: base trims sft-42/tok-6 (f9c->HEAD) now honestly separated; true M2 delta scope -25, pkg -22. Prior MEDIUM closed.
Overage: scope 375 vs MINIMAL 330 = +45 (bin 108 -2, sft 267 +47); token_bytes code 20 (`sft.py:50-72`) + _BYTE_CHARS code 3 (`sft.py:30-32`) = 23 restoration, verified by range recount.
Escapes: 0 additive — `_Refusal` raises sft 16 + bin 7 = 23 total, escape as second arg on existing lines; prior LOW closed. Residual 24 is remainder vs 220 (candidates _find 17 verified `sft.py:73-91`, terminator/eval blocks per fix table) — plausible, not a line partition.
Freshness/API: `_Refusal(LoudError,ValueError)` `bin.py:21`; `np.stack` 0 in bin/sft; `__all__` incl token_bytes `sft.py:20`; prefetch `window_starts` `bin.py:88` before `os.open` `bin.py:90`, fd close in finally `bin.py:104`.
Spans: `__init__` `_turn_spans` `sft.py:153` -> `_mask_from` `sft.py:158`, no assistant_mask rescan; `_shifted` reuse `sft.py:255,292`.
Tests rerun (threads=2, train venv): F1/F2 named tests 2 passed in 3.72s; suite1 test_m2_data+test_data+test_sft_bpb+test_sft 44 passed in 9.10s.
Ruff: train venv ruff 0.17.6 check on 5 touched files incl tokenizer.py — All checks passed, exit 0.
Verdict: PASS B (attribution + escapes closed; residual-24 remainder note only; package 1023 > 650 blueprint remains known out-of-scope gap).
## Re-debug B post-opt — scope/memo (wt v3-m2-data @9527568 uncommitted)
1. Scope: `git diff 9527568` = `bin.py` only, 12+/4− exact (numstat); sft.py/tokenizer.py/tests diffs empty; status only `M bin.py`; HEAD still `9527568`.
2. LOC MINIMAL recount exact: bin 108→116 code, raw 133→141; sft 267 + tok 35 unchanged spot recount; scope 375→383 = MINIMAL 330 +53. Growth honestly disclosed with exact numbers `V3-M2-OPTIMIZER.md:102-104`; "+53" itself not spelled out (LOW note only).
3. Memo: per-instance `_memo` `bin.py:53`; key `(seed,step,batch,seq)` `bin.py:81`; validation step/_span/len `bin.py:74-80` before lookup `bin.py:82-83`; copy-out hit `bin.py:83`, miss store+copy `bin.py:85-86` (stored array never escapes). path/dtype/_buf written only `__init__` `bin.py:47-51` (memmap `mode="r"`, `tokens` exposes it `bin.py:56-58`), `data/` grep 0 tokens/_buf writes, SFTBin composes not subclasses (`sft.py:141,152`) — in-code immutable; memo caches starts (f of len/seed/step `bin.py:64-67`), not token content, so no stale-content risk (residual only external _buf/path reassignment; no in-code path).
4. Untouched: #3 thread-per-step still `bin.py:114`, persistent/queue/executor/worker grep 0; #4–#7 in sft.py empty diff (getattr `sft.py:56`, `token_bytes` `sft.py:50` no cache, `_mask_from` `sft.py:123`, `_masked` `sft.py:258`).
5. Ruff check+format and mypy on bin.py only (train venv): all clean exit 0 — implementer claim confirmed.
Verdict: PASS B-postopt.
