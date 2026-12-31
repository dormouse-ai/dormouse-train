# Eval/accounting contract - 2026-12-18 (CPU-only, no GPU, no commits)

## Inventory (read-only)
- `train/data-pretrain-bound/train.bin`: 639,551,356 B = 319,775,678 uint16 tokens [MEASURED], sha256 `0d0037a6...bc4b` [MEASURED], no manifest; max id 32770, id 32770 count 396,724, ids 32768/32769/32771/32772 count 0 [MEASURED]. `heldout.bin` = 0 B [MEASURED].
- `tokenizer32k_special.json`: 1,549,978 B [MEASURED], sha256 `0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77` [MEASURED], vocab 32,773 with added tokens (32,768 base + 5 added) [MEASURED]; same sha in train/, wt-phase0-snap/, wt-v3/ [MEASURED]. `tokenizer32k.json` sha `ed738586...dace85` has byte-identical base BPE model [MEASURED].
- `wt-phase0-snap/configs/train600m_run.toml` == wt-v3 copy (sha `787ce36d...`): data.train = pretrain-bound/train.bin, data.heldout = data-agentic-special/heldout.bin, seq_len 2048, eval_batches 16 -> 32,768 scored tokens/eval [MEASURED], eval_every 500, bytes_per_token fallback 2.911783 [MEASURED]. Current heldout: 460,390 B = 230,195 tokens [MEASURED], manifest kind agentic-sft, bpt 2.911783 [MEASURED], 435 docs, tokenizer_sha `0eaa43...`; max 112 eval batches [MEASURED].
- Rejected as pretrain-quality: `data-merged/heldout.bin` 53,700 B = 26,850 tokens, kind merged-sft-heldout-agent, bpt 2.821304, tokenizer_sha `d0bbee...` (not current special) [MEASURED]; `data-agentic-special-atomic/heldout.bin` 74,566 B = 37,283 tokens, kind agentic-sft, bpt 3.109433, atomic tokenizer_sha `6ee1e400...` [MEASURED].
- Docs (`NEXT-MODEL-DATA.md` §4, `sft_chat.toml:51`) name `/mnt/.../data-token-hard15/heldout.bin` = 3,141,973 tokens, whole bpt 3.63578 vs 16,384-token slice 3.08972 [MEASURED/doc]; `/mnt/e43497ab-...` is empty/unmounted [MEASURED]. So inside the repo only production `train.bin` exists (0 B pretrain-heldout).
- Archive supply found: `/home/sehaxe/dormouse/data_local/pre/holdout.bin` = 132,735,003 tokens [MEASURED], sha256 `256481a4...9fbe2d5` [MEASURED], 8 natural pretrain sources, split `blake2b8(doc) % 40 == 0` [MEASURED]; encoded with `tokenizer32k.json`. Its manifest `bytes` 265,470,006 is file bytes (2.0 B/token) [MEASURED], not text bytes; recomputed below.

## Created (only these paths)
- `train/data-eval-contract/heldout.bin`: 262,272 B = 131,136 uint16 tokens [MEASURED], sha256 `a1b26ecc9ad549b3c0cf5dcbad4df6361033fe0fa61e926e98439cdd80dae0b0` [MEASURED]; archive slice tokens [1,704,768, 1,835,904) (block 13) [MEASURED].
- `train/data-eval-contract/heldout.bin.json`: 64 windows (start j*2049, need 2049, scored start+1 for 2048), scored_tokens 131,072 [MEASURED]; tokenizer_sha `0eaa43...`, origin_tokenizer_sha `ed738586...`, identical decode on all 131,136 tokens, max id 32767, zero added ids [MEASURED]; bytes_per_token 4.589769400 (601,884 UTF-8 B / 131,136) [MEASURED]; bytes_per_token_scored 4.589630127 (601,572 B / 131,072) [MEASURED].
- Disjointness vs `train.bin` (all 319,775,678 tokens scanned, 64-bit token-shingle join + exact verify): block 13 has 18 distinct candidate 16-gram positions in 5 runs, max shared span 22 tokens, 0 shared 32-gram, 0 shared 64-gram shingles [MEASURED]. Blocks 0..15 scanned; block 15 had 18 shared 64-grams of Creative Commons boilerplate, rejected [MEASURED].
- `train/tools/eval_contract_check.py`: validates sha, tokenizer sha/decode, windows, both denominators; negative test with bpt 9.9 exits 1 [MEASURED]. Production `train.bin`/`heldout.bin` untouched.

## Exact commands and output
```
cd /home/sehaxe/dormouse2/train
.venv/bin/python tools/eval_contract_check.py
manifest: /home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin.json
PASS file /home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin size 262272 B = 131136 uint16 tokens
PASS sha256 a1b26ecc9ad549b3c0cf5dcbad4df6361033fe0fa61e926e98439cdd80dae0b0
PASS windows 64 x 2048 scored = 131072 tokens (stride 2049, file 131136 tokens)
PASS tokenizer_sha 0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77 (tokenizer32k_special.json)
PASS denominator bytes_per_token 4.589769400 (601884 utf-8 B / 131136 tokens)
PASS denominator bytes_per_token_scored 4.589630127 (601572 utf-8 B / 131072 tokens)
PASS origin_tokenizer_sha ed73858678316df359c314f5ecf8971879b125831ec770bd5cdeabc2ebdace85 (tokenizer32k.json); identical decode on all 131136 tokens
PASS compatibility TokenBin.eval_batch: eval_batches=64 batch=1 seq_len=2048
RESULT: PASS
```
Cross-check: existing `dormouse_train.data.manifest.check_manifest(..., tokenizer=special)` returns ok=True, violations=() [MEASURED].

## SE math (sigma_window = 0.287 BPB [MEASURED, prior 32-window other-domain protocol]; iid windows [ESTIMATE])
- SE_n = 0.287/sqrt(n) [ESTIMATE]. 16 windows (32,768 scored tokens): SE 0.07175, 95% CI +/-0.14063, unpaired 2-arm MDE 0.1989 BPB [ESTIMATE]. 64 windows (131,072 scored tokens): SE 0.03588, 95% CI +/-0.07031, unpaired MDE 0.0994 BPB [ESTIMATE].
- 0.02 BPB gate, two-sided 95% (z=1.96): unpaired 2-arm n/arm = 2*(1.96*0.287/0.02)^2 = 1583 windows = 3,241,984 scored tokens/arm (3.24M) [ESTIMATE]. One arm vs fixed baseline: 792 windows = 1,622,016 tokens [ESTIMATE]. 80% power unpaired: 3233 windows/arm = 6,621,184 tokens/arm [ESTIMATE].
- Paired same-window: n/arm = ceil((1.96*sigma_d/0.02)^2), sigma_d = sigma*sqrt(2*(1-rho)); rho is unmeasured. Conservative rho=0: 1583/arm (3.24M) [ESTIMATE]. Illustrative: rho=0.5 -> 792/arm (1.62M); rho=0.8 -> 317/arm (649,216); rho=0.9 -> 159/arm (325,632) [ESTIMATE]. 64 windows passes 0.02 only if rho >= 0.96 (sigma_d <= 0.0816); 16 windows only if rho >= 0.99 [ESTIMATE]. Log per-window losses for both arms to measure sigma_d.
- 16 windows = current eval_batches 16; 64 windows = new contract floor, still ~5x short of the 0.02 unpaired gate (needs ~3.24M scored tokens/arm, ~24.7x new heldout) [ESTIMATE].

## Manager decisions needed
1. Accept the archive-slice heldout (`train/data-eval-contract/heldout.bin`, 64x2048) as interim pretrain eval contract, with caveat: old 8-source mix (fwedu-heavy), not hard15-repackaged `train.bin`; disjointness is empirical shingle evidence (0 shared >=32-token shingles [MEASURED] across block 13), not doc-hash proof. If rejected: restore /mnt hard15 heldout, or carve production `train.bin` (e.g. reserve tail 64*2049 = 131,136 tokens [MEASURED] and exclude those offsets from sampling; NOT applied).
2. If accepted: point `train600m_run.toml` data.heldout at `train/data-eval-contract/heldout.bin`, set eval_batches 64 (or 16 for screening only) [ESTIMATE], and require both whole and scored bpt from manifest. Config not edited [MEASURED].
3. Gate protocol: log per-window losses and evaluate arms paired on identical windows; budget >=3.24M scored tokens/arm [ESTIMATE] for unpaired 0.02 gate (or measure rho first) plus 2 seeds [ESTIMATE]; do not claim 0.02 BPB from 16 or 64 windows alone [ESTIMATE].
