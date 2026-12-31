# BYTE-STAGE0 — byte data/eval contract (CPU-only, no git commits)

All numbers below are MEASURED this session unless marked otherwise; exact script output is in §5.

## 1. Raw-text availability
- `train/data-pretrain-bound/train.bin`: 639,551,356 B = 319,775,678 uint16 tokens [MEASURED]; `heldout.bin` 0 B; no manifest. No original pretrain text locally, `train/data-local` absent; `/mnt/e43497ab-...` empty. Research notes (`NEXT-MODEL-DATA.md`, `BEST-DATA.md`) place hard15/other raw under missing `/mnt`; archive `/home/sehaxe/dormouse/data_local` has raw parquet only for old fwedu0 (2,369,456,837 B), finemath0 (507,607,173 B), cosmo0 (248,133,641 B); its `raw/` dirs are empty, `pre/*.bin` are tokenized (mix 7,923,570,662 B/3,961,785,331 tok; holdout 265,470,006 B/132,735,003 tok; tokenizer32k.json sha `ed7385...` same base as `train/tokenizer32k.json`).
- `train/data-merged`: only `chat_heldout.jsonl` 67,953 B raw (and train/heldout token bins; tokenizer_sha `d0bbee...`, not current). `train/data-agentic-special`: raw `trajectories/round.jsonl` 3,567,693 B and `bonsai-clean.jsonl` 775,881 B; heldout 230,195 tok, manifest bpt 2.911783, tokenizer_sha `0eaa43...`; train 1,112,516 tok. `train/data-chat`: same 67,953 B `chat_heldout.jsonl`. `train/data-eval-contract`: heldout 131,136 tok, bpt 4.589769400. No raw pretrain `.txt`/`.jsonl`/parquet found under `train/`.
- `tokenizer32k_special.json` sha `0eaa43...`, vocab 32,773 = ByteLevel BPE base 32,768 + added ids 32768..32772 (and base 0..2). Tokens store raw bytes via GPT-2 byte-to-unicode; added tokens are literal content. Mapping token id -> byte piece == `tokenizer.decode(ids, skip_special_tokens=False).encode('utf-8')` exactly on slices [MEASURED]; no SentencePiece `▁`/`<0xNN>`.
- `encode(decode(ids)) == ids` PASS at offsets 0, 100M, 200M, 319,675,678 (100k tokens each) [MEASURED]; earlier 9M-token sample across 9 offsets also PASS. Decoded bytes valid UTF-8 on all samples and both stage-0 slices [MEASURED].
- Exact full-stream byte count = 1,191,499,615 B = 3.726048280 B/token [MEASURED, token counts x exact byte pieces]; max id 32770. Special counts: 0:0, 1:97, 2:24, 32768:0, 32769:0, 32770:396,724, 32771:0, 32772:0; literal `<|end|>` occurs 396,724 times and round-trips.

## 2. Existing byte tools and byte bins
- No `*.bytes` files, no `data-bytes*` dirs on disk; `configs/archive/byte_*.toml` expect `/mnt/e434.../data-bytes-final/{train,heldout}.bin` (uint16, vocab 257, bpt 4.23235), absent [MEASURED].
- `tools/build_byte_bin.py` expects uint16 token bins and SentencePiece-style tokenizer (`▁`, `<0xNN>`); it is wrong for this ByteLevel tokenizer (10-token test: true bytes 36 B, tool 45 B different content) [MEASURED].
- `tools/build_byte_mix.py` expects online HF `datasets` streams (8 sources -> per-source `.bytes`, NUL EOS, manifest); network/sources absent. `tools/build_byte_local.py` expects `/mnt/e434.../dormouse-datasets` (dclm JSONL.zst, fw2_rus/synth parquet) + HF streams; missing. `tools/interleave_bytes.py` expects `<name>.bytes` + manifest; no inputs exist.

## 3. Created slices (only under `train/byte-stage0/`)
- `train/byte-stage0/train20m.bytes`: 19,999,996 B, sha256 `8bc43bb18d4a4d09cb52f0e3ab64acbed571d0e83871f4ce5d216f57121690f9`; tokens [0,5,320,325) of `data-pretrain-bound/train.bin` [MEASURED].
- `train/byte-stage0/heldout4m.bytes`: 3,908,986 B, sha256 `14e50d44b590c963990377263ef0571da0f54f3d9b2ca5816c38fe62cfe2431d`; BPE re-encode 1,035,090 tokens, bpt_scored 3.776469679 [MEASURED]. Source: train.bin tokens [200,000,000,202,500,000) scan, 152 clean UTF-8 runs after dropping tokens overlapping duplicated 64-byte shingles.
- Disjointness: heldout vs train20m, vs `data-agentic-special/heldout.bin[decoded]` (670,278 B, 230,195 tok, sha `743d403...`), vs `data-eval-contract/heldout.bin[decoded]` (601,884 B, 131,136 tok, sha `28d5904...`) = 0 shared 64-byte shingles at every byte position (64-bit linear hash, seed 20261218) [MEASURED]. `train/byte-stage0/stage0.json` records bytes, sha256, source, disjoint_from, tokenizer_note.
- Finding: contiguous 4M slices from train.bin are NOT 64-byte-shingle disjoint from the first 20M slice (3,786–48,157 shared windows across 32 offsets; repeated math/textbook passages) [MEASURED]; filtering was required. Heldout is carved from train.bin, so exclude its source tokens or use agentic/eval-contract heldout for a real split.

## 4. Byte BPB definition, conversion, harness plan, sanity
- For scored byte span S of B bytes: `BPB = sum_{i in S} -ln p(b_i | bytes<i) / (B * ln 2) = CE_nats_per_byte / ln2`.
- For BPE tokens covering the same S, T scored tokens, N = sum_j -ln p(tok_j | tok_<j): `BPB = N/(B*ln2) = (N/T)/ln2/(B/T) = CE_nats_per_token/ln2/bytes_per_token_scored`; existing `eval/bpb.py` is the second form (manifest denominator), so harness must recompute B/T on the exact same span (`bytes_per_token_scored`, never a stream-wide average).
- Harness plan: tokenize pinned heldout byte file with `tokenizer32k_special.json`; build windows as token ids + exact byte offsets; byte-patch model consumes identical raw bytes/context and sums NLL nats over every target byte in the span (patch logprobs summed over bytes); BPE model sums NLL over target tokens; divide both by same B*ln2; log per-window BPB, paired differences, denominator; gate byte BPB <= token BPB + 0.10 on identical spans/windows; reject bad sha/nonfinite.
- Trivial-model sanity (`bpb_sanity.py`, held B=3,908,986, T=1,035,090): uniform byte 8.000000, uniform 4-byte patch 8.000000, uniform token V=32773 crosswalk=classic=3.972022, byte unigram 5.384912, token unigram crosswalk=classic=3.046068 [MEASURED].

## 5. Exact commands and output
```
$ cd /home/sehaxe/dormouse2/train && .venv/bin/python byte-stage0/stage0.py
STREAM tokens=319775678 file_bytes=639551356 max_id=32770 exact_bytes=1191499615 bpt=3.726048280 vocab=32773
TOKENIZER sha256=0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77 added=['<pad>', '<s>', '</s>', '<|user|>', '<|assistant|>', '<|end|>', '<|tool|>', '<|result|>']
SPECIAL_COUNTS {'0': 0, '1': 97, '2': 24, '32768': 0, '32769': 0, '32770': 396724, '32771': 0, '32772': 0}
SAMPLE_ROUNDTRIP PASS offsets=[0, 100000000, 200000000, 319675678] tokens_per=100000
SLICE train tokens=[0,5320325) tokens=5320325 bytes=19999996 sha256=8bc43bb18d4a4d09cb52f0e3ab64acbed571d0e83871f4ce5d216f57121690f9
AGENTIC_HELDOUT tokens=230195 bytes=670278 bpt=2.911783488 sha256=743d403bbb932b0eaea90f8ad209a830e0ea5751372bed58d0c5d47bbbf421b1
EVAL_CONTRACT_HELDOUT tokens=131136 bytes=601884 bpt=4.589769400 sha256=28d5904f09d1e128b36c667eedda99e889e502633b4a993fad98cc62cf8decb7
  source_scan bytes=9285984 hits=13740
  source_scan bytes=9285984 hits=0
  source_scan bytes=9285984 hits=0
SLICE heldout source_tokens=[200000000,202500000) runs=152 bytes=3908986 sha256=14e50d44b590c963990377263ef0571da0f54f3d9b2ca5816c38fe62cfe2431d bpe_tokens=1035090 hits_train=0 hits_agentic=0 hits_eval=0 roundtrip=PASS
WROTE /home/sehaxe/dormouse2/train/byte-stage0/train20m.bytes 19999996 bytes
WROTE /home/sehaxe/dormouse2/train/byte-stage0/heldout4m.bytes 3908986 bytes
WROTE /home/sehaxe/dormouse2/train/byte-stage0/stage0.json
$ cd /home/sehaxe/dormouse2/train && .venv/bin/python byte-stage0/bpb_sanity.py
slices train_bytes=19999996 held_bytes=3908986 held_tokens=1035090 bytes_per_token_scored=3.776469679
uniform_byte_bpb=8.000000 uniform_patch4_bpb=8.000000
uniform_token_bpb_crosswalk=3.972022 classic=3.972022 equal=True
unigram_byte_bpb=5.384912 ce_nats_per_byte=3.732537
unigram_token_bpb_crosswalk=3.046068 classic=3.046068 ce_nats_per_token=7.973537 equal=True
PASS: same-byte-span BPB definitions and BPE-to-byte crosswalk agree
```
