# BYTE-TOOLKIT — Stage-0 byte toolkit (CPU-only, no src edits, no git)

Date 2026-12-18. All numbers [MEASURED] this session unless marked.

## Deliverables
- `train/tools/byte_v3.py` (new; ruff check+format PASS): pinned ByteLevel table (`tokenizer_sha256 0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77`, GPT-2 byte map anchors `Ġ=0x20` `Ċ=0x0A`, literal added ids 32768..32772), `decode_ids`, `decode_bin`, `tile_windows`/`sliding_windows`/`iter_window_bytes` (2048-byte, exact partition sum=bytes; stride-1 sliding), `token_byte_offsets`, `scored_byte_mask`, `eos_tag_accounting`, BPB helpers and report builders; CLI `build`/`selftest`.
- `train/data-bytes-v3/train.bytes`: 1,191,499,615 B, sha256 `47d8cdcea3b76d20c01bffc56774a2df5400cb6b7b0b15d09c1d866a1f17ceff`; 319,775,678 tokens, BPT 3.726048280; decode 29.3 s.
- `train/data-bytes-v3/manifest.json` (6,506 B): source sha `0d0037a6b0022153c3f9fec3e550479a363bf50ec89ead75c0c6f65b8edabc4b`, tokenizer sha, bytes/sha, special counts {1:97, 2:24, 32770:396,724}, EOS/tag total 396,845 tokens / 2,777,455 B, scored bytes excl specials 1,188,722,160, token byte-length histogram min 1 / max 37 / mean 3.726048280.
- `train/data-bytes-v3/eval-contract-heldout.bytes`: 601,884 B, sha256 `28d5904f09d1e128b36c667eedda99e889e502633b4a993fad98cc62cf8decb7`; manifest `eval-contract-heldout.manifest.json`: 131,136 tokens, BPT 4.589769400, 0 specials; `eval_contract.scored_bytes=601,572`, `bytes_per_token_scored=4.589630127`, 64 windows PASS.
- `train/data-bytes-v3/agentic-special-heldout.bytes`: 670,278 B, sha256 `743d403bbb932b0eaea90f8ad209a830e0ea5751372bed58d0c5d47bbbf421b1`; manifest `agentic-special-heldout.manifest.json`: 230,195 tokens, BPT 2.911783488 matches declared 2.911783, specials 32768:1312 32769:1312 32770:3059, scored bytes excl specials 621,313.
- Stage0 checks: `train.bytes` prefix == `byte-stage0/train20m.bytes` (19,999,996 B, sha `8bc43bb18d4a4d09cb52f0e3ab64acbed571d0e83871f4ce5d216f57121690f9`) PASS; `heldout4m.bytes` sha `14e50d44b590c963990377263ef0571da0f54f3d9b2ca5816c38fe62cfe2431d` unchanged; total bytes match stage0. Heldout bins match stage0 decoded shas; heldout slices are not canonical BPE re-encodes, train.bin offset samples `encode(decode)==ids` PASS.

## Byte BPB harness usage (S1/S2 report contract)
- `BPB_byte = sum_CE_nats / (ln2 * bytes_scored)`; paired token model on the same span: `CE_nats_per_token / ln2 / bytes_per_token_scored` == `sum_CE_nats/(ln2 * bytes_scored)` (crosswalk==classic <1e-12).
- Log JSON fields: `metric, bytes_scored, nats, bpb, off, off_bytes, sha, window_count, window, tokenizer_sha256, source, checkpoint, model, kind`. `off` is excluded EOS/format CE nats (never enters `bpb`); `sha` is sha256 of the scored byte stream; `window=2048`.
- Paired BPE re-score adds `tokens_scored, bytes_per_token_scored, mean_nats_per_token, bpb_classic`; `check_paired_gate` requires identical `bytes_scored`/`sha`/`window_count` and byte BPB <= token BPB + 0.10; rejects nonfinite, zero denominator, bad sha, span mismatch.
- Hooks: `dormouse_train.eval.bpb.bpb(loss, B/T)` equals `byte_bpb(loss*T, B)`; `scored_byte_mask(ids, table)` marks EOS/format spans so CE is split into `nats` vs `off` with exact denominator.
- Toy anchors: uniform byte 8.000000, uniform patch4 8.000000, uniform token 3.972022, unigram byte 5.384912, unigram token crosswalk=classic 3.046068 (CE 7.973537 nats/token).

## Commands and output
```
$ cd /home/sehaxe/dormouse2/train && time .venv/bin/python tools/byte_v3.py build
DISK free_bytes=60431544320 free_gib=56.3 need_bytes~1191500000
TRAIN tokens=319775678 bytes=1191499615 bpt=3.726048280 sha256=47d8cdcea3b76d20c01bffc56774a2df5400cb6b7b0b15d09c1d866a1f17ceff sec=29.322
STAGE0_PREFIX train20m_bytes=19999996 match=PASS heldout4m_sha_match=True
HELDOUT eval-contract-heldout tokens=131136 bytes=601884 bpt=4.589769400 sha256=28d5904f... PASS
HELDOUT agentic-special-heldout tokens=230195 bytes=670278 bpt=2.911783488 sha256=743d403b... PASS
EVAL_CONTRACT scored_tokens=131072 scored_bytes=601572 bpt_scored=4.589630127 whole_bytes=601884 windows=64 PASS
WROTE /home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes 1191499615 bytes
WROTE /home/sehaxe/dormouse2/train/data-bytes-v3/manifest.json total_sec=29.45
```
```
$ cd /home/sehaxe/dormouse2/train && time .venv/bin/python tools/byte_v3.py selftest
TABLE vocab=32773 tokenizer_sha256=0eaa43c92f15... anchors Ġ->0x20 Ċ->0x0A added_literals=PASS
ROUNDTRIP train.bin offsets=[0, 100000000, 200000000, 319755678] tokens_per=20000 PASS
ROUNDTRIP added_token id=32770 at_token=793 literal=PASS
ROUNDTRIP heldout.bin tokens=131136 bytes=601884 decode_eq=True sha256=28d5904f09d1... stage0_sha=PASS
ROUNDTRIP heldout.bin tokens=230195 bytes=670278 decode_eq=True sha256=743d403bbb93... stage0_sha=PASS
WINDOWS tile=[(0, 4), (4, 8), (8, 10)] stride1_count=7 partition_bytes=10 PASS
MASK exact_denominator total_bytes=9 scored_bytes=2 off_bytes=7 report_bpb=0.072135 paired_gate=PASS
anchors held_bytes=3908986 held_tokens=1035090 bpt_scored=3.776469679
anchors uniform_byte_bpb=8.000000 uniform_patch4_bpb=8.000000 uniform_token_bpb=3.972022
anchors unigram_byte_bpb=5.384912 unigram_token_bpb=3.046068 ce_nats_per_token=7.973537
BPB uniform_256=8.000000 perfect=0.000000 bad_inputs_refused=PASS
FULL_STREAM tokens=319775678 bytes=1191499615 expected_bytes=1191499615 sha256=47d8cdcea3b76d20c01bffc56774a2df5400cb6b7b0b15d09c1d866a1f17ceff sec=27.9 PASS
FILES train.bytes prefix == stage0 train20m.bytes PASS
SELFTEST PASS total_sec=31.0
real 0m31.203s
$ .venv/bin/ruff check tools/byte_v3.py && .venv/bin/ruff format --check tools/byte_v3.py
All checks passed!
1 file already formatted
```
