# Chess-vs-Stockfish prototype (CPU only, no src edits, no commit)
Route: `paru` present (v2.2.1, base-devel ok); `aur/stockfish 1:19-1` built but install stalled at "Pacman is currently in use" and hit the 600s timeout (exit 124; `pacman -Q stockfish` = not found; direct sudo host-denied). Fallback official static binary used for all labels.
Proof: `/tmp/opencode/stockfish_bin/stockfish/stockfish-linux-x86-64-universal`, UCI: `id name Stockfish 19`. python-chess 1.11.2 via `uv pip install --target /tmp/opencode/chess_site python-chess`.

Data: 45,000 positions / 581 biased-random games (capture/promo-biased, check bonus on shortlist; 20 hand-written openings), gen 20.6s. Labeled depth 10, Stockfish threads=2: probe 34.0 pos/s; final 14,600 (14,000 train / 600 heldout, disjoint games) in 390s = 37.4 pos/s (inside 25-min cap).
Puzzles: constructive corridor-sacrifice family (mirrors/colours, random pawn extras), brute-force verified (no mate-in-1; forced mate on move 2 vs every defence), then Stockfish depth-12 `mate==2`: 220/220 verified, yield 220 accepted / 5,399 attempts (4.1%), SF check 1.7s.

Arms (500 steps x batch 64, same data/order, d=128/3-layer/4-head pointer-head transformer, CPU torch threads=6, `CUDA_VISIBLE_DEVICES=`):
| arm | params | legal | top1 vs SF d10 | mate-in-2 |
|---|---|---|---|---|
| heuristic (greedy capture/check) | - | 1.000 | 0.410 | 0.318 (70/220) |
| chess LM | 648,327 | 0.172 | 0.075 | 0.000 (0/220) |
| chess LM + legality aux (BCE w=1.0, 6 sampled moves/pos) | 664,968 (+2.6%) | 0.178 | 0.073 | 0.000 (0/220) |
Eval n=600 heldout positions; puzzles: model m1, Stockfish d10 defence, model m2, exact `is_checkmate`. Final train loss 4.86 (plain) / 5.25 (legality). A superseded mean-pooled-head attempt at same budget: legal 0.115, top1 0.007.

Gates: legal >=95% FAIL; top1 >= heuristic+15pts FAIL; mate-in-2 >=50% FAIL.
Transfer probe: NOT RUN (wall). Command: `CUDA_VISIBLE_DEVICES= PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python -u tools/chess_proto.py transfer --steps 500`
Verdict: no measurable planning installs at this scale. Binding constraint is optimisation scale vs task: 32k examples/arm leaves from/to pointer accuracy low (legal 0.17, loss 4.9), so the model never reaches the regime where depth-10 labels could teach search-like sequencing; legality aux is inert here (+0.6pt legal). Heuristic top1 0.41 shows these random-play labels are largely greedy-capture-like, and even that floor beats both trained arms. A fair test needs ~10-50x training compute and/or legal-move-constrained decoding (masked argmax over legal moves), neither of which fits this CPU/wall budget.

Commands/wall: `gen` 20.6s; `label --probe 100` 2.9s; `label --n-train 14000 --n-eval 600` 390s; `puzzles --n 220` ~19s; `train-eval --steps 500` 426s. All CPU (SF threads=2, torch 6 threads). Artifacts in `runs/chess_proto/` (5.6MB); code `tools/chess_proto.py`.

## Follow-up: legal-masked decoding (2026-12-12)
No checkpoint existed on disk, so the LM+legality arm was retrained (500 steps x64, seed 0; reproduced exactly: loss 5.254, unmasked legal 0.1783/top1 0.0733) and saved to `runs/chess_proto/chess_lm_legality.pt` (664,968 params).
Scoring: for every legal move, score = logp(from)+logp(to|from)+logp(promo|from,to) (summed, no length norm; constant 3 terms), argmax over legal moves only. Same 600 heldout positions.
| decoding | legal | top1 vs SF d10 | mate-in-2 |
|---|---|---|---|
| unmasked greedy | 0.1783 | 0.0733 | 0.000 (SF-defence protocol, prev.) |
| legal-masked | 1.0000 (0 exceptions) | 0.3433 | 0.000 (0/220, brute-force adversarial) |
Mean rank of SF-best move under masked scores: 7.49 (median 3.0, ~30 legal moves/position). Heuristic under the same adversarial protocol: 0.0136 (3/220), vs 0.318 under the previous single-engine-defence protocol — adversarial is far stricter.
Verdict: masking rescues legality (by construction) and quadruples top1 (0.073->0.343, median rank 3 shows real ranking signal), but top1 still trails the heuristic floor (0.410) and mate-in-2 stays 0. Prediction/ranking quality at this training scale is the wall, not generation legality.
Wall 200s total (retrain 157s + evals), CPU torch 6 threads, no engine needed for masked/adversarial eval. Command: `CUDA_VISIBLE_DEVICES= PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python -u tools/chess_proto.py masked --steps 500 --n-mask 600` (summary: `runs/chess_proto/masked_summary.json`).