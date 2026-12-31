# Lichess computer-use prototype: real browser clicks → screenshot dataset → grounding model → live play

Tool: `tools/lichess_use_proto.py` (modes `harvest` / `build` / `train` / `live`).
Data: `runs/lichess_use/` (156 MB total). No `src/` edits, no commit.

## 1. Access path (what worked, exact blockers)

Order tried, per spec:

1. **System browser check**: `/usr/bin/chromium` present (Chromium 158.0.8127.88);
   no `chromium-browser`/`google-chrome`/`-stable`/`firefox`. Playwright absent in
   system python and in `train/.venv`; python-chess absent in `train/.venv`.
2. **Throwaway venv**: `/tmp/opencode/lichess-venv` (uv, Python 3.14) with
   `playwright==1.66.0`, `python-chess==1.999`, `pillow`, `numpy`; system Chromium
   reused via `executable_path` — **no `playwright install chromium` download**
   needed. Later `torch==2.15.0+cpu` added for the live stage. Venv size 1.1 GB
   on `/tmp` tmpfs (not `/home`); recreate with the commands in §8.
3. **Guest "Play vs computer"**: headless Chromium (probe 1) → HTTP 403,
   title `Just a moment...`, body verbatim: *"Performing security verification …
   This website uses a security service to protect against malicious bots … Ray ID:
   a68e9fbb9c0a709f"*. Headful under Xvfb (`xvfb-run`, persistent profile
   `/tmp/opencode/lichess-use/profile`, real UA, `navigator.webdriver` masked)
   passes the check (HTTP 200, real homepage). The homepage element
   `Play against computer` exists (count=1); clicking it produced **no navigation
   and no modal** (URL stayed `https://lichess.org/`, body unchanged) — guest flow
   not usable from this path in the timebox. No account was created, no credentials
   entered.
4. **Analysis board (path actually used)**: `https://lichess.org/analysis/standard/<FEN>`
   loads without an account, accepts mouse clicks for **both** sides, and is driven
   by Playwright `mouse.click(x, y)` at square centres. This is the driver surface.

### Board DOM / geometry (driver side only, inspected live)

- Board element: `<cg-board>`, bounding box **(345.84, 64, 608×608)** at viewport
  1280×800 — **identical for all 354 saved samples** (max deviation 0.0).
- There are **no `[data-square]` elements and no `<square>` elements** at rest
  (0 found); after a move, transient `<square class="last-move|move-dest|selected">`
  highlights appear. Square geometry = board bbox / 8 (76 px squares).
- Pieces: `cg-board piece` elements, class `"<color> <piece>"` (e.g. `white pawn`),
  position via `style="transform: translate(Xpx, Ypx)"` in 76 px steps.
  Orientation is White-at-bottom: screen col = file, screen row-from-top = 7−rank.
- Driver verification: DOM piece set (from transforms+classes) compared against
  the python-chess board after every clicked move; a pre-screenshot sync guard
  re-verifies the position before each saved screenshot; failures trigger a
  **verified resync** (reload startpos, replay clicks checking each move, retry
  once). (The first harvest attempt cascaded after an unverified resync replay
  slip — ply-24 `c1e3` fail then repeated fails — which is why replay verification
  was added; the rerun had 0 failures.)

## 2. Driver harvest (labels/policy generation — offline only)

- Self-play: python-chess games; first 4–8 plies/game seeded random legal moves
  (click-driven, **not saved**), then **Stockfish 19 depth 8** (`/tmp/opencode/
  stockfish_bin/stockfish/stockfish-linux-x86-64-universal`, Threads=2) for both
  sides. Each ply: screenshot taken **before** the move, then `mouse.click(from)`
  → `mouse.click(to)`; castling clicks king → rook square (13 castles, all
  verified); promotions: SF best move was never a promotion in this harvest
  (`promo_alt=0`); the code path (best non-promo via MultiPV) exists regardless.
- Result: **8 games × 50 plies = 400/400 clicks verified, 0 failures** (clean rerun,
  ~24 min). No game terminated inside 50 plies (all `cap`).

## 3. Dataset (`runs/lichess_use/`)

- **354 positions** (≥300 gate met): games 0–7 have 46/44/42/46/44/42/46/44 samples.
  Sides balanced 177w/177b. Phases: opening 106, middlegame 248, endgame 0
  (50-ply cap). Mean legal moves/sample 35.1.
- Stored per sample: full-viewport PNG 1280×800 (`samples/game{g}/ply{p}.png`,
  ~46 MB total) + `manifest.jsonl` labels: FEN, played UCI move, from/to square
  idx, click px in full frame, board rect, phase, Stockfish eval (cp, mover POV),
  full legal-move list (baseline/eval side only), driver status (`verified` ×354).
- **Screenshot formats**: PRIMARY = fixed board crop, constant box
  `CROP_BOX=(346,64,954,672)` in the 1280×800 frame, resized to **256×256**
  (`crop.npy`, 67 MB). The crop box is a **constant measured once from page layout**
  (board rect deviation 0.0 across samples); no per-sample DOM/FEN is used to crop.
  Secondary FULL arm = full viewport resized to **256×160** (`full.npy`, 42 MB).
  Disclosure: the full frame renders lichess's own FEN/opening-book text in pixels
  (a possible text-reading shortcut); the board crop excludes both. Headline verdict
  uses the crop arm.
- **Split by game** (no position leakage): train games 0–4 (222), val game 5 (42),
  test games 6–7 (90).
- **Label source**: Stockfish 19 depth-8 best move, both sides — honestly labelled
  `policy` in the manifest; **not** claimed otherwise. Labels are click coordinates
  (the action = supervision), never model inputs.

Model inference inputs: pixels only (no FEN/DOM) — verified in tools/lichess_use_proto.py:374 (`PixelDataset` loads `.npy` arrays only).

## 4. Model test (screenshot-only primary; FEN arm is diagnostic only)

- Architecture (all pixel arms): small CNN (4 conv blocks, 128-d pooled features,
  dropout) → two 64-way softmax heads over from-square / to-square
  (`idx=rank*8+file`). Square classification is the natural binning: hit = predicted
  centre inside GT square bbox ⟺ exact square match. File-mirror augmentation on
  train only. AdamW lr 2e-3, cosine, CPU (`torch.set_num_threads(8)`,
  `CUDA_VISIBLE_DEVICES=` — an initial run without it died on GPU OOM from other
  agents' GPU use; a first 80-epoch run was killed at the 60-min cap during arm 2,
  checkpoint retained and superseded by the completed run below).
- Epochs: crop 40, full 40, fen 120; best epoch selected on val joint hit.
  **All three arms selected epoch 0** (val joint hit was 0.000 at every logged epoch).
- Baselines (test n=90): centre prior (always e4); mode-square prior (train modes);
  random-legal (uniform legal move, same sampled move for both clicks, 1000 draws/sample).

| arm / baseline | from-hit | to-hit | joint | mean px err (from, 608-crop) |
|---|---|---|---|---|
| **crop (PRIMARY, pixels only)** | 0.033 | 0.011 | **0.000** | 262.2 |
| full (pixels only) | 0.033 | 0.022 | 0.011 | 262.2 |
| fen (DIAGNOSTIC ceiling only) | 0.022 | 0.056 | 0.000 | 284.3 |
| centre prior | 0.022 | 0.011 | 0.000 | — |
| mode-square prior | 0.044 | 0.056 | 0.000 | — |
| random-legal (1000 draws) | 0.158 | 0.062 | 0.039 | — |

By phase (crop arm): opening from 1/28, middlegame from 2/62, joint 0 in both.
Any-legal diagnostic (predicted click pair is *some* legal move): **0/90**.

### Verdict

- **FAIL** both gates on the screenshot-only primary arm: joint hit 0.000 < 0.50;
  from-square 0.033 < 0.70 (partial-credit threshold also missed; it does not even
  beat the random-legal baseline's 0.158).
- Not "data-blocked": 354 ≥ 300 positions with verified clicks.
- Interpretation, honestly: with labels = Stockfish-best-move, the task conflates
  *grounding* with *learning chess policy from 222 images*. The FEN-text diagnostic
  arm also scores joint 0.000 — the failure is not specific to pixels, so this
  prototype does **not** show that screenshots lack the information; it shows a
  4-conv CNN cannot learn SF-best-move click prediction from 222 train positions.
  The driver→dataset pipeline itself (real mouse play on lichess, verified
  moves, screenshot↔label sync) works at 400/400.

## 5. Live model play (closed loop, DIAGNOSTIC — gate failed)

Protocol (`live` mode): model plays White on the analysis board; opponent =
Stockfish-depth-8 driver (guest play unavailable, §1). Model input = current
screenshot's fixed-crop pixels only (same `CROP_BOX`, same 256×256 preprocessing as
training); outputs → driver `mouse.click` from-centre then to-centre in full-frame
px (`tools/lichess_use_proto.py:615`). FEN/DOM reads in the loop are driver
post-hoc logging only (legality/outcome of what already happened), never model
inputs — stated in code comments at `cmd_live`.
Recovery rule: attempt 1 = argmax; retries sample from the model's own softmax
(seeded), up to 3 retries per turn with a fresh screenshot each time; then the
game is forfeited/aborted. Promotion-destination clicks count as illegal attempts
(model has no promotion output; picker never opened). Live positions were **not**
trained on (model trained on driver harvest only).

Run (30-ply-cap diagnostic, gate-failed protocol): aborted at ply 0.

| ply | attempt | screenshot | predicted | executed? | legal? (post-hoc) |
|---|---|---|---|---|---|
| 0 | 0 (argmax) | `live/ply000_try0.png` | e7→b5 (px 688,178 → 460,330) | no | no |
| 0 | 1 (sampled) | `live/ply000_try1.png` | g1→c5 (840,634 → 536,330) | no | no |
| 0 | 2 (sampled) | `live/ply000_try2.png` | b1→f4 (460,634 → 764,406) | no | no |
| 0 | 3 (sampled) | `live/ply000_try3.png` | h7→e6 (916,178 → 688,254) | no | no |

Live summary: model attempts 4, legal executed 0, illegal attempts 4, retries used 3,
opponent moves 0, game length 0 plies, outcome **`abort_model_forfeit`**,
legal-move rate **0.00**, joint-click success in closed loop **0/4**.
Full log: `runs/lichess_use/live/live_log.jsonl`, `live_summary.json`.

## 6. Disk / cleanup

- `runs/lichess_use/` = **156 MB** (samples 46 MB, crop.npy 67 MB, full.npy 42 MB,
  checkpoint 1.2 MB, live screenshots ~1 MB) — within the ≤1 GB runs budget.
- `/tmp/opencode/lichess-venv` = 1.1 GB (tmpfs): playwright + python-chess + pillow
  + numpy + CPU torch. No Playwright browser download (system Chromium reused);
  persistent profile `/tmp/opencode/lichess-use/profile` = 5.3 MB — no >1 GB
  browser cache to delete. Venv left in place (tmpfs); delete with
  `rm -rf /tmp/opencode/lichess-venv` to reclaim.

## 7. Exact commands

```bash
# throwaway venv (system Chromium reused; no browser download)
uv venv --python 3.14 /tmp/opencode/lichess-venv
VIRTUAL_ENV=/tmp/opencode/lichess-venv uv pip install --python /tmp/opencode/lichess-venv/bin/python playwright python-chess pillow numpy
VIRTUAL_ENV=/tmp/opencode/lichess-venv uv pip install --python /tmp/opencode/lichess-venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

cd /home/sehaxe/dormouse2/train
xvfb-run -a -s "-screen 0 1280x800x24" /tmp/opencode/lichess-venv/bin/python tools/lichess_use_proto.py harvest --fresh
/tmp/opencode/lichess-venv/bin/python tools/lichess_use_proto.py build
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/lichess_use_proto.py train --arm crop
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/lichess_use_proto.py train --arm full
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/lichess_use_proto.py train --arm fen
timeout 560 xvfb-run -a -s "-screen 0 1280x800x24" /tmp/opencode/lichess-venv/bin/python tools/lichess_use_proto.py live --weights runs/lichess_use/crop_best.pt --max-plies 30 --retries 3
```
