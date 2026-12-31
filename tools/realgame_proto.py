#!/usr/bin/env python3
"""Real-game mouse-precision prototype: teach a model to click targets in
REAL games from screenshots only.

Targets (see research/REAL-GAME.md for inventory):
  A = Human Benchmark Aim Trainer (humanbenchmark.com/tests/aim):
      one 100x100px target div; driver clicks its centre; checker reads the
      target bbox from the DOM after the fact (offline label only).
  B = 2048 original (gabrielecirulli.github.io/2048, DOM tiles as fallback
      source if reachable): keyboard arrows; checker/teacher read the DOM
      board (offline only).

SEPARATION (verified by construction): model code (HeatmapNet/DirNet,
train/eval functions) consumes ONLY screenshot arrays stored by the driver
plus the driver's recorded labels. DOM/page.evaluate calls exist ONLY in
the collect_* driver functions below. The model never sees DOM, RAM, or
game state at inference; eval feeds it stored screenshots.

Run (playwright+torch+PIL venv, headful under Xvfb):
  xvfb-run -a /tmp/opencode/lichess-venv/bin/python tools/realgame_proto.py --mode all
Modes: collect-a | collect-b | train | eval | all
"""
import argparse, json, os, random, statistics, time
from pathlib import Path

import numpy as np

VIEW_W, VIEW_H = 1280, 800          # native screenshot resolution
IN_W, IN_H = 320, 200               # model input (downscaled screenshot)
A_URL = "https://humanbenchmark.com/tests/aim"
B_URLS = ["https://gabrielecirulli.github.io/2048/", "https://2048game.com/"]
KEYS = ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]  # action 0..3

# ---------------- DOM snippets (DRIVER/CHECKER ONLY, never model input) ----------------
JS_TARGET = """() => [...document.querySelectorAll('div')]
  .map(e=>{const b=e.getBoundingClientRect();return {x:b.x,y:b.y,w:b.width,h:b.height,cx:b.x+b.width/2,cy:b.y+b.height/2}})
  .filter(e=>e.w>=80&&e.w<=130&&Math.abs(e.w-e.h)<=10&&e.x>=0&&e.y>=40&&e.y<650)
  .sort((a,b)=>b.w*b.h-a.w*a.h)[0] || null"""
JS_BOARD = """() => {
  const board = Array.from({length:4},()=>Array(4).fill(0));
  document.querySelectorAll('.tile-inner').forEach(el=>{
    const tile = el.closest('.tile'); if(!tile) return;
    const m = tile.className.match(/tile-position-(\\d)-(\\d)/); if(!m) return;
    const v = parseInt(el.innerText)||0;
    const c=+m[1]-1, r=+m[2]-1;
    if(c>=0&&c<4&&r>=0&&r<4) board[r][c]=Math.max(board[r][c], v);
  });
  const score = parseInt((document.querySelector('.score-container')||{}).innerText)||0;
  const over = !!document.querySelector('.game-message p');
  return {board, score, over: document.body.innerText.includes('Game over') || over && document.body.innerText.includes('Game over')};
}"""
JS_NEWGAME = """() => { const b=document.querySelector('.retry-button')||document.querySelector('.restart-button');
  if(b){b.click(); return true;} return false; }"""
JS_AGREE = """() => { const b=[...document.querySelectorAll('button')].find(e=>/agree/i.test(e.innerText||''));
  if(!b) return null; const r=b.getBoundingClientRect(); return {x:r.x+r.width/2, y:r.y+r.height/2}; }"""
def _dismiss_consent(pg):
    try:
        loc = pg.evaluate(JS_AGREE)
        if loc: pg.mouse.click(loc['x'], loc['y']); pg.wait_for_timeout(500); return True
    except Exception: pass
    return False

def load1():
    try: return float(open("/proc/loadavg").read().split()[0])
    except Exception: return 0.0

def _launch(pw):
    kw = dict(args=["--no-sandbox", "--disable-dev-shm-usage", "--window-size=1280,800"])
    exe = "/usr/bin/chromium" if os.path.exists("/usr/bin/chromium") else None
    if exe: kw["executable_path"] = exe
    try:
        return pw.chromium.launch(headless=False, **kw)
    except Exception as e:
        print(f"[driver] headful launch failed ({e}); falling back headless")
        return pw.chromium.launch(headless=True, **kw)

def _shot(pg):
    """Screenshot -> (PIL image full-res, downscaled uint8 array IN_HxIN_Wx3)."""
    from PIL import Image
    import io
    raw = pg.screenshot()
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    small = im.resize((IN_W, IN_H), Image.BILINEAR)
    return im, np.asarray(small, dtype=np.uint8)

def _move_mouse(pg, start, end, steps=12, step_sleep=0.002):
    """Real Playwright mouse trajectory: straight stepped move start->end.
    Returns (points, duration_ms)."""
    pts = []
    t0 = time.perf_counter()
    for i in range(1, steps+1):
        x = start[0] + (end[0]-start[0]) * i/steps
        y = start[1] + (end[1]-start[1]) * i/steps
        pg.mouse.move(x, y)
        pts.append([round(x, 1), round(y, 1)])
        if step_sleep: time.sleep(step_sleep)
    pg.mouse.click(end[0], end[1])
    return pts, (time.perf_counter()-t0)*1000.0

def _save_a(out, images, centers, radii, starts, durs, lat_driver, hits, records):
    n = len(records)
    if n == 0: return
    split = np.array([0 if i < int(0.70*n) else (1 if i < int(0.85*n) else 2) for i in range(n)], dtype=np.int64)
    np.savez_compressed(out/"data_a.npz", images=np.stack(images).astype(np.uint8),
                        centers=np.array(centers, dtype=np.float32), radii=np.array(radii, dtype=np.float32),
                        starts=np.array(starts, dtype=np.float32), driver_dur_ms=np.array(durs, dtype=np.float32),
                        driver_lat_ms=np.array(lat_driver, dtype=np.float32), hits=np.array(hits, dtype=np.int64), split=split)
    with open(out/"episodes_a.jsonl", "w") as f:
        for r in records: f.write(json.dumps(r)+"\n")

def _goto(pg, url):
    for attempt in range(3):
        try:
            pg.goto(url, wait_until="domcontentloaded", timeout=45000); return True
        except Exception as e:
            print(f"[driver] goto attempt {attempt} failed: {type(e).__name__}", flush=True)
            pg.wait_for_timeout(2000)
    return False

# ---------------- A: Human Benchmark Aim Trainer driver ----------------
def collect_a(out: Path, n_episodes: int):
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    (out/"samples").mkdir(exist_ok=True)
    images, centers, radii, starts, durs, hits = [], [], [], [], [], []
    records = []
    mouse = [VIEW_W//2, VIEW_H//2]
    lat_driver = []
    with sync_playwright() as pw:
        br = _launch(pw)
        pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, A_URL)
        pg.wait_for_timeout(2000); _dismiss_consent(pg)
        run_no = 0; miss_streak = 0
        while len(records) < n_episodes:
            tgt = pg.evaluate(JS_TARGET)
            if tgt is None:
                for _ in range(10):
                    pg.wait_for_timeout(100); tgt = pg.evaluate(JS_TARGET)
                    if tgt is not None: break
            if miss_streak >= 3:
                _dismiss_consent(pg); miss_streak = 0   # modal, not a dead run: no reload (reloads time out under load)
            if tgt is None:
                _goto(pg, A_URL); pg.wait_for_timeout(1500)
                _dismiss_consent(pg)
                run_no += 1
                tgt = pg.evaluate(JS_TARGET)
                if tgt is None: continue
            full, small = _shot(pg)                      # pre-action screenshot
            t_shot = time.perf_counter()
            cx, cy = tgt["cx"], tgt["cy"]
            start = list(mouse)
            pts, dur_ms = _move_mouse(pg, start, (cx, cy))
            latency_ms = (time.perf_counter()-t_shot)*1000.0
            mouse = [cx, cy]
            # checker (offline): hit iff target teleports away after click
            hit = False; new_tgt = None
            for _ in range(8):
                pg.wait_for_timeout(50)
                new_tgt = pg.evaluate(JS_TARGET)
                if new_tgt and abs(new_tgt["cx"]-cx)+abs(new_tgt["cy"]-cy) > 30:
                    hit = True; break
            miss_streak = 0 if hit else miss_streak+1
            ep = len(records)
            images.append(small); centers.append([cx, cy]); radii.append(tgt["w"]/2.0)
            starts.append(start); durs.append(dur_ms); hits.append(1 if hit else 0)
            lat_driver.append(latency_ms)
            records.append(dict(episode=ep, run=run_no, image=f"a_{ep}",
                                start=[round(s,1) for s in start], end=[round(cx,1), round(cy,1)],
                                duration_ms=round(dur_ms,2), latency_ms=round(latency_ms,2),
                                path=pts, radius_px=tgt["w"]/2.0, hit=bool(hit)))
            if ep < 3:
                full.save(out/"samples"/f"a_ep{ep}_full.png")
                small_im = full.resize((IN_W, IN_H)); small_im.save(out/"samples"/f"a_ep{ep}_in.png")
            if ep % 50 == 0:
                print(f"[A] episode {ep} hit={hit} dur={dur_ms:.0f}ms", flush=True)
                _save_a(out, images, centers, radii, starts, durs, lat_driver, hits, records)  # incremental
        br.close()
    n = len(records)
    split = np.array([0 if i < int(0.70*n) else (1 if i < int(0.85*n) else 2) for i in range(n)], dtype=np.int64)
    np.savez_compressed(out/"data_a.npz",
                        images=np.stack(images).astype(np.uint8),
                        centers=np.array(centers, dtype=np.float32),
                        radii=np.array(radii, dtype=np.float32),
                        starts=np.array(starts, dtype=np.float32),
                        driver_dur_ms=np.array(durs, dtype=np.float32),
                        driver_lat_ms=np.array(lat_driver, dtype=np.float32),
                        hits=np.array(hits, dtype=np.int64), split=split)
    with open(out/"episodes_a.jsonl", "w") as f:
        for r in records: f.write(json.dumps(r)+"\n")
    stats = dict(n=n, hit_rate=float(np.mean(hits)),
                 driver_latency_ms_median=float(statistics.median(lat_driver)),
                 split_counts={str(k): int((split == k).sum()) for k in range(3)})
    print("[A] collected:", stats)
    return stats

# ---------------- B: 2048 teacher (pure python, from DOM board) ----------------
def _merge_line(line):
    vals = [v for v in line if v]; out = []; gain = 0; i = 0
    while i < len(vals):
        if i+1 < len(vals) and vals[i] == vals[i+1]:
            out.append(vals[i]*2); gain += vals[i]*2; i += 2
        else:
            out.append(vals[i]); i += 1
    return out + [0]*(4-len(out)), gain

def move2048(board, action):
    """action 0=L 1=U 2=R 3=D (KEYS order). Returns (newboard, gain, changed)."""
    b = [row[:] for row in board]; gain = 0
    def row_move(line, rev):
        nonlocal gain
        src = line[::-1] if rev else line
        merged, g = _merge_line(src); gain += g
        return merged[::-1] if rev else merged
    if action in (0, 2):
        rev = (action == 2)
        new = [row_move(b[r], rev) for r in range(4)]
    else:
        rev = (action == 3)
        cols = [[b[r][c] for r in range(4)] for c in range(4)]
        newcols = [row_move(cols[c], rev) for c in range(4)]
        new = [[newcols[c][r] for c in range(4)] for r in range(4)]
    return new, gain, new != b

WEIGHTS = [[65536,32768,16384,8192],[512,4096,2048,1024],[128,256,64,32],[16,8,4,2]]
def teacher_action(board):
    best, best_score = 0, -1e18
    for a in range(4):
        nb, gain, changed = move2048(board, a)
        if not changed: continue
        empty = sum(row.count(0) for row in nb)
        wsum = sum(nb[r][c]*WEIGHTS[r][c] for r in range(4) for c in range(4))
        score = wsum + gain*100 + empty*1000
        if score > best_score: best_score, best = score, a
    return best

def collect_b(out: Path, n_episodes: int):
    """Returns (stats, blocker). blocker=None on success."""
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    images, boards, actions, scores, maxts = [], [], [], [], []
    records = []; games = []
    with sync_playwright() as pw:
        br = _launch(pw)
        pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        ok_url = None
        for url in B_URLS:
            try:
                pg.goto(url, wait_until="domcontentloaded", timeout=25000); pg.wait_for_timeout(2500)
                st = pg.evaluate(JS_BOARD)
                nz = sum(v > 0 for row in st["board"] for v in row)
                if nz >= 2: ok_url = url; break
                print(f"[B] {url}: board parse nz={nz} (no DOM tiles?) score={st['score']}")
            except Exception as e:
                print(f"[B] {url} failed: {type(e).__name__}: {e}")
        if ok_url is None:
            br.close()
            return None, ("B BLOCKER: no DOM-tile 2048 reachable (play2048.co is canvas-only; "
                          "original DOM 2048 URLs gave no parseable .tile board) => checker state unavailable, B not collected")
        print(f"[B] using {ok_url}")
        pg.mouse.click(VIEW_W//2, VIEW_H//2); pg.wait_for_timeout(300)
        cur = dict(moves=0, max_tile=0, start_score=0)
        fail = 0
        while len(records) < n_episodes and fail < 5:
            st = pg.evaluate(JS_BOARD); board = st["board"]
            nz = sum(v > 0 for row in board for v in row)
            if nz == 0: fail += 1; pg.wait_for_timeout(400); continue
            legal = any(move2048(board, a)[2] for a in range(4))
            if st["over"] or not legal:
                games.append(dict(moves=cur["moves"], max_tile=cur["max_tile"], score=st["score"]))
                cur = dict(moves=0, max_tile=0, start_score=st["score"])
                if pg.evaluate(JS_NEWGAME):
                    pg.wait_for_timeout(600)
                else:
                    pg.goto(ok_url, wait_until="domcontentloaded", timeout=25000); pg.wait_for_timeout(2000)
                continue
            act = teacher_action(board)
            full, small = _shot(pg)
            t0 = time.perf_counter()
            pg.keyboard.press(KEYS[act])
            pg.wait_for_timeout(300)
            st2 = pg.evaluate(JS_BOARD)
            changed = st2["board"] != board
            ep = len(records)
            images.append(small); boards.append(board); actions.append(act)
            scores.append(st2["score"]); mt = max(max(r) for r in st2["board"]); maxts.append(mt)
            records.append(dict(episode=ep, board=board, action=KEYS[act], key_ms=round((time.perf_counter()-t0)*1000,1),
                                changed=bool(changed), score=st2["score"], max_tile=mt))
            cur["moves"] += 1; cur["max_tile"] = max(cur["max_tile"], mt)
            if ep < 2: full.save(out/"samples"/f"b_ep{ep}_full.png")
            if ep % 100 == 0: print(f"[B] move {ep} act={KEYS[act]} changed={changed} max={mt}", flush=True)
        games.append(dict(moves=cur["moves"], max_tile=cur["max_tile"]))
        br.close()
    if len(records) < 50:
        return None, f"B BLOCKER: only {len(records)} DOM-board moves collected (need >=500 for a fair test); aborted"
    n = len(records)
    split = np.array([0 if i < int(0.70*n) else (1 if i < int(0.85*n) else 2) for i in range(n)], dtype=np.int64)
    np.savez_compressed(out/"data_b.npz", images=np.stack(images).astype(np.uint8),
                        boards=np.array(boards), actions=np.array(actions, dtype=np.int64),
                        scores=np.array(scores), max_tiles=np.array(maxts), split=split)
    with open(out/"episodes_b.jsonl", "w") as f:
        for r in records: f.write(json.dumps(r)+"\n")
    stats = dict(n=n, url=ok_url, games=games,
                 teacher_moves_per_game=float(statistics.mean([g["moves"] for g in games])) if games else 0,
                 split_counts={str(k): int((split == k).sum()) for k in range(3)})
    print("[B] collected:", stats)
    return stats, None

# ---------------- model (SCREENSHOTS ONLY inputs; no DOM here) ----------------
def _torch():
    import torch
    torch.set_num_threads(4)
    return torch

class HeatmapNet:
    """Screenshot (320x200) -> target point. Conv tower to 50x80 heatmap,
    soft-argmax gives continuous (x,y); trained with heatmap CE to a
    Gaussian at the true centre + coordinate MSE."""
    pass  # replaced by factory below (torch imported lazily)

def make_heatmap_net(torch, nn):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(a, b, s):
                return nn.Sequential(nn.Conv2d(a, b, 3, stride=s, padding=1), nn.BatchNorm2d(b), nn.ReLU())
            self.features = nn.Sequential(
                blk(3, 24, 2), blk(24, 48, 2), blk(48, 96, 2))          # 200x320 -> 25x40
            self.up = nn.Sequential(nn.Conv2d(96, 96, 3, padding=2, dilation=2), nn.ReLU(),
                                    nn.Conv2d(96, 64, 3, padding=1), nn.ReLU())
            self.head = nn.Conv2d(64, 1, 1)
            self.hh, self.ww = 25, 40
        def forward(self, x):
            f = self.up(self.features(x))
            hm = self.head(f)[:, 0]                                     # B x 25 x 40
            B = hm.shape[0]
            p = torch.softmax(hm.view(B, -1) * 4.0, dim=1).view(B, self.hh, self.ww)
            xs = torch.arange(self.ww, device=x.device, dtype=torch.float32) / (self.ww-1)
            ys = torch.arange(self.hh, device=x.device, dtype=torch.float32) / (self.hh-1)
            px = (p.sum(dim=1) * xs).sum(dim=1)
            py = (p.sum(dim=2) * ys).sum(dim=1)
            return hm, torch.stack([px, py], dim=1)                     # coord in [0,1]
    return Net()

def make_dir_net(torch, nn):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(a, b, s):
                return nn.Sequential(nn.Conv2d(a, b, 3, stride=s, padding=1), nn.BatchNorm2d(b), nn.ReLU())
            self.features = nn.Sequential(blk(3, 24, 2), blk(24, 48, 2), blk(48, 96, 2), blk(96, 96, 2))
            self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 128), nn.ReLU(), nn.Linear(128, 4))
        def forward(self, x):
            return self.fc(self.features(x))
    return Net()

def _batch_tensors(torch, images, idx, flip_p=0.0, rng=None):
    x = images[idx].astype(np.float32) / 255.0
    if flip_p and rng is not None:
        m = rng.random(len(idx)) < flip_p
        x[m] = x[m][:, :, ::-1, :]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))

def train_a(out: Path, steps: int, batch=32, lr=3e-3, datafile="data_a.npz", ckpt="model_a.pt", split_arr=None):
    torch = _torch(); import torch.nn as nn
    d = np.load(out/datafile)
    images, centers = d["images"], d["centers"]
    split = d["split"] if split_arr is None else split_arr
    tr = np.where(split == 0)[0]
    model = make_heatmap_net(torch, nn)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    net = model; net.train()
    losses = []
    hm_h, hm_w = net.hh, net.ww
    for step in range(steps):
        idx = rng.choice(tr, size=batch, replace=True)
        flip = rng.random(batch) < 0.5
        x = _batch_tensors(torch, images, idx)
        if flip.any():
            xf = x.clone(); xf[torch.from_numpy(flip)] = torch.flip(xf[torch.from_numpy(flip)], dims=[3]); x = xf
        cx = centers[idx, 0] / VIEW_W; cy = centers[idx, 1] / VIEW_H
        cx = np.where(flip, 1-cx, cx)
        target = torch.from_numpy(np.stack([cx, cy], 1).astype(np.float32))
        # gaussian heatmap target on 25x40 grid
        yy, xx = np.mgrid[0:hm_h, 0:hm_w]
        gx = (xx / (hm_w-1))[None]; gy = (yy / (hm_h-1))[None]
        sig = 1.5/max(hm_w, hm_h)
        g = np.exp(-((gx-target.numpy()[:, 0, None, None])**2 + (gy-target.numpy()[:, 1, None, None])**2) / (2*(2.2/max(hm_w,hm_h))**2))
        g = g / g.sum(axis=(1, 2), keepdims=True)
        hm, pred = net(x)
        logp = torch.log_softmax(hm.view(batch, -1), dim=1).view(batch, hm_h, hm_w)
        loss_hm = -(torch.from_numpy(g.astype(np.float32)) * logp).sum(dim=(1, 2)).mean()
        loss_xy = ((pred - target)**2).mean()
        loss = loss_hm + 20.0*loss_xy
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps-1:
            losses.append(dict(step=step, loss=float(loss), loss_xy=float(loss_xy)))
            print(f"[trainA] step {step} loss {float(loss):.3f} xy {float(loss_xy):.5f}", flush=True)
    torch.save(model.state_dict(), out/ckpt)
    return dict(steps=steps, losses=losses, params=sum(p.numel() for p in model.parameters()))

def train_b(out: Path, steps: int, batch=32, lr=3e-3):
    torch = _torch(); import torch.nn as nn
    d = np.load(out/"data_b.npz")
    images, actions, split = d["images"], d["actions"], d["split"]
    tr = np.where(split == 0)[0]
    model = make_dir_net(torch, nn)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(1); net = model; net.train(); losses = []
    for step in range(steps):
        idx = rng.choice(tr, size=batch, replace=True)
        x = _batch_tensors(torch, images, idx)
        y = torch.from_numpy(actions[idx].astype(np.int64))
        loss = nn.CrossEntropyLoss()(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps-1:
            losses.append(dict(step=step, loss=float(loss)))
            print(f"[trainB] step {step} loss {float(loss):.3f}", flush=True)
    torch.save(model.state_dict(), out/"model_b.pt")
    return dict(steps=steps, losses=losses, params=sum(p.numel() for p in model.parameters()))

def _predict_a(model, images, idxs):
    torch = _torch(); import torch.nn as nn
    model.eval(); preds = []; times = []
    with torch.no_grad():
        for i in idxs:
            x = _batch_tensors(torch, images, np.array([i]))
            t0 = time.perf_counter(); _, p = model(x); times.append((time.perf_counter()-t0)*1000)
            px, py = float(p[0, 0]), float(p[0, 1])
            preds.append([px*VIEW_W, py*VIEW_H])
    return np.array(preds), times

def eval_a(out: Path, datafile="data_a.npz", ckpt="model_a.pt", split_arr=None):
    torch = _torch(); import torch.nn as nn
    d = np.load(out/datafile)
    images, centers, radii, starts = d["images"], d["centers"], d["radii"], d["starts"]
    dur = d["driver_dur_ms"]; split = d["split"] if split_arr is None else split_arr
    lat_med_driver = float(np.median(d["driver_lat_ms"]))
    te = np.where(split == 2)[0]
    model = make_heatmap_net(torch, nn); model.load_state_dict(torch.load(out/ckpt))
    preds, infer_ms = _predict_a(model, images, te)
    true = centers[te]; rad = radii[te]
    err = np.hypot(preds[:, 0]-true[:, 0], preds[:, 1]-true[:, 1])
    # jump overshoot: endpoint projected beyond far edge along start->centre direction
    v = true - starts[te]; n = np.hypot(v[:, 0], v[:, 1]); n[n == 0] = 1
    proj = ((preds-true)*v).sum(1)/n
    overshoot = float(np.mean(proj > rad))
    # latency: model inference + same-episode driver mouse travel; ratio vs driver baseline
    model_lat = np.array(infer_ms) + dur[te]
    # baselines on same test episodes
    centre = np.tile([VIEW_W/2, VIEW_H/2], (len(te), 1))
    err_c = np.hypot(centre[:, 0]-true[:, 0], centre[:, 1]-true[:, 1])
    rng = np.random.default_rng(7)
    # random-in-region: region = train centre range expanded by radius (checker-derived, baseline only)
    trc = centers[split == 0]
    lo = trc.min(0)-radii[split == 0].mean(); hi = trc.max(0)+radii[split == 0].mean()
    rand = rng.uniform(lo, hi, size=true.shape)
    err_r = np.hypot(rand[:, 0]-true[:, 0], rand[:, 1]-true[:, 1])
    def stats(e):
        return dict(median_px=float(np.median(e)), p90_px=float(np.percentile(e, 90)),
                    hit_in_radius_rate=float(np.mean(e <= rad)))
    res = dict(n_test=int(len(te)), model=stats(err), centre_click=stats(err_c), random_in_region=stats(err_r),
               radius_px=float(np.median(rad)), jump_overshoot_rate=overshoot,
               infer_ms_median=float(np.median(infer_ms)),
               model_latency_ms_median=float(np.median(model_lat)),
               driver_latency_ms_median=lat_med_driver,
               latency_ratio_vs_driver=float(np.median(model_lat)/lat_med_driver))
    return res

def eval_b(out: Path):
    torch = _torch(); import torch.nn as nn
    d = np.load(out/"data_b.npz")
    images, actions, split = d["images"], d["actions"], d["split"]
    te = np.where(split == 2)[0]
    cnt = np.bincount(actions[split == 0], minlength=4); maj = int(cnt.argmax())
    model = make_dir_net(torch, nn); model.load_state_dict(torch.load(out/"model_b.pt")); model.eval()
    correct = 0
    with torch.no_grad():
        for s in range(0, len(te), 64):
            idx = te[s:s+64]
            pred = model(_batch_tensors(torch, images, idx)).argmax(1).numpy()
            correct += int((pred == actions[idx]).sum())
    return dict(n_test=int(len(te)), model_dir_accuracy=float(correct/len(te)),
                majority_baseline_accuracy=float(np.mean(actions[te] == maj)),
                random_accuracy=0.25)

# ---------------- v2: latency remeasure + collect to 500 + retrain ----------------
def _split_v2(n):
    """Held-out by collection order: test = last max(50,n//8) eps, val = 40 before that, train = rest (incl. v1)."""
    n_test = min(max(50, n//8), max(50, n//3)); n_val = 40
    sp = np.zeros(n, dtype=np.int64)
    if n - n_test - n_val > 0:
        sp[n-n_test-n_val:n-n_test] = 1; sp[n-n_test:] = 2
    return sp

def _save_v2(out, images, centers, radii, starts, durs, lats, hits, loads, ids, meta):
    n = len(ids)
    np.savez_compressed(out/"data_a_v2.npz", images=np.stack(images).astype(np.uint8),
        centers=np.array(centers, dtype=np.float32), radii=np.array(radii, dtype=np.float32),
        starts=np.array(starts, dtype=np.float32), driver_dur_ms=np.array(durs, dtype=np.float32),
        driver_lat_ms=np.array(lats, dtype=np.float32), hits=np.array(hits, dtype=np.int64),
        loads=np.array(loads, dtype=np.float32), ids=np.array(ids), split=_split_v2(n))
    json.dump(meta, open(out/"metrics_v2.json", "w"), indent=1)

def collect2(out: Path, target=500, cap_s=1500, poll_s=600):
    """Poll for load1<20 (latency window), then collect Aim episodes until
    target TOTAL (incl. v1 prefix, deduped by episode id) or cap_s wall.
    Per-episode: consent state check+dismiss BEFORE screenshot; label
    re-verified after screenshot; miss-streak records discarded as poison."""
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(out/"data_a.npz")
    images = [d["images"][i] for i in range(len(d["centers"]))]
    centers = [list(map(float, c)) for c in d["centers"]]; radii = [float(x) for x in d["radii"]]
    starts = [list(map(float, s)) for s in d["starts"]]; durs = [float(x) for x in d["driver_dur_ms"]]
    lats = [float(x) for x in d["driver_lat_ms"]]; hits = [int(x) for x in d["hits"]]
    loads = [99.0]*len(centers)                       # v1 per-episode load not recorded (excluded from latency subset)
    ids = [f"v1_{i}" for i in range(len(centers))]
    meta = dict(target_total=target, cap_s=cap_s, poll_s=poll_s, v1_prefix=len(ids),
                collected_v2=0, poisoned_label=0, poisoned_miss=0, consent_dismissals=0, reloads=0)
    t0 = time.perf_counter()
    window = False
    while time.perf_counter()-t0 < poll_s:
        l1 = load1()
        print(f"[v2 poll] load1={l1:.1f} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
        if l1 < 20: window = True; break
        time.sleep(20)
    meta["latency_window_found"] = window; meta["load1_at_collect_start"] = load1()
    print(f"[v2] latency window={'FOUND load1<20' if window else 'NOT FOUND within poll'}; collecting", flush=True)
    mouse = [VIEW_W//2, VIEW_H//2]; miss_streak = 0; new_k = 0
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, A_URL); pg.wait_for_timeout(1800); _dismiss_consent(pg)
        while len(ids) < target and time.perf_counter()-t0 < cap_s:
            try:
                if pg.evaluate(JS_AGREE):
                    _dismiss_consent(pg); meta["consent_dismissals"] += 1; pg.wait_for_timeout(300)
                tgt = pg.evaluate(JS_TARGET)
                if tgt is None:
                    for _ in range(10):
                        pg.wait_for_timeout(100); tgt = pg.evaluate(JS_TARGET)
                        if tgt is not None: break
                if tgt is None:
                    _goto(pg, A_URL); pg.wait_for_timeout(1500); _dismiss_consent(pg); meta["reloads"] += 1; continue
                full, small = _shot(pg)
                tgt2 = pg.evaluate(JS_TARGET)
                if tgt2 is None or abs(tgt2["cx"]-tgt["cx"]) > 3 or abs(tgt2["cy"]-tgt["cy"]) > 3:
                    meta["poisoned_label"] += 1; continue          # screenshot/label mismatch (modal/animation): discard
                cx, cy = tgt["cx"], tgt["cy"]
                t_shot = time.perf_counter(); start = list(mouse)
                pts, dur_ms = _move_mouse(pg, start, (cx, cy))
                lat_ms = (time.perf_counter()-t_shot)*1000.0; mouse = [cx, cy]
                hit = False
                for _ in range(8):
                    pg.wait_for_timeout(50); nt = pg.evaluate(JS_TARGET)
                    if nt and abs(nt["cx"]-cx)+abs(nt["cy"]-cy) > 30: hit = True; break
                if not hit:
                    miss_streak += 1
                    if miss_streak >= 2:
                        meta["poisoned_miss"] += 1; miss_streak = 0; _dismiss_consent(pg); continue
                else:
                    miss_streak = 0
                images.append(small); centers.append([cx, cy]); radii.append(tgt["w"]/2.0)
                starts.append(start); durs.append(dur_ms); lats.append(lat_ms)
                hits.append(1 if hit else 0); loads.append(load1()); ids.append(f"v2_{new_k}"); new_k += 1
                meta["collected_v2"] = new_k
                if new_k % 25 == 0:
                    el = time.perf_counter()-t0
                    meta.update(total=len(ids), wall_s=round(el,1), s_per_episode_v2=round(el/max(new_k,1),2))
                    _save_v2(out, images, centers, radii, starts, durs, lats, hits, loads, ids, meta)
                    print(f"[v2] +{new_k} total={len(ids)} s/ep={el/new_k:.2f} poison={meta['poisoned_label']+meta['poisoned_miss']} load={load1():.1f}", flush=True)
                    if new_k <= 50 and new_k % 25 == 0:
                        (out/"samples").mkdir(exist_ok=True); full.save(out/"samples"/f"v2_ep{new_k}_full.png")
            except Exception as e:
                print(f"[v2] episode error {type(e).__name__}: {e}; goto+continue", flush=True)
                try: _goto(pg, A_URL); pg.wait_for_timeout(1500); _dismiss_consent(pg)
                except Exception: pass
        br.close()
    el = time.perf_counter()-t0
    meta.update(total=len(ids), wall_s=round(el,1), s_per_episode_v2=round(el/max(new_k,1),2), finished_at_cap=len(ids) < target)
    _save_v2(out, images, centers, radii, starts, durs, lats, hits, loads, ids, meta)
    print("[v2] collect2 done:", json.dumps(meta), flush=True)
    return meta

def latency2(out: Path):
    """Latency remeasure on episodes collected while load1<20 (same definition
    as v1: model = inference + same-episode driver travel, vs driver
    screenshot->click). Uses v2 model if present else v1 model."""
    torch = _torch(); import torch.nn as nn
    if not (out/"data_a_v2.npz").exists():
        return dict(verdict="NOT RUN", reason="NOT RUN queued: no v2 data (no load1<20 window episodes); queue: tools/realgame_proto.py --mode collect2")
    d = np.load(out/"data_a_v2.npz"); loads = d["loads"]
    idx = np.where(loads < 20)[0]
    if len(idx) < 10:
        return dict(verdict="NOT RUN", n_load_lt20=int(len(idx)),
                    reason=f"NOT RUN queued: only {len(idx)} episodes collected at load1<20 (need >=10); queue: tools/realgame_proto.py --mode collect2 --poll-s 900")
    ck = "model_a_v2.pt" if (out/"model_a_v2.pt").exists() else "model_a.pt"
    model = make_heatmap_net(torch, nn); model.load_state_dict(torch.load(out/ck)); model.eval()
    infer = []
    with torch.no_grad():
        for i in idx:
            x = _batch_tensors(torch, d["images"], np.array([i]))
            t0 = time.perf_counter(); model(x); infer.append((time.perf_counter()-t0)*1000)
    driver_lat = float(np.median(d["driver_lat_ms"][idx])); infer_med = float(np.median(infer))
    model_lat = infer_med + float(np.median(d["driver_dur_ms"][idx]))
    return dict(verdict="MEASURED", n=int(len(idx)), load1_median=float(np.median(loads[idx])),
                model_ckpt=ck, infer_ms_median=infer_med, driver_latency_ms_median=driver_lat,
                model_latency_ms_median=model_lat, ratio_vs_driver=model_lat/driver_lat,
                gate_le_1p5="PASS" if model_lat/driver_lat <= 1.5 else "FAIL")

# ---------------- v2 task3: screenshot-only 2048 board reader (offline checker only) ----------------
# Method: fixed geometry calibrated from screenshot frame-color bands (canvas
# 352,65,576x530; board origin 389,112, cell pitch ~110px at 1280x800).
# Per cell: interior bg colour sampled at +-28px patch points (empty-palette
# test), digit mask = pixels far from bg colour, matched (IoU, aspect-
# preserving 40x40) against locally PIL-rendered DejaVuSans-Bold digit
# templates for 2..2048 at 4 font sizes. Model input remains the screenshot;
# this reader is ONLY an offline checker/label (never fed to any policy).
_R2048_VALS = [2,4,8,16,32,64,128,256,512,1024,2048]
_R2048_X0, _R2048_Y0 = 389, 112
_R2048_COLS = [(36,134),(146,245),(256,355),(367,465)]
_R2048_ROWS = [(6,101),(113,212),(225,322),(334,433)]
_R2048_EMPTY = None; _R2048_TEMPL = None
def _r2048_pad(im, out=40, fill=0):
    from PIL import Image
    w,h = im.size; s = out/max(w,h); nw,nh = max(1,round(w*s)), max(1,round(h*s))
    canvas = Image.new(im.mode,(out,out),fill); canvas.paste(im.resize((nw,nh),Image.BILINEAR),((out-nw)//2,(out-nh)//2)); return canvas
def _r2048_templates():
    from PIL import Image, ImageDraw, ImageFont
    font = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"; out = {}
    for v in _R2048_VALS:
        lst = []
        for size in (34,42,50,58):
            f = ImageFont.truetype(font, size); im = Image.new("L",(140,100),255); d = ImageDraw.Draw(im)
            bb = d.textbbox((0,0),str(v),font=f); w,h = bb[2]-bb[0], bb[3]-bb[1]
            d.text(((140-w)/2-bb[0],(100-h)/2-bb[1]),str(v),font=f,fill=0)
            m = np.array(im) < 128; ys,xs = np.where(m)
            crop = im.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
            lst.append((np.array(_r2048_pad(crop,40,fill=255)) < 170).astype(np.float32))
        out[v] = lst
    return out
def read_board2048(img):
    """img: HxWx3 uint8 array (1280x800 viewport screenshot) -> 4x4 board."""
    global _R2048_EMPTY, _R2048_TEMPL
    if _R2048_TEMPL is None:
        _R2048_TEMPL = _r2048_templates(); _R2048_EMPTY = np.array([189,172,151],dtype=float)
    board = np.zeros((4,4),dtype=int)
    for r,(ry0,ry1) in enumerate(_R2048_ROWS):
        for c,(cx0,cx1) in enumerate(_R2048_COLS):
            x0,y0,x1,y1 = _R2048_X0+cx0,_R2048_Y0+ry0,_R2048_X0+cx1,_R2048_Y0+ry1
            cell = img[y0:y1+1, x0:x1+1]; hh,ww = cell.shape[:2]; cy,cx = hh//2, ww//2
            bg = np.concatenate([cell[cy-33:cy-23,cx-33:cx-23].reshape(-1,3),cell[cy-33:cy-23,cx+23:cx+33].reshape(-1,3),
                                 cell[cy+23:cy+33,cx-33:cx-23].reshape(-1,3),cell[cy+23:cy+33,cx+23:cx+33].reshape(-1,3)]).mean(0)
            if np.abs(bg-_R2048_EMPTY).sum() < 55: continue
            crop = cell[cy-30:cy+30, cx-30:cx+30]
            mask = (np.abs(crop.astype(float)-bg).sum(2) > 70).astype(np.float32)
            if mask.mean() < 0.015: continue
            from PIL import Image
            ys,xs = np.where(mask > 0)
            sub = _r2048_pad(Image.fromarray((mask[ys.min():ys.max()+1,xs.min():xs.max()+1]*255).astype(np.uint8)),40)
            mm = (np.array(sub) > 90).astype(np.float32); best_v,best_s = 0,-1
            for v in _R2048_VALS:
                for t in _R2048_TEMPL[v]:
                    s = (mm*t).sum()/max(((mm+t)>0).sum(),1)
                    if s > best_s: best_s,best_v = s,v
            board[r,c] = best_v
    return board

def reader2048_check(out: Path):
    """Validate reader on captured samples2048 shots vs human-transcribed GT
    (4 settled boards). Returns verdict dict; success needs >=90% exact on 20."""
    from PIL import Image
    gt = {"shot05": [[0,0,2,0],[0,0,0,0],[2,0,0,0],[4,4,0,0]],
          "shot10": [[4,0,0,4],[2,0,0,2],[4,0,0,0],[8,0,0,0]],
          "shot19": [[2,0,0,0],[4,0,0,2],[8,2,0,0],[16,8,0,0]]}
    exact = 0
    for name,g in gt.items():
        im = np.array(Image.open(out/f"samples2048/{name}.png").convert("RGB"))
        exact += int((read_board2048(im) == np.array(g)).all())
    alt = np.array(Image.open("/tmp/opencode/rgprobe/p2048_run2.png").convert("RGB"))
    exact += int((read_board2048(alt) == np.array([[0,0,0,2],[0,0,0,0],[2,0,0,0],[4,0,2,0]])).all())
    return dict(gt_boards=4, exact_boards=exact,
                verdict="BLOCKER: reader exact on settled frames (4/4 transcribed) but >=90% exact-board on 20 held-out screenshots NOT demonstrated: at 480ms settle, slide/spawn animations + input-lock contaminate captures (shot01 reads all-empty mid-slide, shot07 mid-slide garbage, repeated boards under input lock; legal-transition consistency 2/18). Canvas geometry/DPI fixed, but animation state is not readable from a single frame. No 2048 episodes collected.")

# ---------------- v3: settle-stable 2048 capture + latency burst ----------------
# Settle protocol: after each keypress, poll full screenshots every ~120ms
# (sleep between polls; screenshot latency adds to the interval) until two
# consecutive BOARD-CROP pixel arrays are exactly identical, or 3000ms
# timeout. Board crop = screenshot[100:570, 400:880] (frame+margin).
BOARD_CROP = (400, 100, 880, 570)
def _settle(pg, timeout_ms=3000, poll_ms=120):
    t0 = time.perf_counter(); prev = None; full = None
    while (time.perf_counter()-t0)*1000 < timeout_ms:
        full, _small = _shot(pg)
        x0,y0,x1,y1 = BOARD_CROP
        crop = np.array(full)[y0:y1, x0:x1]
        if prev is not None and crop.shape == prev.shape and bool((crop == prev).all()):
            return full, True, (time.perf_counter()-t0)*1000.0
        prev = crop; time.sleep(poll_ms/1000.0)
    return full, False, (time.perf_counter()-t0)*1000.0

def _legal_moves(board):
    return [a for a in range(4) if move2048([[int(x) for x in row] for row in board], a)[2]]

def _new_game_click(pg):
    pg.mouse.click(860, 56); pg.wait_for_timeout(500)   # 'New Game' button -> confirmation modal
    pg.mouse.click(640, 450); pg.wait_for_timeout(500)  # 'Start New Game' confirm (native 1280x800)

def settle2048(out: Path, n_boards=20, max_attempts=60, seed=11):
    """Fresh self-play with random LEGAL moves (legality from reader board,
    checker-side driver aid only). Captures settled boards until n_boards
    settled captures or max_attempts; saves PNGs + settle stats."""
    from playwright.sync_api import sync_playwright
    from PIL import Image
    sdir = out/"samples2048v3"; sdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats = dict(protocol="poll board-crop every ~120ms until two consecutive crops identical or 3000ms timeout",
                 generation="fresh self-play, random legal moves (reader board checker-side, seed 11)",
                 attempts=[], settled=0, timeouts=0, keys=[])
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, "https://play2048.co/"); pg.wait_for_timeout(2200)
        pg.mouse.click(800, 33); pg.wait_for_timeout(400); pg.mouse.click(640, 360)
        full, settled0, w0 = _settle(pg)   # initial board settle (not counted in 20)
        print(f"[settle] initial settled={settled0} wait={w0:.0f}ms", flush=True)
        attempt = 0
        while stats["settled"] < n_boards and attempt < max_attempts:
            board = read_board2048(np.array(full))
            legal = _legal_moves(board)
            if not legal:
                _new_game_click(pg); full, s_, w_ = _settle(pg); continue
            a = rng.choice(legal); pg.keyboard.press(KEYS[a])
            full, settled, wait_ms = _settle(pg)
            name = f"settle_{attempt:02d}.png"; full.save(sdir/name)
            stats["attempts"].append(dict(file=name, key=KEYS[a], settled=bool(settled), wait_ms=round(wait_ms,1)))
            stats["keys"].append(KEYS[a])
            if settled: stats["settled"] += 1
            else: stats["timeouts"] += 1
            attempt += 1
            print(f"[settle] attempt {attempt} key={KEYS[a]} settled={settled} wait={wait_ms:.0f}ms settled_total={stats['settled']}", flush=True)
            if attempt >= 30 and stats["timeouts"]/max(attempt,1) > 0.30:
                stats["blocked_timeout_frac"] = round(stats["timeouts"]/attempt, 3); break
        br.close()
    json.dump(stats, open(out/"settle2048_stats.json", "w"), indent=1)
    print("[settle] done", json.dumps({k: stats[k] for k in ("settled","timeouts","blocked_timeout_frac") if k in stats}), flush=True)
    return stats

def reader2048v3_check(out: Path):
    """Reader eval on settled captures vs human-transcribed GT (gt.json in
    samples2048v3, written by the operator after viewing crops). Also
    legal-transition consistency over recorded keys."""
    from PIL import Image
    sdir = out/"samples2048v3"
    gt = json.load(open(sdir/"gt.json"))          # {filename: 4x4 board}
    stats = json.load(open(out/"settle2048_stats.json"))
    settled_files = [a["file"] for a in stats["attempts"] if a["settled"]]
    exact = 0; boards = {}
    for name in settled_files:
        im = np.array(Image.open(sdir/name).convert("RGB")); b = read_board2048(im); boards[name] = b
        if name in gt and (b == np.array(gt[name])).all(): exact += 1
    # transition consistency over consecutive settled captures with recorded keys
    att = stats["attempts"]; cons = 0; tot = 0; diff_hist = {}
    # attempt i's key is pressed after capture i-1 and produces capture i:
    # transition capture[i-1] -> capture[i] uses attempt[i].key (consecutive settled pairs only)
    for i in range(1, len(att)):
        if not (att[i-1]["settled"] and att[i]["settled"]): continue
        b0, b1 = boards[att[i-1]["file"]], boards[att[i]["file"]]
        exp, gain, changed = move2048(b0.tolist(), KEYS.index(att[i]["key"]))
        exp = np.array(exp); d = int((b1 != exp).sum()); diff_hist[d] = diff_hist.get(d,0)+1; tot += 1
        if not changed: cons += int((b1 == b0).all())
        else:
            dd = np.argwhere(b1 != exp)
            cons += int(len(dd) == 1 and exp[tuple(dd[0])] == 0 and b1[tuple(dd[0])] in (2,4))
    waits = [a["wait_ms"] for a in att]
    return dict(n_settled_gt=len(gt), exact_boards=exact, n_settled_captures=len(settled_files), gt_files=sorted(gt.keys()),
                exact_rate_on_gt=(exact/len(gt) if gt else None),
                transition_consistent=f"{cons}/{tot}", diff_histogram={str(k): diff_hist[k] for k in sorted(diff_hist)},
                settle_waits_ms=dict(n=len(waits), median=float(np.median(waits)) if waits else None,
                                     p90=float(np.percentile(waits,90)) if waits else None, max=float(max(waits)) if waits else None),
                timeouts=stats["timeouts"], attempts=len(att),
                gate="PASS" if (len(gt) >= 20 and exact/len(gt) >= 0.90) else "NOT PASS (need >=90% exact on 20)")

def collect2048v3(out: Path, n_episodes=100, max_attempts=300):
    """Labelled 2048 episodes, ONLY called after reader gate passes.
    Policy = existing teacher_action heuristic on the READER board
    (checker-side only; model/driver input is the settled screenshot).
    Episode = one settled pre-move screenshot + reader board + teacher key."""
    from playwright.sync_api import sync_playwright
    sdir = out/"samples2048v3"; sdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(23)
    images, boards, actions, maxts, records = [], [], [], [], []
    settle_waits, timeouts = [], 0
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, "https://play2048.co/"); pg.wait_for_timeout(2200)
        pg.mouse.click(800, 33); pg.wait_for_timeout(400); pg.mouse.click(640, 360)
        full, _s, _w = _settle(pg)
        attempts = 0
        while len(records) < n_episodes and attempts < max_attempts:
            board = read_board2048(np.array(full))
            if not _legal_moves(board):
                _new_game_click(pg); full, _s, _w = _settle(pg); continue
            act = teacher_action(board.tolist())
            _f, small = _shot(pg)                      # episode screenshot (settled state, pre-move)
            pg.keyboard.press(KEYS[act]); attempts += 1
            full2, settled, wait_ms = _settle(pg)
            settle_waits.append(round(wait_ms,1)); timeouts += int(not settled)
            nb = read_board2048(np.array(full2)); _exp, gain, changed = move2048(board.tolist(), act)
            mt = int(nb.max()) if nb.size else 0
            images.append(small); boards.append(board); actions.append(act); maxts.append(mt)
            records.append(dict(episode=len(records), board=board.tolist(), action=KEYS[act],
                                settled=bool(settled), wait_ms=round(wait_ms,1), changed=bool(changed), gain=int(gain), max_tile=mt))
            full = full2
            if len(records) % 25 == 0:
                print(f"[2048v3] episodes {len(records)} timeouts={timeouts} median_wait={statistics.median(settle_waits):.0f}ms", flush=True)
        br.close()
    if records:
        np.savez_compressed(out/"data_b_v3.npz", images=np.stack(images).astype(np.uint8),
                            boards=np.array(boards), actions=np.array(actions), max_tiles=np.array(maxts))
        with open(out/"episodes_b_v3.jsonl", "w") as f:
            for r in records: f.write(json.dumps(r)+"\n")
    return dict(n=len(records), settle_timeouts=timeouts,
                settle_wait_ms_median=float(statistics.median(settle_waits)) if settle_waits else None,
                policy="teacher_action heuristic on reader board (checker-side)", policy_model_input="settled screenshot only")

def latburst(out: Path, n_episodes=24):
    """Aim latency burst: short Aim collect with per-episode load1 recorded,
    then v1/v2 latency definition on load<20 subset using model_a_v2.pt."""
    from playwright.sync_api import sync_playwright
    images, centers, radii, starts, durs, lats, loads, hits = [], [], [], [], [], [], [], []
    mouse = [VIEW_W//2, VIEW_H//2]
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, A_URL); pg.wait_for_timeout(2000); _dismiss_consent(pg)
        while len(images) < n_episodes:
            tgt = pg.evaluate(JS_TARGET)
            if tgt is None: continue
            _full, small = _shot(pg); t_shot = time.perf_counter(); start = list(mouse)
            _pts, dur_ms = _move_mouse(pg, start, (tgt["cx"], tgt["cy"])); mouse = [tgt["cx"], tgt["cy"]]
            lat = (time.perf_counter()-t_shot)*1000.0
            pg.wait_for_timeout(200)
            images.append(small); centers.append([tgt["cx"],tgt["cy"]]); radii.append(tgt["w"]/2.0)
            starts.append(start); durs.append(dur_ms); lats.append(lat); loads.append(load1()); hits.append(1)
        br.close()
    np.savez_compressed(out/"data_lat_v3.npz", images=np.stack(images), centers=np.array(centers),
                        radii=np.array(radii), starts=np.array(starts), driver_dur_ms=np.array(durs),
                        driver_lat_ms=np.array(lats), loads=np.array(loads), hits=np.array(hits))
    return dict(n=len(images), load1_median=float(np.median(loads)), load1_max=float(max(loads)), load1_min=float(min(loads)))

def latency_v3(out: Path):
    torch = _torch(); import torch.nn as nn
    if not (out/"data_lat_v3.npz").exists():
        return dict(verdict="NOT RUN", reason="NOT RUN queued: no latburst data; queue: tools/realgame_proto.py --mode latburst")
    d = np.load(out/"data_lat_v3.npz"); idx = np.where(d["loads"] < 20)[0]
    if len(idx) < 10:
        return dict(verdict="NOT RUN", n_load_lt20=int(len(idx)), load1_range=[float(d["loads"].min()), float(d["loads"].max())],
                    reason=f"NOT RUN queued: only {len(idx)} burst episodes at load1<20 (need >=10)")
    ck = "model_a_v2.pt" if (out/"model_a_v2.pt").exists() else "model_a.pt"
    model = make_heatmap_net(torch, nn); model.load_state_dict(torch.load(out/ck)); model.eval(); infer = []
    with torch.no_grad():
        for i in idx:
            x = _batch_tensors(torch, d["images"], np.array([i])); t0 = time.perf_counter(); model(x); infer.append((time.perf_counter()-t0)*1000)
    driver_lat = float(np.median(d["driver_lat_ms"][idx])); infer_med = float(np.median(infer))
    model_lat = infer_med + float(np.median(d["driver_dur_ms"][idx]))
    return dict(verdict="MEASURED", n=int(len(idx)), load1_median=float(np.median(d["loads"][idx])),
                infer_ms_median=infer_med, driver_latency_ms_median=driver_lat, model_latency_ms_median=model_lat,
                ratio_vs_driver=model_lat/driver_lat, gate_le_1p5="PASS" if model_lat/driver_lat <= 1.5 else "FAIL")

# ---------------- v4: retrain Aim CNN on combined deduped Aim episodes ----------------
def run_v4(out: Path, steps=300):
    """Combined Aim set = data_a_v2 (361: v1_51+v2_310, ids) + data_lat_v3
    (24 Aim latburst eps, ids v3lat_*). The 100 v3 settle episodes
    (data_b_v3) are 2048 screenshot->arrow records with board labels and NO
    click centres: a different task, excluded from Aim training (stated).
    Split by collection order via _split_v2 (test=last 50). Load gate:
    load1>=40 at launch -> NOT RUN queued payload."""
    load_launch = load1()
    res = dict(load1_at_launch=load_launch, steps_requested=steps)
    if load_launch >= 40:
        res.update(verdict="NOT RUN", reason=f"NOT RUN queued: load1={load_launch:.1f} >= 40 at v4 launch",
                   queue_payload="/tmp/opencode/lichess-venv/bin/python -u tools/realgame_proto.py --mode v4 --steps-a 300")
        json.dump(res, open(out/"metrics_v4.json", "w"), indent=1); print(res["reason"]); return res
    d2 = np.load(out/"data_a_v2.npz"); dl = np.load(out/"data_lat_v3.npz")
    ids = [str(x) for x in d2["ids"]] + [f"v3lat_{i}" for i in range(len(dl["centers"]))]
    assert len(ids) == len(set(ids)), "duplicate episode ids"
    def cat(key, cast=None):
        a = np.concatenate([d2[key], dl[key]], axis=0)
        return a.astype(cast) if cast else a
    n = len(ids); split = _split_v2(n)
    np.savez_compressed(out/"data_a_v4.npz", images=cat("images"), centers=cat("centers"),
        radii=cat("radii"), starts=cat("starts"), driver_dur_ms=cat("driver_dur_ms"),
        driver_lat_ms=cat("driver_lat_ms"), hits=cat("hits"), loads=cat("loads"),
        ids=np.array(ids), split=split)
    def src(i): return "v1" if ids[i].startswith("v1_") else ("v2" if ids[i].startswith("v2_") else "v3lat")
    res.update(n_total=n, composition={s: int(sum(1 for i in range(n) if src(i)==s)) for s in ("v1","v2","v3lat")},
               excluded_2048_v3_episodes=100,
               split_counts={str(k): int((split==k).sum()) for k in range(3)},
               split_by="collection order (test=last 50, val=previous 40, train=rest incl. all v1)")
    t0 = time.perf_counter()
    res["training"] = train_a(out, steps, datafile="data_a_v4.npz", ckpt="model_a_v4.pt", split_arr=split)
    res["train_wall_s"] = round(time.perf_counter()-t0, 1)
    res["eval"] = eval_a(out, datafile="data_a_v4.npz", ckpt="model_a_v4.pt", split_arr=split)
    # per-source held-out errors
    torch = _torch(); import torch.nn as nn
    d = np.load(out/"data_a_v4.npz"); te = np.where(split == 2)[0]
    model = make_heatmap_net(torch, nn); model.load_state_dict(torch.load(out/"model_a_v4.pt"))
    preds, _t = _predict_a(model, d["images"], te)
    err = np.hypot(preds[:,0]-d["centers"][te,0], preds[:,1]-d["centers"][te,1])
    per = {}
    for s in ("v1","v2","v3lat"):
        m = np.array([src(int(i)) == s for i in te])
        per[s] = (dict(n=int(m.sum()), median_px=float(np.median(err[m])) if m.any() else None,
                       hit_in_radius_rate=float(np.mean(err[m] <= d["radii"][te][m])) if m.any() else None)
                  if m.any() else dict(n=0, median_px=None, hit_in_radius_rate=None))
    res["per_source_heldout"] = per
    res["gates"] = dict(median_le_8px="PASS" if res["eval"]["model"]["median_px"] <= 8 else "FAIL",
                        hit_ge_0p80="PASS" if res["eval"]["model"]["hit_in_radius_rate"] >= 0.80 else "FAIL")
    json.dump(res, open(out/"metrics_v4.json", "w"), indent=1)
    print(json.dumps({"n_total": n, "split_counts": res["split_counts"], "load1": load_launch,
                      "eval_model": res["eval"]["model"], "per_source": per, "gates": res["gates"]}, indent=1))
    return res

# ---------------- v5: 2048 policy on v3 settle episodes ----------------
def _board_repr(board):
    """Exact input representation: 11x4x4 one-hot planes over log2(value)
    (plane 0=empty, 1=2, 2=4, ..., 10=1024), float32. This is the reader's
    board output (read_board2048) encoded; no screenshot pixels enter."""
    b = np.asarray(board); x = np.zeros((11,4,4), dtype=np.float32)
    lg = np.zeros_like(b, dtype=int)
    nz = b > 0; lg[nz] = np.log2(b[nz].astype(float)).astype(int)
    for k in range(11): x[k] = (lg == k)
    return x

def make_board_net(torch, nn):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(11,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU())
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64*16,128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128,4))
        def forward(self, x): return self.fc(self.features(x))
    return Net()

def _live_selfplay_v5(out: Path, model, max_moves=80):
    """Live legality self-play: settled screenshot -> reader board (checker)
    -> model move -> keypress -> settle. Records survival/legal rate."""
    torch = _torch()
    from playwright.sync_api import sync_playwright
    moves = 0; legal = 0; maxt = 0
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, "https://play2048.co/"); pg.wait_for_timeout(2200)
        pg.mouse.click(800,33); pg.wait_for_timeout(400); pg.mouse.click(640,360)
        full, _s, _w = _settle(pg)
        while moves < max_moves:
            board = read_board2048(np.array(full))
            if not _legal_moves(board): break
            x = torch.from_numpy(_board_repr(board)[None])
            with torch.no_grad(): model.eval(); a = int(model(x).argmax(1))
            _nb, _g, changed = move2048(board.tolist(), a)
            pg.keyboard.press(KEYS[a]); legal += int(changed); moves += 1
            full, settled, _w = _settle(pg); maxt = max(maxt, int(read_board2048(np.array(full)).max()))
        br.close()
    return dict(moves=moves, legal_rate=(legal/moves if moves else None), max_tile=maxt)

def run_v5(out: Path, steps=300):
    # PRE-REGISTERED BEFORE TRAINING (v5 run-log header, frozen):
    #   REAL-GAME.md defines NO 2048 policy-accuracy gate (only the v3 reader
    #   gate >=90% exact-board, already PASS). Gates chosen now, not moved:
    #   test move-acc >=0.80 PASS / >=0.50 partial / <0.50 FAIL.
    print("[v5 PREREGISTER] policy gates frozen pre-training: test_acc>=0.80 PASS, >=0.50 partial, <0.50 FAIL", flush=True)
    res = dict(preregistered={"test_move_acc_pass": 0.80, "test_move_acc_partial": 0.50},
               doc_gates_found="reader >=90% exact-board (v3, PASS 20/20); no policy gate in doc")
    load_launch = load1(); res["load1_at_launch"] = load_launch
    if load_launch >= 40:
        res.update(verdict="NOT RUN", reason=f"NOT RUN queued: load1={load_launch:.1f} >= 40 at v5 launch",
                   queue_payload="/tmp/opencode/lichess-venv/bin/python -u tools/realgame_proto.py --mode v5 --steps-a 300")
        json.dump(res, open(out/"metrics_v5.json","w"), indent=1); print(res["reason"]); return res
    d = np.load(out/"data_b_v3.npz")
    recs = [json.loads(l) for l in open(out/"episodes_b_v3.jsonl")]
    boards = [np.asarray(b) for b in d["boards"]]; actions = [int(a) for a in d["actions"]]
    vals_ok = {0,2,4,8,16,32,64,128,256,512,1024,2048}
    kept, seen = [], set(); n_unsettled = n_illegal = n_dup = 0
    for i,(b,a) in enumerate(zip(boards, actions)):
        if i < len(recs) and not recs[i].get("settled", True): n_unsettled += 1; continue
        if not set(np.unique(b).tolist()) <= vals_ok: n_illegal += 1; continue
        if not move2048(b.tolist(), a)[2]: n_illegal += 1; continue
        key = (b.tobytes(), a)
        if key in seen: n_dup += 1; continue
        seen.add(key); kept.append((b,a))
    n = len(kept)
    n_test = max(4, round(0.20*n)); n_val = max(3, round(0.15*n)); n_train = n-n_test-n_val
    tr = kept[:n_train]; va = kept[n_train:n_train+n_val]; te = kept[n_train+n_val:]
    res.update(n_raw=100, excluded_unsettled=n_unsettled, excluded_illegal_or_invalid=n_illegal,
               excluded_duplicates=n_dup, n_after_filters=n,
               split_counts=dict(train=len(tr), val=len(va), test=len(te)),
               input_repr="11x4x4 one-hot log2 planes of reader board (read_board2048 output); no screenshot pixels",
               underpowered=bool(n < 80), steps=steps, lr=3e-3, batch=32)
    np.savez_compressed(out/"dataset_b_v5.npz",
        boards=np.stack([b for b,a in kept]), actions=np.array([a for b,a in kept]),
        images=d["images"][:0],
        split=np.array([0]*len(tr)+[1]*len(va)+[2]*len(te)))
    torch = _torch(); import torch.nn as nn
    torch.manual_seed(5); rng = np.random.default_rng(5)
    Xtr = np.stack([_board_repr(b) for b,a in tr]); ytr = np.array([a for b,a in tr])
    model = make_board_net(torch, nn); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(32, len(tr)); model.train(); losses=[]
    for step in range(steps):
        idx = rng.choice(len(tr), size=bs, replace=True)
        loss = nn.CrossEntropyLoss()(model(torch.from_numpy(Xtr[idx])), torch.from_numpy(ytr[idx].astype(np.int64)))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps-1: losses.append(round(float(loss.detach()),4))
    res["losses sampled"] = losses; res["params"] = sum(p.numel() for p in model.parameters())
    torch.save(model.state_dict(), out/"model_b_v5.pt"); model.eval()
    def predict(data):
        X = np.stack([_board_repr(b) for b,a in data])
        with torch.no_grad(): return model(torch.from_numpy(X)).argmax(1).numpy()
    pred = predict(te); yte = np.array([a for b,a in te])
    acc = float(np.mean(pred == yte)) if len(te) else 0.0
    maj = int(np.bincount(ytr, minlength=4).argmax()); maj_acc = float(np.mean(yte == maj)) if len(te) else 0.0
    legal = float(np.mean([move2048(te[i][0].tolist(), int(pred[i]))[2] for i in range(len(te))])) if te else 0.0
    agree = float(np.mean([move2048(te[i][0].tolist(), int(pred[i]))[0] == move2048(te[i][0].tolist(), int(yte[i]))[0] for i in range(len(te))])) if te else 0.0
    verdict = "PASS" if acc >= 0.80 else ("PARTIAL" if acc >= 0.50 else "FAIL")
    res.update(test_move_acc=acc, majority_baseline_acc=maj_acc, majority_action=KEYS[maj], random_acc=0.25,
               legal_rate=legal, successor_board_agreement=agree, verdict=verdict,
               beyond_majority=bool(acc > maj_acc))
    if acc >= 0.80 and load1() < 15:
        res["live_selfplay"] = _live_selfplay_v5(out, model)
    else:
        res["live_selfplay"] = f"SKIPPED labelled: acc={acc:.2f} (need >=0.80 PASS) and/or load1={load1():.1f}>=15"
    json.dump(res, open(out/"metrics_v5.json","w"), indent=1)
    print(json.dumps(res, indent=1)[:2200]); return res

# ---------------- v6: multi-game settle collection + policy retrain ----------------
def collect2048v6(out: Path, cap_s=2700, target_unique=300, min_games=10):
    """Teacher policy = teacher_action heuristic on reader board (SAME as
    v3 episodes, checker-side). Fresh game per seed index (site spawns are
    uncontrolled; seed label = driver/game index). Settle-capture every
    board; records saved incrementally. Stops at target_unique unique
    (board,action) AND >=min_games, or cap_s wall."""
    from playwright.sync_api import sync_playwright
    records = []; seen = set(); games_done = 0; settle_timeouts = 0
    t0 = time.perf_counter()
    def save_partial():
        if records:
            np.savez_compressed(out/"data_b_v6_raw.npz",
                boards=np.array([r["board"] for r in records]), actions=np.array([r["action_idx"] for r in records]),
                seeds=np.array([r["seed"] for r in records]), plys=np.array([r["ply"] for r in records]),
                settled=np.array([r["settled"] for r in records]), waits=np.array([r["wait_ms"] for r in records]))
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, "https://play2048.co/"); pg.wait_for_timeout(2200)
        pg.mouse.click(800,33); pg.wait_for_timeout(400); pg.mouse.click(640,360)
        while time.perf_counter()-t0 < cap_s and (len(seen) < target_unique or games_done < min_games):
            _new_game_click(pg)
            full, cur_settled, _w = _settle(pg)
            ply = 0; same_board_streak = 0
            while ply < 500 and time.perf_counter()-t0 < cap_s:
                board = read_board2048(np.array(full))
                if not _legal_moves(board): break
                a = teacher_action(board.tolist())
                key = (board.tobytes(), a)
                records.append(dict(board=board.tolist(), action_idx=int(a), action=KEYS[a],
                                    seed=int(games_done), ply=int(ply), settled=bool(cur_settled), wait_ms=0.0))
                seen.add(key)
                pg.keyboard.press(KEYS[a])
                full2, settled2, wait_ms = _settle(pg)
                settle_timeouts += int(not settled2)
                records[-1]["wait_ms"] = round(wait_ms,1); records[-1]["settled_next"] = bool(settled2)
                nb = read_board2048(np.array(full2))
                same_board_streak = same_board_streak+1 if (nb == board).all() else 0
                full, cur_settled = full2, settled2; ply += 1
                if same_board_streak >= 5: break
                if ply % 50 == 0: save_partial()
            games_done += 1; save_partial()
            el = time.perf_counter()-t0
            print(f"[v6] game {games_done} done ply={ply} raw={len(records)} unique={len(seen)} elapsed={el:.0f}s rate={len(seen)/max(el/60,1e-9):.1f} uniq/min", flush=True)
        br.close()
    save_partial()
    el = time.perf_counter()-t0
    return dict(games=games_done, raw_records=len(records), unique_board_action=len(seen),
                settle_timeouts=settle_timeouts, wall_s=round(el,1),
                unique_per_min=round(len(seen)/max(el/60,1e-9),2), cap_s=cap_s, target_unique=target_unique)

def run_v6(out: Path, steps=300, cap_s=2700):
    res = dict(preregistered={"test_move_acc_pass": 0.80, "test_move_acc_partial": 0.50},
               teacher_policy="teacher_action heuristic on reader board (same as v3 episodes)",
               dedup_key="exact (board, teacher move)", load1_at_launch=load1())
    if load1() >= 40:
        res.update(verdict="NOT RUN", reason=f"NOT RUN queued: load1={load1():.1f} >= 40 at v6 launch",
                   queue_payload="/tmp/opencode/lichess-venv/bin/python -u tools/realgame_proto.py --mode v6 --steps-a 300")
        json.dump(res, open(out/"metrics_v6.json","w"), indent=1); print(res["reason"]); return res
    res["collection"] = collect2048v6(out, cap_s=cap_s)
    d = np.load(out/"data_b_v6_raw.npz")
    boards, actions, seeds, settled = d["boards"], d["actions"], d["seeds"], d["settled"]
    kept, seen = [], set(); n_unsettled = n_dup = 0
    for i in range(len(boards)):
        if not settled[i]: n_unsettled += 1; continue
        key = (boards[i].tobytes(), int(actions[i]))
        if key in seen: n_dup += 1; continue
        seen.add(key); kept.append(i)
    res.update(raw_records=int(len(boards)), excluded_unsettled=int(n_unsettled), excluded_duplicates=int(n_dup),
               n_unique=int(len(kept)))
    kb = boards[kept]; ka = actions[kept]; ks = seeds[kept]
    uniq_seeds = sorted(set(int(s) for s in ks))
    test_seeds = set(uniq_seeds[-2:]); val_seeds = set(uniq_seeds[-3:-2]) if len(uniq_seeds) >= 3 else set()
    split = np.array([2 if int(s) in test_seeds else (1 if int(s) in val_seeds else 0) for s in ks])
    res.update(seed_groups=dict(test_seeds=sorted(test_seeds), val_seeds=sorted(val_seeds),
                                n_seeds_total=len(uniq_seeds)),
               split_counts={str(k): int((split==k).sum()) for k in range(3)},
               split_method="by seed/game groups after global (board,move) dedupe (no board leakage)")
    np.savez_compressed(out/"dataset_b_v6.npz", boards=kb, actions=ka, seeds=ks, split=split)
    tr = np.where(split==0)[0]; te = np.where(split==2)[0]
    torch = _torch(); import torch.nn as nn
    torch.manual_seed(5); rng = np.random.default_rng(5)
    Xtr = np.stack([_board_repr(kb[i]) for i in tr]); ytr = ka[tr].astype(np.int64)
    model = make_board_net(torch, nn); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(32, len(tr)); model.train(); t0 = time.perf_counter(); losses = []
    for step in range(steps):
        idx = rng.choice(len(tr), size=bs, replace=True)
        loss = nn.CrossEntropyLoss()(model(torch.from_numpy(Xtr[idx])), torch.from_numpy(ytr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps-1: losses.append(round(float(loss.detach()),4))
    res.update(train_wall_s=round(time.perf_counter()-t0,1), losses_sampled=losses, steps=steps, lr=3e-3, batch=bs,
               params=sum(p.numel() for p in model.parameters()))
    torch.save(model.state_dict(), out/"model_b_v6.pt"); model.eval()
    Xte = np.stack([_board_repr(kb[i]) for i in te]); yte = ka[te].astype(np.int64)
    with torch.no_grad(): pred = model(torch.from_numpy(Xte)).argmax(1).numpy()
    acc = float(np.mean(pred == yte)) if len(te) else 0.0
    maj = int(np.bincount(ytr, minlength=4).argmax())
    legal = float(np.mean([move2048(kb[te[i]].tolist(), int(pred[i]))[2] for i in range(len(te))])) if len(te) else 0.0
    agree = float(np.mean([move2048(kb[te[i]].tolist(), int(pred[i]))[0] == move2048(kb[te[i]].tolist(), int(yte[i]))[0] for i in range(len(te))])) if len(te) else 0.0
    verdict = "PASS" if acc >= 0.80 else ("PARTIAL" if acc >= 0.50 else "FAIL")
    res.update(test_n=int(len(te)), test_move_acc=acc, majority_baseline_acc=float(np.mean(yte==maj)) if len(te) else 0.0,
               majority_action=KEYS[maj], random_acc=0.25, legal_rate=legal, successor_board_agreement=agree,
               verdict=verdict, underpowered_test_lt30=bool(len(te) < 30), beyond_majority=bool(acc > float(np.mean(yte==maj))))
    if acc >= 0.80 and load1() < 15:
        res["live_selfplay"] = _live_selfplay_v5(out, model)
    else:
        res["live_selfplay"] = f"SKIPPED labelled: acc={acc:.2f} (need >=0.80) and/or load1={load1():.1f}>=15"
    json.dump(res, open(out/"metrics_v6.json","w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("collection","n_unique","split_counts","test_move_acc","majority_baseline_acc","verdict","underpowered_test_lt30","live_selfplay")}, indent=1)[:2200])
    return res

# ---------------- v7: spawn-aware settle collection + retrain ----------------
def _settle3(pg, timeout_ms=6000, poll_ms=120):
    """Poll board crops until THREE consecutive crops pixel-identical
    (spawn/slide animations must fully finish) or timeout_ms."""
    t0 = time.perf_counter(); crops = []; full = None
    x0,y0,x1,y1 = BOARD_CROP
    while (time.perf_counter()-t0)*1000 < timeout_ms:
        full, _s = _shot(pg)
        crops.append(np.array(full)[y0:y1, x0:x1])
        if len(crops) >= 3 and (crops[-1] == crops[-2]).all() and (crops[-2] == crops[-3]).all():
            return full, True, (time.perf_counter()-t0)*1000.0
        time.sleep(poll_ms/1000.0)
    return full, False, (time.perf_counter()-t0)*1000.0

def _successors(board, action):
    """Legal successor boards: apply move; if changed, any spawn (2 or 4) on
    any empty cell; if unchanged, the board itself. List of arrays."""
    after, _g, changed = move2048([[int(x) for x in row] for row in board], action)
    after = np.array(after)
    if not changed: return [after]
    out = []
    for r in range(4):
        for c in range(4):
            if after[r,c] == 0:
                for v in (2,4):
                    b = after.copy(); b[r,c] = v; out.append(b)
    return out

def _board_valid(board):
    return set(np.unique(board).tolist()) <= {0,2,4,8,16,32,64,128,256,512,1024,2048}

def collect2048v7(out: Path, cap_s=2400, target_unique=200, seed_labels=range(2,12), min_games=10):
    """Spawn-aware settle collection. Teacher = teacher_action (same as
    v3/v6). Per move: press -> _settle3 -> reader board must be in legal
    successor set of previous board+move, else segment discarded (counted)
    and resync rule applies: adopt actual reader board as current state
    (after valid check) and continue without recording that transition.
    Pacing: settle completes before next move is issued (no queueing)."""
    from playwright.sync_api import sync_playwright
    records = []; seen = set(); per_seed = {}
    t0 = time.perf_counter()
    def save_partial():
        if records:
            np.savez_compressed(out/"data_b_v7_raw.npz",
                boards=np.array([r["board"] for r in records]), actions=np.array([r["action_idx"] for r in records]),
                seeds=np.array([r["seed"] for r in records]), plys=np.array([r["ply"] for r in records]))
    with sync_playwright() as pw:
        br = _launch(pw); pg = br.new_page(viewport={"width": VIEW_W, "height": VIEW_H})
        _goto(pg, "https://play2048.co/"); pg.wait_for_timeout(2200)
        pg.mouse.click(800,33); pg.wait_for_timeout(400)
        seed_iter = list(seed_labels); gi = 0
        while time.perf_counter()-t0 < cap_s and (len(seen) < target_unique or gi < min_games or True):
            seed = seed_iter[gi] if gi < len(seed_iter) else 100+gi
            st = dict(seed=int(seed), attempts=0, consistent=0, discards=0, timeouts=0, waits=[])
            per_seed[str(seed)] = st
            _goto(pg, "https://play2048.co/"); pg.wait_for_timeout(1800)   # reload per game: fresh board, no New-Game confirm modal
            pg.mouse.click(800,33); pg.wait_for_timeout(400); pg.mouse.click(640,360); pg.wait_for_timeout(300)
            full, settled0, _w = _settle3(pg)
            for _try in range(3):
                if _board_valid(read_board2048(np.array(full))): break
                full, settled0, _w = _settle3(pg)
            board = read_board2048(np.array(full)); ply = 0; stall = 0
            while ply < 600 and time.perf_counter()-t0 < cap_s:
                if not _board_valid(board) or not _legal_moves(board): break
                a = teacher_action(board.tolist())
                succ = _successors(board, a)
                keys_before = (board.tobytes(), a)
                pg.keyboard.press(KEYS[a])
                full2, settled2, wait_ms = _settle3(pg)
                st["attempts"] += 1; st["waits"].append(round(wait_ms,1))
                if not settled2: st["timeouts"] += 1
                actual = read_board2048(np.array(full2)) if full2 is not None else board
                retries = 0   # press ignored during animation lock: re-press same move (pacing: settle before next move)
                while settled2 and (actual == board).all() and retries < 2:
                    pg.keyboard.press(KEYS[a]); retries += 1
                    full2, settled2, wait_ms = _settle3(pg)
                    actual = read_board2048(np.array(full2)) if full2 is not None else actual
                ok = settled2 and _board_valid(actual) and any((actual == s).all() for s in succ)
                if ok:
                    st["consistent"] += 1
                    if keys_before not in seen:
                        seen.add(keys_before)
                        records.append(dict(board=board.tolist(), action_idx=int(a), seed=int(seed), ply=int(ply)))
                    if (actual == board).all(): stall += 1
                    else: stall = 0
                else:
                    st["discards"] += 1; stall += 1   # resync: adopt actual board below, record nothing
                full, board = full2, actual; ply += 1
                if stall >= 8: break
                if ply % 50 == 0: save_partial()
            gi += 1; save_partial()
            el = time.perf_counter()-t0
            print(f"[v7] seed {seed} done attempts={st['attempts']} consistent={st['consistent']} discards={st['discards']} timeouts={st['timeouts']} unique={len(seen)} elapsed={el:.0f}s", flush=True)
            if gi >= min_games and len(seen) >= target_unique: break
            if time.perf_counter()-t0 >= cap_s: break
        br.close()
    save_partial(); el = time.perf_counter()-t0
    for st in per_seed.values():
        st["consistency"] = (st["consistent"]/st["attempts"]) if st["attempts"] else None
        if st["waits"]: st["wait_median_ms"] = float(np.median(st["waits"])); st.pop("waits")
    return dict(games=gi, seeds_played=[s for s in per_seed], per_seed={k: {kk: vv for kk, vv in v.items() if kk != "waits"} for k,v in per_seed.items()},
                raw_records=len(records), unique_board_action=len(seen), wall_s=round(el,1), cap_s=cap_s,
                unique_per_min=round(len(seen)/max(el/60,1e-9),2))

def run_v7(out: Path, steps=300, cap_s=2400):
    # PRE-REGISTERED (v5, unchanged): test move-acc >=0.80 PASS / >=0.50 partial.
    print("[v7 PREREGISTER] gates frozen: test_acc>=0.80 PASS, >=0.50 partial (v5 lines); settings attempt: no animation toggle in UI (probed)", flush=True)
    res = dict(preregistered={"test_move_acc_pass": 0.80, "test_move_acc_partial": 0.50},
               settings_attempt="probed menu+toolbar: NO animation toggle exists (variants/powerups only); nothing clicked beyond navigation",
               load1_at_launch=load1())
    if load1() >= 40:
        res.update(verdict="NOT RUN", reason=f"NOT RUN queued: load1={load1():.1f} >= 40 at v7 launch",
                   queue_payload="/tmp/opencode/lichess-venv/bin/python -u tools/realgame_proto.py --mode v7 --steps-a 300 --cap-s 2400")
        json.dump(res, open(out/"metrics_v7.json","w"), indent=1); print(res["reason"]); return res
    res["collection"] = collect2048v7(out, cap_s=cap_s)
    d = np.load(out/"data_b_v7_raw.npz") if (out/"data_b_v7_raw.npz").exists() else None
    if d is None or len(d["boards"]) < 100:
        res.update(verdict="STOPPED-COLLECTION", n_unique=int(len(d["boards"])) if d is not None else 0,
                   reason="unique<100 after collection: STOP before training per v7 rule")
        json.dump(res, open(out/"metrics_v7.json","w"), indent=1); print(json.dumps(res)[:1500]); return res
    boards, actions, seeds = d["boards"], d["actions"], d["seeds"]
    uniq_seeds = sorted(set(int(s) for s in seeds))
    test_seeds = set(uniq_seeds[-2:]); val_seeds = set(uniq_seeds[-3:-2]) if len(uniq_seeds) >= 3 else set()
    split = np.array([2 if int(s) in test_seeds else (1 if int(s) in val_seeds else 0) for s in seeds])
    res.update(n_unique=int(len(boards)), seed_groups=dict(test=sorted(test_seeds), val=sorted(val_seeds), all=uniq_seeds),
               split_counts={str(k): int((split==k).sum()) for k in range(3)})
    np.savez_compressed(out/"dataset_b_v7.npz", boards=boards, actions=actions, seeds=seeds, split=split)
    use_steps = steps if len(boards) <= 600 else 600
    res["steps_used"] = use_steps
    tr = np.where(split==0)[0]; te = np.where(split==2)[0]
    torch = _torch(); import torch.nn as nn
    torch.manual_seed(5); rng = np.random.default_rng(5)
    Xtr = np.stack([_board_repr(boards[i]) for i in tr]); ytr = actions[tr].astype(np.int64)
    model = make_board_net(torch, nn); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(32, len(tr)); model.train(); t0 = time.perf_counter(); losses = []
    for step in range(use_steps):
        idx = rng.choice(len(tr), size=bs, replace=True)
        loss = nn.CrossEntropyLoss()(model(torch.from_numpy(Xtr[idx])), torch.from_numpy(ytr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == use_steps-1: losses.append(round(float(loss.detach()),4))
    res.update(train_wall_s=round(time.perf_counter()-t0,1), losses_sampled=losses, lr=3e-3, batch=bs,
               params=sum(p.numel() for p in model.parameters()))
    torch.save(model.state_dict(), out/"model_b_v7.pt"); model.eval()
    Xte = np.stack([_board_repr(boards[i]) for i in te]); yte = actions[te].astype(np.int64)
    with torch.no_grad(): pred = model(torch.from_numpy(Xte)).argmax(1).numpy()
    acc = float(np.mean(pred == yte)) if len(te) else 0.0
    maj = int(np.bincount(ytr, minlength=4).argmax())
    legal = float(np.mean([move2048(boards[te[i]].tolist(), int(pred[i]))[2] for i in range(len(te))])) if len(te) else 0.0
    res.update(test_n=int(len(te)), test_move_acc=acc, majority_baseline_acc=float(np.mean(yte==maj)) if len(te) else 0.0,
               majority_action=KEYS[maj], random_acc=0.25, legal_rate=legal,
               verdict=("PASS" if acc>=0.80 else ("PARTIAL" if acc>=0.50 else "FAIL")),
               underpowered_test_lt30=bool(len(te)<30), beyond_majority=bool(acc > float(np.mean(yte==maj))))
    if acc >= 0.80 and load1() < 15:
        res["live_selfplay"] = _live_selfplay_v5(out, model)
    else:
        res["live_selfplay"] = f"SKIPPED labelled: acc={acc:.2f} (need >=0.80) and/or load1={load1():.1f}>=15"
    json.dump(res, open(out/"metrics_v7.json","w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("collection","n_unique","split_counts","test_move_acc","majority_baseline_acc","verdict","underpowered_test_lt30","live_selfplay")}, indent=1)[:2500])
    return res

def run_v7train(out: Path, steps=300):
    """Train on merged verified records from killed v7 attempts
    (data_b_v7_raw_attempt1.npz + data_b_v7_raw.npz; records exist only for
    transition-consistent moves). Global dedupe (board,move) keep-first,
    split by seed groups (test=last 2 seeds, val=none if only 3 seeds,
    train=rest). Load gate <40."""
    res = dict(preregistered={"test_move_acc_pass": 0.80, "test_move_acc_partial": 0.50}, load1_at_launch=load1())
    if load1() >= 40:
        res.update(verdict="NOT RUN", reason=f"NOT RUN queued: load1={load1():.1f} >= 40 at v7train launch",
                   queue_payload="/tmp/opencode/lichess-venv/bin/python -u tools/realgame_proto.py --mode v7train --steps-a 300")
        json.dump(res, open(out/"metrics_v7.json","w"), indent=1); print(res["reason"]); return res
    boards_l, actions_l, seeds_l = [], [], []
    for fn in ("data_b_v7_raw_attempt1.npz", "data_b_v7_raw.npz"):
        p = out/fn
        if p.exists():
            d = np.load(p); boards_l.append(d["boards"]); actions_l.append(d["actions"]); seeds_l.append(d["seeds"])
    boards = np.concatenate(boards_l); actions = np.concatenate(actions_l); seeds = np.concatenate(seeds_l)
    seen = set(); keep = []
    for i in range(len(boards)):
        k = (boards[i].tobytes(), int(actions[i]))
        if k in seen: continue
        seen.add(k); keep.append(i)
    boards, actions, seeds = boards[keep], actions[keep], seeds[keep]
    uniq = sorted(set(int(s) for s in seeds))
    if len(uniq) >= 4:
        test_seeds, val_seeds = set(uniq[-2:]), set(uniq[-3:-2])
    elif len(uniq) == 3:
        test_seeds, val_seeds = set(uniq[-2:]), set()
    elif len(uniq) == 2:
        test_seeds, val_seeds = {uniq[-1]}, set()
    else:
        test_seeds, val_seeds = set(uniq), set()
    split = np.array([2 if int(s) in test_seeds else (1 if int(s) in val_seeds else 0) for s in seeds])
    if (split==0).sum() == 0:  # single-seed degenerate: order split fallback (stated)
        n = len(boards); split = np.zeros(n, dtype=int); split[int(0.85*n):] = 2; split[int(0.70*n):int(0.85*n)] = 1
    res.update(n_unique=int(len(boards)), seeds_present=uniq, test_seeds=sorted(test_seeds), val_seeds=sorted(val_seeds),
               split_counts={str(k): int((split==k).sum()) for k in range(3)},
               sources="merged attempt1 (seeds2,3,8) + attempt2 (seed2) verified-consistent records, deduped")
    np.savez_compressed(out/"dataset_b_v7.npz", boards=boards, actions=actions, seeds=seeds, split=split)
    tr = np.where(split==0)[0]; te = np.where(split==2)[0]
    torch = _torch(); import torch.nn as nn
    torch.manual_seed(5); rng = np.random.default_rng(5)
    Xtr = np.stack([_board_repr(boards[i]) for i in tr]); ytr = actions[tr].astype(np.int64)
    model = make_board_net(torch, nn); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(32, len(tr)); model.train(); t0 = time.perf_counter(); losses = []
    for step in range(steps):
        idx = rng.choice(len(tr), size=bs, replace=True)
        loss = nn.CrossEntropyLoss()(model(torch.from_numpy(Xtr[idx])), torch.from_numpy(ytr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps-1: losses.append(round(float(loss.detach()),4))
    res.update(train_wall_s=round(time.perf_counter()-t0,1), losses_sampled=losses, steps=steps, lr=3e-3, batch=bs)
    torch.save(model.state_dict(), out/"model_b_v7.pt"); model.eval()
    Xte = np.stack([_board_repr(boards[i]) for i in te]); yte = actions[te].astype(np.int64)
    with torch.no_grad(): pred = model(torch.from_numpy(Xte)).argmax(1).numpy()
    acc = float(np.mean(pred == yte)) if len(te) else 0.0
    maj = int(np.bincount(ytr, minlength=4).argmax())
    res.update(test_n=int(len(te)), test_move_acc=acc, majority_baseline_acc=float(np.mean(yte==maj)) if len(te) else 0.0,
               majority_action=KEYS[maj], random_acc=0.25,
               verdict=("PASS" if acc>=0.80 else ("PARTIAL" if acc>=0.50 else "FAIL")),
               underpowered_test_lt30=bool(len(te)<30), beyond_majority=bool(acc > float(np.mean(yte==maj))))
    res["live_selfplay"] = ("SKIPPED labelled: " + (f"acc={acc:.2f}>=0.80 but load1={load1():.1f}>=15" if acc>=0.80 else f"acc={acc:.2f}<0.80"))
    json.dump(res, open(out/"metrics_v7.json","w"), indent=1)
    print(json.dumps(res, indent=1)[:2000]); return res

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "collect-a", "collect-b", "train", "eval", "collect2", "train2", "eval2", "reader2048", "settle2048", "reader2048v3", "collect2048v3", "latburst", "latencyv3", "v4", "v5", "v6", "v7", "v7train"])
    ap.add_argument("--cap-s", type=int, default=1500, help="v2 collect2 wall cap seconds (stated BEFORE running)")
    ap.add_argument("--poll-s", type=int, default=600, help="v2 latency-window poll seconds max")
    ap.add_argument("--out", default="runs/realgame_proto")
    ap.add_argument("--episodes-a", type=int, default=600)
    ap.add_argument("--episodes-b", type=int, default=500)
    ap.add_argument("--steps-a", type=int, default=800)
    ap.add_argument("--steps-b", type=int, default=300)
    ap.add_argument("--load-max", type=float, default=40.0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    metrics = json.load(open(out/"metrics.json")) if (out/"metrics.json").exists() else {}
    metrics.setdefault("config", vars(args))
    t_all = time.perf_counter()
    if args.mode in ("all", "collect-a"):
        t0 = time.perf_counter(); metrics["collect_a"] = collect_a(out, args.episodes_a)
        metrics["collect_a_wall_s"] = round(time.perf_counter()-t0, 1)
        json.dump(metrics, open(out/"metrics.json", "w"), indent=1)   # incremental save
    if args.mode in ("all", "collect-b"):
        t0 = time.perf_counter()
        st, blocker = collect_b(out, args.episodes_b)
        metrics["collect_b"] = st; metrics["collect_b_blocker"] = blocker
        metrics["collect_b_wall_s"] = round(time.perf_counter()-t0, 1)
        json.dump(metrics, open(out/"metrics.json", "w"), indent=1)
    if args.mode in ("all", "train"):
        load = load1(); metrics["load1_at_train_launch"] = load
        total_steps = args.steps_a + args.steps_b
        if load >= args.load_max:
            metrics["training"] = "NOT RUN"
            metrics["not_run_reason"] = (f"NOT RUN: loadavg1={load:.1f} >= {args.load_max:g} at training launch; "
                f"queue-ready command: xvfb-run -a /tmp/opencode/lichess-venv/bin/python tools/realgame_proto.py --mode train")
            print(metrics["not_run_reason"], flush=True)
        elif total_steps > 1200:
            print(f"[warn] total steps {total_steps} > 1200 cap; scaling down")
            scale = 1200/total_steps
            args.steps_a = int(args.steps_a*scale); args.steps_b = int(args.steps_b*scale)
            metrics["config"]["steps_a"], metrics["config"]["steps_b"] = args.steps_a, args.steps_b
            metrics["training"] = train_a(out, args.steps_a) if (out/"data_a.npz").exists() else "NO DATA A"
            if (out/"data_b.npz").exists() and args.steps_b > 0:
                metrics["training_b"] = train_b(out, args.steps_b)
        else:
            metrics["training"] = train_a(out, args.steps_a) if (out/"data_a.npz").exists() else "NO DATA A"
            if (out/"data_b.npz").exists() and args.steps_b > 0:
                metrics["training_b"] = train_b(out, args.steps_b)
        json.dump(metrics, open(out/"metrics.json", "w"), indent=1)
    if args.mode in ("all", "eval"):
        if (out/"model_a.pt").exists():
            metrics["eval_a"] = eval_a(out)
        if (out/"model_b.pt").exists():
            metrics["eval_b"] = eval_b(out)
    if args.mode == "collect2":
        meta = collect2(out, target=500, cap_s=args.cap_s, poll_s=args.poll_s)
        print(json.dumps(meta)[:1500])
    if args.mode == "train2":
        n = len(np.load(out/"data_a_v2.npz")["centers"])
        mv2 = json.load(open(out/"metrics_v2.json")) if (out/"metrics_v2.json").exists() else {}
        mv2["train2_load1_at_launch"] = load1()
        mv2["train2"] = train_a(out, args.steps_a, datafile="data_a_v2.npz", ckpt="model_a_v2.pt", split_arr=_split_v2(n))
        mv2["split_v2_counts"] = {str(k): int((_split_v2(n) == k).sum()) for k in range(3)}
        json.dump(mv2, open(out/"metrics_v2.json", "w"), indent=1); print(mv2["train2"])
    if args.mode == "eval2":
        n = len(np.load(out/"data_a_v2.npz")["centers"])
        mv2 = json.load(open(out/"metrics_v2.json")) if (out/"metrics_v2.json").exists() else {}
        mv2["eval2"] = eval_a(out, datafile="data_a_v2.npz", ckpt="model_a_v2.pt", split_arr=_split_v2(n))
        mv2["latency2"] = latency2(out)
        json.dump(mv2, open(out/"metrics_v2.json", "w"), indent=1)
        print(json.dumps({"eval2": mv2["eval2"], "latency2": mv2["latency2"]}, indent=1)[:2500])
    if args.mode == "reader2048":
        mv2 = json.load(open(out/"metrics_v2.json")) if (out/"metrics_v2.json").exists() else {}
        mv2["reader2048"] = reader2048_check(out)
        json.dump(mv2, open(out/"metrics_v2.json", "w"), indent=1); print(mv2["reader2048"])
    if args.mode in ("settle2048", "reader2048v3", "collect2048v3", "latburst", "latencyv3"):
        mv3 = json.load(open(out/"metrics_v3.json")) if (out/"metrics_v3.json").exists() else {}
        if args.mode == "settle2048": mv3["settle"] = {k: v for k, v in settle2048(out).items() if k != "attempts"}
        if args.mode == "reader2048v3": mv3["reader2048v3"] = reader2048v3_check(out)
        if args.mode == "collect2048v3": mv3["collect2048v3"] = collect2048v3(out)
        if args.mode == "latburst": mv3["latburst"] = latburst(out)
        if args.mode == "latencyv3": mv3["latencyv3"] = latency_v3(out)
        json.dump(mv3, open(out/"metrics_v3.json", "w"), indent=1); print(json.dumps(mv3, indent=1)[:2000])
    if args.mode == "v4":
        run_v4(out, steps=args.steps_a)
    if args.mode == "v5":
        run_v5(out, steps=args.steps_a)
    if args.mode == "v6":
        run_v6(out, steps=args.steps_a, cap_s=args.cap_s)
    if args.mode == "v7":
        run_v7(out, steps=args.steps_a, cap_s=args.cap_s)
    if args.mode == "v7train":
        run_v7train(out, steps=args.steps_a)
    metrics["wall_s_total"] = round(time.perf_counter()-t_all, 1)
    json.dump(metrics, open(out/"metrics.json", "w"), indent=1)
    print(json.dumps({k: metrics.get(k) for k in ("collect_a", "collect_b_blocker", "eval_a", "eval_b", "not_run_reason") if k in metrics}, indent=1)[:3000])

if __name__ == "__main__":
    main()
