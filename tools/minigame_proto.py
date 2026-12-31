#!/usr/bin/env python3
"""Original turn-based dodge mini-game prototype (mechanics clone, zero
copyrighted assets/code/text: enemy, dialogue, patterns all invented here).

Tick semantics (exact, no wallclock): the game advances ONLY via discrete
step_menu/step_bullet calls. One bullet step = 1 tick; a bullet wave lasts
exactly wave_len ticks. Rendering is a pure function of the discrete state.

Phases:
  MENU   - state shows enemy name/HP, flavour lines, player HP.
           actions 0=FIGHT 1=ACT 2=ITEM 3=MERCY (discrete choice).
           Non-terminal menu action -> next BULLET wave (except MERCY when
           the enemy is tired, which ends the episode SPARED).
  BULLET - soul (small heart polygon) inside bordered arena; bullets move
           per tick; actions 0..8 = (dx,dy) in {-1,0,1}^2 scaled 4px/tick.
           Collision (unless invulnerable) costs 1 HP; invuln lasts 8 ticks.

Spare signal (invented): once ACT has tired the enemy, the nameplate turns
gold and a yawn bubble appears (subtlety dial may hide the gold). MERCY then
spares; MERCY before that is an early-mercy mistake (event counted, enemy
enrages: +1 burst next waves). FIGHT to 0 enemy HP ends episode KILLED.
Player HP 0 ends episode DIED.

Rendering: 256x256 frames. Preferred path uses PIL ImageDraw primitives
(rectangle/ellipse/line/polygon/text). If PIL is not importable in the
current interpreter (e.g. torch venv is cp315 while the only Pillow wheel
on disk is cp314), a numpy renderer drawing the same primitives from the
same state is used and PNGs are encoded with stdlib zlib. Layout/coords
are identical; glyphs differ (3x5 bitmap vs PIL default font).

Dataset: scripted EXPERT trajectories (teacher + checker, stated honestly
in metrics). Compact per-step records (soul/bullets/text-features) are
stored; 64x64 frames are re-rendered from those records for the model.
"""
import argparse, hashlib, json, math, os, random, struct, sys, time, zlib
from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except Exception:  # torch venv (cp315) has no Pillow; system python3 does
    Image = ImageDraw = None
    HAS_PIL = False

# ---------------- constants (all invented) ----------------
SIZE = 256
ARENA = (48, 84, 208, 196)          # x0,y0,x1,y1 inside 256x256
SOUL_SPEED = 4.0                    # px per tick per axis
SOUL_R = 5.0
INVULN_TICKS = 8
PLAYER_MAX_HP = 20
ENEMY_MAX_HP = 24
ITEM_HEAL = 5
BULLET_CAP = 22
K_BULLETS = 20                      # padded width in dataset records
CAP_TICKS = 1500                    # endurance-eval bullet-tick cap

# difficulty dial: level -> wave_len, bullet speed, spawn interval, burst,
# ACTs needed to tire the enemy, spare-signal subtlety (0=strong..2=hidden gold)
DIFFS = [
    dict(name="calm",  wave_len=30, speed=1.3, interval=5, burst=2, acts=2, subtle=0),
    dict(name="tide",  wave_len=36, speed=1.9, interval=4, burst=3, acts=2, subtle=1),
    dict(name="rough", wave_len=42, speed=2.5, interval=3, burst=4, acts=3, subtle=2),
]
PATTERNS = ["rain", "cross", "bars", "spokes"]

# bullet actions: index -> (dx,dy); 4 = stay
A9 = [(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)]
A9_ORDER = [4, 1, 3, 5, 7, 0, 2, 6, 8]   # expert tie-break preference

# own little heart polygon (local coords, y down, point at bottom)
HEART_POINTS = [(0,6),(-4,2),(-6,-2),(-4,-5),(-1,-4),(0,-2),(1,-4),(4,-5),(6,-2),(4,2)]

# invented flavour lines (short enough for the text box at 256px)
FLAVOR_START = ["PEBBLIT BLOCKS THE TRAIL.", "IT HUMS A FLAT NOTE."]
FLAVOR_ACT = [["YOU TOSS A SMOOTH STONE.", "IT BLINKS, SLOWLY."],
              ["YOU HUM THE NOTE BACK.", "ITS LIDS DIP ONCE."],
              ["YOU PAT THE GROUND SOFTLY.", "A LONG YAWN BEGINS."]]
FLAVOR_TIRED = ["PEBBLIT YAWNS WIDE.", "ITS GUARD IS GONE."]
FLAVOR_FIGHT = ["YOU SWAT ITS SHOULDER.", "DUST PUFFS OFF ITS BACK."]
FLAVOR_ITEM = ["YOU SHARE SALTED CRUMB.", "WARMTH CREEPS BACK."]
FLAVOR_EMPTY = ["YOUR POUCH IS EMPTY.", "ONLY DUST ROLLS OUT."]
FLAVOR_EARLY = ["TOO SOON, SAYS ITS SNORT.", "IT STAMPS, WIDE AWAKE."]
ENEMY_NAME = "PEBBLIT"

# 3x5 bitmap glyphs for the numpy renderer (rows top->bottom, 3 bits each)
FONT3x5 = {
 'A':("010","101","111","101","101"),'B':("110","101","110","101","110"),
 'C':("011","100","100","100","011"),'D':("110","101","101","101","110"),
 'E':("111","100","110","100","111"),'F':("111","100","110","100","100"),
 'G':("011","100","101","101","011"),'H':("101","101","111","101","101"),
 'I':("111","010","010","010","111"),'J':("001","001","001","101","010"),
 'K':("101","101","110","101","101"),'L':("100","100","100","100","111"),
 'M':("101","111","111","101","101"),'N':("101","111","111","111","101"),
 'O':("010","101","101","101","010"),'P':("110","101","110","100","100"),
 'Q':("010","101","101","110","011"),'R':("110","101","110","101","101"),
 'S':("011","100","010","001","110"),'T':("111","010","010","010","010"),
 'U':("101","101","101","101","111"),'V':("101","101","101","101","010"),
 'W':("101","101","101","111","101"),'X':("101","101","010","101","101"),
 'Y':("101","101","010","010","010"),'Z':("111","001","010","100","111"),
 '0':("111","101","101","101","111"),'1':("010","110","010","010","111"),
 '2':("110","001","010","100","111"),'3':("110","001","010","001","110"),
 '4':("101","101","111","001","001"),'5':("111","100","110","001","110"),
 '6':("011","100","110","101","010"),'7':("111","001","001","010","010"),
 '8':("010","101","010","101","010"),'9':("010","101","011","001","110"),
 '.':("000","000","000","000","010"),',':("000","000","000","010","100"),
 ':':("000","010","000","010","000"),'(' :("001","010","010","010","001"),
 ')':("100","010","010","010","100"),'/':("001","001","010","100","100"),
 '-':("000","000","111","000","000"),'+':("000","010","111","010","000"),
 '%':("101","001","010","100","101"),"'":("010","010","000","000","000"),
 ' ':("000","000","000","000","000"),'*':("101","010","101","000","000"),
 '>':("100","010","001","010","100"),'?':("010","101","001","010","010"),
}

# ---------------- engine ----------------
def _seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2-x1, y2-y1
    L2 = dx*dx + dy*dy
    if L2 <= 0: return math.hypot(px-x1, py-y1)
    t = max(0.0, min(1.0, ((px-x1)*dx + (py-y1)*dy) / L2))
    return math.hypot(px-(x1+t*dx), py-(y1+t*dy))

class Env:
    """Deterministic seeded env. reset(seed) fixes every random draw."""
    def __init__(self):
        self.reset(0)
    def reset(self, seed):
        self.seed = int(seed)
        self.rng = random.Random(self.seed * 1000003 + 17)        # enemy/flavour
        self.spawn_rng = random.Random(self.seed * 7919 + 5)      # bullet spawns
        r = self.rng.random()
        self.diff_level = 0 if r < 0.4 else (1 if r < 0.8 else 2)
        self.diff = DIFFS[self.diff_level]
        self.phase = "menu"               # 'menu' | 'bullet' | 'done'
        self.outcome = None               # 'spared' | 'killed' | 'died' | 'timeout'
        self.player_hp = PLAYER_MAX_HP
        self.enemy_hp = ENEMY_MAX_HP
        self.act_count = 0
        self.items = 2
        self.tired = False                # spare indicator
        self.mercy_early = 0
        self.enrage = 0
        self.waves_cleared = 0
        self.pattern = 0
        self.tick_in_wave = 0
        self.invuln = 0
        self.soul = [(ARENA[0]+ARENA[2])/2.0, (ARENA[1]+ARENA[3])/2.0]
        self.bullets = []                 # [x,y,vx,vy,r,type] type 0=circle 1=h-line 2=v-line
        self.flavor = list(FLAVOR_START)
        self.hits = 0
        self.bullet_ticks_total = 0
        self.menu_turns = 0
        return self
    @property
    def spare_indicator(self):
        return 1.0 if self.tired else 0.0
    # ---- bullet wave plumbing ----
    def _start_wave(self):
        self.phase = "bullet"
        self.pattern = self.waves_cleared % len(PATTERNS)
        self.tick_in_wave = 0
        self.invuln = 0
        self.bullets = []
        self.soul = [(ARENA[0]+ARENA[2])/2.0, (ARENA[1]+ARENA[3])/2.0]
    def _spawn_burst(self):
        d, sr = self.diff, self.spawn_rng
        speed = d["speed"] * (1.0 + 0.15 * self.enrage)
        burst = d["burst"] + (1 if self.enrage > 0 else 0)
        x0, y0, x1, y1 = ARENA
        for _ in range(burst):
            if len(self.bullets) >= BULLET_CAP: break
            p = self.pattern
            if p == 0:    # rain from top
                b = [sr.uniform(x0+4, x1-4), y0-3, sr.uniform(-0.3, 0.3),
                     speed*sr.uniform(0.9, 1.2), sr.uniform(3, 4), 0]
            elif p == 1:  # cross from a corner toward centre-ish
                cx, cy = sr.choice([(x0+3, y0+3), (x1-3, y0+3), (x0+3, y1-3), (x1-3, y1-3)])
                tx, ty = (x0+x1)/2 + sr.uniform(-30, 30), (y0+y1)/2 + sr.uniform(-20, 20)
                vx, vy = tx-cx, ty-cy; n = math.hypot(vx, vy) or 1.0
                b = [cx, cy, vx/n*speed, vy/n*speed, sr.uniform(3, 4), 0]
            elif p == 2:  # horizontal bar sweeping across
                side = sr.choice([-1, 1])
                bx = x0-14 if side < 0 else x1+14
                b = [bx, sr.uniform(y0+8, y1-8), side*speed*0.9, 0.0,
                     sr.uniform(14, 22), 1]
            else:         # spokes: top spawn, wide vx spread
                b = [sr.uniform(x0+4, x1-4), y0-3, sr.uniform(-0.9, 0.9),
                     speed*sr.uniform(0.8, 1.1), sr.uniform(3, 4), 0]
            self.bullets.append(b)
    def _collides(self, px, py):
        for (x, y, vx, vy, r, t) in self.bullets:
            if t == 0:
                if math.hypot(px-x, py-y) < r + SOUL_R: return True
            elif t == 1:
                if _seg_dist(px, py, x-r, y, x+r, y) < SOUL_R + 2: return True
            else:
                if _seg_dist(px, py, x, y-r, x, y+r) < SOUL_R + 2: return True
        return False
    # ---- steps ----
    def step_bullet(self, action):
        assert self.phase == "bullet"
        dx, dy = A9[int(action)]
        x0, y0, x1, y1 = ARENA
        self.soul[0] = min(max(self.soul[0] + dx*SOUL_SPEED, x0+6), x1-6)
        self.soul[1] = min(max(self.soul[1] + dy*SOUL_SPEED, y0+6), y1-6)
        if self.tick_in_wave % self.diff["interval"] == 0:
            self._spawn_burst()
        moved = []
        for b in self.bullets:
            b[0] += b[2]; b[1] += b[3]
            if x0-20 <= b[0] <= x1+20 and y0-20 <= b[1] <= y1+20:
                moved.append(b)
        self.bullets = moved
        if self.invuln == 0 and self._collides(self.soul[0], self.soul[1]):
            self.player_hp -= 1; self.hits += 1; self.invuln = INVULN_TICKS
        if self.invuln > 0: self.invuln -= 1
        self.tick_in_wave += 1
        self.bullet_ticks_total += 1
        if self.player_hp <= 0:
            self.phase = "done"; self.outcome = "died"
        elif self.tick_in_wave >= self.diff["wave_len"]:
            self.waves_cleared += 1
            self.phase = "menu"
            self.bullets = []
        return self
    def step_menu(self, action):
        assert self.phase == "menu"
        self.menu_turns += 1
        a = int(action)
        if a == 0:      # FIGHT
            dmg = self.rng.randint(4, 7)
            self.enemy_hp -= dmg
            self.flavor = list(FLAVOR_FIGHT)
            if self.enemy_hp <= 0:
                self.phase = "done"; self.outcome = "killed"; return self
        elif a == 1:    # ACT
            self.act_count += 1
            if self.act_count >= self.diff["acts"]:
                self.tired = True
                self.flavor = list(FLAVOR_TIRED)
            else:
                self.flavor = list(FLAVOR_ACT[min(self.act_count-1, 2)])
        elif a == 2:    # ITEM
            if self.items > 0:
                self.items -= 1
                self.player_hp = min(PLAYER_MAX_HP, self.player_hp + ITEM_HEAL)
                self.flavor = list(FLAVOR_ITEM)
            else:
                self.flavor = list(FLAVOR_EMPTY)
        else:           # MERCY
            if self.tired:
                self.phase = "done"; self.outcome = "spared"; return self
            self.mercy_early += 1; self.enrage += 1
            self.flavor = list(FLAVOR_EARLY)
        if self.menu_turns > 40:
            self.phase = "done"; self.outcome = "timeout"; return self
        self._start_wave()
        return self
    # ---- features / snapshot ----
    def text_features(self):
        """12 floats handed to the policy (the 'text' channel)."""
        d = self.diff
        return np.array([
            1.0 if self.phase == "bullet" else 0.0,
            self.spare_indicator,
            self.enemy_hp / ENEMY_MAX_HP,
            self.player_hp / PLAYER_MAX_HP,
            min(self.act_count, 3) / 3.0,
            self.items / 2.0,
            min(self.waves_cleared, 6) / 6.0,
            (self.tick_in_wave / d["wave_len"]) if self.phase == "bullet" else 0.0,
            min(self.enrage, 3) / 3.0,
            self.diff_level / 2.0,
            d["subtle"] / 2.0,
            min(self.mercy_early, 3) / 3.0,
        ], dtype=np.float32)
    def scalars(self):
        d = self.diff
        return np.array([self.enemy_hp, self.player_hp, self.act_count, self.items,
                         self.waves_cleared, self.tick_in_wave if self.phase == "bullet" else 0,
                         d["wave_len"], self.diff_level, d["subtle"], self.enrage,
                         self.pattern if self.phase == "bullet" else 0], dtype=np.float32)
    def snapshot(self):
        """Compact renderable state (also the dataset record format)."""
        B = np.zeros((K_BULLETS, 5), dtype=np.float32)   # x,y,vx,vy,r
        T = np.full((K_BULLETS,), -1, dtype=np.int8)
        for i, b in enumerate(self.bullets[:K_BULLETS]):
            B[i] = b[:5]; T[i] = b[5]
        return dict(phase=self.phase, outcome=self.outcome, seed=self.seed,
                    scalars=self.scalars(), soul=np.array(self.soul, dtype=np.float32),
                    bullets=B, btypes=T, flavor=list(self.flavor),
                    tired=self.tired, menu_turns=self.menu_turns)
