#!/usr/bin/env python3
"""Cicada-style puzzle-hunt prototype: synthetic generator + RAW/TOOL arms.

No real Cicada materials, no network, no src imports. PNGs are written/read
with the stdlib (zlib/struct) because PIL is not installed in this venv;
pixel format is RGB8, LSBs embedded MSB-first row-major, NUL-terminated.

Epoch = artifact -> tool extraction -> key -> next stage, machine-checkable:
  S1 STEGO : PNG, LSB-hidden header text. Checker: extraction == planted.
  S2 CIPHER: ROT-N / Vigenere / XOR-byte over wordlist sentences, params
             only in the S1-style header. Checker: decrypt(header) == plain.
  S3 PRIME : n = p*q, 40- or 80-bit primes, target p+q. Checker: p*q==n.
  CHAIN    : S1 header (own generated output) fed to S2; flag = last word.

Arms (same backbone, same episodes, vocab from train split only):
  RAW : S1 = 16x16 quantized grayscale pixel tokens (PNG downscaled by block
        averaging, /16); S2 = ciphertext only; S3 = decimal n.
  TOOL: S1 = extracted-LSB text + strings runs + hexdump head; S2 = header
        text + ciphertext; S3 = decimal n (identical to RAW).
Tokens: char-level text; XOR/hexdump bytes as single byte tokens Xxx;
pixels as G0..G15. Loss on output tokens only.
"""
import argparse, json, math, random, re, struct, time, zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORDS = (
 "amber anchor arcade arena arrow aspen atlas aurora autumn avenue badger banjo barley barrow basalt beacon birch bison blanket blaze "
 "cedar chisel cinder clover cobalt comet copper coral cove creek dagger daisy dawn delta denim desert ditch dusk dune eagle ember "
 "emerald engine estuary evening fable falcon fawn fern ferry fiber field flint flora flute forge fossil frost garnet geyser ginger "
 "glacier glen granite grape grove harbor hazel heather heron hollow horizon hostel indigo island ivory jade jaguar jasper juniper "
 "kelp kettle kindle kingfisher lagoon lantern lapis laurel lava ledge lemon lentil lever lichen lilac linden linen lion lotus lunar "
 "lynx lyric mace magnet mahogany maize malachite malt maple marble marine market marsh mascot master meadow melody mender mercury "
 "mesa mint mirror mist mocha molten monocle moose morel moss moth mound mulberry mural muscat myrrh myrtle nadir nectar nickel nimbus "
 "nutmeg nylon oak oasis obelisk obsidian ochre onyx opal orbit orchid oregano organ ottoman outback ouzel oval ozone paddle pagoda "
 "palms paprika parade parcel parlor parrot parsley patina pavilion peach pedal peony pepper perch pergola peril petal pewter "
 "phantom pheasant piano pillar pilot pimento pinion pink pinnacle piper pirate pistil pitch pivot pixel plait plane planet "
 "plaster plateau platter plover plum plume pocket pod point poise polar pollen polo pomelo pond pony poplar poppy porch porridge "
 "port porter posy pouch pound powder prairie pram prance prawn prelude premium press pride primer primrose prince prism prison "
 "private prize probe process produce profit prong proof prop prose proud prow prune pry pulse pump pupil purchase purity purse "
 "push putty puzzle pyramid quail quake quarry quartz quasar quay queen query quest queue quick quill quilt quirk quiver "
 "quota quote quoth "
).split()
_seen = set(); _dedup = []
for _w in WORDS:
    _w = _w.lower()
    if _w.isalpha() and len(_w) >= 3 and _w not in _seen:
        _seen.add(_w); _dedup.append(_w)
WORDS = _dedup[:205]
WORDSET = set(WORDS)
VIG_KEYS = ["lemon", "amber", "cobalt", "velvet", "harbor", "quartz", "mosaic", "tundra"]
PRIME_BITS = [40, 80]
SIZES = [48, 64, 80]

# ---------------- ciphers ----------------
def rot(s, n):
    out = []
    for c in s:
        if "a" <= c <= "z":
            out.append(chr((ord(c) - 97 + n) % 26 + 97))
        else:
            out.append(c)
    return "".join(out)

def vig(s, key, dec=False):
    out, j = [], 0
    for c in s:
        if "a" <= c <= "z":
            sh = ord(key[j % len(key)]) - 97
            out.append(chr((ord(c) - 97 + (-sh if dec else sh)) % 26 + 97))
            j += 1
        else:
            out.append(c)
    return "".join(out)

def make_cipher(rng):
    """Random plaintext sentence + cipher params. Returns plain + header."""
    plain = " ".join(rng.sample(WORDS, rng.randint(5, 7)))
    op = rng.choice(["rot", "vig", "xor"])
    if op == "rot":
        key = rng.randint(1, 25)
        ct = rot(plain, key)
        hdr = f"OPROT {key:02d} CT {ct}"
    elif op == "vig":
        key = rng.choice(VIG_KEYS)
        ct = vig(plain, key)
        hdr = f"OPVIG {key} CT {ct}"
    else:
        key = rng.randint(1, 255)
        ctb = bytes(b ^ key for b in plain.encode())
        ct = ctb.hex(" ")
        hdr = f"OPXOR {key:03d} CT {ct}"
    return plain, op, key, hdr

def parse_header(hdr):
    """-> (op, key, ct_repr); key: int shift|keybyte or str word."""
    parts = hdr.split(" ")
    if parts[0] == "OPROT":
        return "rot", int(parts[1]), " ".join(parts[3:])
    if parts[0] == "OPVIG":
        return "vig", parts[1], " ".join(parts[3:])
    if parts[0] == "OPXOR":
        return "xor", int(parts[1]), " ".join(parts[3:])
    raise ValueError(f"bad header {hdr[:30]!r}")

def decrypt_header(hdr):
    op, key, ct = parse_header(hdr)
    if op == "rot":
        return rot(ct, -key)
    if op == "vig":
        return vig(ct, key, dec=True)
    return bytes(int(h, 16) ^ key for h in ct.split()).decode()

def rot_dictionary_baseline(ct):
    """Scripted tool baseline: try all 26 shifts, score wordlist fraction."""
    best, best_sc = None, -1.0
    for sh in range(26):
        cand = rot(ct, -sh)
        sc = sum(w in WORDSET for w in cand.split()) / max(1, len(cand.split()))
        if sc > best_sc:
            best, best_sc = cand, sc
    return best

# ---------------- primes ----------------
def is_prob_prime(n, rng):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2; r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31) + tuple(rng.randrange(2, n - 1) for _ in range(6)):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True

def gen_prime(bits, rng):
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if cand.bit_length() == bits and is_prob_prime(cand, rng):
            return cand

# ---------------- PNG (stdlib) + LSB ----------------
def write_png(pixels):
    """pixels: HxWx3 uint8 array -> PNG bytes (RGB8, filter 0)."""
    h, w = pixels.shape[:2]
    raw = b"".join(b"\x00" + pixels[y].tobytes() for y in range(h))
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))

def read_png(png):
    """Decode our filter-0 RGB8 PNGs -> HxWx3 uint8 array."""
    pos, idat, w = 8, b"", None
    while pos < len(png):
        ln, = struct.unpack(">I", png[pos:pos + 4]); tag = png[pos + 4:pos + 8]
        data = png[pos + 8:pos + 8 + ln]
        if tag == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", data[:10])
            assert depth == 8 and ctype == 2, (depth, ctype)
        elif tag == b"IDAT":
            idat += data
        pos += 12 + ln
    raw = zlib.decompress(idat)
    stride = 1 + w * 3
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride)
    assert (arr[:, 0] == 0).all(), "only filter-0 rows supported"
    return arr[:, 1:].reshape(h, w, 3).copy()

def embed_lsb(pixels, msg):
    flat = pixels.reshape(-1).copy()
    bits = []
    for b in msg + b"\x00":
        bits += [(b >> (7 - i)) & 1 for i in range(8)]
    assert len(bits) <= flat.size, "message too long for image"
    flat[:len(bits)] = (flat[:len(bits)] & 0xFE) | np.array(bits, dtype=np.uint8)
    return flat.reshape(pixels.shape)

def extract_lsb(pixels):
    flat = (pixels.reshape(-1) & 1).tolist()
    out = bytearray()
    for i in range(0, len(flat) - 7, 8):
        byte = 0
        for bit in flat[i:i + 8]:
            byte = (byte << 1) | bit
        if byte == 0:
            break
        out.append(byte)
    return bytes(out)

def make_texture(seed, size, noise_level):
    """level 0: coarse smooth blocks + 2% noise pixels; level 1: per-pixel noise."""
    rng = np.random.default_rng(seed)
    if noise_level == 0:
        coarse = rng.integers(40, 220, size=(max(2, size // 16), max(2, size // 16), 3)).astype(np.int32)
        img = np.kron(coarse, np.ones((16, 16, 1), dtype=np.int32))[:size, :size]
        img = img + rng.integers(-8, 9, size=(size, size, 1))
        mask = rng.random((size, size)) < 0.02
        img[mask] = rng.integers(0, 256, size=(int(mask.sum()), 3))
    else:
        img = rng.integers(0, 256, size=(size, size, 3))
    return np.clip(img, 0, 255).astype(np.uint8)

def strings_runs(png_bytes, max_runs=3, max_chars=48):
    runs = [m.group().decode("ascii", "replace") for m in re.finditer(rb"[ -~]{4,}", png_bytes)]
    return "|".join(runs[:max_runs])[:max_chars] or "-"

# ---------------- episodes ----------------
def make_s1_episode(seed):
    rng = random.Random(seed)
    plain, op, key, hdr = make_cipher(rng)
    noise = rng.choice([0, 1]); size = rng.choice(SIZES)
    tex = make_texture(seed * 7919 + 13, size, noise)
    pixels = embed_lsb(tex, hdr.encode())
    png = write_png(pixels)
    gray = pixels.astype(np.float32).mean(axis=2)
    blk = size // 16
    down = gray.reshape(16, blk, 16, blk).mean(axis=(1, 3))
    quant = np.clip((down / 16).astype(int), 0, 15)
    return {"seed": seed, "plain": plain, "op": op, "key": key, "header": hdr,
            "flag": plain.split()[-1], "noise_level": noise, "size": size,
            "png": png, "pixels16": quant.tolist(),
            "lsb_text": extract_lsb(read_png(png)).decode("ascii", "replace"),
            "strings": strings_runs(png), "hexhead": list(png[:32])}

def make_s2_episode(seed):
    rng = random.Random(seed)
    plain, op, key, hdr = make_cipher(rng)
    return {"seed": seed, "plain": plain, "op": op, "key": key, "header": hdr,
            "flag": plain.split()[-1]}

def make_s3_episode(seed):
    rng = random.Random(seed)
    bits = rng.choice(PRIME_BITS)
    p, q = gen_prime(bits, rng), gen_prime(bits, rng)
    while q == p:
        q = gen_prime(bits, rng)
    return {"seed": seed, "bits": bits, "p": p, "q": q, "n": p * q, "target": str(p + q)}

def check_episode(stage, ep):
    if stage == "s1":
        return ep["lsb_text"] == ep["header"]
    if stage == "s2":
        return decrypt_header(ep["header"]) == ep["plain"]
    return ep["p"] * ep["q"] == ep["n"] and str(ep["p"] + ep["q"]) == ep["target"]

# ---------------- tokenization ----------------
SPECIALS = ["PAD", "BOS", "SEP", "EOS", "UNK", "T1", "T2", "T3"]
def char_tokens(s):
    return list(s)

def byte_tokens(v, v3=False):
    """v3 nibble-pair Arm A: byte -> [H<hi>, L<lo>] (32 shared tokens 0-f).
    v1/v2: single Xxx token."""
    return [f"H{v >> 4:x}", f"L{v & 15:x}"] if v3 else [f"X{v:02x}"]

def header_tokens(hdr, v3=False):
    """XOR headers: key byte and CT hex bytes become Xxx tokens (v1/v2) or
    nibble pairs (v3)."""
    if hdr.startswith("OPXOR"):
        _, _, rest = hdr.partition(" CT ")
        kb, ct = hdr.split(" ")[1], rest
        toks = char_tokens("OPXOR ") + byte_tokens(int(kb), v3) + char_tokens(" CT ")
        for h in ct.split():
            toks += byte_tokens(int(h, 16), v3)
        return toks
    return char_tokens(hdr)

def raw_ct_tokens(ep):
    if ep["op"] == "xor":
        ct = parse_header(ep["header"])[2]
        return [f"X{int(h, 16):02x}" for h in ct.split()]
    return char_tokens(parse_header(ep["header"])[2])

def factor_tool_line(ep):
    """v2 S3 factoring-tool output. Oracle stand-in: generator emits its own
    construction factors (deterministic), verified p*q==n. A true Pollard-rho
    tool on 40/80-bit semiprimes (~2^20-2^40 iterations) is not run; this
    labels the close-to-oracle tool honestly."""
    assert ep["p"] * ep["q"] == ep["n"]
    return f"\nF {ep['p']} {ep['q']}"

def build_io(stage, ep, arm, v2=False, v3=False):
    """-> (input_tokens, output_tokens). v2 TOOL shrinks the S1 bundle to the
    LSB candidate only (SEP-adjacent) and adds the S3 factoring-tool line.
    v3 (Arm A) additionally tokenizes XOR bytes as nibble pairs everywhere
    the TOOL header appears (S1 in+out, S2 in); RAW/v1/v2 unchanged."""
    v2 = v2 or v3
    if stage == "s1":
        if arm == "raw":
            inp = ["T1"] + [f"G{v}" for row in ep["pixels16"] for v in row]
            return inp, header_tokens(ep["header"])
        if v2:
            inp = ["T1"] + header_tokens(ep["lsb_text"], v3=v3)
        else:
            inp = (["T1"] + char_tokens("LSB\n") + header_tokens(ep["lsb_text"])
                   + char_tokens("\nSTR\n") + char_tokens(ep["strings"])
                   + char_tokens("\nHEX\n") + [f"X{b:02x}" for b in ep["hexhead"]])
        return inp, header_tokens(ep["header"], v3=v3)
    if stage == "s2":
        if arm == "raw":
            inp = ["T2"] + raw_ct_tokens(ep)
        else:
            inp = ["T2"] + header_tokens(ep["header"], v3=v3)
        return inp, char_tokens(ep["plain"])
    if stage == "chain":   # v2: shrunk S1 input -> header \n plaintext (own header feeds plain)
        inp, hdr = build_io("s1", ep, "tool", v2=True, v3=v3)
        return inp, hdr + ["\n"] + char_tokens(ep["plain"])
    if arm == "tool" and v2:
        inp = ["T3"] + char_tokens(str(ep["n"])) + char_tokens(factor_tool_line(ep))
    else:
        inp = ["T3"] + char_tokens(str(ep["n"]))          # v1 S3: arms identical by design
    return inp, char_tokens(ep["target"])

def tokens_to_text(toks):
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if len(t) == 2 and t[0] in "HL" and t[1] in "0123456789abcdef":
            if t[0] == "H" and i + 1 < len(toks) and len(toks[i + 1]) == 2 and toks[i + 1][0] == "L":
                out.append(t[1] + toks[i + 1][1] + " "); i += 2; continue
            i += 1; continue
        if len(t) == 3 and t[0] == "X" and all(c in "0123456789abcdef" for c in t[1:]):
            out.append(t[1:] + " ")
        elif len(t) == 2 and t[0] == "G" and t[1].isdigit():
            pass
        elif t in SPECIALS or t.startswith("T") and len(t) == 2:
            pass
        else:
            out.append(t)
        i += 1
    return "".join(out).strip()

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.heads, self.hd = heads, d // heads
    def forward(self, x, kv, pos_start, use_cache=False):
        B, T, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).reshape(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2); v = torch.cat([kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None
        att = F.scaled_dot_product_attention(q, k, v, is_causal=(kv is None))
        x = x + self.proj(att.transpose(1, 2).reshape(B, T, d))
        x = x + self.mlp(self.ln2(x))  # ln2 pre-norm on residual stream
        return x, new_kv

class LM(nn.Module):
    def __init__(self, vocab, d=160, layers=3, heads=5, max_len=640, ptr=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.ln = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        if ptr:  # v4 Arm B pointer/copy head over TOOL-buffer positions
            self.ptr_q = nn.Linear(d, d, bias=False); self.ptr_k = nn.Linear(d, d, bias=False)
    def forward(self, ids, kv=None, pos_start=0, return_hidden=False):
        T = ids.shape[1]
        pos = torch.arange(pos_start, pos_start + T, device=ids.device).unsqueeze(0)
        x = self.emb(ids) + self.pos(pos.clamp(max=self.pos.num_embeddings - 1))
        new_kv = [] if kv is not None else None
        for i, blk in enumerate(self.blocks):
            x, nkv = blk(x, None if kv is None else kv[i], pos_start, use_cache=(kv is not None))
            if new_kv is not None:
                new_kv.append(nkv)
        h = self.ln(x)
        return (self.head(h), new_kv, h) if return_hidden else (self.head(h), new_kv)

@torch.no_grad()
def generate(model, prompt_ids, stoi, max_new=96):
    model.eval()
    PAD, EOS = stoi["PAD"], stoi["EOS"]
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    kv = [None] * len(model.blocks)
    logits, kv = model(ids, kv=kv, pos_start=0)
    nxt = int(torch.argmax(logits[0, -1]).item())
    out = []
    for step in range(max_new):
        if nxt == EOS:
            break
        out.append(nxt)
        if step == max_new - 1:
            break
        logits, kv = model(torch.tensor([[nxt]]), kv=kv, pos_start=len(prompt_ids) + step)
        nxt = int(torch.argmax(logits[0, -1]).item())
    return out

def ptr_expected_byte_index(gen_ids, stoi, byte_ids):
    """Arm B decode state: byte ordinal expected next, or None (LM emits)."""
    pre = [stoi[c] for c in "OPXOR "]
    if gen_ids[:6] != pre:
        return None
    if len(gen_ids) == 6:
        return 0
    if gen_ids[6] not in byte_ids:
        return None
    if len(gen_ids) < 12:
        return None
    if gen_ids[7:12] != [stoi[c] for c in " CT "]:
        return None
    if len(gen_ids) == 12:
        return 1
    if all(t in byte_ids for t in gen_ids[12:]):
        return 1 + len(gen_ids[12:])
    return None

@torch.no_grad()
def generate_ptr(model, prompt_ids, stoi, itos, max_new=96):
    """v4 greedy with pointer override: at XOR byte positions, copy the input
    token at the pointer-argmax TOOL-buffer position instead of LM argmax."""
    model.eval()
    EOS = stoi["EOS"]
    byte_ids = {i for i, t in enumerate(itos) if is_byte_tok(t)}
    src_pos = [i for i, t in enumerate(prompt_ids) if itos[t] and is_byte_tok(itos[t])]
    d = model.emb.embedding_dim
    K = None
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    kv = [None] * len(model.blocks)
    logits, kv, h = model(ids, kv=kv, pos_start=0, return_hidden=True)
    if src_pos and getattr(model, "ptr_q", None) is not None:
        K = model.ptr_k(h[0, src_pos])                            # (n_src, d)
    cur_h = h[0, -1]
    nxt = int(torch.argmax(logits[0, -1]).item())
    out = []
    for step in range(max_new):
        bi = ptr_expected_byte_index(out, stoi, byte_ids)
        if bi is not None and K is not None and bi < len(src_pos):
            q = model.ptr_q(cur_h.unsqueeze(0))
            pick = int(torch.argmax(q @ K.T).item())
            nxt = prompt_ids[src_pos[pick]]
        else:
            nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == EOS:
            break
        out.append(nxt)
        if step == max_new - 1:
            break
        logits, kv, h = model(torch.tensor([[nxt]]), kv=kv, pos_start=len(prompt_ids) + step, return_hidden=True)
        cur_h = h[0, -1]
    return out

def s1_v5_io(ep):
    """v5 S1 TOOL io. XOR: KEY <keystream bytes> OUT <v4 header output>.
    Keystream gold from generator records: ks_j = plain_j XOR ct_j (== repeated
    single keybyte). Pointer source for every KEY byte = input keybyte position.
    ROT/VIG unchanged (v2 header echo)."""
    inp = ["T1"] + header_tokens(ep["lsb_text"])
    if ep["op"] != "xor":
        return inp, header_tokens(ep["header"]), None
    ctbytes = [int(h, 16) for h in parse_header(ep["header"])[2].split()]
    ks = [p ^ c for p, c in zip(ep["plain"].encode(), ctbytes)]
    out = char_tokens("KEY ") + [f"X{k:02x}" for k in ks] + char_tokens(" OUT ") + header_tokens(ep["header"])
    return inp, out, ks

def ptr_info_v5(inp, out, out_start, n_ct):
    src = [1 + i for i, t in enumerate(inp) if is_byte_tok(t)]
    byte_js = [j for j, t in enumerate(out) if is_byte_tok(t)]
    if not src or len(byte_js) != len(src) + n_ct:
        return None
    pairs = []
    for k, j in enumerate(byte_js):
        is_key = k < n_ct
        pairs.append((out_start + j - 1, 0 if is_key else k - n_ct, is_key))
    return (src, pairs)

@torch.no_grad()
def generate_ptr_v5(model, prompt_ids, stoi, itos, n_ct, max_new=180):
    """v5 greedy: position-phased pointer override (KEY bytes, OUT key+CT bytes)."""
    model.eval(); EOS = stoi["EOS"]
    src_pos = [i for i, t in enumerate(prompt_ids) if is_byte_tok(itos[t])]
    K = None
    kv = [None] * len(model.blocks)
    logits, kv, h = model(torch.tensor([prompt_ids]), kv=kv, pos_start=0, return_hidden=True)
    if src_pos and getattr(model, "ptr_q", None) is not None:
        K = model.ptr_k(h[0, src_pos])
    cur_h = h[0, -1]; out = []
    p0 = 4 + n_ct + 5 + 6
    def is_ptr_pos(pos):
        return (4 <= pos < 4 + n_ct) or pos == p0 or (p0 + 5 <= pos < p0 + 5 + n_ct)
    for step in range(max_new):
        if is_ptr_pos(len(out)) and K is not None:
            q = model.ptr_q(cur_h.unsqueeze(0))
            pick = int(torch.argmax(q @ K.T).item())
            nxt = prompt_ids[src_pos[pick]]
        else:
            nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == EOS:
            break
        out.append(nxt)
        if step == max_new - 1:
            break
        logits, kv, h = model(torch.tensor([[nxt]]), kv=kv, pos_start=len(prompt_ids) + step, return_hidden=True)
        cur_h = h[0, -1]
    return out

# ---------------- training / eval ----------------
HEXBYTE = re.compile(r"^X[0-9a-f]{2}$")
def is_byte_tok(t):
    return bool(HEXBYTE.match(t))

def ptr_info(inp, out, out_start):
    """v4: seq-index byte source positions in input + (predictor_pos, byte_ordinal)."""
    src = [1 + i for i, t in enumerate(inp) if is_byte_tok(t)]
    dst = [j for j, t in enumerate(out) if is_byte_tok(t)]
    if not src or len(src) != len(dst):
        return None
    return (src, [(out_start + j - 1, k) for k, j in enumerate(dst)])

def make_batch(seqs, idxs, stoi, device):
    PAD = stoi["PAD"]
    rows = [seqs[i] for i in idxs]
    m = max(len(r[0]) for r in rows)
    arr = torch.full((len(rows), m), PAD, dtype=torch.long)
    lab = torch.full((len(rows), m), -100, dtype=torch.long)
    ptr_rows = []
    for i, r in enumerate(rows):
        ids, out_start = r[0], r[1]
        arr[i, :len(ids)] = torch.tensor(ids)
        lab[i, out_start:len(ids)] = torch.tensor(ids[out_start:])
        ptr_rows.append(r[2] if len(r) > 2 else None)
    return arr.to(device), lab.to(device), ptr_rows

def train_arm(arm, seqs, vocab, args, init_state=None, eval_points=None):
    stoi = {t: i for i, t in enumerate(vocab)}
    torch.manual_seed(args.seed)   # same init both arms
    model = LM(len(vocab), d=args.d, layers=args.layers, heads=args.heads,
               ptr=getattr(args, "ptr", False)).to(args.device)
    if init_state:
        model.load_state_dict(torch.load(init_state, map_location="cpu"))
        print(f"[{arm}] initialized from {init_state}", flush=True)
    nparam = sum(p.numel() for p in model.parameters())
    freeze = getattr(args, "freeze_backbone", False)
    if freeze:
        for nm, p in model.named_parameters():
            p.requires_grad = nm.startswith("ptr_q") or nm.startswith("ptr_k")
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"[{arm}] FROZEN backbone; trainable ptr params={sum(p.numel() for p in trainable)}", flush=True)
    else:
        trainable = list(model.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    rng = random.Random(777)
    batches = []
    order = list(range(len(seqs))); rng.shuffle(order)
    W = args.batch * 40
    for s in range(0, len(order), W):
        win = sorted(order[s:s + W], key=lambda i: len(seqs[i][0]))
        for b in range(0, len(win), args.batch):
            batches.append(win[b:b + args.batch])
    rng.shuffle(batches)
    total, warm = args.steps, max(10, args.steps // 20)
    losses, t0, curve = [], time.time(), {}
    model.train()
    for step in range(total):
        lr = args.lr * (step + 1) / warm if step < warm else \
            args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        if step > 0 and step % len(batches) == 0:
            rng.shuffle(batches)
        idx = batches[step % len(batches)]
        arr, lab, ptr_rows = make_batch(seqs, idx, stoi, args.device)
        use_ptr = getattr(args, "ptr_loss", True) and getattr(model, "ptr_q", None) is not None and any(p is not None for p in ptr_rows)
        if use_ptr:
            logits, _, h = model(arr, return_hidden=True)
        else:
            logits, _ = model(arr); h = None
        lm_loss = F.cross_entropy(logits[:, :-1].reshape(-1, len(vocab)),
                                  lab[:, 1:].reshape(-1), ignore_index=-100)
        loss = lm_loss
        if use_ptr:
            key_terms, out_terms = [], []
            for bi, pr in enumerate(ptr_rows):
                if pr is None:
                    continue
                src, pairs = pr
                K = model.ptr_k(h[bi, src])                       # (n_src, d)
                Q = model.ptr_q(h[bi, [p[0] for p in pairs]])     # (n_dst, d)
                plog = (Q @ K.T) / math.sqrt(h.shape[-1])
                tgt = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=h.device)
                for seg, terms in ((True, key_terms), (False, out_terms)):
                    idx = [i for i, p in enumerate(pairs) if (len(p) > 2 and bool(p[2])) == seg]
                    if idx:
                        ii = torch.tensor(idx, dtype=torch.long, device=h.device)
                        terms.append(F.cross_entropy(plog[ii], tgt[ii]))
            ptr_loss = logits.new_zeros(())
            if key_terms:
                ptr_loss = ptr_loss + getattr(args, "key_weight", 1.0) * torch.stack(key_terms).mean()
            if out_terms:
                ptr_loss = ptr_loss + getattr(args, "out_weight", 1.0) * torch.stack(out_terms).mean()
            loss = ptr_loss if freeze else lm_loss + ptr_loss
            if freeze:  # zero anchor: keeps grad_fn when a segment/batch has no ptr terms
                loss = loss + 0.0 * model.ptr_q.weight.sum() + 0.0 * model.ptr_k.weight.sum()
        elif freeze:
            loss = lm_loss + 0.0 * model.ptr_q.weight.sum() + 0.0 * model.ptr_k.weight.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        if freeze and (step == 0 or (step + 1) % 200 == 0):
            bad = [nm for nm, p in model.named_parameters() if not nm.startswith("ptr") and p.grad is not None]
            assert not bad, f"backbone grads present despite freeze: {bad[:5]}"
            assert model.ptr_q.weight.grad is not None and model.ptr_k.weight.grad is not None
            print(f"[{arm}] step {step + 1}: backbone grads None (asserted), ptr grads present", flush=True)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(loss.item())
        if eval_points and (step + 1) in eval_points:
            model.eval()
            curve[step + 1] = eval_points[step + 1](model)
            print(f"[{arm} curve@{step + 1}] {curve[step + 1]}", flush=True)
            model.train()
        if (step + 1) % 100 == 0 or step == 0:
            print(f"[{arm}] step {step + 1}/{total} loss {sum(losses[-100:]) / len(losses[-100:]):.3f} "
                  f"elapsed {time.time() - t0:.0f}s load1={open('/proc/loadavg').read().split()[0]}", flush=True)
    print(f"[{arm}] params={nparam} train_wall={time.time() - t0:.0f}s "
          f"final_loss={sum(losses[-100:]) / max(1, len(losses[-100:])):.3f}", flush=True)
    return model, nparam, curve

def encode_io(inp, out, stoi):
    ids = [stoi["BOS"]] + [stoi.get(t, stoi["UNK"]) for t in inp] + [stoi["SEP"]] \
          + [stoi.get(t, stoi["UNK"]) for t in out] + [stoi["EOS"]]
    out_start = 2 + len(inp)                       # first output token index
    prompt = ids[:out_start]                        # BOS inp SEP
    return ids, out_start, prompt

def eval_stage(model, arm, stage, eps, vocab, v2=False, v3=False, ptr=False):
    stoi = {t: i for i, t in enumerate(vocab)}; itos = vocab
    exact, by = 0, Counter(); by_n = Counter(); samples = []
    for ep in eps:
        inp, out = build_io(stage, ep, arm, v2=v2, v3=v3)
        _, _, prompt = encode_io(inp, out, stoi)
        gold = [stoi.get(t, stoi["UNK"]) for t in out]
        pred = generate_ptr(model, prompt, stoi, itos, max_new=len(gold) + 4) if ptr else generate(model, prompt, stoi, max_new=len(gold) + 4)
        ok = pred == gold
        exact += ok
        key = ep.get("op") or (f"bits{ep.get('bits')}" if stage == "s3" else f"noise{ep.get('noise_level')}")
        by[key] += ok; by_n[key] += 1
        if len(samples) < 3:
            samples.append({"gold_text": tokens_to_text(out), "pred_text": tokens_to_text([itos[i] for i in pred]), "ok": bool(ok)})
    return {"exact": exact / max(1, len(eps)), "n": len(eps), "n_exact": exact,
            "by": {k: {"exact": by[k] / by_n[k], "n": by_n[k]} for k in sorted(by_n)},
            "samples": samples}

def eval_chain(model, eps, vocab):
    """TOOL chain: own S1 output feeds S2 prompt; flag = last generated word."""
    stoi = {t: i for i, t in enumerate(vocab)}; itos = vocab
    n1 = n2 = nflag = n2_oracle = 0; samples = []
    for ep in eps:
        inp1, out1 = build_io("s1", ep, "tool")
        _, _, p1 = encode_io(inp1, out1, stoi)
        gen1 = generate(model, p1, stoi, max_new=len(out1) + 4)
        gold1 = [stoi.get(t, stoi["UNK"]) for t in out1]
        s1_ok = gen1 == gold1; n1 += s1_ok
        # S2 prompt from OWN generated header tokens
        prompt2 = [stoi["BOS"], stoi["T2"]] + gen1 + [stoi["SEP"]]
        gen2 = generate(model, prompt2, stoi, max_new=48)
        gold2 = [stoi.get(t, stoi["UNK"]) for t in char_tokens(ep["plain"])]
        s2_ok = gen2 == gold2; n2 += s2_ok
        flag_ok = tokens_to_text([itos[i] for i in gen2]).split()[-1:] == [ep["flag"]]
        nflag += flag_ok
        # oracle-header S2 for diagnosis
        inp2, out2 = build_io("s2", ep, "tool")
        _, _, p2 = encode_io(inp2, out2, stoi)
        n2_oracle += generate(model, p2, stoi, max_new=len(out2) + 4) == gold2
        if len(samples) < 3:
            samples.append({"gold_header": ep["header"], "gen_header": tokens_to_text([itos[i] for i in gen1]),
                            "gold_plain": ep["plain"], "gen_plain": tokens_to_text([itos[i] for i in gen2])})
    n = len(eps)
    return {"n": n, "s1_exact_inchain": n1 / n, "s2_exact_inchain": n2 / n,
            "s2_exact_oracle_header": n2_oracle / n, "flag_exact": nflag / n, "samples": samples}

def eval_chain_v2(model, eps, vocab, v3=False):
    """v2 chain: one generation header\\nplaintext; header part is the model's
    own output feeding the plaintext part. Flag = last plaintext word."""
    stoi = {t: i for i, t in enumerate(vocab)}; itos = vocab; NL = stoi["\n"]
    n1 = n2 = nf = 0; samples = []
    for ep in eps:
        inp, out = build_io("chain", ep, "tool", v2=True, v3=v3)
        _, _, prompt = encode_io(inp, out, stoi)
        gh = [stoi.get(t, stoi["UNK"]) for t in header_tokens(ep["header"], v3=v3)]
        gp = [stoi.get(t, stoi["UNK"]) for t in char_tokens(ep["plain"])]
        pred = generate(model, prompt, stoi, max_new=len(out) + 4)
        h, p = (pred[:pred.index(NL)], pred[pred.index(NL) + 1:]) if NL in pred else (pred, [])
        n1 += h == gh; n2 += p == gp
        nf += tokens_to_text([itos[i] for i in p]).split()[-1:] == [ep["flag"]]
        if len(samples) < 3:
            samples.append({"gold_header": ep["header"], "gen_header": tokens_to_text([itos[i] for i in h]),
                            "gold_plain": ep["plain"], "gen_plain": tokens_to_text([itos[i] for i in p])})
    n = len(eps)
    return {"n": n, "s1_exact_inchain": n1 / n, "s2_exact_inchain": n2 / n,
            "flag_exact": nf / n, "samples": samples}

def main_v2(args, load1, t_start, out_dir):
    """Stage-wise v2: TOOL-shrunk + S3 factor tool. One stage per invocation;
    --init-ckpt continues the sequential model. S1 gate must pass before any
    downstream stage is launched (enforced by operator / STOPPED verdict)."""
    stage = args.stage
    res_path = out_dir / "results_v2.json"
    queue_cmd = (f"OMP_NUM_THREADS=4 .venv/bin/python tools/cicada_proto.py --v2 --stage {stage} "
                 f"--steps {args.steps} --batch {args.batch} --threads 4"
                 + (f" --init-ckpt {args.init_ckpt}" if args.init_ckpt else ""))
    prev = json.loads(res_path.read_text()) if res_path.exists() else {}
    if load1 >= 40:
        prev.setdefault("stages", {})[stage] = {"training": "NOT RUN", "reason": f"load1={load1} >= 40 at launch",
                                                 "queue_ready_command": queue_cmd}
        prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "verdict": "NOT RUN"}]
        res_path.write_text(json.dumps(prev, indent=1))
        print(f"NOT RUN load1={load1} >= 40 queue-ready: {queue_cmd}")
        return
    def seeds(base, n, stride=997):
        return [base + i * stride for i in range(n)]
    pools, testsets, valsets = {}, {}, {}
    for st, mk, off in (("s1", make_s1_episode, 0), ("s2", make_s2_episode, 1), ("s3", make_s3_episode, 2)):
        pools[st] = [mk(s + off) for s in seeds(1000, args.per_stage_train)]
        valsets[st] = [mk(s + off) for s in seeds(5_000_000, args.val_per_stage)]
        testsets[st] = [mk(s + off) for s in seeds(9_000_000, args.eval_per_stage)]
    chain_eps = [make_s1_episode(s) for s in seeds(9_500_000, args.chain_n)]
    checker = {}
    for st in ("s1", "s2", "s3"):
        for name, data in (("val", valsets[st]), ("test", testsets[st])):
            checker[f"{st}_{name}"] = {"pass": sum(check_episode(st, ep) for ep in data), "n": len(data)}
    print(f"[v2] checkers={checker} pass_all={all(v['pass'] == v['n'] for v in checker.values())}", flush=True)
    def mean_in_len(st, v2):
        return sum(len(build_io(st, ep, "tool", v2=v2)[0]) for ep in pools[st]) / len(pools[st])
    token_counts = {f"{st}_tool_input_v1": round(mean_in_len(st, False), 1) for st in ("s1", "s2", "s3")}
    token_counts.update({f"{st}_tool_input_v2": round(mean_in_len(st, True), 1) for st in ("s1", "s2", "s3")})
    print(f"[v2] token counts (mean input tokens, train pool): {token_counts}", flush=True)
    vocab_set = set()
    for st in ("s1", "s2", "s3"):
        for ep in pools[st]:
            for arm in ("raw", "tool"):
                i, o = build_io(st, ep, arm, v2=True); vocab_set.update(i); vocab_set.update(o)
    for ep in pools["s1"]:
        i, o = build_io("chain", ep, "tool", v2=True); vocab_set.update(i); vocab_set.update(o)
    vocab = SPECIALS + sorted(vocab_set - set(SPECIALS)); stoi = {t: i for i, t in enumerate(vocab)}
    rot_eps = [ep for ep in testsets["s2"] if ep["op"] == "rot"]
    rot_ok = sum(rot_dictionary_baseline(parse_header(ep["header"])[2]) == ep["plain"] for ep in rot_eps)
    baselines = {"s2_rot_dictionary": {"rot_subset_exact": rot_ok / max(1, len(rot_eps)), "n_rot": len(rot_eps),
                                       "aggregate_exact_if_zero_else": rot_ok / len(testsets["s2"])}}
    src_stage = "s1" if stage == "chain" else stage
    seqs = []
    for ep in pools[src_stage]:
        inp, out = build_io(stage, ep, "tool", v2=True)
        ids, out_start, _ = encode_io(inp, out, stoi); seqs.append((ids, out_start))
    lens = [len(s[0]) for s in seqs]
    print(f"[v2-{stage}] seqs={len(seqs)} len mean={sum(lens)/len(lens):.1f} max={max(lens)} vocab={len(vocab)}", flush=True)
    def exact_only(st):
        def f(m):
            r = eval_stage(m, "tool", st, testsets[st], vocab, v2=True)
            return {"exact": r["exact"], "n": r["n"]}
        return f
    eval_points = {}
    if stage == "s1":
        pts = sorted({min(p, args.steps) for p in (int(x) for x in args.eval_at_steps.split(",") if x.strip())} | {args.steps})
        eval_points = {p: exact_only("s1") for p in pts}
    model, nparam, curve = train_arm(f"v2-{stage}", seqs, vocab, args,
                                     init_state=args.init_ckpt or None, eval_points=eval_points or None)
    ckpt = str(out_dir / f"tool_v2_{stage}.pt"); torch.save(model.state_dict(), ckpt)
    entry = {"params": nparam, "ckpt": ckpt, "steps": args.steps, "batch": args.batch,
             "init_ckpt": args.init_ckpt or None, "curve": {str(k): v for k, v in sorted(curve.items())},
             "final_loss_wall_s": round(time.time() - t_start, 1)}
    if stage in ("s1", "s2", "s3"):
        entry["test"] = eval_stage(model, "tool", stage, testsets[stage], vocab, v2=True)
        print(f"[v2-{stage}] test exact={entry['test']['exact']:.3f} by={entry['test']['by']}", flush=True)
        for other in (("s1",) if stage == "s2" else ("s1", "s2") if stage == "s3" else ()):
            entry[f"reeval_{other}_exact"] = exact_only(other)(model)["exact"]
            print(f"[v2-{stage}] reeval {other} exact={entry[f'reeval_{other}_exact']:.3f}", flush=True)
    else:
        entry["chain_test"] = eval_chain_v2(model, chain_eps, vocab)
        print(f"[v2-chain] {entry['chain_test']}", flush=True)
        for other in ("s1", "s2", "s3"):
            entry[f"reeval_{other}_exact"] = exact_only(other)(model)["exact"]
            print(f"[v2-chain] reeval {other} exact={entry[f'reeval_{other}_exact']:.3f}", flush=True)
    if stage == "s1":
        ex = entry["test"]["exact"]
        entry["gate_s1_ge_0.90"] = "PASS" if ex >= 0.90 else "FAIL"
        entry["verdict"] = ("S1 gate PASS: downstream stages may be trained" if ex >= 0.90 else
                            "STOPPED: S1 gate FAIL at 2400 steps; downstream NOT trained")
        print(f"[v2-s1] gate={entry['gate_s1_ge_0.90']} {entry['verdict']}", flush=True)
    prev["token_counts_mean_input"] = token_counts
    prev["generator_checkers"] = checker
    prev["baselines"] = baselines
    prev["factor_tool"] = "oracle stand-in: generator construction factors, verified p*q==n (close-to-oracle tool; true Pollard-rho on 40/80-bit semiprimes not run)"
    prev["config"] = {**vars(args), "load1_at_launch_latest": load1, "vocab_size": len(vocab)}
    prev.setdefault("stages", {})[stage] = entry
    prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1,
        "steps": args.steps, "batch": args.batch, "wall_s": round(time.time() - t_start, 1)}]
    res_path.write_text(json.dumps(prev, indent=1))
    print(f"[v2-{stage}] wrote {res_path} ckpt={ckpt}", flush=True)

def xor_taxonomy(model, eps, vocab, v3=True, use_ptr=False):
    """Token-level error taxonomy on held-out XOR slice (gold per v3 flag).
    deletions=gold-only tokens; substitutions=replace pairs;
    duplications=inserted tokens repeating an adjacent pred/gold token;
    insertions=other pred-only tokens."""
    import difflib
    stoi = {t: i for i, t in enumerate(vocab)}
    c = Counter(); examples = []
    for ep in eps:
        inp, out = build_io("s1", ep, "tool", v2=True, v3=v3)
        _, _, prompt = encode_io(inp, out, stoi)
        gold = [stoi.get(t, stoi["UNK"]) for t in out]
        pred = generate_ptr(model, prompt, stoi, vocab, max_new=len(gold) + 6) if use_ptr else generate(model, prompt, stoi, max_new=len(gold) + 6)
        c["n"] += 1; c["exact"] += pred == gold; c["gold_tokens"] += len(gold)
        if pred == gold:
            continue
        if len(examples) < 3:
            examples.append({"gold_len": len(gold), "pred_len": len(pred)})
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=gold, b=pred, autojunk=False).get_opcodes():
            if tag == "equal":
                c["equal_tokens"] += i2 - i1
            elif tag == "delete":
                c["deletions"] += i2 - i1
            elif tag == "insert":
                for k in range(j1, j2):
                    dup = (k > j1 and pred[k] == pred[k - 1]) or (i1 > 0 and pred[k] == gold[i1 - 1]) \
                          or (i1 < len(gold) and pred[k] == gold[i1])
                    c["duplications" if dup else "insertions"] += 1
            else:  # replace
                d, ins = i2 - i1, j2 - j1
                c["substitutions"] += min(d, ins)
                c["deletions"] += max(0, d - ins); c["insertions"] += max(0, ins - d)
    return {"n": c["n"], "exact": c["exact"] / max(1, c["n"]),
            "gold_tokens": c["gold_tokens"], "equal_tokens": c["equal_tokens"],
            "deletions": c["deletions"], "duplications": c["duplications"],
            "insertions": c["insertions"], "substitutions": c["substitutions"], "examples": examples}

def main_v3(args, load1, t_start, out_dir):
    """v3 Arm A nibble-pair. One stage per invocation (--stage s1|s2).
    PRE-RUN GATES (stated before training): S1 exact>=0.90 AND XOR slice>=0.80;
    downstream S2 bonus only if S1 passes: exact>=0.80 and >ROT-dict aggregate."""
    stage = args.stage
    print("[v3] PRE-RUN GATES: S1 exact>=0.90 AND XOR-slice exact>=0.80; S2 bonus (only if S1 passes) >=0.80 and >dict", flush=True)
    res_path = out_dir / "results_v3.json"
    queue_cmd = (f"OMP_NUM_THREADS=4 .venv/bin/python tools/cicada_proto.py --v3 --stage {stage} "
                 f"--steps {args.steps} --batch {args.batch} --threads 4"
                 + (f" --init-ckpt {args.init_ckpt}" if args.init_ckpt else ""))
    prev = json.loads(res_path.read_text()) if res_path.exists() else {}
    if load1 >= 40:
        prev.setdefault("stages", {})[stage] = {"training": "NOT RUN", "reason": f"load1={load1} >= 40 at launch",
                                                 "queue_ready_command": queue_cmd}
        prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "verdict": "NOT RUN"}]
        res_path.write_text(json.dumps(prev, indent=1))
        print(f"NOT RUN load1={load1} >= 40 queue-ready: {queue_cmd}")
        return
    def seeds(base, n, stride=997):
        return [base + i * stride for i in range(n)]
    pools, testsets, valsets = {}, {}, {}
    for st, mk, off in (("s1", make_s1_episode, 0), ("s2", make_s2_episode, 1), ("s3", make_s3_episode, 2)):
        pools[st] = [mk(s + off) for s in seeds(1000, args.per_stage_train)]
        valsets[st] = [mk(s + off) for s in seeds(5_000_000, args.val_per_stage)]
        testsets[st] = [mk(s + off) for s in seeds(9_000_000, args.eval_per_stage)]
    checker = {}
    for st in ("s1", "s2", "s3"):
        for name, data in (("val", valsets[st]), ("test", testsets[st])):
            checker[f"{st}_{name}"] = {"pass": sum(check_episode(st, ep) for ep in data), "n": len(data)}
    xor_train = [ep for ep in pools["s1"] if ep["op"] == "xor"]
    tok = {"s1_tool_input_v3_mean": round(sum(len(build_io("s1", ep, "tool", v2=True, v3=True)[0]) for ep in pools["s1"]) / len(pools["s1"]), 1),
           "xor_header_out_tokens_v2_mean": round(sum(len(header_tokens(ep["header"])) for ep in xor_train) / max(1, len(xor_train)), 1),
           "xor_header_out_tokens_v3_mean": round(sum(len(header_tokens(ep["header"], v3=True)) for ep in xor_train) / max(1, len(xor_train)), 1)}
    print(f"[v3] token counts: {tok} checkers_all={all(v['pass'] == v['n'] for v in checker.values())}", flush=True)
    vocab_set = set()
    for st in ("s1", "s2", "s3"):
        for ep in pools[st]:
            for arm in ("raw", "tool"):
                i, o = build_io(st, ep, arm, v2=True, v3=True); vocab_set.update(i); vocab_set.update(o)
    for ep in pools["s1"]:
        i, o = build_io("chain", ep, "tool", v2=True, v3=True); vocab_set.update(i); vocab_set.update(o)
    vocab = SPECIALS + sorted(vocab_set - set(SPECIALS)); stoi = {t: i for i, t in enumerate(vocab)}
    rot_eps = [ep for ep in testsets["s2"] if ep["op"] == "rot"]
    rot_ok = sum(rot_dictionary_baseline(parse_header(ep["header"])[2]) == ep["plain"] for ep in rot_eps)
    baselines = {"s2_rot_dictionary": {"rot_subset_exact": rot_ok / max(1, len(rot_eps)), "n_rot": len(rot_eps),
                                       "aggregate_exact_if_zero_else": rot_ok / len(testsets["s2"])}}
    seqs = []
    for ep in pools[stage]:
        inp, out = build_io(stage, ep, "tool", v2=True, v3=True)
        ids, out_start, _ = encode_io(inp, out, stoi); seqs.append((ids, out_start))
    lens = [len(s[0]) for s in seqs]
    print(f"[v3-{stage}] seqs={len(seqs)} len mean={sum(lens)/len(lens):.1f} max={max(lens)} vocab={len(vocab)}", flush=True)
    def s1_point(m):
        r = eval_stage(m, "tool", "s1", testsets["s1"], vocab, v3=True)
        x = r["by"].get("xor", {"exact": 0.0, "n": 0})
        return {"exact": r["exact"], "n": r["n"], "xor_exact": x["exact"], "xor_n": x["n"]}
    eval_points = {}
    if stage == "s1":
        pts = sorted({min(p, args.steps) for p in (int(x) for x in args.eval_at_steps.split(",") if x.strip())} | {args.steps})
        eval_points = {p: s1_point for p in pts}
    model, nparam, curve = train_arm(f"v3-{stage}", seqs, vocab, args,
                                     init_state=args.init_ckpt or None, eval_points=eval_points or None)
    ckpt = str(out_dir / f"tool_v3_{stage}.pt"); torch.save(model.state_dict(), ckpt)
    entry = {"params": nparam, "ckpt": ckpt, "steps": args.steps, "batch": args.batch, "lr": args.lr,
             "init_ckpt": args.init_ckpt or None, "curve": {str(k): v for k, v in sorted(curve.items())},
             "wall_s": round(time.time() - t_start, 1)}
    if stage == "s1":
        entry["test"] = eval_stage(model, "tool", "s1", testsets["s1"], vocab, v3=True)
        x = entry["test"]["by"].get("xor", {"exact": 0.0, "n": 0})
        entry["xor_slice"] = x
        entry["xor_taxonomy"] = xor_taxonomy(model, [ep for ep in testsets["s1"] if ep["op"] == "xor"], vocab)
        gate = entry["test"]["exact"] >= 0.90 and x["exact"] >= 0.80
        entry["gate"] = "PASS" if gate else "FAIL"
        entry["verdict"] = ("S1 gates PASS (overall>=0.90 and XOR>=0.80): S2 bonus may proceed" if gate else
                            "STOPPED: S1 gate FAIL; downstream NOT trained")
        print(f"[v3-s1] test exact={entry['test']['exact']:.3f} xor={x['exact']:.3f} (n={x['n']}) gate={entry['gate']} taxonomy={entry['xor_taxonomy']}", flush=True)
    else:
        entry["test"] = eval_stage(model, "tool", "s2", testsets["s2"], vocab, v3=True)
        agg = baselines["s2_rot_dictionary"]["aggregate_exact_if_zero_else"]
        entry["gate_s2"] = "PASS" if entry["test"]["exact"] >= 0.80 and entry["test"]["exact"] > agg else "FAIL"
        entry["reeval_s1"] = s1_point(model)
        print(f"[v3-s2] test exact={entry['test']['exact']:.3f} by={entry['test']['by']} gate={entry['gate_s2']} reeval_s1={entry['reeval_s1']}", flush=True)
    prev["pre_run_gates"] = "S1 exact>=0.90 AND XOR slice>=0.80; S2 bonus >=0.80 and >dict aggregate (stated pre-run)"
    prev["token_counts"] = tok; prev["generator_checkers"] = checker; prev["baselines"] = baselines
    prev["arm"] = "A nibble-pair: XOR byte->[H hi, L lo] (32 tokens), in+out TOOL headers; Arm B pointer-head not run"
    prev["config"] = {**vars(args), "load1_at_launch_latest": load1, "vocab_size": len(vocab)}
    prev.setdefault("stages", {})[stage] = entry
    prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "steps": args.steps,
                                                    "batch": args.batch, "wall_s": round(time.time() - t_start, 1)}]
    res_path.write_text(json.dumps(prev, indent=1))
    print(f"[v3-{stage}] wrote {res_path} ckpt={ckpt}", flush=True)

def main_v4(args, load1, t_start, out_dir):
    """v4 Arm B pointer/copy-head. PRE-RUN GATES (stated before training):
    S1 exact>=0.90 AND XOR slice>=0.80; S2 bonus only if S1 passes >=0.80 & >dict."""
    args.ptr = True
    stage = args.stage
    print("[v4] PRE-RUN GATES: S1 exact>=0.90 AND XOR-slice exact>=0.80; S2 bonus (only if S1 passes) >=0.80 and >dict", flush=True)
    print("[v4] Arm B: pointer head over TOOL-buffer byte positions; at XOR byte output positions emit copied input token at pointer argmax (indices, not byte-token softmax); ROT/VIG unchanged", flush=True)
    res_path = out_dir / "results_v4.json"
    queue_cmd = (f"OMP_NUM_THREADS=4 .venv/bin/python tools/cicada_proto.py --v4 --ptr --stage {stage} "
                 f"--steps {args.steps} --batch {args.batch} --threads 4"
                 + (f" --init-ckpt {args.init_ckpt}" if args.init_ckpt else ""))
    prev = json.loads(res_path.read_text()) if res_path.exists() else {}
    if load1 >= 40:
        prev.setdefault("stages", {})[stage] = {"training": "NOT RUN", "reason": f"load1={load1} >= 40 at launch",
                                                 "queue_ready_command": queue_cmd}
        prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "verdict": "NOT RUN"}]
        res_path.write_text(json.dumps(prev, indent=1))
        print(f"NOT RUN load1={load1} >= 40 queue-ready: {queue_cmd}")
        return
    def seeds(base, n, stride=997):
        return [base + i * stride for i in range(n)]
    pools, testsets, valsets = {}, {}, {}
    for st, mk, off in (("s1", make_s1_episode, 0), ("s2", make_s2_episode, 1), ("s3", make_s3_episode, 2)):
        pools[st] = [mk(s + off) for s in seeds(1000, args.per_stage_train)]
        valsets[st] = [mk(s + off) for s in seeds(5_000_000, args.val_per_stage)]
        testsets[st] = [mk(s + off) for s in seeds(9_000_000, args.eval_per_stage)]
    checker = {}
    for st in ("s1", "s2", "s3"):
        for name, data in (("val", valsets[st]), ("test", testsets[st])):
            checker[f"{st}_{name}"] = {"pass": sum(check_episode(st, ep) for ep in data), "n": len(data)}
    xor_ep = next(ep for ep in pools["s1"] if ep["op"] == "xor")
    i2, o2 = build_io("s1", xor_ep, "tool", v2=True)
    i3, o3 = build_io("s1", xor_ep, "tool", v2=True, v3=True)
    step0 = {"example_seed": xor_ep["seed"], "v2_in_len": len(i2), "v3_in_len": len(i3),
             "v2_out_prefix": o2[:14], "v3_out_prefix": o3[:14], "verdict": "Arm A nibble ACTIVE (lengths differ; see report)"}
    print(f"[v4 step0] {step0}", flush=True)
    vocab_set = set()
    for st in ("s1", "s2", "s3"):
        for ep in pools[st]:
            for arm in ("raw", "tool"):
                i, o = build_io(st, ep, arm, v2=True); vocab_set.update(i); vocab_set.update(o)
    vocab = SPECIALS + sorted(vocab_set - set(SPECIALS)); stoi = {t: i for i, t in enumerate(vocab)}
    rot_eps = [ep for ep in testsets["s2"] if ep["op"] == "rot"]
    rot_ok = sum(rot_dictionary_baseline(parse_header(ep["header"])[2]) == ep["plain"] for ep in rot_eps)
    baselines = {"s2_rot_dictionary": {"rot_subset_exact": rot_ok / max(1, len(rot_eps)), "n_rot": len(rot_eps),
                                       "aggregate_exact_if_zero_else": rot_ok / len(testsets["s2"])}}
    seqs = []
    for ep in pools[stage]:
        inp, out = build_io(stage, ep, "tool", v2=True)
        ids, out_start, _ = encode_io(inp, out, stoi)
        seqs.append((ids, out_start, ptr_info(inp, out, out_start) if stage == "s1" else None))
    lens = [len(s[0]) for s in seqs]
    print(f"[v4-{stage}] seqs={len(seqs)} len mean={sum(lens)/len(lens):.1f} max={max(lens)} vocab={len(vocab)}", flush=True)
    def s1_point(m):
        r = eval_stage(m, "tool", "s1", testsets["s1"], vocab, v2=True, ptr=True)
        x = r["by"].get("xor", {"exact": 0.0, "n": 0})
        return {"exact": r["exact"], "n": r["n"], "xor_exact": x["exact"], "xor_n": x["n"]}
    eval_points = {}
    if stage == "s1":
        pts = sorted({min(p, args.steps) for p in (int(x) for x in args.eval_at_steps.split(",") if x.strip())} | {args.steps})
        eval_points = {p: s1_point for p in pts}
    model, nparam, curve = train_arm(f"v4-{stage}", seqs, vocab, args,
                                     init_state=args.init_ckpt or None, eval_points=eval_points or None)
    ckpt = str(out_dir / f"tool_v4_{stage}.pt"); torch.save(model.state_dict(), ckpt)
    entry = {"params": nparam, "ckpt": ckpt, "steps": args.steps, "batch": args.batch, "lr": args.lr,
             "init_ckpt": args.init_ckpt or None, "curve": {str(k): v for k, v in sorted(curve.items())},
             "wall_s": round(time.time() - t_start, 1)}
    if stage == "s1":
        entry["test"] = eval_stage(model, "tool", "s1", testsets["s1"], vocab, v2=True, ptr=True)
        x = entry["test"]["by"].get("xor", {"exact": 0.0, "n": 0})
        entry["xor_slice"] = x
        entry["xor_taxonomy"] = xor_taxonomy(model, [ep for ep in testsets["s1"] if ep["op"] == "xor"], vocab, v3=False, use_ptr=True)
        gate = entry["test"]["exact"] >= 0.90 and x["exact"] >= 0.80
        entry["gate"] = "PASS" if gate else "FAIL"
        entry["verdict"] = ("S1 gates PASS: S2 bonus may proceed" if gate else "STOPPED: S1 gate FAIL; downstream NOT trained")
        print(f"[v4-s1] test exact={entry['test']['exact']:.3f} xor={x['exact']:.3f} (n={x['n']}) gate={entry['gate']} taxonomy={entry['xor_taxonomy']}", flush=True)
    else:
        entry["test"] = eval_stage(model, "tool", "s2", testsets["s2"], vocab, v2=True)
        agg = baselines["s2_rot_dictionary"]["aggregate_exact_if_zero_else"]
        entry["gate_s2"] = "PASS" if entry["test"]["exact"] >= 0.80 and entry["test"]["exact"] > agg else "FAIL"
        entry["reeval_s1"] = s1_point(model)
        print(f"[v4-s2] test exact={entry['test']['exact']:.3f} by={entry['test']['by']} gate={entry['gate_s2']} reeval_s1={entry['reeval_s1']}", flush=True)
    prev["step0_sanity"] = step0
    prev["pre_run_gates"] = "S1 exact>=0.90 AND XOR slice>=0.80; S2 bonus >=0.80 and >dict aggregate (stated pre-run)"
    prev["generator_checkers"] = checker; prev["baselines"] = baselines
    prev["arm"] = "B pointer/copy-head over TOOL byte positions (emit copied token at pointer argmax); ROT/VIG plain LM"
    prev["config"] = {**vars(args), "load1_at_launch_latest": load1, "vocab_size": len(vocab)}
    prev.setdefault("stages", {})[stage] = entry
    prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "steps": args.steps,
                                                    "batch": args.batch, "wall_s": round(time.time() - t_start, 1)}]
    res_path.write_text(json.dumps(prev, indent=1))
    print(f"[v4-{stage}] wrote {res_path} ckpt={ckpt}", flush=True)

def eval_s1_v5(model, eps, vocab, taxonomy=False, lm_only=False):
    import difflib
    stoi = {t: i for i, t in enumerate(vocab)}
    exact = 0; by = Counter(); by_n = Counter()
    kc = kt = ke = oe = obc = obt = xn = 0; tax = Counter(); examples = []
    for ep in eps:
        inp, out, ks = s1_v5_io(ep)
        _, _, prompt = encode_io(inp, out, stoi)
        gold = [stoi.get(t, stoi["UNK"]) for t in out]
        if ep["op"] == "xor":
            n_ct = len(ks); xn += 1
            pred = generate(model, prompt, stoi, max_new=len(gold) + 6) if lm_only else generate_ptr_v5(model, prompt, stoi, vocab, n_ct, max_new=len(gold) + 6)
            kg = [stoi[f"X{k:02x}"] for k in ks]; kp = pred[4:4 + n_ct]
            kc += sum(a == b for a, b in zip(kp, kg)); kt += n_ct; ke += kp == kg
            hg = [stoi.get(t, stoi["UNK"]) for t in header_tokens(ep["header"])]
            op_ = pred[4 + n_ct + 5:4 + n_ct + 5 + len(hg)]
            oe += op_ == hg
            for a, b in zip(op_, hg):
                if is_byte_tok(vocab[b]):
                    obt += 1; obc += a == b
            if taxonomy and pred != gold:
                if len(examples) < 3:
                    examples.append({"gold_len": len(gold), "pred_len": len(pred)})
                for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=gold, b=pred, autojunk=False).get_opcodes():
                    if tag == "equal":
                        tax["equal_tokens"] += i2 - i1
                    elif tag == "delete":
                        tax["deletions"] += i2 - i1
                    elif tag == "insert":
                        for k in range(j1, j2):
                            dup = (k > j1 and pred[k] == pred[k - 1]) or (i1 > 0 and pred[k] == gold[i1 - 1]) or (i1 < len(gold) and pred[k] == gold[i1])
                            tax["duplications" if dup else "insertions"] += 1
                    else:
                        d, ins = i2 - i1, j2 - j1
                        tax["substitutions"] += min(d, ins); tax["deletions"] += max(0, d - ins); tax["insertions"] += max(0, ins - d)
        else:
            pred = generate(model, prompt, stoi, max_new=len(gold) + 4)
        ok = pred == gold; exact += ok; by[ep["op"]] += ok; by_n[ep["op"]] += 1
    res = {"exact": exact / max(1, len(eps)), "n": len(eps), "n_exact": exact,
           "by": {k: {"exact": by[k] / by_n[k], "n": by_n[k]} for k in sorted(by_n)},
           "xor_diag": {"n": xn, "key_byte_acc": kc / max(1, kt), "key_tokens": kt,
                        "key_exact_rate": ke / max(1, xn), "out_exact_rate": oe / max(1, xn),
                        "out_byte_acc": obc / max(1, obt), "out_byte_tokens": obt}}
    if taxonomy:
        res["xor_taxonomy"] = {"n": xn, "deletions": tax["deletions"], "duplications": tax["duplications"],
                                "insertions": tax["insertions"], "substitutions": tax["substitutions"],
                                "equal_tokens": tax["equal_tokens"], "examples": examples}
    return res

def main_v5(args, load1, t_start, out_dir):
    """v5 pointer + explicit KEYSTREAM segment. PRE-RUN GATES: S1>=0.90 AND XOR>=0.80;
    S2 bonus only if S1 passes (>=0.80 & >dict)."""
    args.ptr = True; args.key_weight = 1.0; args.out_weight = 1.0
    stage = args.stage
    print("[v5] PRE-RUN GATES: S1 exact>=0.90 AND XOR-slice exact>=0.80; S2 bonus (only if S1 passes) >=0.80 and >dict", flush=True)
    print("[v5] XOR output = KEY <keystream bytes via pointer to keybyte source> OUT <header via pointer>; ptr CE weights KEY=1.0 OUT=1.0 + LM CE", flush=True)
    res_path = out_dir / "results_v5.json"
    queue_cmd = (f"OMP_NUM_THREADS=4 .venv/bin/python tools/cicada_proto.py --v5 --stage {stage} "
                 f"--steps {args.steps} --batch {args.batch} --threads 4"
                 + (f" --init-ckpt {args.init_ckpt}" if args.init_ckpt else ""))
    prev = json.loads(res_path.read_text()) if res_path.exists() else {}
    if load1 >= 40:
        prev.setdefault("stages", {})[stage] = {"training": "NOT RUN", "reason": f"load1={load1} >= 40 at launch",
                                                 "queue_ready_command": queue_cmd}
        prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "verdict": "NOT RUN"}]
        res_path.write_text(json.dumps(prev, indent=1))
        print(f"NOT RUN load1={load1} >= 40 queue-ready: {queue_cmd}")
        return
    def seeds(base, n, stride=997):
        return [base + i * stride for i in range(n)]
    pools, testsets, valsets = {}, {}, {}
    for st, mk, off in (("s1", make_s1_episode, 0), ("s2", make_s2_episode, 1), ("s3", make_s3_episode, 2)):
        pools[st] = [mk(s + off) for s in seeds(1000, args.per_stage_train)]
        valsets[st] = [mk(s + off) for s in seeds(5_000_000, args.val_per_stage)]
        testsets[st] = [mk(s + off) for s in seeds(9_000_000, args.eval_per_stage)]
    checker = {}
    for st in ("s1", "s2", "s3"):
        for name, data in (("val", valsets[st]), ("test", testsets[st])):
            checker[f"{st}_{name}"] = {"pass": sum(check_episode(st, ep) for ep in data), "n": len(data)}
    vocab_set = set()
    for st in ("s1", "s2", "s3"):
        for ep in pools[st]:
            for arm in ("raw", "tool"):
                i, o = build_io(st, ep, arm, v2=True); vocab_set.update(i); vocab_set.update(o)
    for ep in pools["s1"]:
        i, o, _ = s1_v5_io(ep); vocab_set.update(i); vocab_set.update(o)
    vocab = SPECIALS + sorted(vocab_set - set(SPECIALS)); stoi = {t: i for i, t in enumerate(vocab)}
    rot_eps = [ep for ep in testsets["s2"] if ep["op"] == "rot"]
    rot_ok = sum(rot_dictionary_baseline(parse_header(ep["header"])[2]) == ep["plain"] for ep in rot_eps)
    baselines = {"s2_rot_dictionary": {"rot_subset_exact": rot_ok / max(1, len(rot_eps)), "n_rot": len(rot_eps),
                                       "aggregate_exact_if_zero_else": rot_ok / len(testsets["s2"])}}
    seqs = []
    for ep in pools[stage]:
        if stage == "s1":
            inp, out, ks = s1_v5_io(ep)
            ids, out_start, _ = encode_io(inp, out, stoi)
            pr = ptr_info_v5(inp, out, out_start, len(ks)) if ks else None
        else:
            inp, out = build_io(stage, ep, "tool", v2=True)
            ids, out_start, _ = encode_io(inp, out, stoi); pr = None
        seqs.append((ids, out_start, pr))
    lens = [len(s[0]) for s in seqs]
    print(f"[v5-{stage}] seqs={len(seqs)} len mean={sum(lens)/len(lens):.1f} max={max(lens)} vocab={len(vocab)}", flush=True)
    def s1_point(m):
        r = eval_s1_v5(m, testsets["s1"], vocab)
        x = r["by"].get("xor", {"exact": 0.0, "n": 0})
        return {"exact": r["exact"], "n": r["n"], "xor_exact": x["exact"], "xor_n": x["n"],
                "key_byte_acc": r["xor_diag"]["key_byte_acc"], "out_exact": r["xor_diag"]["out_exact_rate"]}
    eval_points = {}
    if stage == "s1":
        pts = sorted({min(p, args.steps) for p in (int(x) for x in args.eval_at_steps.split(",") if x.strip())} | {args.steps})
        eval_points = {p: s1_point for p in pts}
    model, nparam, curve = train_arm(f"v5-{stage}", seqs, vocab, args,
                                     init_state=args.init_ckpt or None, eval_points=eval_points or None)
    ckpt = str(out_dir / f"tool_v5_{stage}.pt"); torch.save(model.state_dict(), ckpt)
    entry = {"params": nparam, "ckpt": ckpt, "steps": args.steps, "batch": args.batch, "lr": args.lr,
             "init_ckpt": args.init_ckpt or None, "curve": {str(k): v for k, v in sorted(curve.items())},
             "wall_s": round(time.time() - t_start, 1)}
    if stage == "s1":
        entry["test"] = eval_s1_v5(model, testsets["s1"], vocab, taxonomy=True)
        x = entry["test"]["by"].get("xor", {"exact": 0.0, "n": 0})
        gate = entry["test"]["exact"] >= 0.90 and x["exact"] >= 0.80
        entry["gate"] = "PASS" if gate else "FAIL"
        entry["verdict"] = ("S1 gates PASS: S2 bonus may proceed" if gate else "STOPPED: S1 gate FAIL; downstream NOT trained")
        print(f"[v5-s1] test exact={entry['test']['exact']:.3f} xor={x['exact']:.3f} diag={entry['test']['xor_diag']} tax={entry['test'].get('xor_taxonomy')} gate={entry['gate']}", flush=True)
    else:
        entry["test"] = eval_stage(model, "tool", "s2", testsets["s2"], vocab, v2=True)
        agg = baselines["s2_rot_dictionary"]["aggregate_exact_if_zero_else"]
        entry["gate_s2"] = "PASS" if entry["test"]["exact"] >= 0.80 and entry["test"]["exact"] > agg else "FAIL"
        entry["reeval_s1"] = s1_point(model)
        print(f"[v5-s2] test exact={entry['test']['exact']:.3f} by={entry['test']['by']} gate={entry['gate_s2']} reeval_s1={entry['reeval_s1']}", flush=True)
    prev["key_construction"] = "KEY gold ks_j=plain_j XOR ct_j from generator records (==repeated keybyte); every KEY byte pointer target = input keybyte source position (ordinal 0); OUT header bytes pointer targets as v4"
    prev["loss_weights"] = {"lm_ce": 1.0, "key_ptr_ce": 1.0, "out_ptr_ce": 1.0}
    prev["pre_run_gates"] = "S1 exact>=0.90 AND XOR slice>=0.80; S2 bonus >=0.80 and >dict aggregate (stated pre-run)"
    prev["note_v4_workspace"] = "v4 workspace run was killed at step1100 (curve@600 exact0.000, no results_v4.json); parent-supplied v4 @2400 numbers are not present in this workspace"
    prev["generator_checkers"] = checker; prev["baselines"] = baselines
    prev["config"] = {**vars(args), "load1_at_launch_latest": load1, "vocab_size": len(vocab)}
    prev.setdefault("stages", {})[stage] = entry
    prev["launches"] = prev.get("launches", []) + [{"stage": stage, "load1_at_launch": load1, "steps": args.steps,
                                                    "batch": args.batch, "wall_s": round(time.time() - t_start, 1)}]
    res_path.write_text(json.dumps(prev, indent=1))
    print(f"[v5-{stage}] wrote {res_path} ckpt={ckpt}", flush=True)

def main_v6(args, load1, t_start, out_dir):
    """v6 decoupled: Stage1 LM-only pretrain (v5 KEY+OUT format, no ptr loss);
    Stage2 pointer fine-tune KEY+OUT CE 1.0/1.0, backbone FROZEN (asserted).
    PRE-RUN GATES: final S1 exact>=0.90 AND XOR slice>=0.80."""
    args.ptr = True; args.key_weight = 1.0; args.out_weight = 1.0
    print("[v6] PRE-RUN GATES (final ptr eval): S1 exact>=0.90 AND XOR-slice exact>=0.80", flush=True)
    print("[v6] Stage1 LM-only %d steps (no pointer loss); Stage2 frozen-backbone pointer KEY+OUT CE 1.0/1.0" % args.steps, flush=True)
    res_path = out_dir / "results_v6.json"
    queue_cmd = (f"OMP_NUM_THREADS=4 .venv/bin/python tools/cicada_proto.py --v6 --steps {args.steps} "
                 f"--steps2 {args.steps2} --batch {args.batch} --threads 4")
    prev = json.loads(res_path.read_text()) if res_path.exists() else {}
    if load1 >= 40:
        prev["training"] = "NOT RUN"; prev["reason"] = f"load1={load1} >= 40 at launch"
        prev["queue_ready_command"] = queue_cmd
        prev["launches"] = prev.get("launches", []) + [{"load1_at_launch": load1, "verdict": "NOT RUN"}]
        res_path.write_text(json.dumps(prev, indent=1))
        print(f"NOT RUN load1={load1} >= 40 queue-ready: {queue_cmd}")
        return
    def seeds(base, n, stride=997):
        return [base + i * stride for i in range(n)]
    pools, testsets, valsets = {}, {}, {}
    for st, mk, off in (("s1", make_s1_episode, 0), ("s2", make_s2_episode, 1), ("s3", make_s3_episode, 2)):
        pools[st] = [mk(s + off) for s in seeds(1000, args.per_stage_train)]
        valsets[st] = [mk(s + off) for s in seeds(5_000_000, args.val_per_stage)]
        testsets[st] = [mk(s + off) for s in seeds(9_000_000, args.eval_per_stage)]
    checker = {}
    for st in ("s1", "s2", "s3"):
        for name, data in (("val", valsets[st]), ("test", testsets[st])):
            checker[f"{st}_{name}"] = {"pass": sum(check_episode(st, ep) for ep in data), "n": len(data)}
    vocab_set = set()
    for st in ("s1", "s2", "s3"):
        for ep in pools[st]:
            for arm in ("raw", "tool"):
                i, o = build_io(st, ep, arm, v2=True); vocab_set.update(i); vocab_set.update(o)
    for ep in pools["s1"]:
        i, o, _ = s1_v5_io(ep); vocab_set.update(i); vocab_set.update(o)
    vocab = SPECIALS + sorted(vocab_set - set(SPECIALS)); stoi = {t: i for i, t in enumerate(vocab)}
    rot_eps = [ep for ep in testsets["s2"] if ep["op"] == "rot"]
    rot_ok = sum(rot_dictionary_baseline(parse_header(ep["header"])[2]) == ep["plain"] for ep in rot_eps)
    baselines = {"s2_rot_dictionary": {"rot_subset_exact": rot_ok / max(1, len(rot_eps)), "n_rot": len(rot_eps),
                                       "aggregate_exact_if_zero_else": rot_ok / len(testsets["s2"])}}
    seqs = []
    for ep in pools["s1"]:
        inp, out, ks = s1_v5_io(ep)
        ids, out_start, _ = encode_io(inp, out, stoi)
        seqs.append((ids, out_start, ptr_info_v5(inp, out, out_start, len(ks)) if ks else None))
    lens = [len(s[0]) for s in seqs]
    print(f"[v6] seqs={len(seqs)} len mean={sum(lens)/len(lens):.1f} max={max(lens)} vocab={len(vocab)}", flush=True)
    def point(lm_only):
        def f(m):
            r = eval_s1_v5(m, testsets["s1"], vocab, lm_only=lm_only)
            x = r["by"].get("xor", {"exact": 0.0, "n": 0})
            return {"exact": r["exact"], "n": r["n"], "xor_exact": x["exact"], "xor_n": x["n"],
                    "key_byte_acc": r["xor_diag"]["key_byte_acc"], "out_exact": r["xor_diag"]["out_exact_rate"],
                    "out_byte_acc": r["xor_diag"]["out_byte_acc"]}
        return f
    # ---- Stage 1: LM-only ----
    args.ptr_loss = False; args.freeze_backbone = False
    pts1 = sorted({min(p, args.steps) for p in (int(x) for x in args.eval_at_steps.split(",") if x.strip())} | {args.steps})
    model1, nparam, curve1 = train_arm("v6-stage1", seqs, vocab, args,
                                       eval_points={p: point(True) for p in pts1})
    ckpt1 = str(out_dir / "tool_v6_stage1.pt"); torch.save(model1.state_dict(), ckpt1)
    stage1_test = eval_s1_v5(model1, testsets["s1"], vocab, taxonomy=True, lm_only=True)
    print(f"[v6-stage1] LM-only test exact={stage1_test['exact']:.3f} by={stage1_test['by']} diag={stage1_test['xor_diag']}", flush=True)
    # ---- Stage 2: frozen-backbone pointer fine-tune ----
    steps2 = args.steps2; args.steps = steps2
    args.ptr_loss = True; args.freeze_backbone = True
    pts2 = sorted({min(600, steps2), steps2})
    model2, _, curve2 = train_arm("v6-stage2", seqs, vocab, args, init_state=ckpt1,
                                  eval_points={p: point(False) for p in pts2})
    trainable = sum(p.numel() for p in model2.parameters() if p.requires_grad)
    ckpt2 = str(out_dir / "tool_v6_final.pt"); torch.save(model2.state_dict(), ckpt2)
    final_test = eval_s1_v5(model2, testsets["s1"], vocab, taxonomy=True)
    x = final_test["by"].get("xor", {"exact": 0.0, "n": 0})
    gate = final_test["exact"] >= 0.90 and x["exact"] >= 0.80
    print(f"[v6-stage2] final ptr test exact={final_test['exact']:.3f} xor={x['exact']:.3f} diag={final_test['xor_diag']} gate={'PASS' if gate else 'FAIL'}", flush=True)
    prev["stage1_lm_only"] = {"steps": pts1[-1], "batch": args.batch, "lr": args.lr, "ckpt": ckpt1,
                              "curve": {str(k): v for k, v in sorted(curve1.items())}, "test_lm": stage1_test}
    prev["stage2_ptr_frozen"] = {"steps": steps2, "batch": args.batch, "lr": args.lr, "ckpt": ckpt2,
                                  "trainable_params": trainable, "backbone_grad_none_asserted": True,
                                  "loss_weights": {"key_ptr_ce": 1.0, "out_ptr_ce": 1.0},
                                  "curve": {str(k): v for k, v in sorted(curve2.items())}, "test_ptr": final_test}
    prev["gate"] = "PASS" if gate else "FAIL"
    prev["params_total"] = nparam
    prev["pre_run_gates"] = "final S1 exact>=0.90 AND XOR slice>=0.80 (stated pre-run)"
    prev["generator_checkers"] = checker; prev["baselines"] = baselines
    prev["config"] = {**vars(args), "load1_at_launch": load1, "vocab_size": len(vocab)}
    prev["launches"] = prev.get("launches", []) + [{"load1_at_launch": load1, "stage1_steps": pts1[-1],
        "stage2_steps": steps2, "batch": args.batch, "wall_s": round(time.time() - t_start, 1)}]
    prev["wall_s"] = round(time.time() - t_start, 1)
    res_path.write_text(json.dumps(prev, indent=1))
    print(f"[v6] wrote {res_path} wall={prev['wall_s']}s gate={prev['gate']}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--per-stage-train", type=int, default=900)
    ap.add_argument("--eval-per-stage", type=int, default=150)
    ap.add_argument("--val-per-stage", type=int, default=100)
    ap.add_argument("--chain-n", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="runs/cicada_proto")
    ap.add_argument("--v2", action="store_true", help="stage-wise shrunk-TOOL + S3 factor-tool protocol")
    ap.add_argument("--stage", default="s1", choices=["s1", "s2", "s3", "chain"])
    ap.add_argument("--eval-at-steps", default="600,1200,2400")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--v3", action="store_true", help="Arm A nibble-pair XOR copy-fidelity protocol (implies v2 shrink)")
    ap.add_argument("--v4", action="store_true", help="Arm B pointer/copy-head XOR protocol")
    ap.add_argument("--ptr", action="store_true", help="enable pointer head (v4)")
    ap.add_argument("--v5", action="store_true", help="pointer + explicit KEYSTREAM segment protocol")
    ap.add_argument("--v6", action="store_true", help="decoupled: LM pretrain then frozen pointer fine-tune")
    ap.add_argument("--steps2", type=int, default=1200)
    args = ap.parse_args()
    args.threads = min(args.threads, 4)
    torch.set_num_threads(args.threads)
    t_start = time.time()
    load1 = float(open("/proc/loadavg").read().split()[0])
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples").mkdir(exist_ok=True)
    queue_cmd = (f"OMP_NUM_THREADS=4 .venv/bin/python tools/cicada_proto.py "
                 f"--steps {args.steps} --batch {args.batch} --threads 4")
    print(f"load1_at_launch={load1} words={len(WORDS)} threads={args.threads}", flush=True)
    if args.v6:
        main_v6(args, load1, t_start, out_dir)
        return
    if args.v5:
        main_v5(args, load1, t_start, out_dir)
        return
    if args.v4:
        main_v4(args, load1, t_start, out_dir)
        return
    if args.v3:
        main_v3(args, load1, t_start, out_dir)
        return
    if args.v2:
        main_v2(args, load1, t_start, out_dir)
        return

    # ---- generate splits (disjoint seed ranges) ----
    def seeds(base, n, stride=997):
        return [base + i * stride for i in range(n)]
    pools, testsets, valsets = {}, {}, {}
    for stage, mk, off in (("s1", make_s1_episode, 0), ("s2", make_s2_episode, 1), ("s3", make_s3_episode, 2)):
        pools[stage] = [mk(s + off) for s in seeds(1000, args.per_stage_train)]
        valsets[stage] = [mk(s + off) for s in seeds(5_000_000, args.val_per_stage)]
        testsets[stage] = [mk(s + off) for s in seeds(9_000_000, args.eval_per_stage)]
    chain_eps = [make_s1_episode(s) for s in seeds(9_500_000, args.chain_n)]
    print(f"generated train/val/test/chain in {time.time() - t_start:.0f}s", flush=True)

    # ---- generator checkers on val + test (must be 1.0) ----
    checker = {}
    for stage in ("s1", "s2", "s3"):
        for name, data in (("val", valsets[stage]), ("test", testsets[stage])):
            ok = sum(check_episode(stage, ep) for ep in data)
            checker[f"{stage}_{name}"] = {"pass": ok, "n": len(data)}
    checks_ok = all(v["pass"] == v["n"] for v in checker.values())
    print(f"generator checkers pass={checks_ok} {checker}", flush=True)

    # ---- vocab from TRAIN split only (both arms' inputs/outputs) ----
    vocab_set = set()
    for stage in ("s1", "s2", "s3"):
        for ep in pools[stage]:
            for arm in ("raw", "tool"):
                inp, out = build_io(stage, ep, arm)
                vocab_set.update(inp); vocab_set.update(out)
    vocab = SPECIALS + sorted(vocab_set - set(SPECIALS))
    stoi = {t: i for i, t in enumerate(vocab)}
    unk_rate = {}
    for stage in ("s1", "s2", "s3"):
        tot = unk = 0
        for ep in testsets[stage]:
            for arm in ("raw", "tool"):
                inp, out = build_io(stage, ep, arm)
                for t in inp + out:
                    tot += 1; unk += t not in stoi
        unk_rate[stage] = unk / max(1, tot)

    # ---- baselines ----
    mode_out = {}
    for stage in ("s1", "s2", "s3"):
        cnt = Counter()
        for ep in pools[stage]:
            _, out = build_io(stage, ep, "tool")
            cnt[tuple(out)] += 1
        mode_out[stage] = cnt.most_common(1)[0][0]
    baselines = {}
    for stage in ("s1", "s2", "s3"):
        ex = sum(tuple(build_io(stage, ep, "tool")[1]) == mode_out[stage] for ep in testsets[stage])
        baselines[stage] = {"mode_exact": ex / len(testsets[stage]), "mode_out_text": tokens_to_text(list(mode_out[stage]))}
    rot_eps = [ep for ep in testsets["s2"] if ep["op"] == "rot"]
    rot_ok = 0
    for ep in rot_eps:
        ct = parse_header(ep["header"])[2]
        rot_ok += rot_dictionary_baseline(ct) == ep["plain"]
    baselines["s2_rot_dictionary"] = {
        "rot_subset_exact": rot_ok / max(1, len(rot_eps)), "n_rot": len(rot_eps),
        "aggregate_exact_if_zero_else": rot_ok / len(testsets["s2"]),
        "note": "dictionary attack applies to ROT only; aggregate counts vig/xor as 0"}

    # sample PNG artifacts
    for i, ep in enumerate(testsets["s1"][:2] + [e for e in testsets["s1"] if e["noise_level"] == 1][:2]):
        (out_dir / "samples" / f"s1_{i}.png").write_bytes(ep["png"])
    (out_dir / "samples" / "episodes.json").write_text(json.dumps(
        [{"header": ep["header"], "plain": ep["plain"], "flag": ep["flag"], "op": ep["op"]}
         for ep in chain_eps[:5]], indent=1))

    results = {"config": {**vars(args), "load1_at_launch": load1, "words": len(WORDS),
                          "vocab_size": len(vocab), "prime_bits": PRIME_BITS,
                          "sizes": SIZES, "noise_levels": [0, 1]},
               "generator_checkers": checker, "generator_checkers_all_pass": checks_ok,
               "test_unseen_token_rate": unk_rate, "baselines": baselines}

    if load1 >= 40:
        results["training"] = "NOT RUN"
        results["not_run_reason"] = f"load1={load1} >= 40 at launch"
        results["queue_ready_command"] = queue_cmd
        results["wall_s"] = round(time.time() - t_start, 1)
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))
        print(f"NOT RUN load1={load1} queue-ready: {queue_cmd}")
        return

    arms_res = {}
    for arm in ("raw", "tool"):
        seqs = []
        for stage in ("s1", "s2", "s3"):
            for ep in pools[stage]:
                inp, out = build_io(stage, ep, arm)
                ids, out_start, _ = encode_io(inp, out, stoi)
                seqs.append((ids, out_start))
        lens = [len(s[0]) for s in seqs]
        print(f"[{arm}] train seqs={len(seqs)} len mean={sum(lens)/len(lens):.1f} max={max(lens)}", flush=True)
        model, nparam, _curve = train_arm(arm, seqs, vocab, args)
        torch.save(model.state_dict(), str(out_dir / f"{arm}.pt"))
        res = {"params": nparam}
        for stage in ("s1", "s2", "s3"):
            res[stage] = eval_stage(model, arm, stage, testsets[stage], vocab)
            print(f"[{arm}] {stage}: exact={res[stage]['exact']:.3f} by={res[stage]['by']}", flush=True)
        if arm == "tool":
            res["chain"] = eval_chain(model, chain_eps, vocab)
            print(f"[tool] chain: {res['chain']}", flush=True)
        res["wall_s"] = round(time.time() - t_start, 1)
        arms_res[arm] = res
        results["arms"] = arms_res
        results["wall_s"] = res["wall_s"]
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print(f"Wrote {out_dir}/results.json wall={results['wall_s']}s")

if __name__ == "__main__":
    main()
