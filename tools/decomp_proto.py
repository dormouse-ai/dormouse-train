"""Decompilation-games prototype over self-generated, gcc-compiled C programs.

Levels (one generated binary per row, split disjoint by binary seed/index):
  L1 behaviour: prompt = <main> disassembly of the STRIPPED binary + query x
     list; answer = f(x) values. Ground truth obtained by running the binary.
  L2 key recovery: binary checks a staged derivation of the input key against
     an embedded target; answer = the (unique) passing key. Checker recompiles
     from stored params and runs the binary with the proposed key.
  L3 constants quiz: answer = embedded $immediates (first-appearance order,
     checker compares as sets) + conditional-branch count of <main>.

Obfuscation dials (per binary, generator transforms):
  none : plain literals.
  xor  : every computation literal v is emitted as the folded literal (v^K)
         xor'ed with a `volatile int ka=K`, so the raw immediate hides v and
         the compiler cannot fold the volatile load away.
  dead : an opaque branch `if ((x ^ dc1) == dc2) y += dc3;` whose only integer
         solution is x=100003 (outside every query/key range) is inserted;
         it survives -O2 because the condition is runtime-dependent.
  opt  : -O0 or -O2 (random per binary).

Caps: <main> lines capped at 220; disassembly tokens capped at 700 (truncate
keeping the head); total prompt capped at 768 tokens. Overflow fraction is
counted over all generated binaries and stored in the gen summary.

Tokenizer: addresses/jump targets/rip-relative displacements -> ADDR; call
targets keep the callee name (atoi/printf/...); hex immediates -> decimal
(signed-32 wrap). Numbers with |v|<=999 become one token `n{v}`; larger
values (L2 targets, dead sentinels) are digit-expanded (sign token `m`, one
token per digit) so unseen large constants remain representable.

Run (from repo root, CPU threads <= 4):
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py gen
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py baselines
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/decomp_proto.py train-eval --steps-a 1200 --steps-b 700
train-eval refuses to train when the 1-min load average is >= 40 and instead
writes a queue-ready command labelled NOT RUN.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
CAP_LINES = 220
CAP_DISASM_TOKENS = 700
CAP_PROMPT_TOKENS = 768
QUERY_TEST = [-3, 2, 5, 9]
COND_JUMPS = {
    "ja", "jae", "jb", "jbe", "jc", "je", "jg", "jge", "jl", "jle", "jna",
    "jnae", "jnb", "jnbe", "jnc", "jne", "jng", "jnge", "jnl", "jnle", "jno",
    "jnp", "jns", "jnz", "jo", "jp", "js", "jz", "jcxz", "jecxz", "jrcxz",
}
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "TASK1", "TASK2", "TASK3", "TASK4",
            "Q", "O", ",", ";", "#", "m", "ADDR"] + [str(i) for i in range(10)]
QUEUE_CMD = ("OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python "
             "tools/decomp_proto.py train-eval --steps-a 1200 --steps-b 700")


def out_dir(a) -> Path:
    p = Path(a.out)
    return p if p.is_absolute() else ROOT / p


def load1() -> float:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return -1.0


def toolchain() -> dict:
    info = {}
    for tool, args in [("gcc", ["--version"]), ("objdump", ["--version"]),
                       ("readelf", ["--version"])]:
        path = shutil.which(tool)
        first = ""
        if path:
            r = subprocess.run([path, *args], capture_output=True, text=True, timeout=10)
            first = (r.stdout or r.stderr).splitlines()[0] if (r.stdout or r.stderr) else ""
        info[tool] = {"path": path, "version_first_line": first}
    return info


# ---------------- parameter generation (deterministic per level+idx) --------

def gen_params(level: int, idx: int) -> dict:
    rng = random.Random(900000 + level * 100000 + idx)
    p: dict = {"level": level, "idx": idx,
               "dial": rng.choice(["none", "xor", "dead"]),
               "opt": rng.choice([0, 2]), "K": rng.randint(16, 127)}
    if p["dial"] == "dead":
        p["dc1"] = rng.randint(1000, 9999)
        p["dc2"] = 100003 ^ p["dc1"]
        p["dc3"] = rng.randint(100, 999)
    if level in (1, 3):
        p["fam"] = rng.randrange(5 if level == 1 else 4)
        p["a"] = rng.choice([v for v in range(-4, 5) if v != 0])
        p["b"] = rng.randint(-20, 20)
        p["c"] = rng.randint(-20, 20)
        p["d"] = rng.randint(-20, 20)
        p["t"] = rng.randint(-5, 10)
        p["k"] = rng.randint(1, 31)
        p["s"] = rng.randint(1, 2)
    else:  # L2
        p["key"] = rng.randint(0, 999)
        p["a"] = rng.randint(1, 63)
        p["b"] = rng.randint(-40, 40)
        p["m"] = rng.choice([3, 5, 7, 9, 11, 13, 15])
        p["c"] = rng.randint(1, 63)
        p["T"] = stage2(p["a"], p["b"], p["m"], p["c"], p["key"])
    return p


def stage2(a: int, b: int, m: int, c: int, key: int) -> int:
    y = key ^ a
    y += b
    y *= m
    y ^= c
    return y


def lit(v: int, p: dict) -> str:
    if p["dial"] == "xor":
        return f"(({v ^ p['K']}) ^ ka)"
    return str(v)


def eval_l1(p: dict, x: int) -> int:
    fam = p["fam"]
    if fam == 0:
        return p["a"] * x + p["b"]
    if fam == 1:
        return p["a"] * x * x + p["b"] * x + p["c"]
    if fam == 2:
        return p["a"] * x + p["b"] if x < p["t"] else p["c"] * x + p["d"]
    if fam == 3:
        return ((x ^ p["k"]) * p["a"] + p["b"]) ^ p["c"]
    return ((x << p["s"]) ^ p["k"]) + p["b"]


def build_source(level: int, p: dict) -> str:
    L = lit
    out = ["#include <stdlib.h>", "#include <stdio.h>",
           "int main(int argc, char **argv) {",
           "    if (argc < 2) return 2;",
           "    int in = atoi(argv[1]);"]
    if p["dial"] == "xor":
        out.append(f"    volatile int ka = {p['K']};")
    dead = ""
    if p["dial"] == "dead":
        dead = (f"    {{ int dz = (in ^ {p['dc1']}); "
                f"if (dz == {p['dc2']}) y += {p['dc3']}; }}")
    if level in (1, 3):
        fam = p["fam"]
        if fam == 0:
            expr = f"{L(p['a'], p)} * in + {L(p['b'], p)}"
        elif fam == 1:
            expr = f"{L(p['a'], p)} * in * in + {L(p['b'], p)} * in + {L(p['c'], p)}"
        elif fam == 2:
            expr = (f"(in < {L(p['t'], p)}) ? {L(p['a'], p)} * in + {L(p['b'], p)}"
                    f" : {L(p['c'], p)} * in + {L(p['d'], p)}")
        elif fam == 3:
            expr = (f"((in ^ {L(p['k'], p)}) * {L(p['a'], p)} + {L(p['b'], p)})"
                    f" ^ {L(p['c'], p)}")
        else:
            expr = f"((in << {L(p['s'], p)}) ^ {L(p['k'], p)}) + {L(p['b'], p)}"
        out.append(f"    int y = {expr};")
        if dead:
            out.append(dead)
        out.append('    printf("%d\\n", y);')
        out.append("    return 0;")
    else:
        out.append("    int y = in;")
        out.append(f"    y ^= {L(p['a'], p)};")
        out.append(f"    y += {L(p['b'], p)};")
        out.append(f"    y *= {L(p['m'], p)};")
        out.append(f"    y ^= {L(p['c'], p)};")
        if dead:
            out.append(dead)
        out.append(f"    if (y == {L(p['T'], p)}) {{ printf(\"OK\\n\"); return 0; }}")
        out.append('    printf("NO\\n");')
        out.append("    return 1;")
    out.append("}")
    return "\n".join(out) + "\n"


# ---------------- disassembly extraction ------------------------------------


def run_bin(path: str, arg) -> tuple[int, str]:
    r = subprocess.run([path, str(arg)], capture_output=True, text=True, timeout=10)
    return r.returncode, r.stdout.strip()


def extract_main(stripped: str, unstripped: str) -> list[str]:
    full = subprocess.run(["objdump", "-d", unstripped], capture_output=True,
                          text=True, timeout=30).stdout
    m = re.search(r"^([0-9a-fA-F]+) <main>:", full, re.M)
    if not m:
        raise RuntimeError("no <main> in unstripped objdump")
    start = int(m.group(1), 16)
    nxt = re.search(r"^([0-9a-fA-F]+) <[^>]+>:", full[m.end():], re.M)
    end = int(nxt.group(1), 16) if nxt else start + 0x1000
    text = subprocess.run(["objdump", "-d", stripped], capture_output=True,
                          text=True, timeout=30).stdout
    lines = []
    for raw in text.splitlines():
        mm = re.match(r"\s*([0-9a-fA-F]+):\t(.*)$", raw)
        if not mm or not (start <= int(mm.group(1), 16) < end):
            continue
        instr = mm.group(2).split("\t")[-1].split("#")[0].strip()
        # keep callee name for direct calls: `call 1040 <atoi@plt>` -> `call atoi`
        cm = re.match(r"call\s+[0-9a-fA-F]+\s*<([a-z_][a-z0-9_]*)@plt>$", instr)
        if cm:
            instr = f"call {cm.group(1)}"
        else:
            instr = re.sub(r"\s*<[^>]*>", "", instr).strip()
        instr = re.sub(r"\s+", " ", instr)
        if instr and re.match(r"[a-z]", instr):  # drop wrapped raw-byte continuation lines
            lines.append(instr)
    while lines and lines[-1].split()[0].startswith(("nop", "nopl")):
        lines.pop()
    return lines[:CAP_LINES]


def embedded_constants(lines: list[str]) -> list[int]:
    seen, out = set(), []
    for ln in lines:
        for tok in re.findall(r"\$(-?0x[0-9a-fA-F]+|-?\d+)", ln):
            v = int(tok, 0)
            if 2**31 <= v < 2**32:  # sign-extended 32-bit immediate as printed unsigned
                v -= 2**32
            elif v >= 2**63:
                v -= 2**64
            if v != 0 and v not in seen:
                seen.add(v)
                out.append(v)
    return out


def branch_count(lines: list[str]) -> int:
    return sum(1 for ln in lines if ln.split()[0] in COND_JUMPS)


# ---------------- tokenizer ---------------------------------------------------


def _hex_repl(m: re.Match) -> str:
    v = int(m.group(2), 16)
    if m.group(1):
        return str(-v)
    if v >= 2**63:
        v -= 2**64
    elif 2**31 <= v < 2**32:
        v -= 2**32
    return str(v)


def tokenize_disasm(lines: list[str]) -> list[str]:
    toks: list[str] = []
    for ln in lines:
        s = re.sub(r"^(j\w+|call)\s+[0-9a-fA-F]{3,}$", r"\1 ADDR", ln)
        s = re.sub(r"-?0x[0-9a-fA-F]+\(%rip\)", "ADDR(%rip)", s)
        s = re.sub(r"(-?)0x([0-9a-fA-F]+)", _hex_repl, s)
        for tok in re.findall(r"%[a-z0-9]+|[a-z_][a-z0-9_]*|-?\d+|[^\s\w]", s):
            if re.fullmatch(r"-?\d+", tok):
                v = int(tok)
                if -999 <= v <= 999:  # common small numbers: one token (n{v})
                    toks.append(f"n{v}")
                else:  # rare/large (targets, sentinels): digit-expanded
                    toks.append("#")
                    if tok.startswith("-"):
                        toks.append("m")
                    toks.extend(tok.lstrip("-"))
            else:
                toks.append(tok)
    return toks


def encode_num(n: int) -> list[str]:
    return (["m"] if n < 0 else []) + list(str(abs(n)))


def prompt_and_answer(row: dict, xs: list[int] | None = None) -> tuple[list[str], list[str]]:
    level = row["level"]
    prompt = [f"TASK{level}"] + tokenize_disasm(row["lines"])[:CAP_DISASM_TOKENS]
    if level == 1:
        qs = QUERY_TEST if xs is None else xs
        prompt.append("Q")
        for x in qs:
            prompt += encode_num(x)
        vals = row["qtest_answers"] if xs is None else [eval_l1(row["params"], x) for x in xs]
        ans: list[str] = []
        for i, v in enumerate(vals):
            ans += ([","] if i else []) + encode_num(v)
        return prompt, ans
    if level == 2:
        return prompt, encode_num(row["params"]["key"])
    ans = []
    for i, v in enumerate(row["constants"]):
        ans += ([","] if i else []) + encode_num(v)
    ans += [";"] + encode_num(row["branches"])
    return prompt, ans


# ---------------- generation --------------------------------------------------


def gen_one(task: tuple) -> dict:
    level, idx, split, out = task
    p = gen_params(level, idx)
    src = build_source(level, p)
    work = Path(out) / "build_tmp" / f"{level}_{idx}"
    work.mkdir(parents=True, exist_ok=True)
    prog = work / "prog"
    prog_s = work / "prog_s"
    try:
        (work / "prog.c").write_text(src)
        subprocess.run(["gcc", f"-O{p['opt']}", "-o", str(prog), str(work / "prog.c")],
                       check=True, capture_output=True, text=True, timeout=60)
        subprocess.run(["strip", "-o", str(prog_s), str(prog)], check=True,
                       capture_output=True, timeout=30)
        lines = extract_main(str(prog_s), str(prog))
        row: dict = {"level": level, "idx": idx, "split": split, "params": p,
                     "lines": lines, "constants": embedded_constants(lines),
                     "branches": branch_count(lines),
                     "sha256_stripped": hashlib.sha256(prog_s.read_bytes()).hexdigest()}
        toks = tokenize_disasm(lines)
        row["n_disasm_tokens"] = len(toks)
        row["token_overflow"] = len(toks) > CAP_DISASM_TOKENS
        row["line_overflow"] = len(lines) >= CAP_LINES
        if level == 1:
            ans, ok = [], True
            for x in QUERY_TEST:
                rc, so = run_bin(str(prog_s), x)
                ans.append(int(so))
                ok = ok and rc == 0 and int(so) == eval_l1(p, x)
            for x in (-11, 13):  # formula cross-check off the test quartet
                rc, so = run_bin(str(prog_s), x)
                ok = ok and rc == 0 and int(so) == eval_l1(p, x)
            row["qtest_answers"] = ans
            row["formula_ok"] = ok
        elif level == 2:
            rc_ok, so_ok = run_bin(str(prog_s), p["key"])
            wrong = (p["key"] + 1) % 1000
            rc_bad, so_bad = run_bin(str(prog_s), wrong)
            row["checker_secret_ok"] = (rc_ok == 0 and so_ok == "OK")
            row["checker_wrong_ok"] = (rc_bad == 0 and so_bad == "OK")
        else:
            rc, _ = run_bin(str(prog_s), 3)
            row["run_ok"] = (rc == 0)
        return row
    finally:
        shutil.rmtree(work, ignore_errors=True)


def do_gen(a) -> None:
    out = out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = []
    for level in (1, 2, 3):
        idxs = list(range(a.n_per_level))
        random.Random(42 + level).shuffle(idxs)
        n_train = int(0.70 * a.n_per_level)
        n_val = int(0.15 * a.n_per_level)
        split_of = {}
        for rank, idx in enumerate(idxs):
            split_of[idx] = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")
        tasks += [(level, i, split_of[i], str(out)) for i in range(a.n_per_level)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(gen_one, tasks))
    rows.sort(key=lambda r: (r["level"], r["idx"]))
    with open(out / "dataset.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = collections.Counter((r["level"], r["split"]) for r in rows)
    dials = collections.Counter((r["level"], r["params"]["dial"], r["params"]["opt"]) for r in rows)
    overflow = [r for r in rows if r["token_overflow"] or r["line_overflow"]]
    summary = {
        "toolchain": toolchain(), "n_total": len(rows),
        "counts_level_split": {f"L{k[0]}_{k[1]}": v for k, v in counts.items()},
        "counts_dial_opt": {str(k): v for k, v in dials.items()},
        "caps": {"lines": CAP_LINES, "disasm_tokens": CAP_DISASM_TOKENS,
                 "prompt_tokens": CAP_PROMPT_TOKENS},
        "overflow_n": len(overflow),
        "overflow_frac": round(len(overflow) / max(1, len(rows)), 4),
        "overflow_by_level": {str(l): round(sum(1 for r in overflow if r["level"] == l) /
                                            max(1, sum(1 for r in rows if r["level"] == l)), 4)
                              for l in (1, 2, 3)},
        "formula_ok_n": sum(1 for r in rows if r.get("formula_ok")),
        "l1_n": sum(1 for r in rows if r["level"] == 1),
        "checker_secret_ok_n": sum(1 for r in rows if r.get("checker_secret_ok")),
        "checker_wrong_ok_n": sum(1 for r in rows if r.get("checker_wrong_ok")),
        "l3_run_ok_n": sum(1 for r in rows if r.get("run_ok")),
        "wall_sec": round(time.time() - t0, 1),
        "load1_at_end": round(load1(), 2),
    }
    (out / "summary_gen.json").write_text(json.dumps(summary, indent=1))
    print("GEN", json.dumps({k: summary[k] for k in
          ("n_total", "overflow_n", "overflow_frac", "formula_ok_n", "l1_n",
           "checker_secret_ok_n", "checker_wrong_ok_n", "l3_run_ok_n", "wall_sec")}))
    for tool in ("gcc", "objdump", "readelf"):
        t = summary["toolchain"][tool]
        print(f"TOOL {tool}: {t['version_first_line']} | path={t['path']}")


def load_rows(out: Path) -> list[dict]:
    return [json.loads(x) for x in open(out / "dataset.jsonl") if x.strip()]


# ---------------- examples / vocab ------------------------------------------


def build_examples(rows: list[dict]) -> dict:
    arm_a, arm_b = [], []
    test = {1: [], 2: [], 3: []}
    for r in rows:
        if r["split"] == "test":
            test[r["level"]].append(r)
    for r in rows:
        if r["split"] != "train":
            continue
        if r["level"] == 1:
            arm_a.append({"row": r, "prompt": prompt_and_answer(r)[0],
                          "ans": prompt_and_answer(r)[1]})
            rng = random.Random(7000 + r["idx"])
            for _ in range(8):  # augmented query quartets, answers by verified formula
                xs = [rng.randint(-15, 15) for _ in range(4)]
                pr, ans = prompt_and_answer(r, xs)
                arm_a.append({"row": r, "prompt": pr, "ans": ans})
        elif r["level"] == 3:
            pr, ans = prompt_and_answer(r)
            for _ in range(4):  # upsample so L3 is not swamped by augmented L1
                arm_a.append({"row": r, "prompt": pr, "ans": ans})
        else:
            pr, ans = prompt_and_answer(r)
            arm_b.append({"row": r, "prompt": pr, "ans": ans})
    for lv in test:
        test[lv].sort(key=lambda r: r["idx"])
    return {"A": arm_a, "B": arm_b, "test": test}


def build_vocab(examples: list[dict], cap: int = 2500) -> tuple[dict, list]:
    cnt = collections.Counter()
    for e in examples:
        cnt.update(e["prompt"])
        cnt.update(e["ans"])
    toks = [t for t, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    itos = SPECIALS + [t for t in toks if t not in SPECIALS][: cap - len(SPECIALS)]
    return {t: i for i, t in enumerate(itos)}, itos


def encode_example(e: dict, stoi: dict) -> tuple[list[int], list[int]]:
    unk = stoi["<unk>"]
    ids = ([stoi["<bos>"]] + [stoi.get(t, unk) for t in e["prompt"]] + [stoi["O"]]
           + [stoi.get(t, unk) for t in e["ans"]] + [stoi["<eos>"]])
    o_pos = 1 + len(e["prompt"])
    labels = [tok if i > o_pos else -100 for i, tok in enumerate(ids)]
    return ids, labels


# ---------------- model -------------------------------------------------------


class SmallLM(nn.Module):
    def __init__(self, vocab_size: int, d: int = 96, layers: int = 4, heads: int = 4,
                 ff: int = 256, maxlen: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ff,
                                           dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers,
                                         enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        self.maxlen = maxlen

    def forward(self, x, padmask, pos_ids=None):
        seq = x.size(1)
        if pos_ids is None:
            pos_ids = torch.arange(seq, device=x.device).unsqueeze(0).expand_as(x)
        h = self.emb(x) + self.pos(pos_ids.clamp(max=self.maxlen - 1))
        mask = torch.triu(torch.full((seq, seq), float("-inf"), device=x.device), diagonal=1)
        h = self.enc(h, mask=mask, src_key_padding_mask=padmask)
        return self.head(self.norm(h))


def train_arm(name: str, encoded: list[tuple], vocab_size: int, steps: int, batch: int,
              out_path: Path, init_path: Path | None = None,
              max_seconds: float | None = None) -> dict:
    torch.manual_seed(0)
    model = SmallLM(vocab_size)
    if init_path is not None:  # fine-tune from an existing checkpoint (L5 repair)
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def lr_at(step: int) -> float:  # 50-step warmup then cosine-ish decay to 10%
        if step < 50:
            return (step + 1) / 50
        t = (step - 50) / max(1, steps - 50)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = random.Random(1234 if name == "A" else 5678)
    # length-bucketed batches: contiguous groups after sorting by length
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    groups = [order[i:i + batch] for i in range(0, len(order), batch)]
    t0, last_loss = time.time(), float("nan")
    model.train()
    steps_done = 0
    for step in range(steps):
        if max_seconds is not None and step > 0 and time.time() - t0 > max_seconds:
            print(f"TRAIN {name} wall cap {max_seconds}s hit at step {step}", flush=True)
            break
        steps_done = step + 1
        idxs = groups[rng.randrange(len(groups))]
        seqs = [encoded[i][0] for i in idxs]
        labs = [encoded[i][1] for i in idxs]
        mx = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), mx, dtype=torch.long)
        y = torch.full((len(seqs), mx), -100, dtype=torch.long)
        pad = torch.ones(len(seqs), mx, dtype=torch.bool)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            y[i, :len(labs[i])] = torch.tensor(labs[i])
            pad[i, :len(s)] = False
        logits = model(x, pad)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab_size), y[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.detach())
        if (step + 1) % 100 == 0 or step == 0:
            print(f"TRAIN {name} step {step + 1}/{steps} loss {last_loss:.4f} "
                  f"elapsed {time.time() - t0:.1f}s load1 {load1():.1f}", flush=True)
    meta = {"arm": name, "steps": steps_done, "steps_requested": steps,
            "wall_cap_s": max_seconds, "sec": round(time.time() - t0, 1),
            "final_loss": round(last_loss, 4), "n_examples": len(encoded)}
    torch.save({"state": model.state_dict(),
                "config": {"vocab_size": vocab_size}}, out_path)
    return meta


# ---------------- decoding / parsing ------------------------------------------


def greedy_decode(model, stoi: dict, itos: list, prompts: list[list[str]],
                  max_new: int, batch: int = 16) -> list[list[str]]:
    # Right-padded batched decoding, matching the training layout. (An earlier
    # left-padded version poisoned <pad> positions through the encoder layers
    # and generated <pad>; teacher-forced accuracy exposed the discrepancy.)
    model.eval()
    unk, eos, pad_id = stoi["<unk>"], stoi["<eos>"], stoi["<pad>"]
    out: list[list[str]] = [[] for _ in prompts]
    with torch.no_grad():
        for base in range(0, len(prompts), batch):
            chunk = prompts[base:base + batch]
            seqs = [[stoi["<bos>"]] + [stoi.get(t, unk) for t in pr] + [stoi["O"]]
                    for pr in chunk]
            lens = [len(s) for s in seqs]
            gen: list[list[int]] = [[] for _ in chunk]
            done = [False] * len(chunk)
            for _step in range(max_new):
                if all(done):
                    break
                mx = max(lens)
                x = torch.zeros(len(chunk), mx, dtype=torch.long)
                pad = torch.ones(len(chunk), mx, dtype=torch.bool)
                for i, s in enumerate(seqs):
                    x[i, :len(s)] = torch.tensor(s)
                    pad[i, :len(s)] = False
                logits = model(x, pad)
                for i in range(len(chunk)):
                    if done[i]:
                        continue
                    nxt = int(logits[i, lens[i] - 1].argmax())
                    gen[i].append(nxt)
                    seqs[i].append(nxt)
                    lens[i] += 1
                    if nxt == eos:
                        done[i] = True
            for i, g in enumerate(gen):
                toks = []
                for t in g:
                    if t == eos:
                        break
                    toks.append(itos[t])
                out[base + i] = toks
    return out


def parse_numbers(tokens: list[str]) -> list[int]:
    nums, digits, neg = [], "", False
    for tok in tokens + [","]:
        if tok == "m" and not digits:
            neg = True
        elif len(tok) == 1 and tok.isdigit():
            digits += tok
        elif tok in (",", ";"):
            if digits:
                nums.append(-int(digits) if neg else int(digits))
            digits, neg = "", False
    return nums


def parse_l3(tokens: list[str]) -> tuple[list[int], int | None]:
    if ";" in tokens:
        i = tokens.index(";")
        consts = parse_numbers(tokens[:i])
        br = parse_numbers(tokens[i + 1:])
        return consts, (br[0] if br else None)
    return parse_numbers(tokens), None


def f1_micro(pred_sets: list[set], true_sets: list[set]) -> float:
    tp = sum(len(p & t) for p, t in zip(pred_sets, true_sets))
    fp = sum(len(p - t) for p, t in zip(pred_sets, true_sets))
    fn = sum(len(t - p) for p, t in zip(pred_sets, true_sets))
    return (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


# ---------------- L2 checker: recompile + run ---------------------------------


def check_keys(rows: list[dict], candidates: dict[str, list], out: Path) -> dict[str, list[bool]]:
    res: dict[str, list[bool]] = {k: [] for k in candidates}
    for ri, row in enumerate(rows):
        work = out / "check_tmp" / f"{row['level']}_{row['idx']}"
        work.mkdir(parents=True, exist_ok=True)
        prog = work / "prog"
        try:
            (work / "prog.c").write_text(build_source(2, row["params"]))
            subprocess.run(["gcc", f"-O{row['params']['opt']}", "-o", str(prog),
                            str(work / "prog.c")], check=True, capture_output=True, timeout=60)
            for name, keys in candidates.items():
                k = keys[ri]
                if k is None:
                    res[name].append(False)
                else:
                    rc, so = run_bin(str(prog), k)
                    res[name].append(rc == 0 and so == "OK")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return res


def rate_by_dial(rows: list[dict], oks: list[bool]) -> dict:
    out = {}
    for dial in ("none", "xor", "dead"):
        sel = [o for r, o in zip(rows, oks) if r["params"]["dial"] == dial]
        out[dial] = {"n": len(sel), "pass_rate": round(sum(sel) / len(sel), 4) if sel else None}
    return out


# ---------------- baselines ----------------------------------------------------


def compute_baselines(rows: list[dict], out: Path) -> dict:
    by = {k: [r for r in rows if r["level"] == k[0] and r["split"] == k[1]]
          for k in [(l, s) for l in (1, 2, 3) for s in ("train", "test")]}
    toksets = {(r["level"], r["idx"]): set(tokenize_disasm(r["lines"])) for r in rows}

    def nearest(level: int, trow: dict) -> dict:
        best, best_j = None, -1.0
        ts = toksets[(level, trow["idx"])]
        for cand in by[(level, "train")]:
            cs = toksets[(level, cand["idx"])]
            j = len(ts & cs) / max(1, len(ts | cs))
            if j > best_j:
                best, best_j = cand, j
        return best

    res: dict = {}
    # L1
    train1, test1 = by[(1, "train")], by[(1, "test")]
    mode1 = [collections.Counter(r["qtest_answers"][i] for r in train1).most_common(1)[0][0]
             for i in range(4)]
    nn1 = [nearest(1, r)["qtest_answers"] for r in test1]
    res["L1"] = {
        "n_test": len(test1),
        "mode_exact": round(sum(1 for r in test1 if mode1 == r["qtest_answers"]) / len(test1), 4),
        "nn_exact": round(sum(1 for n, r in zip(nn1, test1) if n == r["qtest_answers"]) / len(test1), 4),
        "mode_pred": mode1}
    # L3
    train3, test3 = by[(3, "train")], by[(3, "test")]
    mode_set = collections.Counter(frozenset(r["constants"]) for r in train3).most_common(1)[0][0]
    mode_br = collections.Counter(r["branches"] for r in train3).most_common(1)[0][0]
    nn3 = [nearest(3, r) for r in test3]
    res["L3"] = {
        "n_test": len(test3),
        "mode_f1": round(f1_micro([set(mode_set)] * len(test3),
                                  [set(r["constants"]) for r in test3]), 4),
        "nn_f1": round(f1_micro([set(r["constants"]) for r in nn3],
                                [set(r["constants"]) for r in test3]), 4),
        "mode_branch_exact": round(sum(1 for r in test3 if mode_br == r["branches"]) / len(test3), 4),
        "nn_branch_exact": round(sum(1 for n, r in zip(nn3, test3) if n["branches"] == r["branches"]) / len(test3), 4)}
    # L2 (checker runs the recompiled binary)
    train2, test2 = by[(2, "train")], by[(2, "test")]
    mode2 = collections.Counter(r["params"]["key"] for r in train2).most_common(1)[0][0]
    nn2 = [nearest(2, r)["params"]["key"] for r in test2]
    oks = check_keys(test2, {"secret_sanity": [r["params"]["key"] for r in test2],
                             "mode": [mode2] * len(test2), "nn": nn2}, out)
    for name in ("mode", "nn"):
        res.setdefault("L2", {})[f"{name}_pass"] = round(sum(oks[name]) / len(test2), 4)
    res["L2"]["secret_sanity_pass"] = round(sum(oks["secret_sanity"]) / len(test2), 4)
    res["L2"]["n_test"] = len(test2)
    res["L2"]["mode_key"] = mode2
    return res


def do_baselines(a) -> None:
    out = out_dir(a)
    rows = load_rows(out)
    res = compute_baselines(rows, out)
    (out / "baselines.json").write_text(json.dumps(res, indent=1))
    print("BASELINES", json.dumps(res))


# ---------------- train + evaluate ----------------------------------------------


def load_smalllm(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    d = ck["state"]["emb.weight"].shape[1]  # infer d_model (older ckpts lack it)
    m = SmallLM(ck["config"]["vocab_size"], d=d)
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def evaluate_models(out: Path, rows: list[dict], ex: dict, stoi: dict, itos: list,
                    model_a, model_b, train_meta: dict, ld: float) -> dict:
    test = ex["test"]
    results: dict = {"status": "RUN", "load1_at_launch": round(ld, 2),
                     "train": train_meta, "vocab_size": len(itos)}
    # L1 via arm A
    rows1 = test[1]
    prompts1 = [prompt_and_answer(r)[0] for r in rows1]
    need1 = max(len(prompt_and_answer(r)[1]) for r in rows1) + 4
    dec1 = greedy_decode(model_a, stoi, itos, prompts1, max_new=need1)
    pred1 = [parse_numbers(t) for t in dec1]
    exact1 = [p == r["qtest_answers"] for p, r in zip(pred1, rows1)]
    results["L1"] = {"n_test": len(rows1),
                     "model_exact": round(sum(exact1) / len(rows1), 4)}
    # L3 via arm A
    rows3 = test[3]
    prompts3 = [prompt_and_answer(r)[0] for r in rows3]
    need3 = max(len(prompt_and_answer(r)[1]) for r in rows3) + 4
    dec3 = greedy_decode(model_a, stoi, itos, prompts3, max_new=need3)
    parsed3 = [parse_l3(t) for t in dec3]
    f1 = f1_micro([set(c) for c, _ in parsed3], [set(r["constants"]) for r in rows3])
    br_ok = [b == r["branches"] for (_, b), r in zip(parsed3, rows3)]
    results["L3"] = {"n_test": len(rows3), "model_f1": round(f1, 4),
                     "model_branch_exact": round(sum(br_ok) / len(rows3), 4)}
    # L2 via arm B, checker runs recompiled binaries
    rows2 = test[2]
    prompts2 = [prompt_and_answer(r)[0] for r in rows2]
    dec2 = greedy_decode(model_b, stoi, itos, prompts2, max_new=16)
    pred2 = [(parse_numbers(t)[0] if parse_numbers(t) else None) for t in dec2]
    oks2 = check_keys(rows2, {"model": pred2}, out)["model"]
    results["L2"] = {"n_test": len(rows2),
                     "model_pass": round(sum(oks2) / len(rows2), 4),
                     "model_pass_by_dial": rate_by_dial(rows2, oks2),
                     "model_preds_head": pred2[:10]}
    # baselines (reuse cached file when present)
    bpath = out / "baselines.json"
    if bpath.exists():
        base = json.loads(bpath.read_text())
    else:
        base = compute_baselines(rows, out)
        bpath.write_text(json.dumps(base, indent=1))
    results["baselines"] = base
    best_l1_base = max(base["L1"]["mode_exact"], base["L1"]["nn_exact"])
    easiest = results["L2"]["model_pass_by_dial"]["none"]["pass_rate"]
    results["gates"] = {
        "L1_exact_ge_0.50_and_beat_baselines_plus10pts": bool(
            results["L1"]["model_exact"] >= 0.50
            and results["L1"]["model_exact"] > best_l1_base + 0.10),
        "L2_pass_ge_0.30_easiest_obfuscation(none)": bool(
            easiest is not None and easiest >= 0.30),
        "L3_f1_ge_0.80": bool(results["L3"]["model_f1"] >= 0.80),
    }
    print("RESULTS", json.dumps({"L1": results["L1"], "L2": results["L2"],
                                 "L3": results["L3"], "baselines": base,
                                 "gates": results["gates"]}))
    return results


def do_train_eval(a) -> None:
    out = out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    ld = load1()
    rows = load_rows(out)
    if ld >= 40:
        payload = {"status": "NOT RUN", "load1_at_launch": round(ld, 2),
                   "queue_command": QUEUE_CMD, "n_rows": len(rows)}
        (out / "results.json").write_text(json.dumps(payload, indent=1))
        print(f"NOT RUN load1={ld:.2f} >= 40; queue: {QUEUE_CMD}")
        return
    ex = build_examples(rows)
    stoi, itos = build_vocab(ex["A"] + ex["B"])
    (out / "vocab.json").write_text(json.dumps({"itos": itos}, indent=0))
    enc_a = [encode_example(e, stoi) for e in ex["A"]]
    enc_b = [encode_example(e, stoi) for e in ex["B"]]
    print(f"VOCAB {len(itos)} A_examples {len(enc_a)} B_examples {len(enc_b)} "
          f"load1 {ld:.2f}", flush=True)
    meta_a = train_arm("A", enc_a, len(itos), a.steps_a, 32, out / "model_a.pt")
    meta_b = train_arm("B", enc_b, len(itos), a.steps_b, 32, out / "model_b.pt")
    train_meta = {"load1_at_launch": round(ld, 2), "A": meta_a, "B": meta_b}
    (out / "train_meta.json").write_text(json.dumps(train_meta, indent=1))
    results = evaluate_models(out, rows, ex, stoi, itos,
                              load_smalllm(out / "model_a.pt"),
                              load_smalllm(out / "model_b.pt"), train_meta, ld)
    (out / "results.json").write_text(json.dumps(results, indent=1))


def do_eval(a) -> None:
    """Re-evaluate existing checkpoints (no training)."""
    out = out_dir(a)
    rows = load_rows(out)
    ex = build_examples(rows)
    itos = json.loads((out / "vocab.json").read_text())["itos"]
    stoi = {t: i for i, t in enumerate(itos)}
    meta_path = out / "train_meta.json"
    train_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    ld = train_meta.get("load1_at_launch", round(load1(), 2))
    results = evaluate_models(out, rows, ex, stoi, itos,
                              load_smalllm(out / "model_a.pt"),
                              load_smalllm(out / "model_b.pt"), train_meta, ld)
    results["eval_only"] = True
    (out / "results.json").write_text(json.dumps(results, indent=1))


# ---------------- L4: recovered-C ---------------------------------------------
# Signature contract: emitted source is exactly one function definition
#   int f(int x) { ... }
# no #include, no main (checker rejects both). Harness declares `int f(int);`
# and links against the candidate object. Checker: gcc -O0 -std=c11
# -fno-builtin, 10 s compile timeout/binary, source blacklist
# (include/main/system/popen/fopen/exec/fork/socket), 5 s run timeout;
# behaviour = outputs equal original binary's on 32 held-out inputs in
# [-50, 50] seeded per binary. Output cap 96 tokens; no EOS within the cap
# counts as overflow and therefore compile-fail.

L4_MAX_OUT_TOKENS = 96
L4_N_INPUTS = 32
L4_INPUT_RANGE = (-50, 50)
L4_QUEUE_CMD = ("OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python "
                "tools/decomp_proto.py l4 --steps-l4 1000")
L4_BLACKLIST = re.compile(
    r"#\s*include|\bmain\s*\(|\bsystem\s*\(|\bpopen\s*\(|\bfopen\s*\(|"
    r"\bexec\w*\s*\(|\bfork\s*\(|\bsocket\s*\(|\bFILE\b")


def _cnum(v: int) -> str:
    return str(v) if v >= 0 else f"({v})"


def canonical_c(p: dict) -> str:
    """Ground-truth recovered C for an L1-family binary (true literals)."""
    fam = p["fam"]
    if fam == 0:
        expr = f"{_cnum(p['a'])}*x+{_cnum(p['b'])}"
    elif fam == 1:
        expr = f"{_cnum(p['a'])}*x*x+{_cnum(p['b'])}*x+{_cnum(p['c'])}"
    elif fam == 2:
        expr = (f"(x<{_cnum(p['t'])})?{_cnum(p['a'])}*x+{_cnum(p['b'])}"
                f":{_cnum(p['c'])}*x+{_cnum(p['d'])}")
    elif fam == 3:
        expr = (f"((x^{_cnum(p['k'])})*{_cnum(p['a'])}+{_cnum(p['b'])})"
                f"^{_cnum(p['c'])}")
    else:
        expr = f"((x<<{_cnum(p['s'])})^{_cnum(p['k'])})+{_cnum(p['b'])}"
    return f"int f(int x){{return {expr};}}"


def tokenize_c(src: str) -> list[str]:
    toks: list[str] = []
    for tok in re.findall(r"[a-z_][a-z0-9_]*|-?\d+|[^\s\w]", src):
        if re.fullmatch(r"-?\d+", tok):
            v = int(tok)
            if -999 <= v <= 999:
                toks.append(f"n{v}")
            else:
                toks.append("#")
                if v < 0:
                    toks.append("m")
                toks.extend(str(abs(v)))
        else:
            toks.append(tok)
    return toks


def detokenize_c(tokens: list[str]) -> str:
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if re.fullmatch(r"n-?\d+", t):
            out.append(t[1:])
            i += 1
        elif t == "#" or (t == "m" and i + 1 < len(tokens) and tokens[i + 1].isdigit()) or (len(t) == 1 and t.isdigit()):
            neg = False
            if t == "#":
                i += 1
                if i < len(tokens) and tokens[i] == "m":
                    neg = True
                    i += 1
            elif t == "m":
                neg = True
                i += 1
            digits = ""
            while i < len(tokens) and len(tokens[i]) == 1 and tokens[i].isdigit():
                digits += tokens[i]
                i += 1
            out.append(("-" if neg else "") + digits)
        else:
            out.append(t)
            i += 1
    src = " ".join(out)
    return src.replace("< <", "<<").replace("> >", ">>")


def l4_prompt(row: dict) -> list[str]:
    return ["TASK4"] + tokenize_disasm(row["lines"])[:CAP_DISASM_TOKENS]


def l4_examples(rows: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    train, test = [], {"O0_none": [], "O0_xor": [], "O2_none": [], "O2_xor": []}
    for r in rows:
        if r["level"] != 1 or r["params"]["dial"] not in ("none", "xor"):
            continue
        ex = {"row": r, "prompt": l4_prompt(r), "ans": tokenize_c(canonical_c(r["params"]))}
        if r["split"] == "train":
            train.append(ex)
        elif r["split"] == "test":
            test[f"O{r['params']['opt']}_{r['params']['dial']}"].append(ex)
    for v in test.values():
        v.sort(key=lambda e: e["row"]["idx"])
    return train, test


def l4_heldout_inputs(row: dict) -> list[int]:
    rng = random.Random(555000 + row["idx"])
    return [rng.randint(*L4_INPUT_RANGE) for _ in range(L4_N_INPUTS)]


def _gcc(args: list[str], timeout: int = 10) -> bool:
    try:
        r = subprocess.run(["gcc", *args], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def score_candidates(row: dict, candidates: dict[str, str], out: Path) -> dict[str, dict]:
    """Compile+run each candidate C source against the original binary."""
    p = row["params"]
    inputs = l4_heldout_inputs(row)
    work = out / "l4_check_tmp" / f"{row['idx']}_{p['dial']}_{p['opt']}"
    work.mkdir(parents=True, exist_ok=True)
    res: dict[str, dict] = {}
    try:
        (work / "orig.c").write_text(build_source(1, p))
        if not _gcc([f"-O{p['opt']}", "-o", str(work / "orig"), str(work / "orig.c")]):
            raise RuntimeError("original compile failed")
        golden = [int(run_bin(str(work / "orig"), x)[1]) for x in inputs]
        harness = ("int f(int);\n#include <stdio.h>\n"
                   "static const int IN[" + str(len(inputs)) + "] = {" +
                   ",".join(map(str, inputs)) + "};\n"
                   "int main(void){for(int i=0;i<" + str(len(inputs)) +
                   ";i++){printf(\"%d\",f(IN[i]));putchar(10);}return 0;}\n")
        (work / "harness.c").write_text(harness)
        for name, src in candidates.items():
            entry = {"compile_ok": False, "behavior_ok": False, "overflow": False,
                     "reason": "", "mismatch": None, "src_head": src[:200]}
            if L4_BLACKLIST.search(src):
                entry["reason"] = "blacklist"
                res[name] = entry
                continue
            (work / "cand.c").write_text(src)
            if not _gcc(["-O0", "-std=c11", "-fno-builtin", "-c", str(work / "cand.c"), "-o", str(work / "cand.o")]):
                entry["reason"] = "compile"
                res[name] = entry
                continue
            entry["compile_ok"] = True
            if not _gcc(["-O0", "-std=c11", str(work / "harness.c"), str(work / "cand.o"), "-o", str(work / "cand_exe")]):
                entry["reason"] = "link"
                res[name] = entry
                continue
            try:
                r = subprocess.run([str(work / "cand_exe")], capture_output=True, text=True, timeout=5)
            except subprocess.TimeoutExpired:
                entry["reason"] = "run_timeout"
                res[name] = entry
                continue
            if r.returncode != 0:
                entry["reason"] = f"crash_rc{r.returncode}"
                res[name] = entry
                continue
            try:
                got = [int(v) for v in r.stdout.split()]
            except ValueError:
                entry["reason"] = "bad_output"
                res[name] = entry
                continue
            entry["behavior_ok"] = (got == golden)
            if got != golden:
                entry["reason"] = "behavior_mismatch"
                padded = got + [None] * len(golden)
                for i, (g, c) in enumerate(zip(golden, padded)):
                    if g != c:
                        entry["mismatch"] = {"x": inputs[i], "golden": g, "cand": c}
                        break
            res[name] = entry
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


def tf_token_accuracy(model, encoded: list[tuple]) -> float:
    model.eval()
    correct = tot = 0
    with torch.no_grad():
        for ids, labels in encoded:
            x = torch.tensor([ids])
            logits = model(x, torch.zeros_like(x, dtype=torch.bool))
            pred = logits[0, :-1].argmax(-1).tolist()
            for pv, tv in zip(pred, labels[1:]):
                if tv != -100:
                    tot += 1
                    correct += int(pv == tv)
    return round(correct / max(1, tot), 4)


def _l4_rates(entries: list[dict]) -> dict:
    n = len(entries)
    return {"n": n,
            "compile_rate": round(sum(e["compile_ok"] for e in entries) / n, 4) if n else None,
            "behavior_rate": round(sum(e["behavior_ok"] for e in entries) / n, 4) if n else None,
            "overflow_rate": round(sum(e.get("overflow", False) for e in entries) / n, 4) if n else None}


def do_l4(a) -> None:
    out = out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    ld = load1()
    rows = load_rows(out)
    if ld >= 40:
        payload = {"status": "NOT RUN", "load1_at_launch": round(ld, 2),
                   "queue_command": L4_QUEUE_CMD, "n_rows": len(rows)}
        (out / "results_l4.json").write_text(json.dumps(payload, indent=1))
        print(f"L4 NOT RUN load1={ld:.2f} >= 40; queue: {L4_QUEUE_CMD}")
        return
    t0 = time.time()
    train_ex, test_ex = l4_examples(rows)
    stoi, itos = build_vocab(train_ex)
    (out / "vocab_l4.json").write_text(json.dumps({"itos": itos}, indent=0))
    encoded = [encode_example(e, stoi) for e in train_ex]
    print(f"L4 VOCAB {len(itos)} train_examples {len(encoded)} load1 {ld:.2f}", flush=True)
    meta = train_arm("L4", encoded, len(itos), a.steps_l4, 32, out / "model_l4.pt")
    model = load_smalllm(out / "model_l4.pt")
    tf_acc = tf_token_accuracy(model, encoded)
    train_rows = [e["row"] for e in train_ex]
    toksets = {(r["level"], r["idx"]): set(tokenize_disasm(r["lines"])) for r in train_rows}

    def nn_source(trow: dict) -> str:
        ts = set(tokenize_disasm(trow["lines"]))
        best, best_j = None, -1.0
        for cand in train_rows:
            cs = toksets[(cand["level"], cand["idx"])]
            j = len(ts & cs) / max(1, len(ts | cs))
            if j > best_j:
                best, best_j = cand, j
        return canonical_c(best["params"])

    stub = "int f(int x){return 0;}"
    slices: dict[str, dict] = {}
    failures: list[dict] = []
    for slice_name, examples in test_ex.items():
        if not examples:
            continue
        entries = {"model": [], "nn": [], "stub": [], "gold": []}
        dec = greedy_decode(model, stoi, itos, [e["prompt"] for e in examples], max_new=L4_MAX_OUT_TOKENS)
        for e, toks in zip(examples, dec):
            src = detokenize_c(toks)
            overflow = len(toks) >= L4_MAX_OUT_TOKENS
            srcs = {"model": src, "nn": nn_source(e["row"]), "stub": stub, "gold": canonical_c(e["row"]["params"])}
            scored = score_candidates(e["row"], srcs, out)
            if overflow:
                scored["model"]["compile_ok"] = False
                scored["model"]["behavior_ok"] = False
                scored["model"]["reason"] = "overflow"
            scored["model"]["overflow"] = overflow
            for nm in entries:
                entries[nm].append(scored[nm])
            m = scored["model"]
            if slice_name.startswith("O0") and len(failures) < 3 and m["compile_ok"] and not m["behavior_ok"]:
                failures.append({"slice": slice_name, "idx": e["row"]["idx"], "fam": e["row"]["params"]["fam"],
                                   "dial": e["row"]["params"]["dial"], "gold": canonical_c(e["row"]["params"]),
                                   "emitted": src[:200], "mismatch": m["mismatch"], "reason": m["reason"]})
        slices[slice_name] = {"entries": entries}
    summary_slices: dict[str, dict] = {}
    primary_entries = {nm: [] for nm in ("model", "nn", "stub", "gold")}
    for slice_name, data in slices.items():
        summary_slices[slice_name] = {nm: _l4_rates(data["entries"][nm]) for nm in ("model", "nn", "stub", "gold")}
        if slice_name.startswith("O0"):
            for nm in primary_entries:
                primary_entries[nm] += data["entries"][nm]
    primary = {nm: _l4_rates(v) for nm, v in primary_entries.items()}
    none_model = summary_slices.get("O0_none", {}).get("model", {})
    xor_model = summary_slices.get("O0_xor", {}).get("model", {})
    gates = {
        "compile_ge_0.90_primary_O0": bool(primary["model"]["compile_rate"] is not None and primary["model"]["compile_rate"] >= 0.90),
        "behavior_none_O0_ge_0.50": bool(none_model.get("behavior_rate") is not None and none_model["behavior_rate"] >= 0.50),
        "behavior_none_beats_nn_plus10": bool(none_model.get("behavior_rate") is not None and none_model["behavior_rate"] > summary_slices["O0_none"]["nn"]["behavior_rate"] + 0.10),
        "behavior_xor_O0_ge_0.30": bool(xor_model.get("behavior_rate") is not None and xor_model["behavior_rate"] >= 0.30),
    }
    results = {"status": "RUN", "load1_at_launch": round(ld, 2), "steps": a.steps_l4,
               "train": meta, "tf_token_acc_train": tf_acc,
               "signature": "int f(int x) { ... } (single function, no #include/main)",
               "checker": {"flags": "gcc -O0 -std=c11 -fno-builtin", "compile_timeout_s": 10, "run_timeout_s": 5, "blacklist": L4_BLACKLIST.pattern, "n_inputs": L4_N_INPUTS, "input_range": list(L4_INPUT_RANGE)},
               "out_cap_tokens": L4_MAX_OUT_TOKENS, "n_train": len(train_ex),
               "slices": summary_slices, "primary_O0": primary, "gates": gates,
               "failure_examples": failures, "wall_sec": round(time.time() - t0, 1)}
    (out / "results_l4.json").write_text(json.dumps(results, indent=1))
    print("L4 RESULTS", json.dumps({"primary_O0": primary, "slices": summary_slices, "gates": gates, "tf_acc": tf_acc}))


# ---------------- L5: scale-data decisive test --------------------------------
# Same generator/checker/spec as L4 (int f(int x), cap 96, gcc -O0 -std=c11
# -fno-builtin, 32 held-out inputs in [-50,50]). Data x10: a fresh pool of
# 15000 L1 binaries at seed offset 500000 (gen_params idx = 500000+i, seeds
# disjoint from every v1 level), from which the L4 train cells are selected
# at 10x size: xor/O0 650, xor/O2 640, none/O0 600, none/O2 580 = 2470
# (1250 at -O0). Test slices are the unchanged L4 held-out v1 test rows.
# Training: same backbone/config and batch 32 as L4, steps cap from
# --steps-l5 (default 1500) AND a 1500 s wall cap in train_arm (steps_done
# is reported honestly when the wall cap cuts training short).
# Conditional repair (only when primary-O0 compile >= 0.90 AND O0-none
# behaviour <= NN-copy behaviour): one fine-tune of at most 300 steps /
# 600 s from the L5 checkpoint. Repair examples are 256 sampled train rows
# whose prompt gains a diagnostic suffix computed from the first-pass
# candidate's checker verdict: '#' + status code (0 ok, 1 compile-fail,
# 2 behaviour-mismatch, 3 crash/timeout) + first-mismatch (x, golden,
# candidate) values, all in the existing L5 vocabulary. At test time the
# same diagnostic is computed for the first-pass candidate on that binary
# (checker feedback only, no gold constants) and appended to its prompt.

L5_OFFSET = 500000
L5_POOL_N = 15000
L5_TRAIN_CELLS = {("xor", 0): 650, ("xor", 2): 640, ("none", 0): 600, ("none", 2): 580}
L5_TRAIN_WALL_CAP_S = 1500
L5_REPAIR_STEPS = 300
L5_REPAIR_WALL_CAP_S = 600
L5_QUEUE_CMD = ("OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python "
                "tools/decomp_proto.py l5 --steps-l5 1500")


def l5_gen_pool(out: Path) -> tuple[list[dict], dict]:
    pool_path = out / "dataset_l5_pool.jsonl"
    if pool_path.exists():
        rows = [json.loads(x) for x in open(pool_path) if x.strip()]
        return rows, {"reused": True, "wall_sec": 0.0, "n": len(rows)}
    t0 = time.time()
    tasks = [(1, L5_OFFSET + i, "train", str(out)) for i in range(L5_POOL_N)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(gen_one, tasks))
    rows.sort(key=lambda r: r["idx"])
    with open(pool_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    info = {"reused": False, "wall_sec": round(time.time() - t0, 1), "n": len(rows),
            "offset": L5_OFFSET,
            "formula_ok_n": sum(1 for r in rows if r.get("formula_ok")),
            "dial_opt": {str(k): v for k, v in collections.Counter(
                (r["params"]["dial"], r["params"]["opt"]) for r in rows).items()}}
    (out / "dataset_l5_pool_summary.json").write_text(json.dumps(info, indent=1))
    return rows, info


def l5_select_train(pool: list[dict]) -> tuple[list[dict], dict]:
    cells: dict[tuple, list[dict]] = {}
    for r in pool:
        cells.setdefault((r["params"]["dial"], r["params"]["opt"]), []).append(r)
    rng = random.Random(777)
    sel, counts = [], {}
    for (dial, opt), target in sorted(L5_TRAIN_CELLS.items()):
        lst = sorted(cells.get((dial, opt), []), key=lambda r: r["idx"])
        rng.shuffle(lst)
        picked = lst[:target]
        counts[f"{dial}_O{opt}"] = len(picked)
        sel += picked
    sel.sort(key=lambda r: r["idx"])
    return sel, counts


def l5_diag_tokens(entry: dict) -> list[str]:
    if entry.get("behavior_ok"):
        code = 0
    elif entry.get("reason") == "behavior_mismatch":
        code = 2
    elif entry.get("reason") in ("compile", "link", "blacklist", "overflow"):
        code = 1
    else:
        code = 3
    mm = entry.get("mismatch") or {}
    xv = mm.get("x") if mm.get("x") is not None else 0
    gv = mm.get("golden") if mm.get("golden") is not None else 0
    cv = mm.get("cand") if mm.get("cand") is not None else 0
    return (["#"] + encode_num(code) + [","] + encode_num(xv) + [","]
            + encode_num(gv) + [","] + encode_num(cv))


def l5_gates(summary_slices: dict, primary: dict) -> dict:
    none_model = summary_slices.get("O0_none", {}).get("model", {})
    xor_model = summary_slices.get("O0_xor", {}).get("model", {})
    return {
        "compile_ge_0.90_primary_O0": bool(primary["model"]["compile_rate"] is not None and primary["model"]["compile_rate"] >= 0.90),
        "behavior_none_O0_ge_0.50": bool(none_model.get("behavior_rate") is not None and none_model["behavior_rate"] >= 0.50),
        "behavior_none_beats_nn_plus10": bool(none_model.get("behavior_rate") is not None and none_model["behavior_rate"] > summary_slices["O0_none"]["nn"]["behavior_rate"] + 0.10),
        "behavior_xor_O0_ge_0.30": bool(xor_model.get("behavior_rate") is not None and xor_model["behavior_rate"] >= 0.30),
    }


def l5_probe(records: list[dict]) -> dict:
    per, exacts, poss = [], [], []
    for rec in records:
        gold = [int(v) for v in re.findall(r"-?\d+", canonical_c(rec["row"]["params"]))]
        emit = [int(v) for v in re.findall(r"-?\d+", rec["src"])]
        matches = sum(1 for a, b in zip(emit, gold) if a == b)
        exacts.append(emit == gold)
        poss.append(matches / max(1, len(gold), len(emit)))
        per.append({"idx": rec["row"]["idx"], "gold_ints": gold,
                    "emit_ints": emit, "exact": emit == gold})
    n = len(records)
    return {"method": "integer literals regex-extracted from emitted C vs gold canonical C; exact = full sequence equal; pos_acc = per-row matches/max(len(emit),len(gold)) averaged",
            "n": n,
            "exact_sequence_rate": round(sum(exacts) / n, 4) if n else None,
            "mean_position_acc": round(sum(poss) / n, 4) if n else None,
            "examples": per[:3]}


def do_l5(a) -> None:
    out = out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    ld0 = load1()
    rows_v1 = load_rows(out)
    if ld0 >= 40:
        payload = {"status": "NOT RUN", "stage": "launch", "load1_at_launch": round(ld0, 2),
                   "queue_command": L5_QUEUE_CMD, "n_rows_v1": len(rows_v1)}
        (out / "results_l5.json").write_text(json.dumps(payload, indent=1))
        print(f"L5 NOT RUN load1={ld0:.2f} >= 40; queue: {L5_QUEUE_CMD}")
        return
    pool, gen_info = l5_gen_pool(out)
    ld1 = load1()
    sel, cell_counts = l5_select_train(pool)
    if ld1 >= 40:
        payload = {"status": "NOT RUN", "stage": "train_launch", "load1_at_launch": round(ld0, 2),
                   "load1_at_train_launch": round(ld1, 2), "queue_command": L5_QUEUE_CMD,
                   "pool": gen_info, "selected_train_n": len(sel)}
        (out / "results_l5.json").write_text(json.dumps(payload, indent=1))
        print(f"L5 NOT RUN load1_at_train_launch={ld1:.2f} >= 40; queue: {L5_QUEUE_CMD}")
        return
    t0 = time.time()
    rows_all = sel + [r for r in rows_v1 if r["level"] == 1 and r["split"] == "test"]
    train_ex, test_ex = l4_examples(rows_all)
    stoi, itos = build_vocab(train_ex)
    (out / "vocab_l5.json").write_text(json.dumps({"itos": itos}, indent=0))
    encoded = [encode_example(e, stoi) for e in train_ex]
    print(f"L5 VOCAB {len(itos)} train_examples {len(encoded)} load1_launch {ld0:.2f} load1_train {ld1:.2f}", flush=True)
    meta = train_arm("L5", encoded, len(itos), a.steps_l5, 32, out / "model_l5.pt",
                     max_seconds=L5_TRAIN_WALL_CAP_S)
    model = load_smalllm(out / "model_l5.pt")
    tf_acc = tf_token_accuracy(model, encoded[:256])
    train_rows = [e["row"] for e in train_ex]
    toksets = {(r["level"], r["idx"]): set(tokenize_disasm(r["lines"])) for r in train_rows}

    def nn_source(trow: dict) -> str:
        ts = set(tokenize_disasm(trow["lines"]))
        best, best_j = None, -1.0
        for cand in train_rows:
            cs = toksets[(cand["level"], cand["idx"])]
            j = len(ts & cs) / max(1, len(ts | cs))
            if j > best_j:
                best, best_j = cand, j
        return canonical_c(best["params"])

    stub = "int f(int x){return 0;}"

    def run_slice(examples, dec_model, prompts):
        dec = greedy_decode(dec_model, stoi, itos, prompts, max_new=L4_MAX_OUT_TOKENS)
        entries = {"model": [], "nn": [], "stub": [], "gold": []}
        records = []
        for e, toks in zip(examples, dec):
            src = detokenize_c(toks)
            overflow = len(toks) >= L4_MAX_OUT_TOKENS
            srcs = {"model": src, "nn": nn_source(e["row"]), "stub": stub, "gold": canonical_c(e["row"]["params"])}
            scored = score_candidates(e["row"], srcs, out)
            if overflow:
                scored["model"]["compile_ok"] = False
                scored["model"]["behavior_ok"] = False
                scored["model"]["reason"] = "overflow"
            scored["model"]["overflow"] = overflow
            for nm in entries:
                entries[nm].append(scored[nm])
            records.append({"row": e["row"], "src": src, "entry": scored["model"]})
        return entries, records

    def aggregate(slices_in):
        summary, primary_entries = {}, {nm: [] for nm in ("model", "nn", "stub", "gold")}
        for slice_name, data in slices_in.items():
            summary[slice_name] = {nm: _l4_rates(data["entries"][nm]) for nm in ("model", "nn", "stub", "gold")}
            if slice_name.startswith("O0"):
                for nm in primary_entries:
                    primary_entries[nm] += data["entries"][nm]
        return summary, {nm: _l4_rates(v) for nm, v in primary_entries.items()}

    slices, records_by = {}, {}
    for slice_name, examples in test_ex.items():
        if not examples:
            continue
        entries, records = run_slice(examples, model, [e["prompt"] for e in examples])
        slices[slice_name] = {"entries": entries}
        records_by[slice_name] = records
    summary_slices, primary = aggregate(slices)
    gates = l5_gates(summary_slices, primary)
    probe = l5_probe(records_by.get("O0_none", []))
    none_model = summary_slices.get("O0_none", {}).get("model", {})
    none_nn = summary_slices.get("O0_none", {}).get("nn", {})
    cond = (primary["model"]["compile_rate"] is not None and primary["model"]["compile_rate"] >= 0.90
            and none_model.get("behavior_rate") is not None
            and none_nn.get("behavior_rate") is not None
            and none_model["behavior_rate"] <= none_nn["behavior_rate"])
    repair: dict = {"done": False}
    if cond:
        sample_idx = sorted(random.Random(99).sample(range(len(train_ex)), 256))
        sample_ex = [train_ex[i] for i in sample_idx]
        dec_s = greedy_decode(model, stoi, itos, [e["prompt"] for e in sample_ex], max_new=L4_MAX_OUT_TOKENS)
        rep_ex = []
        for e, toks in zip(sample_ex, dec_s):
            src = detokenize_c(toks)
            entry = score_candidates(e["row"], {"model": src}, out)["model"]
            if len(toks) >= L4_MAX_OUT_TOKENS:
                entry = dict(entry, compile_ok=False, behavior_ok=False, reason="overflow", overflow=True)
            rep_ex.append({"row": e["row"], "prompt": e["prompt"] + l5_diag_tokens(entry), "ans": e["ans"]})
        enc_r = [encode_example(e, stoi) for e in rep_ex]
        meta_r = train_arm("L5repair", enc_r, len(itos), L5_REPAIR_STEPS, 32,
                           out / "model_l5_repair.pt", init_path=out / "model_l5.pt",
                           max_seconds=L5_REPAIR_WALL_CAP_S)
        model_r = load_smalllm(out / "model_l5_repair.pt")
        tf_r = tf_token_accuracy(model_r, enc_r[:128])
        slices_r = {}
        for slice_name, examples in test_ex.items():
            if not examples:
                continue
            recs = records_by[slice_name]
            prompts_r = [e["prompt"] + l5_diag_tokens(rec["entry"]) for e, rec in zip(examples, recs)]
            entries_r, _recs_r = run_slice(examples, model_r, prompts_r)
            slices_r[slice_name] = {"entries": entries_r}
        summary_r, primary_r = aggregate(slices_r)
        repair = {"done": True, "condition": "compile_primary>=0.90 and behavior_none<=NN_none",
                  "meta": meta_r, "tf_token_acc_subsample": tf_r,
                  "slices": summary_r, "primary_O0": primary_r,
                  "gates": l5_gates(summary_r, primary_r)}
    else:
        repair = {"done": False, "reason": (f"condition not met: compile_primary={primary['model']['compile_rate']} "
                  f"behavior_none={none_model.get('behavior_rate')} nn_none={none_nn.get('behavior_rate')}")}
    results = {"status": "RUN", "load1_at_launch": round(ld0, 2),
               "load1_at_train_launch": round(ld1, 2),
               "gen": {**gen_info, "pool_n": len(pool), "selected_train_n": len(sel), "cell_counts": cell_counts},
               "steps_requested": a.steps_l5, "train_wall_cap_s": L5_TRAIN_WALL_CAP_S,
               "train": meta, "tf_token_acc_train": tf_acc,
               "tf_method": "teacher-forced on first 256 train examples (sorted by idx)",
               "signature": "int f(int x) { ... } (single function, no #include/main)",
               "checker": {"flags": "gcc -O0 -std=c11 -fno-builtin", "compile_timeout_s": 10, "run_timeout_s": 5, "blacklist": L4_BLACKLIST.pattern, "n_inputs": L4_N_INPUTS, "input_range": list(L4_INPUT_RANGE)},
               "out_cap_tokens": L4_MAX_OUT_TOKENS, "n_train": len(train_ex),
               "test_slice_counts": {k: len(v) for k, v in test_ex.items()},
               "slices": summary_slices, "primary_O0": primary, "gates": gates,
               "constant_copy_probe": probe, "repair": repair,
               "wall_sec": round(time.time() - t0, 1)}
    (out / "results_l5.json").write_text(json.dumps(results, indent=1))
    print("L5 RESULTS", json.dumps({"primary_O0": primary, "O0_none": summary_slices.get("O0_none"),
          "O0_xor": summary_slices.get("O0_xor"), "gates": gates,
          "probe_exact": probe["exact_sequence_rate"], "probe_pos": probe["mean_position_acc"],
          "tf_acc": tf_acc, "repair_done": repair["done"], "train": meta}))


# ---------------- L6: pointer/copy decoding -----------------------------------
# PRIMARY mechanism (the only arm): an attention-based pointer head over
# prompt immediate positions, composed with the L5 LM decoder.
#  * PointerLM(SmallLM) adds ptr_q/ptr_k projections on the normed hidden
#    states. At a position t predicting a literal token, scores are
#    ptr_q(h_t) . ptr_k(h_j) / sqrt(d) over prompt positions j whose token
#    is a single-token immediate n{v} (|v|<=999); softmax over those
#    positions only.
#  * Training loss = LM CE (all answer tokens, as L5) + 1.0 * pointer CE
#    at gold literal positions that have an alignment (below).
#  * Alignment construction (from generator records): gold literals are
#    the integer literals of canonical_c(params) in C order (tokenize_c
#    emits n{v}); prompt immediates are the n{v} tokens of the tokenized
#    disassembly in order. Each gold literal is greedily matched to the
#    earliest unmatched prompt immediate with equal value; unmatched gold
#    literals (xor-folded values, -O2 lea-transformed constants) get no
#    pointer loss and are counted in the alignment coverage. Pointer
#    targets therefore exist only where the true value literally appears
#    in the prompt (overwhelmingly dial=none); xor rows contribute LM
#    loss only, and at inference the pointer may point at folded values
#    there -- a stated limitation, reported per dial.
#  * Inference (greedy, right-padded as L5): the LM head proposes the next
#    token; if (and only if) it is a literal token n{v}, the emitted token
#    is replaced by the prompt token at the pointer argmax position.
#    Template/syntax tokens always come from the LM head. No fallback arm.
# Eval/checker/gates are L4/L5 verbatim except gates: compile>=0.90
# primary-O0, behaviour > NN+0.10 on O0-none, behaviour > NN on O0-xor.

L6_TRAIN_WALL_CAP_S = 1500
L6_QUEUE_CMD = ("OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python "
                "tools/decomp_proto.py l6 --steps-l6 1500")
L6_LITERAL_RE = re.compile(r"n-?\d+")


class PointerLM(SmallLM):
    def __init__(self, vocab_size: int, d: int = 96, **kw):
        super().__init__(vocab_size, d=d, **kw)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.d_model = d

    def logits_and_hidden(self, x, padmask, pos_ids=None):
        seq = x.size(1)
        if pos_ids is None:
            pos_ids = torch.arange(seq, device=x.device).unsqueeze(0).expand_as(x)
        h = self.emb(x) + self.pos(pos_ids.clamp(max=self.maxlen - 1))
        mask = torch.triu(torch.full((seq, seq), float("-inf"), device=x.device), diagonal=1)
        h = self.enc(h, mask=mask, src_key_padding_mask=padmask)
        h = self.norm(h)
        return self.head(h), h


def load_pointerlm(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    m = PointerLM(cfg["vocab_size"], d=cfg.get("d", 96))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def l6_align(prompt_tokens: list[str], ans_tokens: list[str]):
    """Return (imm_seq_positions, {ans_seq_pos: imm_index}, aligned, total)."""
    imm_pos, imm_val = [], []
    for pi, tok in enumerate(prompt_tokens):
        if L6_LITERAL_RE.fullmatch(tok):
            imm_pos.append(pi + 1)  # +1 for BOS in the encoded sequence
            imm_val.append(int(tok[1:]))
    ans_start = 1 + len(prompt_tokens) + 1  # BOS + prompt + O
    targets: dict[int, int] = {}
    used = [False] * len(imm_val)
    aligned = total = 0
    for ai, tok in enumerate(ans_tokens):
        if not L6_LITERAL_RE.fullmatch(tok):
            continue
        total += 1
        v = int(tok[1:])
        for ii, iv in enumerate(imm_val):
            if not used[ii] and iv == v:
                used[ii] = True
                targets[ans_start + ai] = ii
                aligned += 1
                break
    return imm_pos, targets, aligned, total


def l6_encode(e: dict, stoi: dict) -> dict:
    ids, labels = encode_example(e, stoi)
    imm_pos, targets, aligned, total = l6_align(e["prompt"], e["ans"])
    return {"ids": ids, "labels": labels, "imm_pos": imm_pos,
            "targets": targets, "aligned": aligned, "total": total}


def train_l6(encoded: list[dict], vocab_size: int, steps: int, batch: int,
             out_path: Path, max_seconds: float) -> dict:
    torch.manual_seed(0)
    model = PointerLM(vocab_size, d=96)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    def lr_at(step: int) -> float:
        if step < 50:
            return (step + 1) / 50
        t = (step - 50) / max(1, steps - 50)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = random.Random(2468)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]["ids"]))
    groups = [order[i:i + batch] for i in range(0, len(order), batch)]
    t0, last_loss, steps_done = time.time(), float("nan"), 0
    model.train()
    for step in range(steps):
        if step > 0 and time.time() - t0 > max_seconds:
            print(f"TRAIN L6 wall cap {max_seconds}s hit at step {step}", flush=True)
            break
        steps_done = step + 1
        idxs = groups[rng.randrange(len(groups))]
        batch_ex = [encoded[i] for i in idxs]
        mx = max(len(e["ids"]) for e in batch_ex)
        x = torch.zeros(len(batch_ex), mx, dtype=torch.long)
        y = torch.full((len(batch_ex), mx), -100, dtype=torch.long)
        pad = torch.ones(len(batch_ex), mx, dtype=torch.bool)
        for i, e in enumerate(batch_ex):
            x[i, :len(e["ids"])] = torch.tensor(e["ids"])
            y[i, :len(e["labels"])] = torch.tensor(e["labels"])
            pad[i, :len(e["ids"])] = False
        logits, h = model.logits_and_hidden(x, pad)
        lm_loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab_size), y[:, 1:].reshape(-1))
        ptr_losses = []
        for b, e in enumerate(batch_ex):
            if not e["targets"] or not e["imm_pos"]:
                continue
            keys = model.ptr_k(h[b, e["imm_pos"]])
            for ppos, tgt in e["targets"].items():
                q = model.ptr_q(h[b, ppos - 1])
                scores = (keys @ q) / math.sqrt(model.d_model)
                ptr_losses.append(F.cross_entropy(scores.unsqueeze(0), torch.tensor([tgt])))
        ptr_loss = torch.stack(ptr_losses).mean() if ptr_losses else h.new_zeros(())
        loss = lm_loss + ptr_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.detach())
        if (step + 1) % 100 == 0 or step == 0:
            print(f"TRAIN L6 step {step + 1}/{steps} loss {last_loss:.4f} "
                  f"elapsed {time.time() - t0:.1f}s load1 {load1():.1f}", flush=True)
    meta = {"arm": "L6", "steps": steps_done, "steps_requested": steps,
            "wall_cap_s": max_seconds, "sec": round(time.time() - t0, 1),
            "final_loss": round(last_loss, 4), "n_examples": len(encoded)}
    torch.save({"state": model.state_dict(),
                "config": {"vocab_size": vocab_size, "pointer": True, "d": 96}}, out_path)
    return meta


def l6_greedy_decode(model, stoi: dict, itos: list, prompts: list[list[str]],
                     max_new: int = L4_MAX_OUT_TOKENS, batch: int = 16,
                     constrain: bool = False):
    model.eval()
    unk, eos = stoi["<unk>"], stoi["<eos>"]
    literal_ids = {stoi[t] for t in stoi if L6_LITERAL_RE.fullmatch(t)}
    out: list[list[str]] = [[] for _ in prompts]
    n_literal_steps = n_substituted = n_violations = n_fallbacks = 0
    with torch.no_grad():
        for base in range(0, len(prompts), batch):
            chunk = prompts[base:base + batch]
            seqs = [[stoi["<bos>"]] + [stoi.get(t, unk) for t in pr] + [stoi["O"]] for pr in chunk]
            imm_lists = [[pi + 1 for pi, t in enumerate(pr) if L6_LITERAL_RE.fullmatch(t)]
                         for pr in chunk]
            consumed = [set() for _ in chunk]  # L7 multiset constraint: per-occurrence consumption
            lens = [len(s) for s in seqs]
            gen: list[list[int]] = [[] for _ in chunk]
            done = [False] * len(chunk)
            for _step in range(max_new):
                if all(done):
                    break
                mx = max(lens)
                x = torch.zeros(len(chunk), mx, dtype=torch.long)
                pad = torch.ones(len(chunk), mx, dtype=torch.bool)
                for i, s in enumerate(seqs):
                    x[i, :len(s)] = torch.tensor(s)
                    pad[i, :len(s)] = False
                logits, h = model.logits_and_hidden(x, pad)
                for i in range(len(chunk)):
                    if done[i]:
                        continue
                    last = lens[i] - 1
                    nxt = int(logits[i, last].argmax())
                    if nxt in literal_ids:
                        n_literal_steps += 1
                        if imm_lists[i]:
                            q = model.ptr_q(h[i, last])
                            keys = model.ptr_k(h[i, imm_lists[i]])
                            scores = (keys @ q) / math.sqrt(model.d_model)
                            order = scores.argsort(descending=True).tolist()
                            if constrain:
                                # Unconstrained (L6) pick = pointer argmax over all
                                # immediate occurrences; a violation is that pick
                                # naming an already-consumed occurrence. The
                                # constrained emission is the best unconsumed one.
                                if imm_lists[i][order[0]] in consumed[i]:
                                    n_violations += 1
                                pick = next((oi for oi in order
                                             if imm_lists[i][oi] not in consumed[i]), None)
                                if pick is None:
                                    n_fallbacks += 1
                                else:
                                    j = imm_lists[i][pick]
                                    consumed[i].add(j)
                                    nxt = int(seqs[i][j])
                                    n_substituted += 1
                            else:
                                j = imm_lists[i][order[0]]
                                nxt = int(seqs[i][j])
                                n_substituted += 1
                    gen[i].append(nxt)
                    seqs[i].append(nxt)
                    lens[i] += 1
                    if nxt == eos:
                        done[i] = True
            for i, g in enumerate(gen):
                toks = []
                for t in g:
                    if t == eos:
                        break
                    toks.append(itos[t])
                out[base + i] = toks
    stats = {"literal_steps": n_literal_steps, "pointer_substitutions": n_substituted,
             "constraint_violations": n_violations, "constraint_fallbacks": n_fallbacks}
    return out, stats


def do_l6(a) -> None:
    out = out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    ld0 = load1()
    rows_v1 = load_rows(out)
    if ld0 >= 40:
        payload = {"status": "NOT RUN", "stage": "launch", "load1_at_launch": round(ld0, 2),
                   "queue_command": L6_QUEUE_CMD, "n_rows_v1": len(rows_v1)}
        (out / "results_l6.json").write_text(json.dumps(payload, indent=1))
        print(f"L6 NOT RUN load1={ld0:.2f} >= 40; queue: {L6_QUEUE_CMD}")
        return
    pool, gen_info = l5_gen_pool(out)
    ld1 = load1()
    sel, cell_counts = l5_select_train(pool)
    if ld1 >= 40:
        payload = {"status": "NOT RUN", "stage": "train_launch", "load1_at_launch": round(ld0, 2),
                   "load1_at_train_launch": round(ld1, 2), "queue_command": L6_QUEUE_CMD,
                   "pool": gen_info, "selected_train_n": len(sel)}
        (out / "results_l6.json").write_text(json.dumps(payload, indent=1))
        print(f"L6 NOT RUN load1_at_train_launch={ld1:.2f} >= 40; queue: {L6_QUEUE_CMD}")
        return
    t0 = time.time()
    rows_all = sel + [r for r in rows_v1 if r["level"] == 1 and r["split"] == "test"]
    train_ex, test_ex = l4_examples(rows_all)
    stoi, itos = build_vocab(train_ex)
    (out / "vocab_l6.json").write_text(json.dumps({"itos": itos}, indent=0))
    encoded = [l6_encode(e, stoi) for e in train_ex]
    aligned_total = sum(e["aligned"] for e in encoded)
    literal_total = sum(e["total"] for e in encoded)
    align_cov = round(aligned_total / max(1, literal_total), 4)
    print(f"L6 VOCAB {len(itos)} train_examples {len(encoded)} align_cov {align_cov} "
          f"load1_launch {ld0:.2f} load1_train {ld1:.2f}", flush=True)
    meta = train_l6(encoded, len(itos), a.steps_l6, 32, out / "model_l6.pt", L6_TRAIN_WALL_CAP_S)
    model = load_pointerlm(out / "model_l6.pt")
    tf_pairs = [(e["ids"], e["labels"]) for e in encoded[:256]]
    tf_acc = tf_token_accuracy(model, tf_pairs)
    train_rows = [e["row"] for e in train_ex]
    toksets = {(r["level"], r["idx"]): set(tokenize_disasm(r["lines"])) for r in train_rows}

    def nn_source(trow: dict) -> str:
        ts = set(tokenize_disasm(trow["lines"]))
        best, best_j = None, -1.0
        for cand in train_rows:
            cs = toksets[(cand["level"], cand["idx"])]
            j = len(ts & cs) / max(1, len(ts | cs))
            if j > best_j:
                best, best_j = cand, j
        return canonical_c(best["params"])

    stub = "int f(int x){return 0;}"
    slices: dict[str, dict] = {}
    records_by: dict[str, list[dict]] = {}
    decode_stats = {"literal_steps": 0, "pointer_substitutions": 0}
    for slice_name, examples in test_ex.items():
        if not examples:
            continue
        dec, stats = l6_greedy_decode(model, stoi, itos, [e["prompt"] for e in examples])
        decode_stats["literal_steps"] += stats["literal_steps"]
        decode_stats["pointer_substitutions"] += stats["pointer_substitutions"]
        entries = {"model": [], "nn": [], "stub": [], "gold": []}
        records = []
        for e, toks in zip(examples, dec):
            src = detokenize_c(toks)
            overflow = len(toks) >= L4_MAX_OUT_TOKENS
            srcs = {"model": src, "nn": nn_source(e["row"]), "stub": stub, "gold": canonical_c(e["row"]["params"])}
            scored = score_candidates(e["row"], srcs, out)
            if overflow:
                scored["model"]["compile_ok"] = False
                scored["model"]["behavior_ok"] = False
                scored["model"]["reason"] = "overflow"
            scored["model"]["overflow"] = overflow
            for nm in entries:
                entries[nm].append(scored[nm])
            records.append({"row": e["row"], "src": src, "entry": scored["model"]})
        slices[slice_name] = {"entries": entries}
        records_by[slice_name] = records
    summary_slices: dict[str, dict] = {}
    primary_entries = {nm: [] for nm in ("model", "nn", "stub", "gold")}
    for slice_name, data in slices.items():
        summary_slices[slice_name] = {nm: _l4_rates(data["entries"][nm]) for nm in ("model", "nn", "stub", "gold")}
        if slice_name.startswith("O0"):
            for nm in primary_entries:
                primary_entries[nm] += data["entries"][nm]
    primary = {nm: _l4_rates(v) for nm, v in primary_entries.items()}
    none_model = summary_slices.get("O0_none", {}).get("model", {})
    none_nn = summary_slices.get("O0_none", {}).get("nn", {})
    xor_model = summary_slices.get("O0_xor", {}).get("model", {})
    xor_nn = summary_slices.get("O0_xor", {}).get("nn", {})
    gates = {
        "compile_ge_0.90_primary_O0": bool(primary["model"]["compile_rate"] is not None and primary["model"]["compile_rate"] >= 0.90),
        "behavior_none_beats_nn_plus10": bool(none_model.get("behavior_rate") is not None and none_nn.get("behavior_rate") is not None and none_model["behavior_rate"] > none_nn["behavior_rate"] + 0.10),
        "behavior_xor_beats_nn": bool(xor_model.get("behavior_rate") is not None and xor_nn.get("behavior_rate") is not None and xor_model["behavior_rate"] > xor_nn["behavior_rate"]),
    }
    probe = l5_probe(records_by.get("O0_none", []))
    results = {"status": "RUN", "load1_at_launch": round(ld0, 2),
               "load1_at_train_launch": round(ld1, 2),
               "gen": {**gen_info, "pool_n": len(pool), "selected_train_n": len(sel), "cell_counts": cell_counts},
               "mechanism": "pointer head (ptr_q/ptr_k over normed hidden states of prompt immediate positions n{v}); LM CE + 1.0 pointer CE at aligned gold literals; inference replaces LM literal proposals with pointer argmax prompt token",
               "alignment": {"method": "greedy earliest unmatched prompt n{v} with value equal to each gold literal in canonical_c order (generator params)",
                             "aligned": aligned_total, "total_gold_literals": literal_total, "coverage": align_cov},
               "steps_requested": a.steps_l6, "train_wall_cap_s": L6_TRAIN_WALL_CAP_S,
               "train": meta, "tf_token_acc_train": tf_acc,
               "tf_method": "teacher-forced LM tokens on first 256 train examples (sorted by idx)",
               "decode_stats": decode_stats,
               "signature": "int f(int x) { ... } (single function, no #include/main)",
               "checker": {"flags": "gcc -O0 -std=c11 -fno-builtin", "compile_timeout_s": 10, "run_timeout_s": 5, "blacklist": L4_BLACKLIST.pattern, "n_inputs": L4_N_INPUTS, "input_range": list(L4_INPUT_RANGE)},
               "out_cap_tokens": L4_MAX_OUT_TOKENS, "n_train": len(train_ex),
               "test_slice_counts": {k: len(v) for k, v in test_ex.items()},
               "slices": summary_slices, "primary_O0": primary, "gates": gates,
               "constant_copy_probe": probe, "wall_sec": round(time.time() - t0, 1)}
    (out / "results_l6.json").write_text(json.dumps(results, indent=1))
    print("L6 RESULTS", json.dumps({"primary_O0": primary, "O0_none": summary_slices.get("O0_none"),
          "O0_xor": summary_slices.get("O0_xor"), "gates": gates,
          "probe_exact": probe["exact_sequence_rate"], "probe_pos": probe["mean_position_acc"],
          "tf_acc": tf_acc, "align_cov": align_cov, "decode_stats": decode_stats, "train": meta}))


# ---------------- L7: pointer arm + constrained decoding + longer train ----
# Identical data/splits/arm/checker to L6, with two stated changes:
#  (1) Constrained decoding at eval: pointer picks are restricted to
#      unconsumed prompt-immediate occurrences. The multiset is built from
#      the generator-record prompt itself: every n{v} token occurrence in
#      the tokenized disassembly is one consumable unit; decoding consumes
#      an occurrence when the pointer emits its token, so each immediate
#      value can be emitted at most its prompt occurrence count times
#      (per-occurrence multiset constraint, enforced position-wise).
#      A constraint violation is counted when the unconstrained (L6)
#      pointer argmax would re-emit an already-consumed occurrence;
#      fallbacks (no unconsumed occurrence left, LM token kept) are
#      counted separately. Violation rate = violations / literal steps.
#  (2) Training: 4500 steps requested (3x L6) under an 1800 s wall cap;
#      steps actually completed are reported exactly (train_l6 meta).
# Gates identical to L6: compile>=0.90 primary-O0, behaviour >NN+0.10 on
# O0-none, behaviour >NN on O0-xor, plus the constant-copy probe.

L7_TRAIN_WALL_CAP_S = 1800
L7_QUEUE_CMD = ("OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python "
                "tools/decomp_proto.py l7 --steps-l7 4500")


def do_l7(a) -> None:
    out = out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    ld0 = load1()
    rows_v1 = load_rows(out)
    if ld0 >= 40:
        payload = {"status": "NOT RUN", "stage": "launch", "load1_at_launch": round(ld0, 2),
                   "queue_command": L7_QUEUE_CMD, "n_rows_v1": len(rows_v1)}
        (out / "results_l7.json").write_text(json.dumps(payload, indent=1))
        print(f"L7 NOT RUN load1={ld0:.2f} >= 40; queue: {L7_QUEUE_CMD}")
        return
    pool, gen_info = l5_gen_pool(out)
    ld1 = load1()
    sel, cell_counts = l5_select_train(pool)
    if ld1 >= 40:
        payload = {"status": "NOT RUN", "stage": "train_launch", "load1_at_launch": round(ld0, 2),
                   "load1_at_train_launch": round(ld1, 2), "queue_command": L7_QUEUE_CMD,
                   "pool": gen_info, "selected_train_n": len(sel)}
        (out / "results_l7.json").write_text(json.dumps(payload, indent=1))
        print(f"L7 NOT RUN load1_at_train_launch={ld1:.2f} >= 40; queue: {L7_QUEUE_CMD}")
        return
    t0 = time.time()
    rows_all = sel + [r for r in rows_v1 if r["level"] == 1 and r["split"] == "test"]
    train_ex, test_ex = l4_examples(rows_all)
    stoi, itos = build_vocab(train_ex)
    (out / "vocab_l7.json").write_text(json.dumps({"itos": itos}, indent=0))
    encoded = [l6_encode(e, stoi) for e in train_ex]
    aligned_total = sum(e["aligned"] for e in encoded)
    literal_total = sum(e["total"] for e in encoded)
    align_cov = round(aligned_total / max(1, literal_total), 4)
    print(f"L7 VOCAB {len(itos)} train_examples {len(encoded)} align_cov {align_cov} "
          f"load1_launch {ld0:.2f} load1_train {ld1:.2f}", flush=True)
    meta = train_l6(encoded, len(itos), a.steps_l7, 32, out / "model_l7.pt", L7_TRAIN_WALL_CAP_S)
    meta = dict(meta, arm="L7")
    model = load_pointerlm(out / "model_l7.pt")
    tf_pairs = [(e["ids"], e["labels"]) for e in encoded[:256]]
    tf_acc = tf_token_accuracy(model, tf_pairs)
    train_rows = [e["row"] for e in train_ex]
    toksets = {(r["level"], r["idx"]): set(tokenize_disasm(r["lines"])) for r in train_rows}

    def nn_source(trow: dict) -> str:
        ts = set(tokenize_disasm(trow["lines"]))
        best, best_j = None, -1.0
        for cand in train_rows:
            cs = toksets[(cand["level"], cand["idx"])]
            j = len(ts & cs) / max(1, len(ts | cs))
            if j > best_j:
                best, best_j = cand, j
        return canonical_c(best["params"])

    stub = "int f(int x){return 0;}"
    slices: dict[str, dict] = {}
    records_by: dict[str, list[dict]] = {}
    decode_stats = {"literal_steps": 0, "pointer_substitutions": 0,
                    "constraint_violations": 0, "constraint_fallbacks": 0}
    for slice_name, examples in test_ex.items():
        if not examples:
            continue
        dec, stats = l6_greedy_decode(model, stoi, itos, [e["prompt"] for e in examples],
                                      constrain=True)
        for k in decode_stats:
            decode_stats[k] += stats[k]
        entries = {"model": [], "nn": [], "stub": [], "gold": []}
        records = []
        for e, toks in zip(examples, dec):
            src = detokenize_c(toks)
            overflow = len(toks) >= L4_MAX_OUT_TOKENS
            srcs = {"model": src, "nn": nn_source(e["row"]), "stub": stub, "gold": canonical_c(e["row"]["params"])}
            scored = score_candidates(e["row"], srcs, out)
            if overflow:
                scored["model"]["compile_ok"] = False
                scored["model"]["behavior_ok"] = False
                scored["model"]["reason"] = "overflow"
            scored["model"]["overflow"] = overflow
            for nm in entries:
                entries[nm].append(scored[nm])
            records.append({"row": e["row"], "src": src, "entry": scored["model"]})
        slices[slice_name] = {"entries": entries}
        records_by[slice_name] = records
    summary_slices: dict[str, dict] = {}
    primary_entries = {nm: [] for nm in ("model", "nn", "stub", "gold")}
    for slice_name, data in slices.items():
        summary_slices[slice_name] = {nm: _l4_rates(data["entries"][nm]) for nm in ("model", "nn", "stub", "gold")}
        if slice_name.startswith("O0"):
            for nm in primary_entries:
                primary_entries[nm] += data["entries"][nm]
    primary = {nm: _l4_rates(v) for nm, v in primary_entries.items()}
    none_model = summary_slices.get("O0_none", {}).get("model", {})
    none_nn = summary_slices.get("O0_none", {}).get("nn", {})
    xor_model = summary_slices.get("O0_xor", {}).get("model", {})
    xor_nn = summary_slices.get("O0_xor", {}).get("nn", {})
    gates = {
        "compile_ge_0.90_primary_O0": bool(primary["model"]["compile_rate"] is not None and primary["model"]["compile_rate"] >= 0.90),
        "behavior_none_beats_nn_plus10": bool(none_model.get("behavior_rate") is not None and none_nn.get("behavior_rate") is not None and none_model["behavior_rate"] > none_nn["behavior_rate"] + 0.10),
        "behavior_xor_beats_nn": bool(xor_model.get("behavior_rate") is not None and xor_nn.get("behavior_rate") is not None and xor_model["behavior_rate"] > xor_nn["behavior_rate"]),
    }
    probe = l5_probe(records_by.get("O0_none", []))
    violation_rate = round(decode_stats["constraint_violations"] / max(1, decode_stats["literal_steps"]), 4)
    results = {"status": "RUN", "load1_at_launch": round(ld0, 2),
               "load1_at_train_launch": round(ld1, 2),
               "gen": {**gen_info, "pool_n": len(pool), "selected_train_n": len(sel), "cell_counts": cell_counts},
               "mechanism": "L6 pointer head + constrained decoding: pointer argmax restricted to unconsumed prompt-immediate occurrences (per-occurrence multiset from tokenized disassembly); LM CE + pointer CE training as L6",
               "constraint": {"construction": "each n{v} prompt-token occurrence consumable once per generated binary; pointer picks best unconsumed occurrence; violation = unconstrained pointer argmax names an already-consumed occurrence",
                              "violations": decode_stats["constraint_violations"],
                              "fallbacks": decode_stats["constraint_fallbacks"],
                              "literal_steps": decode_stats["literal_steps"],
                              "violation_rate": violation_rate},
               "alignment": {"aligned": aligned_total, "total_gold_literals": literal_total, "coverage": align_cov},
               "steps_requested": a.steps_l7, "train_wall_cap_s": L7_TRAIN_WALL_CAP_S,
               "train": meta, "tf_token_acc_train": tf_acc,
               "decode_stats": decode_stats,
               "signature": "int f(int x) { ... } (single function, no #include/main)",
               "checker": {"flags": "gcc -O0 -std=c11 -fno-builtin", "compile_timeout_s": 10, "run_timeout_s": 5, "blacklist": L4_BLACKLIST.pattern, "n_inputs": L4_N_INPUTS, "input_range": list(L4_INPUT_RANGE)},
               "out_cap_tokens": L4_MAX_OUT_TOKENS, "n_train": len(train_ex),
               "test_slice_counts": {k: len(v) for k, v in test_ex.items()},
               "slices": summary_slices, "primary_O0": primary, "gates": gates,
               "constant_copy_probe": probe, "wall_sec": round(time.time() - t0, 1)}
    (out / "results_l7.json").write_text(json.dumps(results, indent=1))
    print("L7 RESULTS", json.dumps({"primary_O0": primary, "O0_none": summary_slices.get("O0_none"),
          "O0_xor": summary_slices.get("O0_xor"), "gates": gates,
          "probe_exact": probe["exact_sequence_rate"], "probe_pos": probe["mean_position_acc"],
          "tf_acc": tf_acc, "violation_rate": violation_rate, "train": meta}))


# ---------------- L8: eval-only beam search over literal assignments -------
# Beam width 8 over literal-slot immediate assignments, using the L7
# pointer model unchanged (no training). Decoding is synchronous per
# binary: template (non-literal) steps are deterministic LM argmax and
# shared by all beams; at a literal step (LM argmax in the literal-token
# set) each beam expands over the top-8 pointer-ranked unconsumed prompt
# immediate occurrences (L7 per-occurrence multiset constraint), scored
# by pointer log-probability; template steps add LM log-probability.
# Beams are pruned to width 8 by cumulative score; finished (EOS) beams
# are collected first, then unfinished beams at the 96-token cap
# (overflow candidates). Distinct generated token sequences are scored
# with the existing checker (gcc compile + behaviour vs the original
# binary on the same 32 held-out inputs). oracle@8 = any candidate in
# the beam set passes. Greedy-L7 comparators are read from results_l7.json.

L8_WALL_CAP_S = 1500


def l8_beam_decode(model, stoi: dict, itos: list, prompt: list[str],
                   width: int = 8, max_new: int = L4_MAX_OUT_TOKENS):
    unk, eos = stoi["<unk>"], stoi["<eos>"]
    literal_ids = {stoi[t] for t in stoi if L6_LITERAL_RE.fullmatch(t)}
    prompt_ids = [stoi["<bos>"]] + [stoi.get(t, unk) for t in prompt] + [stoi["O"]]
    imm_pos = [pi + 1 for pi, t in enumerate(prompt) if L6_LITERAL_RE.fullmatch(t)]
    beams = [{"seq": list(prompt_ids), "gen": [], "consumed": set(), "score": 0.0}]
    finished: list[dict] = []
    model.eval()
    with torch.no_grad():
        for _step in range(max_new):
            if not beams:
                break
            mx = max(len(b["seq"]) for b in beams)
            x = torch.zeros(len(beams), mx, dtype=torch.long)
            pad = torch.ones(len(beams), mx, dtype=torch.bool)
            for i, b in enumerate(beams):
                x[i, :len(b["seq"])] = torch.tensor(b["seq"])
                pad[i, :len(b["seq"])] = False
            logits, h = model.logits_and_hidden(x, pad)
            children: list[dict] = []
            for bi, b in enumerate(beams):
                last = len(b["seq"]) - 1
                lp = F.log_softmax(logits[bi, last].float(), dim=-1)
                nxt_lm = int(logits[bi, last].argmax())
                if nxt_lm in literal_ids and imm_pos:
                    q = model.ptr_q(h[bi, last])
                    keys = model.ptr_k(h[bi, imm_pos])
                    scores = (keys @ q) / math.sqrt(model.d_model)
                    plp = F.log_softmax(scores.float(), dim=-1)
                    order = scores.argsort(descending=True).tolist()
                    unconsumed = [oi for oi in order if imm_pos[oi] not in b["consumed"]]
                    if unconsumed:
                        for oi in unconsumed[:width]:
                            tok = int(b["seq"][imm_pos[oi]])
                            children.append({"seq": b["seq"] + [tok], "gen": b["gen"] + [tok],
                                             "consumed": b["consumed"] | {imm_pos[oi]},
                                             "score": b["score"] + float(plp[oi])})
                        continue
                child = {"seq": b["seq"] + [nxt_lm], "gen": b["gen"] + [nxt_lm],
                         "consumed": set(b["consumed"]),
                         "score": b["score"] + float(lp[nxt_lm])}
                if nxt_lm == eos:
                    child["finished"] = True
                    finished.append(child)
                else:
                    children.append(child)
            beams = sorted(children, key=lambda c: c["score"], reverse=True)[:width]
    pool = sorted(finished, key=lambda c: c["score"], reverse=True) + beams
    seen, cand_tokens, cand_finished = set(), [], []
    for c in pool:
        key = tuple(c["gen"])
        if key in seen:
            continue
        seen.add(key)
        cand_tokens.append([itos[t] for t in c["gen"] if t != eos])
        cand_finished.append(bool(c.get("finished")))
        if len(cand_tokens) >= width:
            break
    return cand_tokens, cand_finished


def do_l8(a) -> None:
    out = out_dir(a)
    # gcc intermediates go to TMPDIR; /tmp may be full (shared tmpfs), so
    # use a scratch dir on the work filesystem for checker compiles.
    _tmpd = out / "tmp_l8"
    _tmpd.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(_tmpd.resolve())
    model_path = out / "model_l7.pt"
    vocab_path = out / "vocab_l7.json"
    ld0 = load1()
    if not model_path.exists() or not vocab_path.exists():
        payload = {"status": "STOP", "reason": "model_l7.pt/vocab_l7.json missing",
                   "load1_at_launch": round(ld0, 2)}
        (out / "results_l8.json").write_text(json.dumps(payload, indent=1))
        print(f"L8 STOP missing L7 checkpoint/vocab load1={ld0:.2f}")
        return
    t0 = time.time()
    rows_v1 = load_rows(out)
    pool, _gen_info = l5_gen_pool(out)
    sel, _cells = l5_select_train(pool)
    rows_all = sel + [r for r in rows_v1 if r["level"] == 1 and r["split"] == "test"]
    train_ex, test_ex = l4_examples(rows_all)
    itos = json.loads(vocab_path.read_text())["itos"]
    stoi = {t: i for i, t in enumerate(itos)}
    model = load_pointerlm(model_path)
    greedy_l7 = {}
    r7path = out / "results_l7.json"
    if r7path.exists():
        greedy_l7 = json.loads(r7path.read_text()).get("slices", {})
    train_rows = [e["row"] for e in train_ex]
    toksets = {(r["level"], r["idx"]): set(tokenize_disasm(r["lines"])) for r in train_rows}

    def nn_source(trow: dict) -> str:
        ts = set(tokenize_disasm(trow["lines"]))
        best, best_j = None, -1.0
        for cand in train_rows:
            cs = toksets[(cand["level"], cand["idx"])]
            j = len(ts & cs) / max(1, len(ts | cs))
            if j > best_j:
                best, best_j = cand, j
        return canonical_c(best["params"])

    slices: dict[str, dict] = {}
    partial = False
    for slice_name, examples in test_ex.items():
        if not examples:
            continue
        agg = {"beam": [], "oracle_compile": [], "oracle_behavior": [], "nn": [], "gold": [], "n_cand": []}
        for e in examples:
            if time.time() - t0 > L8_WALL_CAP_S:
                partial = True
                break
            cand_toks, cand_finished = l8_beam_decode(model, stoi, itos, e["prompt"], width=a.beam_width)
            srcs = {f"beam{i}": detokenize_c(toks) for i, toks in enumerate(cand_toks)}
            srcs["nn"] = nn_source(e["row"])
            srcs["gold"] = canonical_c(e["row"]["params"])
            scored = score_candidates(e["row"], srcs, out)
            beam_entries = []
            for i in range(len(cand_toks)):
                ent = scored[f"beam{i}"]
                if not cand_finished[i]:
                    ent = dict(ent, compile_ok=False, behavior_ok=False, reason="overflow", overflow=True)
                beam_entries.append(ent)
            agg["beam"].append(beam_entries[0] if beam_entries else {"compile_ok": False, "behavior_ok": False})
            agg["oracle_compile"].append(any(x["compile_ok"] for x in beam_entries))
            agg["oracle_behavior"].append(any(x["behavior_ok"] for x in beam_entries))
            agg["nn"].append(scored["nn"])
            agg["gold"].append(scored["gold"])
            agg["n_cand"].append(len(cand_toks))
        def _rate(flags):
            return round(sum(flags) / len(flags), 4) if flags else None
        slices[slice_name] = {
            "n": len(agg["beam"]),
            "beam_compile": _rate([x["compile_ok"] for x in agg["beam"]]),
            "beam_behavior": _rate([x["behavior_ok"] for x in agg["beam"]]),
            "oracle8_compile": _rate(agg["oracle_compile"]),
            "oracle8_behavior": _rate(agg["oracle_behavior"]),
            "nn_compile": _rate([x["compile_ok"] for x in agg["nn"]]),
            "nn_behavior": _rate([x["behavior_ok"] for x in agg["nn"]]),
            "gold_behavior": _rate([x["behavior_ok"] for x in agg["gold"]]),
            "mean_candidates": round(sum(agg["n_cand"]) / max(1, len(agg["n_cand"])), 2),
            "greedy_l7": (greedy_l7.get(slice_name, {}).get("model") if greedy_l7 else None),
        }
        if partial:
            break
    def _primary(key):
        vals = [slices[s][key] for s in ("O0_none", "O0_xor") if s in slices and slices[s][key] is not None and slices[s]["n"]]
        ns = [slices[s]["n"] for s in ("O0_none", "O0_xor") if s in slices]
        if not vals or not ns:
            return None
        return round(sum(v * n for v, n in zip(vals, ns)) / sum(ns), 4)
    primary = {k: _primary(k) for k in ("beam_compile", "beam_behavior", "oracle8_compile", "oracle8_behavior", "nn_behavior", "nn_compile")}
    none_nn = slices.get("O0_none", {}).get("nn_behavior")
    gates = {
        "compile_ge_0.90_primary_O0": bool(primary["beam_compile"] is not None and primary["beam_compile"] >= 0.90),
        "behavior_none_beats_nn_plus10": bool(slices.get("O0_none", {}).get("beam_behavior") is not None and none_nn is not None and slices["O0_none"]["beam_behavior"] > none_nn + 0.10),
        "behavior_xor_beats_nn": bool(slices.get("O0_xor", {}).get("beam_behavior") is not None and slices.get("O0_xor", {}).get("nn_behavior") is not None and slices["O0_xor"]["beam_behavior"] > slices["O0_xor"]["nn_behavior"]),
    }
    results = {"status": "RUN", "partial_wall_cap": partial, "load1_at_launch": round(ld0, 2),
               "beam_width": a.beam_width, "wall_cap_s": L8_WALL_CAP_S,
               "scoring": "beam top-1 vs oracle@8 (any candidate) vs NN-copy, existing checker, same slices as L7",
               "slices": slices, "primary_O0": primary, "gates": gates,
               "wall_sec": round(time.time() - t0, 1)}
    (out / "results_l8.json").write_text(json.dumps(results, indent=1))
    print("L8 RESULTS", json.dumps({"primary_O0": primary, "slices": slices, "gates": gates,
                                    "load1": round(ld0, 2), "wall_sec": results["wall_sec"]}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "baselines", "train-eval", "eval", "l4", "l5", "l6", "l7", "l8"])
    ap.add_argument("--out", default="runs/decomp_proto")
    ap.add_argument("--n-per-level", type=int, default=500)
    ap.add_argument("--steps-a", type=int, default=1200)
    ap.add_argument("--steps-b", type=int, default=700)
    ap.add_argument("--steps-l4", type=int, default=1000)
    ap.add_argument("--steps-l5", type=int, default=1500)
    ap.add_argument("--steps-l6", type=int, default=1500)
    ap.add_argument("--steps-l7", type=int, default=4500)
    ap.add_argument("--beam-width", type=int, default=8)
    a = ap.parse_args()
    {"gen": do_gen, "baselines": do_baselines, "train-eval": do_train_eval,
     "eval": do_eval, "l4": do_l4, "l5": do_l5, "l6": do_l6, "l7": do_l7,
     "l8": do_l8}[a.cmd](a)


if __name__ == "__main__":
    main()
