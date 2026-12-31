#!/usr/bin/env python3
"""Logic-tasks prototype: formal logic with verifiable certificates.

Families (generator + checker each, seeded):
  ent  syllogistic entailment over invented predicates; certificate = ordered
       premise indices (checker: sufficient + minimal set under licensed rules).
  sat  random 3-SAT n=6..10; certificate = satisfying assignment (SAT only).
  kk   knights/knaves mini; certificate = per-statement truth values under the
       claimed assignment.

Arms (same small transformer, matched params): DIRECT = answer only,
CERT = answer + certificate. CPU only, torch threads <= 4. No src imports.

Run:
  .venv/bin/python tools/logic_proto.py gen
  .venv/bin/python tools/logic_proto.py selftest
  .venv/bin/python tools/logic_proto.py train --steps 1200   # refuses if load1 >= 40
"""
import argparse, json, math, random, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "logic_proto"
SEED = 20261213

# ---------------- vocab ----------------
SPECIALS = ["PAD", "BOS", "SEP", "EOS", "SEMI", "QUERY", "FAMENT", "FAMSAT", "FAMKK",
            "ALL", "NO", "SOME", "IS", "ISNOT", "VALID", "INVALID", "CERT", "NONE",
            "SAT", "UNSAT", "SAY", "KNIGHT", "KNAVE", "ASSIGN",
            "SELF_KNIGHT", "SELF_KNAVE", "OTH_KNIGHT", "OTH_KNAVE", "BOTH_KNIGHT",
            "SAME_TYPE", "DIFF_TYPE", "ANY_KNAVE", "ALL_KNAVE"]
NAMES = [f"M{i}" for i in range(32)]            # M0-15 train pool, M16-31 held pool
PREDS = [f"P{i}" for i in range(16)]
VARS = [f"V{i}" for i in range(10)]
LITS = [f"P{v}" for v in VARS] + [f"N{v}" for v in VARS]  # P Vi = +Vi true token, N Vi = -Vi
KNUMS = [f"K{i}" for i in range(25)]             # numeric tokens K6..K24 used
IDXS = [f"I{i}" for i in range(8)]               # premise-index tokens (entailment cert)
QTRUTH = [f"Q{i}{s}" for i in range(4) for s in ("T", "F")]  # kk cert truth tokens
# --- v2 additions (appended; v1 token ids unchanged) ---
TRACE_TOKENS = ["STEP", "FROM", "CHK", "SATBY", "FAIL", "CAND", "EVAL", "TRUE", "FALSE", "ANS"]
RULE_TOKENS = [f"R{i}" for i in range(1, 10)]            # ent trace rule citations R1-R9
STEP_REFS = [f"S{i}" for i in range(8)]                  # ent trace previous-step refs
CLAUSE_REFS = [f"C{i}" for i in range(24)]               # sat trace clause refs
VOCAB = SPECIALS + NAMES + PREDS + LITS + KNUMS + IDXS + QTRUTH + TRACE_TOKENS + RULE_TOKENS + STEP_REFS + CLAUSE_REFS
SEED2 = SEED + 777  # v2 rng streams, disjoint from v1 (SEED+1/2/3)
# --- v3 additions (appended; v1/v2 token ids unchanged) ---
TRACE3_TOKENS = ["TRY", "USED", "REJECTED", "DECIDE", "UNIT", "BACKTRACK", "CONFLICT", "ELIM", "KEEP"]
VOCAB += TRACE3_TOKENS
SEED3 = SEED + 31337  # v3 rng streams, disjoint from v1/v2
DPLL_CAP = 48  # v3 SAT trace line cap; instances needing more are resampled (stated)
STOI = {t: i for i, t in enumerate(VOCAB)}  # rebuilt below after v3 append
PAD, BOS, SEP, EOS = STOI["PAD"], STOI["BOS"], STOI["SEP"], STOI["EOS"]
MAXLEN = 256
TRAIN_NAMES, HELD_NAMES = NAMES[:16], NAMES[16:]

def lit_tok(var, sign):  # sign True = positive literal; tokens PV<i> / NV<i>
    return f"PV{var}" if sign else f"NV{var}"

# ============================================================
# Family 1: entailment. Premise/conclusion tuples:
#   ('ALL',a,b) ('NO',a,b) ('SOME',a,b) ('IS',name,p) ('ISNOT',name,p)
# Licensed derivation rules (closure system; validity := conclusion in closure):
#   R1  ALL a b, ALL b c            |- ALL a c
#   R2  NO a b                      |- NO b a ;  SOME a b |- SOME b a
#   R3  ALL a b, NO b c             |- NO a c
#   R4  IS n a, ALL a b             |- IS n b
#   R5  IS n a, NO a b              |- ISNOT n b
#   R6  SOME a b, ALL b c           |- SOME a c
#   R7  ALL a b, SOME a c           |- SOME b c
#   R8  IS n a, IS n b              |- SOME a b   (incl. SOME a a from one fact)
#   R9  ISNOT n b, ALL a b          |- ISNOT n a
# Certificate (VALID claim): ordered premise indices; valid iff the cited set
# alone derives the conclusion AND removing any cited premise breaks the
# derivation (sufficient + minimal). INVALID claim cert must be 'CERT NONE',
# valid iff conclusion is not in closure(all premises) (stated asymmetry).
# ============================================================
def ent_closure(premises):
    d = set(premises)
    for _ in range(60):
        new = set()
        alls = [(a, b) for (k, a, b) in d if k == "ALL"]
        nos = [(a, b) for (k, a, b) in d if k == "NO"]
        somes = [(a, b) for (k, a, b) in d if k == "SOME"]
        facts = [(n, p) for (k, n, p) in d if k == "IS"]
        nfacts = [(n, p) for (k, n, p) in d if k == "ISNOT"]
        for (k, a, b) in list(d):
            if k == "NO": new.add(("NO", b, a))
            if k == "SOME": new.add(("SOME", b, a))
        for (a, b) in alls:
            for (b2, c) in alls:
                if b == b2: new.add(("ALL", a, c))
            for (b2, c) in nos:
                if b == b2: new.add(("NO", a, c))
            for (n, p) in facts:
                if p == a: new.add(("IS", n, b))
            for (n, p) in nfacts:
                if p == b: new.add(("ISNOT", n, a))
            for (a2, c) in somes:
                if a2 == a: new.add(("SOME", b, c))
        for (a, b) in somes:
            for (b2, c) in alls:
                if b == b2: new.add(("SOME", a, c))
        for (n, p) in facts:
            new.add(("SOME", p, p))
            for (n2, p2) in facts:
                if n == n2: new.add(("SOME", p, p2))
            for (a, b) in nos:
                if p == a: new.add(("ISNOT", n, b))
        if new <= d: break
        d |= new
    return d

def ent_valid(premises, conclusion):
    return conclusion in ent_closure(premises)

def ent_cert_valid(premises, conclusion, claimed_label, cert_idxs):
    """cert_idxs: None means NONE token emitted; else list of premise indices."""
    if claimed_label == "INVALID":
        return cert_idxs is None and not ent_valid(premises, conclusion)
    if claimed_label != "VALID" or not cert_idxs:
        return False
    if len(set(cert_idxs)) != len(cert_idxs) or any(i < 0 or i >= len(premises) for i in cert_idxs):
        return False
    sub = [premises[i] for i in cert_idxs]
    if not ent_valid(sub, conclusion):
        return False
    return all(not ent_valid([premises[i] for i in cert_idxs if i != j], conclusion)
               for j in cert_idxs)

def ent_rule_applies(rule, srcs, fact):
    """v2 trace checker primitive: does `rule` applied (in pattern order) to
    source facts `srcs` yield `fact`? Rules R1-R9 as in header."""
    def is_t(t, k): return len(t) == 3 and t[0] == k
    s = [tuple(x) for x in srcs]; f = tuple(fact)
    if rule == "R1" and len(s) == 2 and is_t(s[0], "ALL") and is_t(s[1], "ALL"):
        return s[0][2] == s[1][1] and f == ("ALL", s[0][1], s[1][2])
    if rule == "R2" and len(s) == 1 and (is_t(s[0], "NO") or is_t(s[0], "SOME")):
        return f == (s[0][0], s[0][2], s[0][1])
    if rule == "R3" and len(s) == 2 and is_t(s[0], "ALL") and is_t(s[1], "NO"):
        return s[0][2] == s[1][1] and f == ("NO", s[0][1], s[1][2])
    if rule == "R4" and len(s) == 2 and is_t(s[0], "IS") and is_t(s[1], "ALL"):
        return s[0][2] == s[1][1] and f == ("IS", s[0][1], s[1][2])
    if rule == "R5" and len(s) == 2 and is_t(s[0], "IS") and is_t(s[1], "NO"):
        return s[0][2] == s[1][1] and f == ("ISNOT", s[0][1], s[1][2])
    if rule == "R6" and len(s) == 2 and is_t(s[0], "SOME") and is_t(s[1], "ALL"):
        return s[0][2] == s[1][1] and f == ("SOME", s[0][1], s[1][2])
    if rule == "R7" and len(s) == 2 and is_t(s[0], "ALL") and is_t(s[1], "SOME"):
        return s[0][1] == s[1][1] and f == ("SOME", s[0][2], s[1][2])
    if rule == "R8":
        if len(s) == 1 and is_t(s[0], "IS"):
            return f == ("SOME", s[0][2], s[0][2])
        if len(s) == 2 and is_t(s[0], "IS") and is_t(s[1], "IS"):
            return s[0][1] == s[1][1] and f == ("SOME", s[0][2], s[1][2])
    if rule == "R9" and len(s) == 2 and is_t(s[0], "ISNOT") and is_t(s[1], "ALL"):
        return s[1][2] == s[0][2] and f == ("ISNOT", s[0][1], s[1][1])
    return False

def ent_derive(premises):
    """v2 gold-derivation generation: breadth-ordered provenance closure.
    Seed premises (provenance None). Each round, apply R1-R9 in fixed rule
    order over the sorted facts known at round start; record the FIRST
    derivation (rule, pattern-ordered source facts) for each new fact.
    Round-start snapshots make the provenance graph acyclic. Derived fact
    set equals ent_closure(premises) (checked in selftest2)."""
    prov = {tuple(p): None for p in premises}
    for _round in range(60):
        known = sorted(prov.keys())
        alls = [(a, b) for (k, a, b) in known if k == "ALL"]
        nos = [(a, b) for (k, a, b) in known if k == "NO"]
        somes = [(a, b) for (k, a, b) in known if k == "SOME"]
        facts = [(n, p) for (k, n, p) in known if k == "IS"]
        nfacts = [(n, p) for (k, n, p) in known if k == "ISNOT"]
        cand = []  # (fact, rule, srcs) in rule order R1..R9
        for (a, b) in alls:
            for (b2, c) in alls:
                if b == b2: cand.append((("ALL", a, c), "R1", [("ALL", a, b), ("ALL", b, c)]))
        for (k, a, b) in known:
            if k in ("NO", "SOME"): cand.append(((k, b, a), "R2", [(k, a, b)]))
        for (a, b) in alls:
            for (b2, c) in nos:
                if b == b2: cand.append((("NO", a, c), "R3", [("ALL", a, b), ("NO", b, c)]))
        for (n, p) in facts:
            for (a, b) in alls:
                if p == a: cand.append((("IS", n, b), "R4", [("IS", n, p), ("ALL", a, b)]))
        for (n, p) in facts:
            for (a, b) in nos:
                if p == a: cand.append((("ISNOT", n, b), "R5", [("IS", n, p), ("NO", a, b)]))
        for (a, b) in somes:
            for (b2, c) in alls:
                if b == b2: cand.append((("SOME", a, c), "R6", [("SOME", a, b), ("ALL", b, c)]))
        for (a, b) in alls:
            for (a2, c) in somes:
                if a2 == a: cand.append((("SOME", b, c), "R7", [("ALL", a, b), ("SOME", a, c)]))
        for (n, p) in facts:
            cand.append((("SOME", p, p), "R8", [("IS", n, p)]))
            for (n2, p2) in facts:
                if n == n2: cand.append((("SOME", p, p2), "R8", [("IS", n, p), ("IS", n, p2)]))
        for (n, p) in nfacts:
            for (a, b) in alls:
                if b == p: cand.append((("ISNOT", n, a), "R9", [("ISNOT", n, p), ("ALL", a, b)]))
        added = False
        for fact, rule, srcs in cand:
            if fact not in prov:
                prov[fact] = (rule, srcs); added = True
        if not added: break
    return prov

def ent_subproof(premises, prov, target):
    """DFS post-order subproof of target: [(fact, rule, [src facts])].
    Premise facts need no step."""
    steps = []; seen = set()
    def visit(f):
        f = tuple(f)
        if f in seen or prov.get(f) is None: return
        seen.add(f)
        rule, srcs = prov[f]
        for s in srcs: visit(s)
        steps.append((f, rule, [tuple(s) for s in srcs]))
    visit(target)
    return steps

def ent_trace_tokens(premises, conclusion, label):
    """Gold v2 ENT trace. VALID: subproof of conclusion (final step == concl).
    INVALID: subproof of the derivable fact closest to the conclusion
    (max token overlap, lexicographic tie-break; empty if that fact is a
    premise) — every emitted step is rule-licensed, verdict carries the
    non-derivability (checker confirms via closure)."""
    prov = ent_derive(premises)
    concl = tuple(conclusion)
    if label == "VALID":
        steps = ent_subproof(premises, prov, concl)
    else:
        cset = set(concl)
        best = min(prov.keys(), key=lambda f: (-len(set(f) & cset), f))
        steps = ent_subproof(premises, prov, best)
    prem_idx = {}
    for i, p in enumerate(premises): prem_idx.setdefault(tuple(p), i)
    step_id = {}
    toks = []
    for (fact, rule, srcs) in steps:
        refs = []
        for s in srcs:
            refs.append(f"I{prem_idx[tuple(s)]}" if tuple(s) in prem_idx else f"S{step_id[tuple(s)]}")
        step_id[fact] = len(step_id)
        toks += ["STEP"] + list(fact) + ["FROM"] + refs + [rule]
    return toks + ["ANS", label]

def ent_trace3_tokens(premises, conclusion, label):
    """v3 interleaved ENT trace: per-premise search lines BEFORE the v2 STEP
    chain. TRY I<i> <premise fact> USED for premises the gold subproof uses
    (transitively referenced by steps); else TRY I<i> <fact> REJECTED <wit>
    where wit = first premise token (of fact[1:]) appearing in neither the
    used premises nor the conclusion (checker-verifiable witness). Then the
    v2 STEP lines, then ANS <verdict>."""
    prov = ent_derive(premises)
    concl = tuple(conclusion)
    if label == "VALID":
        steps = ent_subproof(premises, prov, concl)
    else:
        cset = set(concl)
        best = min(prov.keys(), key=lambda f: (-len(set(f) & cset), f))
        steps = ent_subproof(premises, prov, best)
    used_prem = {tuple(s) for (_, _, srcs) in steps for s in srcs if tuple(s) in {tuple(p) for p in premises}}
    used_tokens = set()  # witness: premise token absent from USED premises (conclusion overlap allowed)
    for p in premises:
        if tuple(p) in used_prem: used_tokens |= set(p)
    toks = []
    for i, p in enumerate(premises):
        if tuple(p) in used_prem:
            toks += ["TRY", f"I{i}"] + list(p) + ["USED"]
        else:
            wit = next((t for t in p[1:] if t not in used_tokens), p[1])
            toks += ["TRY", f"I{i}"] + list(p) + ["REJECTED", wit]
    prem_idx = {}
    for i, p in enumerate(premises): prem_idx.setdefault(tuple(p), i)
    step_id = {}
    for (fact, rule, srcs) in steps:
        refs = [f"I{prem_idx[tuple(s)]}" if tuple(s) in prem_idx else f"S{step_id[tuple(s)]}" for s in srcs]
        step_id[fact] = len(step_id)
        toks += ["STEP"] + list(fact) + ["FROM"] + refs + [rule]
    return toks + ["ANS", label]

def ent_tokens(tup):
    k, a, b = tup
    return [k, a, b]

def gen_ent(rng, name_pool, want_valid=None, pack=None, pred_mode=None):
    """One entailment instance. pack (counterfactual base) reuses skeleton.
    pred_mode (v2 combo split): 'mono' = chain predicates all from one half
    (P0-7 or P8-15); 'mixed' = chain spans both halves; None = v1 (any)."""
    for _try in range(200):
        if pack is None:
            half_pool = None
            if pred_mode == "mono":
                half_pool = rng.choice([PREDS[:8], PREDS[8:]])
                chain = rng.sample(half_pool, 5)
            elif pred_mode == "mixed":
                chain = rng.sample(PREDS[:8], 2) + rng.sample(PREDS[8:], 3)
                rng.shuffle(chain)
            else:
                chain = rng.sample(PREDS, 5)          # c0..c4 distinct invented predicates
            name = rng.choice(name_pool)
            tmpl = rng.choice(["chain_fact", "chain_fact", "chain_all", "no_chain",
                               "some_chain", "fact_no", "fact_some"])
            L = rng.choice([2, 3])                # ALL-links in chain
            c = chain[:L + 1]
            fresh = chain[L + 1]
            core, concl_v, concl_i, order = [], None, None, []
            if tmpl == "chain_fact":
                core = [("ALL", c[i + 1], c[i]) for i in range(L)] + [("IS", name, c[L])]
                concl_v = ("IS", name, c[0]); concl_i = ("IS", name, fresh)
                order = [len(core) - 1] + [L - 1 - i for i in range(L)]
            elif tmpl == "chain_all":
                core = [("ALL", c[i + 1], c[i]) for i in range(L)]
                concl_v = ("ALL", c[L], c[0]); concl_i = ("ALL", c[0], c[L])
                order = list(range(len(core)))
            elif tmpl == "no_chain":
                core = [("ALL", c[2], c[1]), ("NO", c[1], c[0])]
                concl_v = ("NO", c[2], c[0]); concl_i = ("SOME", c[2], c[0])
                order = [1, 0]
            elif tmpl == "some_chain":
                c = chain[:4]
                core = [("SOME", c[0], c[1]), ("ALL", c[1], c[2]), ("ALL", c[2], c[3])]
                concl_v = ("SOME", c[0], c[3]); concl_i = ("ALL", c[0], c[3])
                order = [0, 1, 2]; fresh = chain[4]
            elif tmpl == "fact_no":
                core = [("IS", name, c[0]), ("ALL", c[0], c[1]), ("NO", c[1], c[2])]
                concl_v = ("ISNOT", name, c[2]); concl_i = ("IS", name, c[2])
                order = [0, 1, 2]
            else:  # fact_some
                core = [("IS", name, c[0]), ("IS", name, c[1])]
                concl_v = ("SOME", c[0], c[1]); concl_i = ("SOME", c[0], fresh)
                order = [0, 1]
            valid = rng.random() < 0.5 if want_valid is None else want_valid
            concl = concl_v if valid else concl_i
            skel = dict(chain=chain, name=name, tmpl=tmpl, L=L, core=core, order=order,
                        concl_v=concl_v, concl_i=concl_i, valid=valid, pred_mode=pred_mode,
                        half_pool=list(half_pool) if half_pool else None)
        else:
            skel = pack; valid = not pack["_flip_valid"]
        premises = list(skel["core"])
        if pack is not None and pack.get("_flip_premise") is not None:
            i = pack["_flip_premise"]; k, a, b = premises[i]
            premises[i] = (k, b, a) if k == "ALL" else ("NO", a, b)
        # distractors among fresh predicates (must not flip the label)
        used = {x for t in premises for x in t[1:]} | {skel["concl_v"][1], skel["concl_v"][2]}
        concl = skel["concl_v"] if valid else skel["concl_i"]
        if pack is None:
            dpool = skel.get("half_pool") or PREDS
            for _ in range(rng.randint(0, 2)):
                fa, fb = rng.sample([p for p in dpool if p not in used], 2)
                cand = premises + [(rng.choice(["ALL", "SOME", "NO"]), fa, fb)]
                if ent_valid(cand, concl) == valid:
                    premises = cand; used |= {fa, fb}
        lab = ent_valid(premises, concl)
        if lab != valid:
            continue
        perm = list(range(len(premises))); rng.shuffle(perm)
        shuffled = [premises[j] for j in perm]
        inv = {old: new for new, old in enumerate(perm)}
        core_old = skel["order"]
        cert = [inv[o] for o in core_old] if valid else None
        inp = ["FAMENT"]
        for j, p in enumerate(shuffled):
            if j: inp.append("SEMI")
            inp += ent_tokens(p)
        inp += ["QUERY"] + ent_tokens(concl)
        label = "VALID" if valid else "INVALID"
        out_d = [label]
        out_c = [label, "CERT"] + (["NONE"] if cert is None else [f"I{i}" for i in cert])
        out_t = ent_trace_tokens(shuffled, concl, label)  # v2 gold derivation trace
        out_t3 = ent_trace3_tokens(shuffled, concl, label)  # v3 TRY+STEP interleaved trace
        meta = dict(premises=[list(p) for p in shuffled], conclusion=list(concl),
                    label=label, cert=cert, tmpl=skel["tmpl"], name=skel["name"],
                    skel={k: v for k, v in skel.items() if k not in ("core", "concl_v", "concl_i")},
                    core=[list(p) for p in skel["core"]], concl_v=list(skel["concl_v"]),
                    concl_i=list(skel["concl_i"]), order=skel["order"], pred_mode=skel.get("pred_mode"))
        return dict(input=inp, out_direct=out_d, out_cert=out_c, out_trace=out_t, out_trace3=out_t3, meta=meta), skel
    raise RuntimeError("ent gen failed")

def gen_ent_pair(rng, name_pool):
    """Counterfactual pair: same skeleton, swap one ALL premise -> label flips."""
    for _ in range(300):
        base, skel = gen_ent(rng, name_pool, want_valid=True)
        if skel["tmpl"] not in ("chain_fact", "chain_all", "some_chain", "no_chain", "fact_no"):
            continue
        all_idx = [i for i, p in enumerate(skel["core"]) if p[0] == "ALL"]
        if not all_idx: continue
        pack = dict(skel); pack["_flip_valid"] = True; pack["_flip_premise"] = rng.choice(all_idx)
        try:
            flip, _ = gen_ent(rng, name_pool, want_valid=False, pack=pack)
        except RuntimeError:
            continue
        if flip["meta"]["label"] == "INVALID" and base["meta"]["label"] == "VALID":
            return base, flip
    raise RuntimeError("ent pair gen failed")

# ============================================================
# Family 2: SATsmall. 3-SAT, nvars 6-10, clauses 12-24. Planted-sat (sample an
# assignment, keep only clauses it satisfies) + uniform (quota-balanced by
# brute-force label, <=80 tries/slot, imbalance recorded) mix recorded in meta.
# Ratios: planted clauses/n ~ U[1.8,2.6]; uniform U[3.2,4.0]; both clipped 12-24.
# Certificate: SAT claim -> assignment of n literal tokens (any satisfying one
# verifies). UNSAT claim -> 'CERT NONE'; checker knows via brute force, model
# has no proof obligation for UNSAT in v1 (stated asymmetry).
# ============================================================
def sat_bruteforce(clauses, n):
    for bits in range(1 << n):
        ok = True
        for cl in clauses:
            if not any((((bits >> v) & 1) == 1) == s for (v, s) in cl):
                ok = False; break
        if ok:
            return True, [(bits >> v) & 1 == 1 for v in range(n)]
    return False, None

def sat_verify(clauses, assign):  # assign: list[bool] len n, or None
    if assign is None: return False
    return all(any(assign[v] == s for (v, s) in cl) for cl in clauses)

def gen_sat_candidate(rng, n, ncl, planted):
    assign = [rng.random() < 0.5 for _ in range(n)] if planted else None
    clauses = []
    tries = 0
    while len(clauses) < ncl and tries < 500:
        tries += 1
        vs = rng.sample(range(n), 3)
        cl = [(v, rng.random() < 0.5) for v in vs]
        if planted and not any(assign[v] == s for (v, s) in cl):
            continue
        clauses.append(cl)
    return clauses, assign

def gen_sat(rng, n_range, slot, planted_band=(1.8, 2.6), uniform_band=(3.2, 4.0)):
    """v2 combo split: train/rand use band1, combo uses disjoint band2 ratios
    at the same nvars (unseen (n x ratio-band) combos, all tokens seen)."""
    n = rng.choice(n_range)
    planted = (slot % 2 == 0)
    want_sat = None if planted else (slot % 4 < 2)  # uniform slots alternate SAT/UNSAT quotas
    ratio = rng.uniform(*planted_band) if planted else rng.uniform(*uniform_band)
    ncl = max(12, min(24, round(ratio * n)))
    clauses, passign = None, None
    tries = 1 if planted else (400 if want_sat is False else 80)
    for _ in range(tries):
        clauses, passign = gen_sat_candidate(rng, n, ncl, planted)
        is_sat, sol = sat_bruteforce(clauses, n)
        if planted or want_sat is None or is_sat == want_sat:
            break
    is_sat, sol = sat_bruteforce(clauses, n)
    rng.shuffle(clauses)  # meta clause order == input clause order (v2 trace refs C<i>)
    clause_toks = [[lit_tok(v, s) for (v, s) in cl] for cl in clauses]
    inp = ["FAMSAT", f"K{n}", f"K{ncl}"]
    for j, ct in enumerate(clause_toks):
        if j: inp.append("SEMI")
        inp += ct
    label = "SAT" if is_sat else "UNSAT"
    atoks = [lit_tok(v, sol[v]) if sol else lit_tok(v, False) for v in range(n)] if is_sat else None
    out_d = [label]
    out_c = [label, "CERT"] + (atoks if is_sat else ["NONE"])
    # v2 gold trace. SAT: ASSIGN lits, then per input clause in order
    # CHK C<i> SATBY <first satisfied literal in clause order>, ANS SAT.
    # UNSAT (chosen semantics, honest): a single failed attempt — the
    # max-clauses-satisfied assignment (brute force, smallest-bits tie-break)
    # plus CHK C<i> FAIL for its first unsatisfied clause, ANS UNSAT. This
    # proves nothing about UNSAT by itself; checker trace-validity for UNSAT
    # = complete assignment shown + clause truly unsatisfied by it + verdict
    # matches brute-force gold (same asymmetry as v1, made explicit).
    attempt = None
    if is_sat:
        out_t = ["ASSIGN"] + atoks
        for i, cl in enumerate(clauses):
            lit = next((v, s) for (v, s) in cl if sol[v] == s)
            out_t += ["CHK", f"C{i}", "SATBY", lit_tok(*lit)]
        out_t += ["ANS", "SAT"]
    else:
        best_bits, best_cnt = None, -1
        for bits in range(1 << n):
            cnt = sum(1 for cl in clauses if any((((bits >> v) & 1) == 1) == s for (v, s) in cl))
            if cnt > best_cnt: best_bits, best_cnt = bits, cnt
        attempt = [((best_bits >> v) & 1) == 1 for v in range(n)]
        fi = next(i for i, cl in enumerate(clauses)
                  if not any(attempt[v] == s for (v, s) in cl))
        out_t = (["ASSIGN"] + [lit_tok(v, attempt[v]) for v in range(n)]
                 + ["CHK", f"C{fi}", "FAIL", "ANS", "UNSAT"])
    meta = dict(n=n, nclauses=ncl, ratio=round(ncl / n, 2), planted=planted,
                clauses=[[[int(v), bool(s)] for (v, s) in cl] for cl in clauses],
                label=label, solution=[bool(x) for x in sol] if sol else None,
                attempt=[bool(x) for x in attempt] if attempt is not None else None)
    return dict(input=inp, out_direct=out_d, out_cert=out_c, out_trace=out_t, meta=meta)

class _DPLLExceedsCap(Exception): pass

def dpll_trace3(clauses, n, cap=DPLL_CAP):
    """v3 SAT interleaved DPLL trace (answer-free search before ASSIGN).
    Unit propagation (first unit clause in input order), branch on most-
    frequent unassigned var in unsatisfied clauses (tie: smallest index),
    values True then False. Emits DECIDE/UNIT/BACKTRACK/CONFLICT lines;
    snapshot-restore on BACKTRACK mirrors checker frame pops. Returns
    (tokens, sat_bool) or (None, None) if line cap exceeded."""
    lines = []; assign = [None] * n
    def emit(toks):
        lines.append(toks)
        if len(lines) > cap: raise _DPLLExceedsCap()
    def clause_state(cl):
        unass = []; sat = False
        for (v, s) in cl:
            if assign[v] is None: unass.append((v, s))
            elif assign[v] == s: sat = True
        if sat: return ("sat", None)
        if not unass: return ("conflict", None)
        if len(unass) == 1: return ("unit", unass[0])
        return ("open", None)
    def propagate():
        while True:
            changed = False
            for i, cl in enumerate(clauses):
                st, u = clause_state(cl)
                if st == "conflict":
                    emit(["CONFLICT", f"C{i}"]); return "conflict"
                if st == "unit":
                    v, s = u; assign[v] = s; emit(["UNIT", lit_tok(v, s)]); changed = True
            if not changed: break
        return "sat" if all(clause_state(cl)[0] == "sat" for cl in clauses) else "open"
    def solve():
        st = propagate()
        if st == "sat": return True
        if st == "conflict": return False
        cnt = Counter()
        for cl in clauses:
            if clause_state(cl)[0] != "sat":
                for (v, s) in cl:
                    if assign[v] is None: cnt[v] += 1
        if not cnt: return True
        v = min(cnt, key=lambda x: (-cnt[x], x))
        snap = list(assign)
        for val in (True, False):
            emit(["DECIDE", lit_tok(v, val)]); assign[v] = val
            if solve(): return True
            emit(["BACKTRACK"])
            for j in range(n): assign[j] = snap[j]
        return False
    try:
        sat = solve()
    except _DPLLExceedsCap:
        return None, None
    toks = [t for ln in lines for t in ln]
    if sat:
        full = [a if a is not None else False for a in assign]
        toks += ["ASSIGN"] + [lit_tok(v, full[v]) for v in range(n)] + ["ANS", "SAT"]
    else:
        toks += ["ANS", "UNSAT"]
    return toks, sat

def gen_sat_v3(rng, n_range, slot, planted_band=(1.8, 2.6), uniform_band=(3.2, 4.0)):
    """v3 SAT instance: v1/v2 gen_sat candidate + DPLL trace; resample the
    whole candidate if the DPLL trace exceeds DPLL_CAP (<=60 tries).
    Conditioning on short DPLL traces is a stated distribution caveat."""
    for attempt in range(60):
        inst = gen_sat(rng, n_range, slot, planted_band, uniform_band)
        clauses = [[(int(v), bool(s)) for (v, s) in cl] for cl in inst["meta"]["clauses"]]
        toks, sat = dpll_trace3(clauses, inst["meta"]["n"])
        if toks is not None:
            inst["out_trace3"] = toks
            inst["meta"]["dpll_lines"] = sum(1 for t in toks if t in ("DECIDE", "UNIT", "BACKTRACK", "CONFLICT"))
            inst["meta"]["sat_gen_attempts"] = attempt + 1
            return inst
    raise RuntimeError("gen_sat_v3: DPLL cap exceeded 60x")

# ============================================================
# Family 3: knights/knaves mini. 3-4 inhabitants, one statement per speaker from
# templates (self/other reference, negation, both/same/diff, any/all knave).
# Knight iff statement true. Generator brute-checks a UNIQUE consistent
# assignment (== planted gold). Answer = role per inhabitant in input order.
# CERT arm additionally emits per-statement proposition truth tokens Q<i>T/F
# in input statement order; checker verifies them under the claimed assignment.
# ============================================================
KK_KINDS = ["SELF_KNIGHT", "SELF_KNAVE", "OTH_KNIGHT", "OTH_KNAVE", "BOTH_KNIGHT",
            "SAME_TYPE", "DIFF_TYPE", "ANY_KNAVE", "ALL_KNAVE"]
KK_NEEDS_OTHER = {"OTH_KNIGHT", "OTH_KNAVE", "BOTH_KNIGHT", "SAME_TYPE", "DIFF_TYPE"}

def kk_prop(kind, target, assign, speaker, order):
    kn = lambda nm: assign[nm]
    if kind == "SELF_KNIGHT": return kn(speaker)
    if kind == "SELF_KNAVE": return not kn(speaker)
    if kind == "OTH_KNIGHT": return kn(target)
    if kind == "OTH_KNAVE": return not kn(target)
    if kind == "BOTH_KNIGHT": return kn(speaker) and kn(target)
    if kind == "SAME_TYPE": return kn(speaker) == kn(target)
    if kind == "DIFF_TYPE": return kn(speaker) != kn(target)
    if kind == "ANY_KNAVE": return any(not kn(x) for x in order)
    if kind == "ALL_KNAVE": return all(not kn(x) for x in order)
    raise ValueError(kind)

def kk_consistent(assign, statements, order):
    return all(assign[sp] == kk_prop(kind, tgt, assign, sp, order) for (sp, kind, tgt) in statements)

def kk_trace3_tokens(names, gold, order_stmts):
    """v3 KK interleaved trace: case-split enumeration BEFORE ASSIGN.
    Candidates in binary-counting order (all-KNIGHT mask down to all-KNAVE,
    inhabitant i = bit i). Each inconsistent candidate: ELIM <roles> I<j>
    (j = first inconsistent statement in input order). The unique consistent
    candidate: KEEP <roles>. Then ASSIGN <== KEEP."""
    toks = []
    k = len(names)
    for mask in range((1 << k) - 1, -1, -1):
        cand = {names[i]: bool((mask >> i) & 1) for i in range(k)}
        role_toks = []
        for nm in names: role_toks += [nm, "KNIGHT" if cand[nm] else "KNAVE"]
        bad = None
        for si, (sp, kind, tgt) in enumerate(order_stmts):
            if cand[sp] != kk_prop(kind, tgt, cand, sp, names): bad = si; break
        if bad is None:
            toks += ["KEEP"] + role_toks; break
        toks += ["ELIM"] + role_toks + [f"I{bad}"]
    toks += ["ASSIGN"]
    for nm in names: toks += [nm, "KNIGHT" if gold[nm] else "KNAVE"]
    return toks

def gen_kk(rng, name_pool, k, name_mode=None):
    """name_mode (v2 combo): 'mono' = all inhabitants from one half of the
    (16-name train) pool; 'mixed' = inhabitants span both halves, k=3.
    Names all seen in train either way; the name-set x template combos differ."""
    for _try in range(300):
        if name_mode == "mono":
            half = rng.choice([name_pool[:8], name_pool[8:]])
            names = rng.sample(half, k)
        elif name_mode == "mixed":
            names = rng.sample(name_pool, k)
            if all(nm in name_pool[:8] for nm in names) or all(nm in name_pool[8:] for nm in names):
                continue
        else:
            names = rng.sample(name_pool, k)
        gold = {nm: (rng.random() < 0.5) for nm in names}
        statements = []
        for sp in names:
            for _st in range(60):  # statement must be true iff speaker is knight under gold
                kind = rng.choice(KK_KINDS)
                tgt = rng.choice([x for x in names if x != sp]) if kind in KK_NEEDS_OTHER else None
                if kk_prop(kind, tgt, gold, sp, names) == gold[sp]:
                    break
            statements.append((sp, kind, tgt))
        sols = []
        for mask in range(1 << k):
            cand = {names[i]: bool((mask >> i) & 1) for i in range(k)}
            if kk_consistent(cand, statements, names):
                sols.append(cand)
        if len(sols) == 1 and sols[0] == gold:
            break
    else:
        raise RuntimeError("kk gen failed")
    order_stmts = list(statements); rng.shuffle(order_stmts)
    inp = ["FAMKK", f"K{k}"] + names
    for (sp, kind, tgt) in order_stmts:
        inp += ["SEMI", "SAY", sp, kind] + ([tgt] if tgt else [])
    roles = [("KNIGHT" if gold[nm] else "KNAVE") for nm in names]
    truths = [kk_prop(kind, tgt, gold, sp, names) for (sp, kind, tgt) in order_stmts]
    out_d = ["ASSIGN"] + [x for nm in names for x in (nm, gold and ("KNIGHT" if gold[nm] else "KNAVE"))]
    # rebuild cleanly (avoid truthiness bug above)
    out_d = ["ASSIGN"]
    for nm in names: out_d += [nm, "KNIGHT" if gold[nm] else "KNAVE"]
    out_c = out_d + ["CERT"] + [f"Q{i}{'T' if t else 'F'}" for i, t in enumerate(truths)]
    # v2 gold trace: CAND <assignment> then per input statement in order
    # EVAL <speaker> <TRUE|FALSE under CAND> <kind> [<target>], then ASSIGN <== CAND.
    cand_toks = []
    for nm in names: cand_toks += [nm, "KNIGHT" if gold[nm] else "KNAVE"]
    out_t = ["CAND"] + cand_toks
    for (sp, kind, tgt), tv in zip(order_stmts, truths):
        out_t += ["EVAL", sp, "TRUE" if tv else "FALSE", kind] + ([tgt] if tgt else [])
    out_t += ["ASSIGN"] + cand_toks
    out_t3 = kk_trace3_tokens(names, gold, order_stmts)  # v3 ELIM case-split trace
    meta = dict(names=names, gold={nm: bool(gold[nm]) for nm in names}, k=k,
                statements=[[sp, kind, tgt] for (sp, kind, tgt) in order_stmts],
                truths=[bool(t) for t in truths])
    return dict(input=inp, out_direct=out_d, out_cert=out_c, out_trace=out_t, out_trace3=out_t3, meta=meta)

# ---------------- splits / dataset ----------------
def build_dataset(n_train=1200, n_rand=300, n_comp=300, n_pairs=200):
    data = []
    def add(family, split, inst):
        data.append(dict(family=family, split=split, **inst))
    # entailment: train names / random-test train names unseen instances / comp held names
    rng_e = random.Random(SEED + 1)
    for split, pool, cnt in [("train", TRAIN_NAMES, n_train), ("rand", TRAIN_NAMES, n_rand),
                             ("comp", HELD_NAMES, n_comp)]:
        for _ in range(cnt):
            inst, _ = gen_ent(rng_e, pool)
            add("ent", split, inst)
    pair_ids = []
    for i in range(n_pairs):
        pool = TRAIN_NAMES if i % 2 == 0 else HELD_NAMES
        base, flip = gen_ent_pair(rng_e, pool)
        pair_ids.append(len(data)); add("ent", "pair", base)
        add("ent", "pair", flip)
        data[-1]["meta"]["pair_id"] = i; data[-2]["meta"]["pair_id"] = i
        data[-1]["meta"]["pair_role"] = "flip"; data[-2]["meta"]["pair_role"] = "base"
    # sat: train/rand n in 6..8 (seen combos), comp n in 9..10 (unseen numbers)
    rng_s = random.Random(SEED + 2)
    for split, nrange, cnt in [("train", [6, 7, 8], n_train), ("rand", [6, 7, 8], n_rand),
                               ("comp", [9, 10], n_comp)]:
        for slot in range(cnt):
            add("sat", split, gen_sat(rng_s, nrange, slot))
    # kk: train/rand k=3 train names; comp k=4 held names (numbers x names unseen)
    rng_k = random.Random(SEED + 3)
    for split, pool, k, cnt in [("train", TRAIN_NAMES, 3, n_train), ("rand", TRAIN_NAMES, 3, n_rand),
                                ("comp", HELD_NAMES, 4, n_comp)]:
        for _ in range(cnt):
            add("kk", split, gen_kk(rng_k, pool, k))
    return data

SAT_BAND1 = ((1.8, 2.2), (3.2, 3.6))   # v2 train/rand ratio bands
SAT_BAND2 = ((2.3, 2.6), (3.7, 4.0))   # v2 combo ratio bands (disjoint, same nvars)

def build_dataset_v2(n_train=2400, n_rand=300, n_combo=300, n_comp=300, n_pairs=200):
    """v2: instance-diverse train 2400/family (SEED2 streams disjoint from v1).
    rand = unseen instances from the train distribution (mono/band1);
    combo = seen tokens, unseen combinations (ENT bichromatic predicate
    chains / KK mixed-half name triples / SAT disjoint ratio bands at
    train nvars), names/vars all from the train distribution;
    comp = v1 compositional (held names; SAT n=9-10 orig bands; KK k=4 held)."""
    data = []
    def add(family, split, inst):
        data.append(dict(family=family, split=split, **inst))
    rng_e = random.Random(SEED2 + 1)
    for split, pool, mode, cnt in [("train", TRAIN_NAMES, "mono", n_train),
                                   ("rand", TRAIN_NAMES, "mono", n_rand),
                                   ("combo", TRAIN_NAMES, "mixed", n_combo),
                                   ("comp", HELD_NAMES, None, n_comp)]:
        for _ in range(cnt):
            inst, _ = gen_ent(rng_e, pool, pred_mode=mode)
            add("ent", split, inst)
    for i in range(n_pairs):
        pool = TRAIN_NAMES if i % 2 == 0 else HELD_NAMES
        base, flip = gen_ent_pair(rng_e, pool)
        add("ent", "pair", base); add("ent", "pair", flip)
        data[-1]["meta"]["pair_id"] = i; data[-2]["meta"]["pair_id"] = i
        data[-1]["meta"]["pair_role"] = "flip"; data[-2]["meta"]["pair_role"] = "base"
    rng_s = random.Random(SEED2 + 2)
    for split, nrange, bands, cnt in [("train", [6, 7, 8], SAT_BAND1, n_train),
                                      ("rand", [6, 7, 8], SAT_BAND1, n_rand),
                                      ("combo", [6, 7, 8], SAT_BAND2, n_combo),
                                      ("comp", [9, 10], ((1.8, 2.6), (3.2, 4.0)), n_comp)]:
        for slot in range(cnt):
            add("sat", split, gen_sat(rng_s, nrange, slot, bands[0], bands[1]))
    rng_k = random.Random(SEED2 + 3)
    for split, pool, mode, k, cnt in [("train", TRAIN_NAMES, "mono", 3, n_train),
                                      ("rand", TRAIN_NAMES, "mono", 3, n_rand),
                                      ("combo", TRAIN_NAMES, "mixed", 3, n_combo),
                                      ("comp", HELD_NAMES, None, 4, n_comp)]:
        for _ in range(cnt):
            add("kk", split, gen_kk(rng_k, pool, k, name_mode=mode))
    return data

def cmd_gen_v2(args):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = build_dataset_v2(getattr(args, "n_train_v2", 2400), args.n_rand, args.n_combo, args.n_comp, args.n_pairs)
    path = OUT / "data_v2.jsonl"
    with open(path, "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    stats = {}
    for r in data:
        key = f"{r['family']}/{r['split']}"
        stats.setdefault(key, Counter())
        lab = r["meta"].get("label") or ("KK" if r["family"] == "kk" else "?")
        stats[key][lab] += 1
        if r["family"] == "sat": stats[key][f"planted={r['meta']['planted']} ratio={r['meta']['ratio']}"] += 1
    print(f"wrote {len(data)} instances -> {path} in {time.time()-t0:.1f}s")
    for k in sorted(stats): print(f"  {k}: {dict(stats[k])}")
    return data

def build_dataset_v3(n_train=4800, n_rand=300, n_combo=300, n_comp=300, n_pairs=200):
    """v3: 4800 unique train/family (SEED3 streams disjoint from v1/v2),
    splits rand/combo/comp as v2 (mono/band1 train distribution = rand;
    mixed/band2 = combo; held names / n=9-10 = comp). SAT instances are
    conditioned on DPLL trace <= DPLL_CAP (resampled, see gen_sat_v3)."""
    data = []
    def add(family, split, inst):
        data.append(dict(family=family, split=split, **inst))
    rng_e = random.Random(SEED3 + 1)
    for split, pool, mode, cnt in [("train", TRAIN_NAMES, "mono", n_train),
                                   ("rand", TRAIN_NAMES, "mono", n_rand),
                                   ("combo", TRAIN_NAMES, "mixed", n_combo),
                                   ("comp", HELD_NAMES, None, n_comp)]:
        for _ in range(cnt):
            inst, _ = gen_ent(rng_e, pool, pred_mode=mode)
            add("ent", split, inst)
    for i in range(n_pairs):
        pool = TRAIN_NAMES if i % 2 == 0 else HELD_NAMES
        base, flip = gen_ent_pair(rng_e, pool)
        add("ent", "pair", base); add("ent", "pair", flip)
        data[-1]["meta"]["pair_id"] = i; data[-2]["meta"]["pair_id"] = i
        data[-1]["meta"]["pair_role"] = "flip"; data[-2]["meta"]["pair_role"] = "base"
    rng_s = random.Random(SEED3 + 2)
    for split, nrange, bands, cnt in [("train", [6, 7, 8], SAT_BAND1, n_train),
                                      ("rand", [6, 7, 8], SAT_BAND1, n_rand),
                                      ("combo", [6, 7, 8], SAT_BAND2, n_combo),
                                      ("comp", [9, 10], ((1.8, 2.6), (3.2, 4.0)), n_comp)]:
        for slot in range(cnt):
            add("sat", split, gen_sat_v3(rng_s, nrange, slot, bands[0], bands[1]))
    rng_k = random.Random(SEED3 + 3)
    for split, pool, mode, k, cnt in [("train", TRAIN_NAMES, "mono", 3, n_train),
                                      ("rand", TRAIN_NAMES, "mono", 3, n_rand),
                                      ("combo", TRAIN_NAMES, "mixed", 3, n_combo),
                                      ("comp", HELD_NAMES, None, 4, n_comp)]:
        for _ in range(cnt):
            add("kk", split, gen_kk(rng_k, pool, k, name_mode=mode))
    return data

def cmd_gen_v3(args):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = build_dataset_v3(getattr(args, "n_train_v3", 4800), args.n_rand, args.n_combo, args.n_comp, args.n_pairs)
    path = OUT / "data_v3.jsonl"
    with open(path, "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    stats = {}
    for r in data:
        key = f"{r['family']}/{r['split']}"
        stats.setdefault(key, Counter())
        lab = r["meta"].get("label") or ("KK" if r["family"] == "kk" else "?")
        stats[key][lab] += 1
        if r["family"] == "sat" and r["split"] == "train" and "dpll_lines" in r["meta"]:
            stats[key]["dpll_lines_max"] = max(stats[key]["dpll_lines_max"], r["meta"]["dpll_lines"])
    print(f"wrote {len(data)} instances -> {path} in {time.time()-t0:.1f}s")
    for k in sorted(stats): print(f"  {k}: {dict(stats[k])}")
    return data

def cmd_gen(args):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = build_dataset(args.n_train, args.n_rand, args.n_comp, args.n_pairs)
    path = OUT / "data.jsonl"
    with open(path, "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    stats = {}
    for r in data:
        key = f"{r['family']}/{r['split']}"
        stats.setdefault(key, Counter())
        lab = r["meta"].get("label") or ("KK" if r["family"] == "kk" else "?")
        stats[key][lab] += 1
        if r["family"] == "sat": stats[key][f"planted={r['meta']['planted']}"] += 1
        if r["family"] == "ent": stats[key][f"tmpl={r['meta']['tmpl']}"] += 1
    print(f"wrote {len(data)} instances -> {path} in {time.time()-t0:.1f}s")
    for k in sorted(stats):
        print(f"  {k}: {dict(stats[k])}")
    return data

# ---------------- checkers on model output ----------------
def parse_ent(pred):
    """-> (label or None, cert_idxs or 'NONE' or None)"""
    if not pred or pred[0] not in ("VALID", "INVALID"): return None, None
    label = pred[0]
    if len(pred) < 2 or pred[1] != "CERT": return label, "ABSENT"
    rest = pred[2:]
    if rest == ["NONE"]: return label, None
    idxs = []
    for t in rest:
        if t in IDXS: idxs.append(int(t[1:]))
        else: return label, "BAD"
    return label, idxs

def score_ent(meta, pred, arm):
    premises = [tuple(p) for p in meta["premises"]]; concl = tuple(meta["conclusion"])
    label, cert = parse_ent(pred)
    ans_ok = (label == meta["label"])
    cert_ok = False
    if arm == "cert" and label is not None and cert != "ABSENT" and cert != "BAD":
        cert_ok = ent_cert_valid(premises, concl, label, cert)
    return ans_ok, cert_ok, label

def parse_sat(pred, n):
    if not pred or pred[0] not in ("SAT", "UNSAT"): return None, None
    label = pred[0]
    if len(pred) < 2 or pred[1] != "CERT": return label, "ABSENT"
    rest = pred[2:]
    if rest == ["NONE"]: return label, None
    assign = [None] * n
    for t in rest:
        if t[:2] not in ("PV", "NV") or t[2:] not in [str(i) for i in range(n)]:
            return label, "BAD"
        v = int(t[2:])
        if assign[v] is not None: return label, "BAD"
        assign[v] = (t[0] == "P")
    if any(a is None for a in assign): return label, "BAD"
    return label, assign

def score_sat(meta, pred, arm):
    n = meta["n"]; clauses = [[(int(v), bool(s)) for (v, s) in cl] for cl in meta["clauses"]]
    label, cert = parse_sat(pred, n)
    gold_sat = meta["label"] == "SAT"
    sat_claim = (label == "SAT")
    assign_ok = sat_claim and isinstance(cert, list) and sat_verify(clauses, cert)
    if arm == "cert":
        ans_ok = assign_ok if sat_claim else (label == "UNSAT" and not gold_sat)
        cert_ok = (assign_ok if sat_claim else
                   (label == "UNSAT" and cert is None and not gold_sat))
    else:  # direct: correctness = label match with brute force; certificate n/a
        ans_ok = (label is not None and ((label == "SAT") == gold_sat))
        cert_ok = False
    return ans_ok, cert_ok, label, sat_claim, assign_ok

def parse_kk(pred, names):
    if not pred or pred[0] != "ASSIGN": return None, None
    assign = {}
    i = 1
    while i + 1 < len(pred) and pred[i] in names and pred[i + 1] in ("KNIGHT", "KNAVE"):
        if pred[i] in assign: return None, None
        assign[pred[i]] = (pred[i + 1] == "KNIGHT"); i += 2
    if set(assign) != set(names): return assign if assign else None, "BAD"
    cert = "ABSENT"
    if i < len(pred) and pred[i] == "CERT":
        cert = pred[i + 1:]
    return assign, cert

def score_kk(meta, pred, arm):
    names = meta["names"]; assign, cert = parse_kk(pred, names)
    gold = {k: bool(v) for k, v in meta["gold"].items()}
    ans_ok = (assign == gold)
    cert_ok = False
    if arm == "cert" and isinstance(assign, dict) and isinstance(cert, list):
        stmts = [tuple(s) for s in meta["statements"]]
        want = [f"Q{i}{'T' if kk_prop(kind, tgt, assign, sp, names) else 'F'}"
                for i, (sp, kind, tgt) in enumerate(stmts)]
        cert_ok = (cert == want and kk_consistent(assign, stmts, names))
    return ans_ok, cert_ok

# ---------------- v2 trace scorers ----------------
def score_ent_trace(meta, pred):
    """Replay STEP lines: STEP <fact3> FROM <refs I<i>|S<k>>++ <R1..R9>, then
    ANS <VALID|INVALID>. trace_ok = every step rule-licensed from earlier
    steps/premises AND verdict internally consistent (VALID => conclusion
    derived by the steps; INVALID => conclusion not derived by the steps).
    ans_ok = verdict == gold label."""
    premises = [tuple(p) for p in meta["premises"]]; concl = tuple(meta["conclusion"])
    if "ANS" not in pred: return False, False, None
    ai = pred.index("ANS")
    if ai + 1 >= len(pred) or ai + 2 != len(pred): return False, False, None
    verdict = pred[ai + 1]
    if verdict not in ("VALID", "INVALID"): return False, False, None
    ans_ok = (verdict == meta["label"])
    toks = pred[:ai]; derived = []; i = 0; ok = True
    while i < len(toks):
        if toks[i] != "STEP" or i + 4 >= len(toks): ok = False; break
        fact = tuple(toks[i + 1:i + 4])
        if toks[i + 4] != "FROM": ok = False; break
        j = i + 5; refs = []
        while j < len(toks) and toks[j] not in RULE_TOKENS:
            refs.append(toks[j]); j += 1
        if j >= len(toks) or not (1 <= len(refs) <= 2): ok = False; break
        rule = toks[j]; srcs = []
        for r in refs:
            if r in IDXS and int(r[1:]) < len(premises): srcs.append(premises[int(r[1:])])
            elif r in STEP_REFS and int(r[1:]) < len(derived): srcs.append(derived[int(r[1:])])
            else: ok = False; break
        if not ok: break
        if not ent_rule_applies(rule, srcs, fact): ok = False; break
        derived.append(fact); i = j + 1
    if ok and i != len(toks): ok = False
    if ok:
        reaches = concl in derived
        ok = reaches if verdict == "VALID" else not reaches
    return ans_ok, ok, verdict

def parse_assign_lits(rest, n):
    assign = [None] * n
    for t in rest:
        if t[:2] not in ("PV", "NV") or t[2:] not in [str(i) for i in range(n)]: return None
        v = int(t[2:])
        if assign[v] is not None: return None
        assign[v] = (t[0] == "P")
    return assign if all(a is not None for a in assign) else None

def score_sat_trace(meta, pred):
    """ASSIGN lits (CHK C<i> SATBY lit)* | (CHK C<i> FAIL) ANS <SAT|UNSAT>.
    SAT trace_ok: exactly one line per clause in input order, lit == first
    satisfied literal under claimed assignment. UNSAT trace_ok: single FAIL
    line whose clause is truly unsatisfied by the shown assignment
    (honest weak semantics; see gen_sat). ans_ok: SAT => assignment verifies;
    UNSAT => gold UNSAT."""
    n = meta["n"]; clauses = [[(int(v), bool(s)) for (v, s) in cl] for cl in meta["clauses"]]
    gold_sat = meta["label"] == "SAT"
    if not pred or pred[0] != "ASSIGN" or "ANS" not in pred: return False, False, None, False, False
    ai = pred.index("ANS")
    if ai + 1 >= len(pred) or ai + 2 != len(pred): return False, False, None, False, False
    verdict = pred[ai + 1]
    if verdict not in ("SAT", "UNSAT"): return False, False, None, False, False
    ci = pred.index("CHK") if "CHK" in pred[:ai] else None
    if ci is None: return False, False, verdict, verdict == "SAT", False
    assign = parse_assign_lits(pred[1:ci], n)
    sat_claim = (verdict == "SAT")
    assign_ok = bool(sat_claim and assign is not None and sat_verify(clauses, assign))
    ans_ok = assign_ok if sat_claim else (verdict == "UNSAT" and not gold_sat)
    trace_ok = False
    if assign is not None:
        body = pred[ci:ai]; lines = []
        j = 0; parse_ok = True
        while j < len(body):
            if body[j] != "CHK" or j + 2 >= len(body): parse_ok = False; break
            cref = body[j + 1]
            if cref not in CLAUSE_REFS: parse_ok = False; break
            idx = int(cref[1:])
            if body[j + 2] == "SATBY" and j + 3 < len(body):
                lines.append((idx, "SATBY", body[j + 3])); j += 4
            elif body[j + 2] == "FAIL":
                lines.append((idx, "FAIL", None)); j += 3
            else: parse_ok = False; break
        if parse_ok and j == len(body):
            if sat_claim:
                if [x[0] for x in lines] == list(range(len(clauses))) and all(x[1] == "SATBY" for x in lines):
                    trace_ok = all(
                        lines[i][2] == lit_tok(*next((v, s) for (v, s) in clauses[i] if assign[v] == s))
                        for i in range(len(clauses)) if any(assign[v] == s for (v, s) in clauses[i])) \
                        and len(lines) == len(clauses) and all(
                        any(assign[v] == s for (v, s) in clauses[i]) for i in range(len(clauses)))
            else:
                if len(lines) == 1 and lines[0][1] == "FAIL" and lines[0][0] < len(clauses):
                    cl = clauses[lines[0][0]]
                    trace_ok = not any(assign[v] == s for (v, s) in cl)
    return ans_ok, trace_ok, verdict, sat_claim, assign_ok

def score_kk_trace(meta, pred):
    """CAND <name role>* (EVAL <sp> <TRUE|FALSE> <kind> [<tgt>])* ASSIGN <name role>*.
    trace_ok: EVAL lines match input statements in order, truth == proposition
    value under CAND, final ASSIGN == CAND. ans_ok: final == gold."""
    names = meta["names"]; stmts = [tuple(s) for s in meta["statements"]]
    gold = {k: bool(v) for k, v in meta["gold"].items()}
    if not pred or pred[0] != "CAND": return False, False
    i = 1; cand = {}
    while i + 1 < len(pred) and pred[i] in names and pred[i + 1] in ("KNIGHT", "KNAVE"):
        if pred[i] in cand: return False, False
        cand[pred[i]] = (pred[i + 1] == "KNIGHT"); i += 2
    if set(cand) != set(names): return False, False
    trace_ok = True; si = 0
    while i < len(pred) and pred[i] == "EVAL":
        if si >= len(stmts) or i + 3 >= len(pred): return False, False
        sp, truth_tok, kind = pred[i + 1], pred[i + 2], pred[i + 3]
        tgt = None; adv = 4
        if kind in KK_NEEDS_OTHER:
            if i + 4 >= len(pred): return False, False
            tgt = pred[i + 4]; adv = 5
        gsp, gkind, gtgt = stmts[si]
        if (sp, kind, tgt) != (gsp, gkind, gtgt): trace_ok = False
        elif truth_tok not in ("TRUE", "FALSE") or (truth_tok == "TRUE") != kk_prop(gkind, gtgt, cand, gsp, names):
            trace_ok = False
        i += adv; si += 1
    if si != len(stmts): trace_ok = False
    if i >= len(pred) or pred[i] != "ASSIGN": return (False, False)
    i += 1; final = {}
    while i + 1 < len(pred) and pred[i] in names and pred[i + 1] in ("KNIGHT", "KNAVE"):
        if pred[i] in final: return False, False
        final[pred[i]] = (pred[i + 1] == "KNIGHT"); i += 2
    if i != len(pred) or set(final) != set(names): return False, False
    return (final == gold), bool(trace_ok and final == cand)

# ---------------- v3 scorers ----------------
def score_ent_trace3(meta, pred):
    """TRY phase (per premise, input order) then STEP replay then ANS.
    trace_ok = TRY lines correct vs step-used premise set (USED iff used;
    REJECTED iff unused and witness in premise[1:] and outside used-premise
    tokens + conclusion tokens) AND steps licensed AND verdict consistent."""
    premises = [tuple(p) for p in meta["premises"]]; concl = tuple(meta["conclusion"])
    if "ANS" not in pred: return False, False, None
    ai = pred.index("ANS")
    if ai + 1 >= len(pred) or ai + 2 != len(pred): return False, False, None
    verdict = pred[ai + 1]
    if verdict not in ("VALID", "INVALID"): return False, False, None
    ans_ok = (verdict == meta["label"])
    toks = pred[:ai]; i = 0; try_info = []
    while i < len(toks) and toks[i] == "TRY":
        if i + 5 >= len(toks) or toks[i + 1] not in IDXS: return ans_ok, False, verdict
        pidx = int(toks[i + 1][1:]); fact = tuple(toks[i + 2:i + 5]); tag = toks[i + 5]
        if tag == "USED":
            try_info.append((pidx, fact, True, None)); i += 6
        elif tag == "REJECTED" and i + 6 < len(toks):
            try_info.append((pidx, fact, False, toks[i + 6])); i += 7
        else: return ans_ok, False, verdict
    derived = []; used_by_steps = set(); ok = True
    while i < len(toks):
        if toks[i] != "STEP" or i + 4 >= len(toks): ok = False; break
        fact = tuple(toks[i + 1:i + 4])
        if toks[i + 4] != "FROM": ok = False; break
        j = i + 5; refs = []
        while j < len(toks) and toks[j] not in RULE_TOKENS:
            refs.append(toks[j]); j += 1
        if j >= len(toks) or not (1 <= len(refs) <= 2): ok = False; break
        rule = toks[j]; srcs = []
        for r in refs:
            if r in IDXS and int(r[1:]) < len(premises):
                srcs.append(premises[int(r[1:])]); used_by_steps.add(int(r[1:]))
            elif r in STEP_REFS and int(r[1:]) < len(derived): srcs.append(derived[int(r[1:])])
            else: ok = False; break
        if not ok: break
        if not ent_rule_applies(rule, srcs, fact): ok = False; break
        derived.append(fact); i = j + 1
    if ok and i != len(toks): ok = False
    if ok:
        reaches = concl in derived
        ok = reaches if verdict == "VALID" else not reaches
    if ok:
        if len(try_info) != len(premises): ok = False
        else:
            used_tokens = set()  # witness must be absent from USED premises only
            for j in used_by_steps: used_tokens |= set(premises[j])
            for pos, (pidx, fact, used, wit) in enumerate(try_info):
                if pidx != pos or fact != premises[pos]: ok = False; break
                if used and pos not in used_by_steps: ok = False; break
                if not used and (pos in used_by_steps or wit not in fact[1:] or wit in used_tokens): ok = False; break
    return ans_ok, ok, verdict

def score_sat_trace3(meta, pred):
    """Replay DPLL lines with a frame stack (DECIDE pushes, BACKTRACK pops
    frame+its UNITs, UNIT must be forced by some clause, CONFLICT clause
    must be falsified), then ASSIGN (SAT: must extend partial assignment
    and satisfy all) or ANS UNSAT with empty stack."""
    n = meta["n"]; clauses = [[(int(v), bool(s)) for (v, s) in cl] for cl in meta["clauses"]]
    gold_sat = meta["label"] == "SAT"
    if "ANS" not in pred: return False, False, None, False, False
    ai = pred.index("ANS")
    if ai + 1 >= len(pred) or ai + 2 != len(pred): return False, False, None, False, False
    verdict = pred[ai + 1]
    if verdict not in ("SAT", "UNSAT"): return False, False, None, False, False
    sat_claim = (verdict == "SAT")
    partial = {}; frames = []; level0 = []
    def parse_lit(t):
        if t[:2] not in ("PV", "NV") or t[2:] not in [str(i) for i in range(n)]: return None
        return int(t[2:]), (t[0] == "P")
    def forced(v, s):
        for cl in clauses:
            if (v, s) not in cl: continue
            if all(partial.get(v2, None) is not None and partial[v2] != s2
                   for (v2, s2) in cl if (v2, s2) != (v, s)) and partial.get(v) is None:
                return True
        return False
    toks = pred[:ai]; i = 0; ok = True; assign = None
    while i < len(toks):
        t = toks[i]
        if t in ("DECIDE", "UNIT"):
            if i + 1 >= len(toks): ok = False; break
            pl = parse_lit(toks[i + 1])
            if pl is None: ok = False; break
            v, s = pl
            if v in partial: ok = False; break
            if t == "DECIDE":
                frames.append([v])
            else:
                if not forced(v, s): ok = False; break
                (frames[-1] if frames else level0).append(v)
            partial[v] = s; i += 2
        elif t == "BACKTRACK":
            if not frames: ok = False; break
            for v in frames.pop(): partial.pop(v, None)
            i += 1
        elif t == "CONFLICT":
            if i + 1 >= len(toks) or toks[i + 1] not in CLAUSE_REFS: ok = False; break
            ci = int(toks[i + 1][1:])
            if ci >= len(clauses) or not all(partial.get(v) is not None and partial[v] != s for (v, s) in clauses[ci]):
                ok = False; break
            i += 2
        elif t == "ASSIGN":
            j = i + 1; rest = []
            while j < len(toks) and toks[j][:2] in ("PV", "NV"): rest.append(toks[j]); j += 1
            assign = parse_assign_lits(rest, n)
            if assign is None: ok = False
            i = j
            if i != len(toks): ok = False
            break
        else:
            ok = False; break
    assign_ok = bool(sat_claim and assign is not None and sat_verify(clauses, assign))
    ans_ok = assign_ok if sat_claim else (verdict == "UNSAT" and not gold_sat)
    trace_ok = False
    if ok:
        if sat_claim:
            trace_ok = assign_ok and all(partial[v] == assign[v] for v in partial)
        else:
            trace_ok = (assign is None and not frames)
    return ans_ok, trace_ok, verdict, sat_claim, assign_ok

def score_kk_trace3(meta, pred):
    """ELIM/KEEP lines must follow binary-counting candidate order; ELIM
    witness == first inconsistent statement idx; KEEP == unique consistent
    candidate; final ASSIGN == KEEP."""
    names = meta["names"]; stmts = [tuple(s) for s in meta["statements"]]
    gold = {k: bool(v) for k, v in meta["gold"].items()}
    k = len(names)
    if "ASSIGN" not in pred: return False, False
    ai = pred.index("ASSIGN")
    toks = pred[:ai]; i = 0; mask = (1 << k) - 1; keep_assign = None; ok = True
    while i < len(toks):
        tag = toks[i]
        if tag not in ("ELIM", "KEEP") or mask < 0: ok = False; break
        cand = {names[j]: bool((mask >> j) & 1) for j in range(k)}
        i += 1; line_ok = True
        for nm in names:
            if i + 1 >= len(toks) or toks[i] != nm or toks[i + 1] not in ("KNIGHT", "KNAVE") or (toks[i + 1] == "KNIGHT") != cand[nm]:
                line_ok = False; break
            i += 2
        if not line_ok: ok = False; break
        first_bad = next((si for si, (sp, kind, tgt) in enumerate(stmts)
                          if cand[sp] != kk_prop(kind, tgt, cand, sp, names)), None)
        if tag == "ELIM":
            if first_bad is None or i >= len(toks) or toks[i] != f"I{first_bad}": ok = False; break
            i += 1
        else:
            if first_bad is not None: ok = False; break
            keep_assign = cand
            if i != len(toks): ok = False; break
        mask -= 1
    if keep_assign is None: ok = False
    final = {}
    rest = pred[ai + 1:]
    j = 0
    while j + 1 < len(rest) and rest[j] in names and rest[j + 1] in ("KNIGHT", "KNAVE"):
        if rest[j] in final: return False, False
        final[rest[j]] = (rest[j + 1] == "KNIGHT"); j += 2
    if j != len(rest) or set(final) != set(names): return False, False
    return (final == gold), bool(ok and final == keep_assign)

def majority_baseline(family, records):
    if family == "kk":
        outs = Counter(tuple(r["out_direct"]) for r in records)
        return outs.most_common(1)[0][1] / len(records) if records else 0.0
    labs = Counter(r["meta"]["label"] for r in records)
    return max(labs.values()) / len(records) if records else 0.0

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d); self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.heads, self.d = heads, d
    def forward(self, x, padmask):
        h = self.ln1(x); B, L, _ = h.shape; nh, hd = self.heads, self.d // self.heads
        q, k, v = self.qkv(h).view(B, L, 3, nh, hd).permute(2, 0, 3, 1, 4)
        mask = torch.zeros(B, 1, L, L)
        pos = torch.arange(L).unsqueeze(0)
        mask = mask.masked_fill(pos.unsqueeze(0) > pos.unsqueeze(1), float("-inf"))
        mask = mask.masked_fill(padmask.view(B, 1, 1, L), float("-inf"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).reshape(B, L, -1)
        x = x + self.out(a)
        x = x + self.mlp(self.ln2(x))
        return x

class LM(nn.Module):
    def __init__(self, vocab, d=192, layers=4, heads=6):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        self.pos = nn.Embedding(MAXLEN, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
    def forward(self, ids):
        L = ids.shape[1]
        x = self.emb(ids) + self.pos(torch.arange(L).unsqueeze(0))
        padmask = (ids == PAD)
        for b in self.blocks: x = b(x, padmask)
        return self.head(self.ln(x))

def encode_seq(inp, out):
    prompt = [BOS] + [STOI[t] for t in inp] + [SEP]
    full = prompt + [STOI[t] for t in out] + [EOS]
    return full, len(prompt)

def make_batch(seqs, idxs):
    rows = [seqs[i][0] for i in idxs]; seps = [seqs[i][1] for i in idxs]
    m = max(len(r) for r in rows)
    arr = torch.full((len(rows), m), PAD, dtype=torch.long)
    for i, r in enumerate(rows): arr[i, :len(r)] = torch.tensor(r)
    return arr, seps

@torch.no_grad()
def generate(model, prompts, max_new=24, bs=64):
    model.eval(); preds = [None] * len(prompts)
    groups = {}
    for idx, p in enumerate(prompts): groups.setdefault(len(p), []).append(idx)
    for plen, idxs in groups.items():
        for s in range(0, len(idxs), bs):
            chunk = idxs[s:s + bs]
            seqs = [list(prompts[i]) for i in chunk]
            done = [False] * len(chunk); outs = [[] for _ in chunk]
            for _step in range(max_new):
                m = max(len(x) for x in seqs)
                arr = torch.full((len(chunk), m), PAD, dtype=torch.long)
                for i, x in enumerate(seqs): arr[i, :len(x)] = torch.tensor(x)
                logits = model(arr)
                nxts = [int(torch.argmax(logits[i, len(seqs[i]) - 1]).item()) for i in range(len(chunk))]
                for i in range(len(chunk)):
                    if not done[i]:
                        outs[i].append(nxts[i])
                        seqs[i].append(nxts[i])
                        if nxts[i] == EOS: done[i] = True
                    else:
                        seqs[i].append(EOS)
                if all(done): break
            for i, gi in enumerate(chunk):
                preds[gi] = outs[i]
    return preds

def train_model(arm_key, train_recs, steps, batch, lr, seed=99, ckpt_at=0, ckpt_fn=None, ckpt_out=None, model_ref=None):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    seqs = [encode_seq(r["input"], r[arm_key]) for r in train_recs]
    model = LM(len(VOCAB))
    if model_ref is not None: model_ref[0] = model
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(10, steps // 20)
    rng = random.Random(seed)
    order = list(range(len(seqs))); rng.shuffle(order)
    batches = []
    W = batch * 40
    for s in range(0, len(order), W):
        win = sorted(order[s:s + W], key=lambda i: len(seqs[i][0]))
        for b in range(0, len(win), batch): batches.append(win[b:b + batch])
    rng.shuffle(batches)
    def lr_at(step):
        if step < warm: return lr * (step + 1) / warm
        p = (step - warm) / max(1, steps - warm)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
    model.train(); t0 = time.time(); losses = []
    for step in range(steps):
        for g in opt.param_groups: g["lr"] = lr_at(step)
        idx = batches[step % len(batches)]
        if step % len(batches) == 0 and step > 0: rng.shuffle(batches)
        arr, seps = make_batch(seqs, idx)
        logits = model(arr)
        labels = arr[:, 1:].clone()
        mask = torch.zeros_like(labels, dtype=torch.bool)
        for i, sp in enumerate(seps):  # predict tokens from position sp onwards (0-based next-token shift)
            mask[i, sp - 1:arr.shape[1] - 1] = True
        mask &= (labels != PAD)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, len(VOCAB))[mask.reshape(-1)],
                               labels.reshape(-1)[mask.reshape(-1)])
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(loss.item())
        if ckpt_at and step + 1 == ckpt_at and ckpt_fn is not None:
            s = ckpt_fn()
            if ckpt_out is not None: ckpt_out.append(s)
            model.train()
        if (step + 1) % 200 == 0 or step == 0:
            print(f"  [{arm_key}] step {step+1}/{steps} loss {sum(losses[-100:])/len(losses[-100:]):.3f} {time.time()-t0:.0f}s", flush=True)
    wall = time.time() - t0
    print(f"  [{arm_key}] params={nparam} wall={wall:.0f}s final_loss={sum(losses[-100:])/max(1,len(losses[-100:])):.3f}", flush=True)
    return model, nparam, wall

def evaluate_arm(model, arm, family, records):
    prompts = [[BOS] + [STOI[t] for t in r["input"]] + [SEP] for r in records]
    pred_ids = generate(model, prompts, max_new=24)
    preds = [[VOCAB[i] for i in p if i != EOS] for p in pred_ids]
    res = dict(n=len(records), ans_ok=0, cert_ok_correct=0, cert_ok_wrong=0,
               n_correct=0, n_wrong=0, pred_labels=Counter(), sat_claims=0,
               sat_claim_assign_ok=0, sat_claim_true=0, preds=[])
    for r, pred in zip(records, preds):
        if family == "ent":
            ok, cok, lab = score_ent(r["meta"], pred, arm)
            res["pred_labels"][lab] += 1; extra = {}
        elif family == "sat":
            ok, cok, lab, claim, aok = score_sat(r["meta"], pred, arm)
            res["pred_labels"][lab] += 1
            if claim:
                res["sat_claims"] += 1
                if aok: res["sat_claim_assign_ok"] += 1
                if r["meta"]["label"] == "SAT": res["sat_claim_true"] += 1
            extra = dict(sat_claim=claim, assign_ok=aok)
        else:
            ok, cok = score_kk(r["meta"], pred, arm)
            extra = {}
        res["ans_ok"] += int(ok); res["n_correct"] += int(ok); res["n_wrong"] += int(not ok)
        if ok and cok: res["cert_ok_correct"] += 1
        if not ok and cok: res["cert_ok_wrong"] += 1
        res["preds"].append(dict(correct=bool(ok), cert_ok=bool(cok), pred=pred, **extra))
    return res

def evaluate_arm_v2(model, arm, family, records):
    max_new = {("ent", "trace"): 72, ("ent", "cert"): 24, ("sat", "trace"): 150,
               ("sat", "cert"): 24, ("kk", "trace"): 56, ("kk", "cert"): 24}[(family, arm)]
    prompts = [[BOS] + [STOI[t] for t in r["input"]] + [SEP] for r in records]
    pred_ids = generate(model, prompts, max_new=max_new)
    preds = [[VOCAB[i] for i in p if i != EOS] for p in pred_ids]
    res = dict(n=len(records), ans_ok=0, cert_ok_correct=0, cert_ok_wrong=0,
               n_correct=0, n_wrong=0, pred_labels=Counter(), sat_claims=0,
               sat_claim_assign_ok=0, sat_claim_true=0, preds=[])
    for r, pred in zip(records, preds):
        if family == "ent":
            if arm == "trace": ok, cok, lab = score_ent_trace(r["meta"], pred)
            else: ok, cok, lab = score_ent(r["meta"], pred, arm)
            res["pred_labels"][lab] += 1; extra = {}
        elif family == "sat":
            if arm == "trace": ok, cok, lab, claim, aok = score_sat_trace(r["meta"], pred)
            else: ok, cok, lab, claim, aok = score_sat(r["meta"], pred, arm)
            res["pred_labels"][lab] += 1
            if claim:
                res["sat_claims"] += 1
                if aok: res["sat_claim_assign_ok"] += 1
                if r["meta"]["label"] == "SAT": res["sat_claim_true"] += 1
            extra = dict(sat_claim=claim, assign_ok=aok)
        else:
            if arm == "trace": ok, cok = score_kk_trace(r["meta"], pred)
            else: ok, cok = score_kk(r["meta"], pred, arm)
            extra = {}
        res["ans_ok"] += int(ok); res["n_correct"] += int(ok); res["n_wrong"] += int(not ok)
        if ok and cok: res["cert_ok_correct"] += 1
        if not ok and cok: res["cert_ok_wrong"] += 1
        res["preds"].append(dict(correct=bool(ok), cert_ok=bool(cok), pred=pred, **extra))
    return res

def summarize(res):
    n = res["n"]
    out = dict(n=n, acc=res["ans_ok"] / n if n else 0.0,
               cert_valid_among_correct=(res["cert_ok_correct"] / res["n_correct"] if res["n_correct"] else None),
               cert_valid_when_wrong=(res["cert_ok_wrong"] / res["n_wrong"] if res["n_wrong"] else None),
               pred_label_dist={str(k): v for k, v in res["pred_labels"].items()})
    if res["sat_claims"]:
        out["sat_claim_n"] = res["sat_claims"]
        out["sat_claim_assign_verify_rate"] = res["sat_claim_assign_ok"] / res["sat_claims"]
        out["sat_claim_precision_true_sat"] = res["sat_claim_true"] / res["sat_claims"]
    return out

def load1():
    try: return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception: return 0.0

def cmd_selftest(args):
    data = build_dataset(60, 10, 10, 10)
    bad = 0; tot = 0
    for r in data:
        for arm, key in [("direct", "out_direct"), ("cert", "out_cert")]:
            tot += 1
            if r["family"] == "ent":
                ok, cok, _ = score_ent(r["meta"], r[key], arm)
                good = ok and (cok if arm == "cert" else True)
            elif r["family"] == "sat":
                ok, cok, *_ = score_sat(r["meta"], r[key], arm)
                good = ok and (cok if arm == "cert" else True)
            else:
                ok, cok = score_kk(r["meta"], r[key], arm)
                good = ok and (cok if arm == "cert" else True)
            if not good: bad += 1
    # perturbation checks: flipped certs must fail
    pert_bad = 0
    for r in data:
        if r["family"] == "ent" and r["meta"]["label"] == "VALID" and r["meta"]["cert"]:
            badcert = list(r["out_cert"]); badcert[2:] = badcert[3:]  # drop one index
            _, cok, _ = score_ent(r["meta"], badcert, "cert")
            pert_bad += int(cok)
    print(f"selftest: gold-output check {tot-bad}/{tot} pass; perturbed-cert false-valid {pert_bad}; examples ent/sat/kk ok")
    assert bad == 0 and pert_bad == 0
    print("SELFTEST PASS")

def cmd_train(args):
    ld = load1()
    print(f"load1 at launch: {ld:.2f} (gate <40)")
    if ld >= 40:
        print(f"NOT RUN: load1={ld:.2f} >= 40; queue-ready command: "
              f".venv/bin/python tools/logic_proto.py train --steps {args.steps}")
        return
    data = cmd_gen(args) if not (OUT / "data.jsonl").exists() else \
        [json.loads(l) for l in open(OUT / "data.jsonl")]
    results = dict(seed=SEED, steps=args.steps, batch=args.batch, lr=args.lr,
                   vocab=len(VOCAB), load1_launch=round(ld, 2), arms={}, wall_total=0.0)
    if getattr(args, "families", "") and (OUT / "results.json").exists():
        prev = json.loads((OUT / "results.json").read_text())
        results["arms"] = prev.get("arms", {})
        results["wall_total_prev"] = prev.get("wall_total")
    t_all = time.time()
    fams = [f.strip() for f in args.families.split(",") if f.strip()] if getattr(args, "families", "") else ["ent", "sat", "kk"]
    for family in fams:
        train_recs = [r for r in data if r["family"] == family and r["split"] == "train"]
        rand_recs = [r for r in data if r["family"] == family and r["split"] == "rand"]
        comp_recs = [r for r in data if r["family"] == family and r["split"] == "comp"]
        for arm, key in [("direct", "out_direct"), ("cert", "out_cert")]:
            print(f"== family={family} arm={arm} train={len(train_recs)} ==", flush=True)
            model, nparam, wall = train_model(key, train_recs, args.steps, args.batch, args.lr,
                                               seed=99 + (0 if family == "ent" else 1 if family == "sat" else 2))
            entry = dict(params=nparam, wall=round(wall, 1),
                         rand=summarize(evaluate_arm(model, arm, family, rand_recs)),
                         comp=summarize(evaluate_arm(model, arm, family, comp_recs)),
                         majority_rand=round(majority_baseline(family, rand_recs), 4),
                         majority_comp=round(majority_baseline(family, comp_recs), 4))
            print(f"  {family}/{arm}: rand acc={entry['rand']['acc']:.3f} comp acc={entry['comp']['acc']:.3f} "
                  f"maj rand={entry['majority_rand']:.3f} comp={entry['majority_comp']:.3f}", flush=True)
            if family == "ent":
                pair_recs = [r for r in data if r["family"] == "ent" and r["split"] == "pair"]
                pres = evaluate_arm(model, arm, family, pair_recs)
                by_pair = {}
                for r, p in zip(pair_recs, pres["preds"]):
                    by_pair.setdefault(r["meta"]["pair_id"], []).append(p["correct"])
                both = sum(1 for v in by_pair.values() if len(v) == 2 and all(v))
                entry["pair_consistency"] = both / len(by_pair) if by_pair else None
                entry["pair_acc"] = pres["ans_ok"] / len(pair_recs)
                print(f"  ent pair-consistency={entry['pair_consistency']:.3f} (n_pairs={len(by_pair)})", flush=True)
            results["arms"][f"{family}/{arm}"] = entry
            results["wall_total"] = round(time.time() - t_all, 1)
            (OUT / "results.json").write_text(json.dumps(results, indent=1))
            del model
    print(f"DONE wall_total={results['wall_total']}s -> {OUT/'results.json'}")

def cmd_selftest_v2(args):
    data = build_dataset_v2(60, 10, 10, 10, 10)
    bad = 0; tot = 0; pert_bad = 0; deriv_bad = 0
    for r in data:
        # vocab completeness for every token in every gold output
        for t in r["input"] + r["out_direct"] + r["out_cert"] + r["out_trace"]:
            assert t in STOI, f"token not in vocab: {t}"
        tot += 1
        if r["family"] == "ent":
            if set(ent_derive([tuple(p) for p in r["meta"]["premises"]])) != ent_closure([tuple(p) for p in r["meta"]["premises"]]):
                deriv_bad += 1
            ok, cok, _ = score_ent_trace(r["meta"], r["out_trace"])
            if not (ok and cok): bad += 1
            p2 = list(r["out_trace"]); p2[-1] = "INVALID" if p2[-1] == "VALID" else "VALID"
            _, cok2, _ = score_ent_trace(r["meta"], p2)
            pert_bad += int(cok2)
        elif r["family"] == "sat":
            ok, cok, *_ = score_sat_trace(r["meta"], r["out_trace"])
            if not (ok and cok): bad += 1
            p2 = list(r["out_trace"]); p2[-1] = "UNSAT" if p2[-1] == "SAT" else "SAT"
            _, cok2, *_ = score_sat_trace(r["meta"], p2)
            pert_bad += int(cok2)
            if r["meta"]["label"] == "SAT":  # flip first SATBY literal sign
                p3 = list(r["out_trace"]); ix = p3.index("SATBY") + 1
                p3[ix] = ("N" if p3[ix][0] == "P" else "P") + p3[ix][1:]
                _, cok3, *_ = score_sat_trace(r["meta"], p3)
                pert_bad += int(cok3)
        else:
            ok, cok = score_kk_trace(r["meta"], r["out_trace"])
            if not (ok and cok): bad += 1
            p2 = list(r["out_trace"]); ix = p2.index("EVAL") + 2
            p2[ix] = "FALSE" if p2[ix] == "TRUE" else "TRUE"
            _, cok2 = score_kk_trace(r["meta"], p2)
            pert_bad += int(cok2)
    print(f"selftest2: gold-trace check {tot-bad}/{tot} pass; derivation-set mismatches {deriv_bad}; perturbed-trace false-valid {pert_bad}; vocab={len(VOCAB)}")
    assert bad == 0 and pert_bad == 0 and deriv_bad == 0
    print("SELFTEST2 PASS")

def cmd_train_v2(args):
    ld = load1()
    print(f"load1 at launch: {ld:.2f} (gate <40)")
    if ld >= 40:
        print(f"NOT RUN: load1={ld:.2f} >= 40; queue-ready command: "
              f".venv/bin/python tools/logic_proto.py train2 --trace-steps {args.trace_steps} "
              f"--cert-steps {args.cert_steps} --wall-cap-min {args.wall_cap_min}")
        return
    if (OUT / "data_v2.jsonl").exists():
        data = [json.loads(l) for l in open(OUT / "data_v2.jsonl")]
    else:
        data = cmd_gen_v2(args)
    results = dict(version=2, seed=SEED2, vocab=len(VOCAB), load1_launch=round(ld, 2),
                   trace_steps=args.trace_steps, cert_steps=args.cert_steps,
                   wall_cap_min=args.wall_cap_min, arms={}, not_run=[], wall_total=0.0)
    if (OUT / "results_v2.json").exists():
        prev = json.loads((OUT / "results_v2.json").read_text())
        results["arms"] = prev.get("arms", {}); results["not_run"] = prev.get("not_run", [])
    t_all = time.time()
    plan = [("trace", "ent", args.trace_steps), ("trace", "kk", args.trace_steps),
            ("trace", "sat", args.trace_steps), ("cert", "ent", args.cert_steps),
            ("cert", "kk", args.cert_steps), ("cert", "sat", args.cert_steps)]
    fams = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else None
    arms_f = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None
    for arm, family, steps in plan:
        if fams and family not in fams: continue
        if arms_f and arm not in arms_f: continue
        key = f"{family}/{arm}"
        elapsed = time.time() - t_all
        if elapsed > args.wall_cap_min * 60:
            print(f"WALL CAP {args.wall_cap_min}min exceeded at {elapsed:.0f}s; {key} NOT RUN", flush=True)
            results["not_run"].append(dict(arm=key, reason=f"wall_cap_{args.wall_cap_min}min", elapsed_s=round(elapsed, 1)))
            (OUT / "results_v2.json").write_text(json.dumps(results, indent=1))
            continue
        recs = {s: [r for r in data if r["family"] == family and r["split"] == s]
                for s in ("train", "rand", "combo", "comp")}
        print(f"== v2 family={family} arm={arm} steps={steps} train={len(recs['train'])} ==", flush=True)
        ckpt_out = []
        def ckpt_fn(recs=recs, arm=arm, family=family):
            out = {}
            for s in ("rand", "combo", "comp"):
                out[s] = summarize(evaluate_arm_v2(model_ref[0], arm, family, recs[s][:150]))
            print(f"  [ckpt1200-sub150] " + " ".join(f"{s}={out[s]['acc']:.3f}" for s in out), flush=True)
            return out
        model_ref = [None]
        model, nparam, wall = train_model(f"out_{arm}", recs["train"], steps, args.batch, args.lr,
                                          seed=199 + (0 if family == "ent" else 1 if family == "sat" else 2),
                                          ckpt_at=1200 if (arm == "trace" and steps > 1200) else 0,
                                          ckpt_fn=ckpt_fn, ckpt_out=ckpt_out, model_ref=model_ref)
        entry = dict(params=nparam, wall=round(wall, 1), steps=steps)
        for s in ("rand", "combo", "comp"):
            entry[s] = summarize(evaluate_arm_v2(model, arm, family, recs[s]))
            entry[f"majority_{s}"] = round(majority_baseline(family, recs[s]), 4)
        if ckpt_out: entry["ckpt1200_sub150"] = ckpt_out[0]
        if family == "ent":
            pair_recs = [r for r in data if r["family"] == "ent" and r["split"] == "pair"]
            pres = evaluate_arm_v2(model, arm, family, pair_recs)
            by_pair = {}
            for r, p in zip(pair_recs, pres["preds"]):
                by_pair.setdefault(r["meta"]["pair_id"], []).append(p["correct"])
            both = sum(1 for v in by_pair.values() if len(v) == 2 and all(v))
            entry["pair_consistency"] = both / len(by_pair) if by_pair else None
            entry["pair_acc"] = pres["ans_ok"] / len(pair_recs)
        print(f"  {family}/{arm}: " + " ".join(f"{s}={entry[s]['acc']:.3f}(maj {entry[f'majority_{s}']:.3f})" for s in ("rand", "combo", "comp")), flush=True)
        results["arms"][key] = entry
        results["wall_total"] = round(time.time() - t_all, 1)
        (OUT / "results_v2.json").write_text(json.dumps(results, indent=1))
        del model
    print(f"DONE-V2 wall_total={results['wall_total']}s not_run={[x['arm'] for x in results['not_run']]} -> {OUT/'results_v2.json'}")

def evaluate_arm_v3(model, family, records):
    max_new = {"ent": 110, "sat": 220, "kk": 200}[family]
    prompts = [[BOS] + [STOI[t] for t in r["input"]] + [SEP] for r in records]
    pred_ids = generate(model, prompts, max_new=max_new)
    preds = [[VOCAB[i] for i in p if i != EOS] for p in pred_ids]
    res = dict(n=len(records), ans_ok=0, cert_ok_correct=0, cert_ok_wrong=0,
               n_correct=0, n_wrong=0, pred_labels=Counter(), sat_claims=0,
               sat_claim_assign_ok=0, sat_claim_true=0, preds=[])
    for r, pred in zip(records, preds):
        if family == "ent":
            ok, cok, lab = score_ent_trace3(r["meta"], pred)
            res["pred_labels"][lab] += 1; extra = {}
        elif family == "sat":
            ok, cok, lab, claim, aok = score_sat_trace3(r["meta"], pred)
            res["pred_labels"][lab] += 1
            if claim:
                res["sat_claims"] += 1
                if aok: res["sat_claim_assign_ok"] += 1
                if r["meta"]["label"] == "SAT": res["sat_claim_true"] += 1
            extra = dict(sat_claim=claim, assign_ok=aok)
        else:
            ok, cok = score_kk_trace3(r["meta"], pred)
            extra = {}
        res["ans_ok"] += int(ok); res["n_correct"] += int(ok); res["n_wrong"] += int(not ok)
        if ok and cok: res["cert_ok_correct"] += 1
        if not ok and cok: res["cert_ok_wrong"] += 1
        res["preds"].append(dict(correct=bool(ok), cert_ok=bool(cok), pred=pred, **extra))
    return res

def cmd_selftest_v3(args):
    data = build_dataset_v3(60, 10, 10, 10, 10)
    bad = 0; tot = 0; pert_bad = 0
    for r in data:
        for t in r["input"] + r["out_direct"] + r["out_cert"] + r["out_trace"] + r["out_trace3"]:
            assert t in STOI, f"token not in vocab: {t}"
        tot += 1
        if r["family"] == "ent":
            ok, cok, _ = score_ent_trace3(r["meta"], r["out_trace3"])
            if not (ok and cok): bad += 1
            p2 = list(r["out_trace3"]); p2[-1] = "INVALID" if p2[-1] == "VALID" else "VALID"
            _, cok2, _ = score_ent_trace3(r["meta"], p2); pert_bad += int(cok2)
        elif r["family"] == "sat":
            ok, cok, *_ = score_sat_trace3(r["meta"], r["out_trace3"])
            if not (ok and cok): bad += 1
            p2 = list(r["out_trace3"]); p2[-1] = "UNSAT" if p2[-1] == "SAT" else "SAT"
            _, cok2, *_ = score_sat_trace3(r["meta"], p2); pert_bad += int(cok2)
            if "UNIT" in r["out_trace3"]:
                p3 = list(r["out_trace3"]); ix = p3.index("UNIT") + 1
                p3[ix] = ("N" if p3[ix][0] == "P" else "P") + p3[ix][1:]
                _, cok3, *_ = score_sat_trace3(r["meta"], p3); pert_bad += int(cok3)
        else:
            ok, cok = score_kk_trace3(r["meta"], r["out_trace3"])
            if not (ok and cok): bad += 1
            p2 = list(r["out_trace3"])
            if "ELIM" in p2:  # bump first witness idx (after ELIM + 2k role toks)
                wix = p2.index("ELIM") + 1 + 2 * len(r["meta"]["names"])
                p2[wix] = f"I{(int(p2[wix][1:]) + 1) % max(2, len(r['meta']['statements']))}"
            else:  # all-knight gold: first line is KEEP; retagging breaks it
                p2[0] = "ELIM"
            _, cok2 = score_kk_trace3(r["meta"], p2); pert_bad += int(cok2)
    print(f"selftest3: gold-trace3 check {tot-bad}/{tot} pass; perturbed false-valid {pert_bad}; vocab={len(VOCAB)}")
    assert bad == 0 and pert_bad == 0
    print("SELFTEST3 PASS")

def cmd_train_v3(args):
    ld = load1()
    print(f"load1 at launch: {ld:.2f} (gate <40)")
    if ld >= 40:
        print(f"NOT RUN: load1={ld:.2f} >= 40; queue-ready command: "
              f".venv/bin/python tools/logic_proto.py train3 --steps {args.trace_steps} --wall-cap-min {args.wall_cap_min}")
        return
    if (OUT / "data_v3.jsonl").exists():
        data = [json.loads(l) for l in open(OUT / "data_v3.jsonl")]
    else:
        data = cmd_gen_v3(args)
    results = dict(version=3, seed=SEED3, vocab=len(VOCAB), load1_launch=round(ld, 2),
                   steps=args.trace_steps, wall_cap_min=args.wall_cap_min, arms={}, not_run=[], wall_total=0.0)
    if (OUT / "results_v3.json").exists():
        prev = json.loads((OUT / "results_v3.json").read_text())
        results["arms"] = prev.get("arms", {}); results["not_run"] = prev.get("not_run", [])
    t_all = time.time()
    fams = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else ["ent", "kk", "sat"]
    for family in fams:
        key = f"{family}/trace3"
        elapsed = time.time() - t_all
        if elapsed > args.wall_cap_min * 60:
            print(f"WALL CAP {args.wall_cap_min}min exceeded at {elapsed:.0f}s; {key} NOT RUN", flush=True)
            results["not_run"].append(dict(arm=key, reason=f"wall_cap_{args.wall_cap_min}min", elapsed_s=round(elapsed, 1)))
            (OUT / "results_v3.json").write_text(json.dumps(results, indent=1))
            continue
        recs = {s: [r for r in data if r["family"] == family and r["split"] == s]
                for s in ("train", "rand", "combo", "comp")}
        print(f"== v3 family={family} arm=trace3 steps={args.trace_steps} train={len(recs['train'])} ==", flush=True)
        model, nparam, wall = train_model("out_trace3", recs["train"], args.trace_steps, args.batch, args.lr,
                                          seed=299 + (0 if family == "ent" else 1 if family == "sat" else 2))
        entry = dict(params=nparam, wall=round(wall, 1), steps=args.trace_steps)
        for s in ("rand", "combo", "comp"):
            entry[s] = summarize(evaluate_arm_v3(model, family, recs[s]))
            entry[f"majority_{s}"] = round(majority_baseline(family, recs[s]), 4)
        if family == "ent":
            pair_recs = [r for r in data if r["family"] == "ent" and r["split"] == "pair"]
            pres = evaluate_arm_v3(model, family, pair_recs)
            by_pair = {}
            for r, p in zip(pair_recs, pres["preds"]):
                by_pair.setdefault(r["meta"]["pair_id"], []).append(p["correct"])
            both = sum(1 for v in by_pair.values() if len(v) == 2 and all(v))
            entry["pair_consistency"] = both / len(by_pair) if by_pair else None
            entry["pair_acc"] = pres["ans_ok"] / len(pair_recs)
        print(f"  {family}/trace3: " + " ".join(f"{s}={entry[s]['acc']:.3f}(maj {entry[f'majority_{s}']:.3f})" for s in ("rand", "combo", "comp")), flush=True)
        results["arms"][key] = entry
        results["wall_total"] = round(time.time() - t_all, 1)
        (OUT / "results_v3.json").write_text(json.dumps(results, indent=1))
        del model
    print(f"DONE-V3 wall_total={results['wall_total']}s not_run={[x['arm'] for x in results['not_run']]} -> {OUT/'results_v3.json'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "selftest", "train", "gen2", "selftest2", "train2", "gen3", "selftest3", "train3"])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-rand", type=int, default=300)
    ap.add_argument("--n-comp", type=int, default=300)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--families", type=str, default="")
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--n-combo", type=int, default=300)
    ap.add_argument("--n-train-v2", type=int, default=2400)
    ap.add_argument("--n-train-v3", type=int, default=4800)
    ap.add_argument("--trace-steps", type=int, default=2400)
    ap.add_argument("--cert-steps", type=int, default=1200)
    ap.add_argument("--wall-cap-min", type=int, default=180)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.cmd == "gen": cmd_gen(args)
    elif args.cmd == "selftest": cmd_selftest(args)
    elif args.cmd == "gen2": cmd_gen_v2(args)
    elif args.cmd == "selftest2": cmd_selftest_v2(args)
    elif args.cmd == "train2": cmd_train_v2(args)
    elif args.cmd == "gen3": cmd_gen_v3(args)
    elif args.cmd == "selftest3": cmd_selftest_v3(args)
    elif args.cmd == "train3": cmd_train_v3(args)
    else: cmd_train(args)

if __name__ == "__main__":
    main()
