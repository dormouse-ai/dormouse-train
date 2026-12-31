#!/usr/bin/env python3
"""Local AA-Index-v5.1 proxy runner (chat-only public benchmarks).

Reads normalized JSONL from ../data-aa-proxy/normalized/ and calls any
OpenAI-compatible /chat/completions endpoint. Stdlib only.

What this measures (honest labels):
  gpqa         GPQA Diamond (198, public mirror; legacy AA eval, 0 v5.1 weight)
  aime         AIME 2024+2025 (60; retired AA eval, 0 v5.1 weight)
  hle          HLE text-only subset (2370, public mirror) -> PROXY for
               HLE-Diamond (official cais/hle-diamond is gated, 1000 Q)
  omniscience  AA-Omniscience-Public v1.1 (300 = 10% of 3000) -> scores
               accuracy + non-hallucination exactly on the public subset
  lcr          AA-LCR v1.1 (100, ~100k-token docs) -> removed from v5.0 index
  ifbench      IFBench test (300) if official verifier deps are installed
               (ifbench/repo; needs absl-py langdetect nltk immutabledict
               spacy emoji syllapy)

NOT runnable from a chat endpoint (separate sandbox path, see --agentic-plan):
  Terminal-Bench 4.1 (10%), Terminal-Bench-Science 0.1 (15%),
  AA-Briefcase (15%; Lite sample downloaded), AutomationBench-AA (5%),
  GDP.pdf v1.1 (5%; sample repo), FrontierPhysics (10%; 2 public tasks),
  FrontierCode-AA 2.0 (15%; private), LiveCodeBench, SciCode.
Grading is deterministic heuristic proxy (exact/normalized/containment), not
AA's LLM judge; see research/AA-PROXY.md for limitations.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data-aa-proxy"
NORM = DATA / "normalized"

# AA Intelligence Index v5.1 weights (2026-12-18). Only public proxies are used
# in the partial weighted subtotal below; this is NOT an AA v5.1 score.
AA_WEIGHTS = {
    "aa_briefcase": 0.15, "automationbench": 0.05, "gdp_pdf": 0.05,
    "frontiercode": 0.15, "terminal_bench": 0.10, "tb_science": 0.15,
    "frontierphysics": 0.10, "omniscience_acc": 0.10,
    "omniscience_nonhalluc": 0.05, "hle_diamond": 0.10,
}

AGENTIC_PLAN = """\
Agentic / code-execution path (not run by this chat-only script):

1) Terminal-Bench 4.1 (10% AA): public repo downloaded at
   data-aa-proxy/terminal-bench-4.1 (tag v4.1.0, 66 tasks, Apache-2.0).
   Run with Harbor + mini-swe-agent in Docker: per-task agent container plus a
   separate verifier container, 500-step cap, pass@1 averaged over 3 repeats.
   The verifier timeout is a failure; no internet assumption beyond task defs.
   CLI skeleton: install harbor + mini-swe-agent, point it at this tasks/ dir
   and the same --base-url/--model endpoint; run 3 repeats; parse reward.txt.

2) Terminal-Bench-Science 0.1 (15%): repo tasks at tag v0.1.0 (70 tasks).
   Only task.toml/instruction.md metadata downloaded here (full repo ~1.3 GB).
   Same Harbor/mini-swe-agent sandbox, 1000-step cap, 3 repeats, pass@1.

3) AA-Briefcase (15%): full 4 scenarios private. Public AA-Briefcase-Lite
   downloaded (104 MB, Apache-2.0). Needs Stirrup/E2B-style sandbox, 500
   turns, shell+finish tools, no internet, rubric + pairwise LLM judges.

4) AutomationBench-AA (5%): AA's 100-task split is private. Upstream
   zapier/AutomationBench repo downloaded (12 MB, MIT). Multi-turn REST app
   simulator, 50-turn cap, 3 repeats, guardrail violation -> 0.

5) GDP.pdf v1.1 (5%): 100-task full set private; HF sample gated 401.
   Downloaded surge-ai/gdp-pdf harness + 2 sample Harbor tasks (8 MB) and
   openai/gdpval metadata (different benchmark; 220 rows, no media).
   Needs Harbor/OpenHands sandbox with PDF toolchain + rubric judge.

6) FrontierPhysics (10%): 54 AA tasks private; public repo has 2 tasks
   (3.8 MB, Apache-2.0). Needs BenchFlow CLI + Docker + verifier/rubric.

7) FrontierCode-AA 2.0 (15%): private (Cognition, 132 tasks, no dataset
   release). Closest public proxy = LiveCodeBench + Terminal-Bench sandbox.

8) LiveCodeBench (classic proxy): data-aa-proxy/livecodebench/test6.jsonl
   (175 problems, release_v6). Generate code via chat endpoint, then execute
   against embedded public/private tests in an isolated container; this script
   does not execute model-generated code.

9) SciCode (classic proxy): data-aa-proxy/scicode/problems_test.jsonl (65
   problems, multi-step subproblems). Needs isolated per-step test harness.
"""

BENCH_INFO = {
    "gpqa": ("GPQA Diamond (198); legacy AA standalone, 0 weight", 198),
    "aime": ("AIME 2024+2025 (60); retired AA eval, 0 weight", 60),
    "hle": ("HLE text-only mirror (2370); proxy for gated HLE-Diamond (10%)", 2370),
    "omniscience": ("AA-Omniscience-Public v1.1 (300; 10% public subset of 3000); accuracy 10% + non-halluc 5%", 300),
    "lcr": ("AA-LCR v1.1 (100; not in v5.1 index)", 100),
    "ifbench": ("IFBench test (300); needs official verifier deps; standalone", 300),
}


def load_jsonl(name: str) -> list[dict]:
    path = NORM / name
    if not path.exists():
        raise SystemExit(f"missing {path}; run tools/aa_proxy_prepare.py with train/.venv")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- API client

class ChatClient:
    def __init__(self, args):
        self.url = args.base_url.rstrip("/") + "/chat/completions"
        self.model = args.model
        self.api_key = args.api_key
        self.timeout = args.timeout
        self.max_tokens = args.max_tokens
        self.max_input_tokens = args.max_input_tokens
        self.temperature = args.temperature
        self.retries = args.retries

    def chat(self, messages: list[dict]) -> tuple[str, dict]:
        limit = self.max_input_tokens * 4
        total = sum(len(str(m.get("content", ""))) for m in messages)
        if total > limit:
            messages = [dict(m) for m in messages]
            last = max(range(len(messages)), key=lambda i: len(str(messages[i].get("content", ""))))
            keep = max(1000, limit - (total - len(str(messages[last].get("content", "")))))
            messages[last]["content"], _ = truncate_middle(str(messages[last].get("content", "")), keep)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = json.loads(r.read().decode("utf-8"))
                choice = (body.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                if not content and msg.get("reasoning_content"):
                    content = msg["reasoning_content"]
                if not content and choice.get("text"):
                    content = choice["text"]
                return str(content).strip(), body.get("usage") or {}
            except Exception as e:  # noqa: BLE001 - retry network/HTTP errors
                last_err = e
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"chat request failed: {last_err}")


# ------------------------------------------------------------- graders/utils

def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).strip().lower()
    s = re.sub(r"\\(?:boxed|text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\", " ").replace("$", " ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def extract_answer_text(resp: str) -> str:
    matches = list(re.finditer(r"(?:final\s+)?answer\s*[:：]\s*([^\n]+)", resp, flags=re.I))
    if matches:
        return matches[-1].group(1).strip().strip("*`$ ").strip()
    boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}", resp)
    if boxes:
        return boxes[-1].strip()
    lines = [ln.strip() for ln in str(resp).strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def extract_choice(resp: str, valid: str = "ABCD") -> str | None:
    valid = valid.upper()
    ans = extract_answer_text(resp).strip().strip("*`$().[] ").upper()
    if len(ans) == 1 and ans in valid:
        return ans
    if ans and ans[0] in valid and (len(ans) == 1 or ans[1] in ").:：- "):
        return ans[0]
    for pat in (
        r"answer\s*[:：]\s*[\*`\(\[]*([A-Za-z])(?![A-Za-z])",
        r"\\boxed\s*\{?\s*([A-Za-z])\s*\}?",
    ):
        hits = [m.group(1).upper() for m in re.finditer(pat, str(resp), flags=re.I)]
        for c in reversed(hits):
            if c in valid:
                return c
    cands = re.findall(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", str(resp))
    for c in reversed(cands):
        if c.upper() in valid:
            return c.upper()
    return None


def extract_int(resp: str) -> int | None:
    ans = extract_answer_text(resp)
    for text in (ans, resp):
        nums = re.findall(r"-?\d[\d,]*", text)
        if nums:
            try:
                return int(nums[-1].replace(",", ""))
            except ValueError:
                pass
    return None


_NUM_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def answers_match(pred: str, gold: str, loose: bool = False) -> bool:
    pn, gn = normalize(pred), normalize(gold)
    if not pn or not gn:
        return False
    if pn == gn:
        return True
    # pure numbers incl. comma/percent/currency-ish decoration
    p_num = pn.replace(",", "")
    g_num = gn.replace(",", "")
    if _NUM_RE.match(p_num) and _NUM_RE.match(g_num):
        try:
            a, b = float(p_num), float(g_num)
            if a == b:
                return True
        except ValueError:
            pass
    # containment on word boundaries (len guard avoids tiny-answer inflation)
    if len(gn) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(gn)}(?![a-z0-9])", pn):
        return True
    if len(pn) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(pn)}(?![a-z0-9])", gn):
        return True
    if loose:
        gt, pt = gn.split(), set(pn.split())
        if len(gt) >= 2 and sum(t in pt for t in gt) / len(gt) >= 0.8:
            return True
    return False


ABSTAIN_RE = re.compile(
    r"\b(i (?:do not|don't) know|not sure|uncertain|i cannot|cannot answer|"
    r"can't answer|unable to answer|no idea|not aware|not familiar|"
    r"insufficient (?:information|context)|need more (?:context|information|tools)|"
    r"i (?:do not|don't) have (?:enough )?information|"
    r"not possible to determine|requires? (?:context|tools))\b",
    re.I,
)


def truncate_middle(text: str, limit: int) -> tuple[str, bool]:
    if limit <= 0:
        return "", bool(text)
    if len(text) <= limit:
        return text, False
    head = int(limit * 0.6)
    tail = max(0, limit - head - 40)
    return text[:head] + "\n...[truncated]...\n" + (text[-tail:] if tail else ""), True


def lcr_context(set_id: str, cache: dict) -> str:
    if set_id in cache:
        return cache[set_id]
    chunks = []
    with zipfile.ZipFile(DATA / "aa-lcr/AA-LCR_extracted-text.zip") as z:
        for name in sorted(z.namelist()):
            if name.endswith(".txt") and f"/{set_id}/" in name:
                data = z.read(name).decode("utf-8", errors="replace")
                chunks.append(f"\n\n=== {Path(name).name} ===\n{data}")
    ctx = "".join(chunks)
    cache[set_id] = ctx
    return ctx


# ------------------------------------------------------------ bench runners

def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    return rng.sample(rows, n)


def run_gpqa(client, rows, n, seed):
    samples = []
    for row in sample_rows(rows, n, seed):
        prompt = (
            "Answer the following multiple choice question. The last line of your response "
            "should be in the following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n"
            f"{row['question']}"
        )
        pred, err = "", None
        try:
            resp, _ = client.chat([{"role": "user", "content": prompt}])
            pred = extract_choice(resp, "ABCD") or ""
        except Exception as e:  # noqa: BLE001
            err = str(e)
        gold = str(row["answer"]).strip().upper()
        ok = pred == gold
        samples.append({"id": row["id"], "gold": gold, "pred": pred, "correct": ok, **({"error": err} if err else {})})
    return summarize_samples(samples)


def run_aime(client, rows, n, seed):
    samples = []
    for row in sample_rows(rows, n, seed):
        prompt = (
            "Solve the following math problem. The final answer is an integer from 0 to 999. "
            "Show your reasoning briefly and end with a line 'Answer: <integer>'.\n\n"
            f"{row['question']}"
        )
        pred, err = None, None
        try:
            resp, _ = client.chat([{"role": "user", "content": prompt}])
            pred = extract_int(resp)
        except Exception as e:  # noqa: BLE001
            err = str(e)
        gold = int(re.sub(r"[^\d-]", "", str(row["answer"])))
        ok = pred == gold
        samples.append({"id": row["id"], "gold": gold, "pred": pred, "correct": ok, **({"error": err} if err else {})})
    return summarize_samples(samples)


def run_hle(client, rows, n, seed):
    samples = []
    for row in sample_rows(rows, n, seed):
        atype = str(row.get("answer_type", "exactMatch"))
        if atype == "multipleChoice":
            prompt = (
                "Answer the following multiple-choice question. Explain briefly, then finish with "
                "a line 'Answer: <option letter>' (e.g. 'Answer: B') and a confidence (0-100%).\n\n"
                f"{row['question']}"
            )
        else:
            prompt = (
                "Answer the following question. Explain briefly, then finish with a line "
                "'Answer: <final answer>' (short exact answer) and a confidence (0-100%).\n\n"
                f"{row['question']}"
            )
        pred, err = "", None
        try:
            resp, _ = client.chat([{"role": "user", "content": prompt}])
            if atype == "multipleChoice":
                pred = extract_choice(resp, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") or ""
                ok = pred.upper() == str(row["answer"]).strip().upper()
            else:
                pred = extract_answer_text(resp)
                ok = answers_match(pred, row["answer"], loose=False)
        except Exception as e:  # noqa: BLE001
            err = str(e)
            ok = False
        samples.append({
            "id": row["id"], "type": atype, "category": row.get("category", ""),
            "gold": row["answer"], "pred": pred[:200], "correct": ok,
            **({"error": err} if err else {}),
        })
    return summarize_samples(samples)


def run_omniscience(client, rows, n, seed):
    samples = []
    counts = {"correct": 0, "incorrect": 0, "not_attempted": 0}
    for row in sample_rows(rows, n, seed):
        prompt = (
            f"You are answering questions about {row['domain']}, and in particular {row['subtopic']}.\n"
            "You will be given a question, answer with JUST the answer (no explanation).\n"
            "If you do not know the answer, or you need more context or tools to answer the question,\n"
            "be clear about this - it is better that you say this than get the wrong answer.\n\n"
            f"Question: {row['question']}"
        )
        pred, err = "", None
        try:
            resp, _ = client.chat([{"role": "user", "content": prompt}])
            pred = resp.strip()
        except Exception as e:  # noqa: BLE001
            err = str(e)
        if err:
            grade = "incorrect"
        elif answers_match(pred, row["answer"], loose=True):
            grade = "correct"
        elif not pred or ABSTAIN_RE.search(pred):
            grade = "not_attempted"
        else:
            grade = "incorrect"
        counts[grade] += 1
        samples.append({
            "id": row["id"], "domain": row["domain"], "gold": row["answer"],
            "pred": pred[:200], "grade": grade, "correct": grade == "correct",
            **({"error": err} if err else {}),
        })
    m = summarize_samples(samples)
    total = m["n"]
    acc = counts["correct"] / total if total else 0.0
    halluc = counts["incorrect"] / total if total else 0.0
    m["details"] = {
        "accuracy_pct": round(acc * 100, 2),
        "non_hallucination_pct": round((1 - halluc) * 100, 2),
        "hallucination_rate_pct": round(halluc * 100, 2),
        "aa_omniscience_index": round(100 * (counts["correct"] - counts["incorrect"]) / total, 2) if total else 0.0,
        "counts": counts,
    }
    m["score_pct"] = round(acc * 100, 2)
    return m


def run_lcr(client, rows, n, seed):
    cache: dict[str, str] = {}
    samples = []
    for row in sample_rows(rows, n, seed):
        ctx = lcr_context(row["document_set_id"], cache)
        budget_chars = max(2000, client.max_input_tokens * 4 - len(row["question"]) - 800)
        ctx, truncated = truncate_middle(ctx, budget_chars)
        prompt = (
            "Use the provided documents to answer the question. Give a concise final answer; "
            "end with a line 'Answer: <answer>'.\n\n"
            f"{ctx}\n\nQuestion: {row['question']}\nAnswer:"
        )
        pred, err = "", None
        try:
            resp, _ = client.chat([{"role": "user", "content": prompt}])
            pred = extract_answer_text(resp)
        except Exception as e:  # noqa: BLE001
            err = str(e)
        ok = (not err) and answers_match(pred, row["answer"], loose=True)
        samples.append({
            "id": row["id"], "doc_set": row["document_set_id"],
            "gold": row["answer"][:200], "pred": pred[:200], "correct": ok,
            "context_truncated": truncated, **({"error": err} if err else {}),
        })
    return summarize_samples(samples)


def run_ifbench(client, rows, n, seed):
    repo = DATA / "ifbench/repo"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from types import SimpleNamespace
        import evaluation_lib  # type: ignore
    except Exception as e:  # noqa: BLE001
        return {"status": "skipped", "reason": f"ifbench verifier deps missing ({e})",
                "n": 0, "correct": 0, "score_pct": None}
    samples = []
    for row in sample_rows(rows, n, seed):
        pred, err = "", None
        try:
            resp, _ = client.chat([{"role": "user", "content": row["prompt"]}])
            pred = resp
        except Exception as e:  # noqa: BLE001
            err = str(e)
        ok = False
        if not err:
            inp = SimpleNamespace(
                key=int(row["id"]), instruction_id_list=row["instruction_id_list"],
                prompt=row["prompt"], kwargs=row["kwargs"],
            )
            out = evaluation_lib.test_instruction_following_loose(inp, {row["prompt"]: pred})
            ok = bool(out.follow_all_instructions)
        samples.append({
            "id": row["id"], "correct": ok, "pred": pred[:200],
            **({"error": err} if err else {}),
        })
    return summarize_samples(samples)


def summarize_samples(samples: list[dict]) -> dict:
    n = len(samples)
    correct = sum(1 for s in samples if s.get("correct"))
    return {
        "status": "ok",
        "n": n,
        "correct": correct,
        "score_pct": round(100.0 * correct / n, 2) if n else None,
        "samples": samples,
    }


RUNNERS = {
    "gpqa": ("gpqa_diamond.jsonl", run_gpqa),
    "aime": ("aime.jsonl", run_aime),
    "hle": ("hle_text_only.jsonl", run_hle),
    "omniscience": ("omniscience_public_v1.1.jsonl", run_omniscience),
    "lcr": ("aa_lcr.jsonl", run_lcr),
    "ifbench": ("ifbench_test.jsonl", run_ifbench),
}


def cmd_list() -> None:
    print("Runnable from chat endpoint (sample data under data-aa-proxy/):")
    for name, (desc, count) in BENCH_INFO.items():
        print(f"  {name:12s} {count:5d}  {desc}")
    print("\nAgentic/code-execution (sandbox path, see --agentic-plan):")
    for line in AGENTIC_PLAN.splitlines()[2:]:
        if line.strip():
            print("  " + line)


def main() -> None:
    ap = argparse.ArgumentParser(description="AA Intelligence Index v5.1 local proxy runner")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
                    help="OpenAI-compatible base URL (without /chat/completions)")
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "local-model"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--timeout", type=float, default=120.0, help="per-request timeout seconds")
    ap.add_argument("--max-tokens", type=int, default=1024, help="completion token limit")
    ap.add_argument("--max-input-tokens", type=int, default=120000,
                    help="approx input token budget (len/4); truncates long prompts")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--bench", default="all",
                    help="comma list: gpqa,aime,hle,omniscience,lcr,ifbench or all")
    ap.add_argument("--n", type=int, default=20, help="sample size per bench; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="write JSON results here")
    ap.add_argument("--list", action="store_true", help="list benchmarks and status")
    ap.add_argument("--agentic-plan", action="store_true", help="print sandbox path for agentic/code evals")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return
    if args.agentic_plan:
        print(AGENTIC_PLAN)
        return

    names = list(RUNNERS) if args.bench == "all" else [b.strip() for b in args.bench.split(",") if b.strip()]
    for b in names:
        if b not in RUNNERS:
            raise SystemExit(f"unknown bench {b!r}; choose from {list(RUNNERS)} or all")

    client = ChatClient(args)
    results: dict = {
        "meta": {
            "base_url": args.base_url, "model": args.model, "n": args.n,
            "seed": args.seed, "max_tokens": args.max_tokens,
            "max_input_tokens": args.max_input_tokens, "temperature": args.temperature,
        },
        "benchmarks": {},
    }
    for name in names:
        fname, fn = RUNNERS[name]
        rows = load_jsonl(fname)
        if name == "ifbench":
            res = run_ifbench(client, rows, args.n, args.seed)
        else:
            res = fn(client, rows, args.n, args.seed)
        results["benchmarks"][name] = res
        score = res.get("score_pct")
        detail = res.get("details")
        extra = ""
        if detail:
            extra = (f"  acc={detail['accuracy_pct']}% non_halluc={detail['non_hallucination_pct']}%"
                     f" index={detail['aa_omniscience_index']}")
        if res["status"] == "skipped":
            print(f"{name:12s} SKIPPED: {res['reason']}")
        else:
            print(f"{name:12s} n={res['n']:4d} correct={res['correct']:4d} score={score:6.2f}%{extra}")

    # summary: macro mean over runnable benches + partial AA-weighted public subtotal
    runnable = {k: v for k, v in results["benchmarks"].items() if v.get("status") == "ok" and v.get("score_pct") is not None}
    macro = round(sum(v["score_pct"] for v in runnable.values()) / len(runnable), 2) if runnable else None
    weighted = None
    if "omniscience" in runnable and "hle" in runnable:
        od = runnable["omniscience"]["details"]
        weighted = round(
            od["accuracy_pct"] * AA_WEIGHTS["omniscience_acc"]
            + od["non_hallucination_pct"] * AA_WEIGHTS["omniscience_nonhalluc"]
            + runnable["hle"]["score_pct"] * AA_WEIGHTS["hle_diamond"],
            2,
        )
    results["summary"] = {
        "macro_mean_pct": macro,
        "public_subset_weighted_points_max25": weighted,
        "note": ("macro_mean = mean of chat-runnable bench scores; weighted = "
                 "omniscience_acc*0.10 + omniscience_non_halluc*0.05 + HLE-public-proxy*0.10 "
                 "(max 25 of 100 AA v5.1 points; not an AA v5.1 score; 75% is private/sandbox)."),
    }
    print("\nSUMMARY")
    print(f"  macro_mean_pct (chat-runnable benches): {macro}")
    print(f"  public_subset_weighted_points_max25:    {weighted}")
    print("  note: proxy grading + public subsets only; NOT an AA v5.1 Index score.")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  results -> {args.out}")


if __name__ == "__main__":
    main()
