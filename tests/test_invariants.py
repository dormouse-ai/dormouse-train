"""Three claims the artifacts must keep true, checked against the files, not the prose.

A published number with no file behind it is a number a jury can take apart. A
hand-written parameter count is a formula that drifts from the model it describes.
A run journal that does not name its own code cannot be rebuilt. Each test below
fails on a new violation; the allowed literals are named with their sources.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from dormouse_core.journal import Journal

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.train.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
#: The container checkout: `train/`, `train-frozen/` and the `wt/site` sibling.
CONTAINER = ROOT.parent
METRICS = CONTAINER / "wt" / "site" / "data" / "metrics.json"

#: A repo-relative file a `source` string names, with an optional `:15-19` or `@step`.
_SOURCE_FILE = re.compile(r"[A-Za-z0-9_][\w.-]*(?:/[\w.-]+)*\.(?:md|jsonl|json|toml|pt|bin|txt|py)")
#: A number with a sign-free body; the suffix is read only when no letter follows it.
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:[kKmMbB](?![A-Za-z]))?")
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _normalise(text: str) -> str:
    """Unify the notations the project uses for the same number."""
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
    #: `2.28x10¹⁸` and `10²⁵` are the same numbers as `2.28e18` and `1e25`.
    text = re.sub(
        r"[xx]\s*10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)",
        lambda m: "e" + m.group(1).translate(_SUPERSCRIPTS),
        text,
    )
    text = re.sub(
        r"10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: "1e" + m.group(1).translate(_SUPERSCRIPTS),
        text,
    )
    #: `4 384 119` and `100 000` are thousands separators, not two numbers.
    for _ in range(3):
        text = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", text)
    return text


def _numbers(text: str) -> set[float]:
    """Every numeric value in `text`, with separators and suffixes resolved."""
    values: set[float] = set()
    for token in _NUMBER.findall(_normalise(text)):
        suffix = token[-1].lower() if token[-1].isalpha() else ""
        if suffix:
            body = token[:-1]
            scale = {"k": 1e3, "m": 1e6, "b": 1e9}[suffix]
        else:
            body, scale = token, 1.0
        try:
            values.add(float(body.replace(",", "")) * scale)
        except ValueError:  # e.g. a bare `e` that was not part of a number
            continue
    return values


def _source_files(source: str) -> list[Path]:
    """The repo-relative files a `source` string names, whether or not they exist."""
    return [CONTAINER / name for name in _SOURCE_FILE.findall(source)]


def _corpus() -> set[float]:
    """Every number written in the project's own prose and configs."""
    files = sorted((ROOT / "research").glob("*.md"))
    files += sorted((ROOT / "configs").glob("*.toml"))
    values: set[float] = set()
    for path in files:
        values |= _numbers(path.read_text(encoding="utf-8", errors="ignore"))
    return values


#: A published value rounded from a measured one: literal -> (file, exact value).
#: Rounding is not a source; the exact number must still be in the file. The
#: cont_v2 journal is external to this container, so the checked-in quote of its
#: exact 0.885836 is the file this container can read.
ROUNDED = {
    "0.886": ("wt/site/deck/QA.md", "0.885836"),
}


def test_every_published_number_has_a_source() -> None:
    """Each `measured` row names an existing file, and a file holds the number."""
    if not METRICS.exists():
        pytest.skip(f"site checkout is absent at {METRICS}")
    entries = json.loads(METRICS.read_text(encoding="utf-8"))["entries"]
    measured = [entry for entry in entries if entry["status"] == "measured"]
    assert measured, "no measured entry to check"

    corpus = _corpus()
    for entry in measured:
        source = entry.get("source")
        assert isinstance(source, str) and source, f"{entry['id']}: no source"
        named = _source_files(source)
        existing = [path for path in named if path.exists()]
        assert existing, f"{entry['id']}: source names no existing file: {source!r}"

        #: The cited files are evidence too; a checkpoint is not, so its bytes do not count.
        for path in existing:
            if path.suffix in {".md", ".jsonl", ".json", ".toml", ".txt"}:
                corpus |= _numbers(path.read_text(encoding="utf-8", errors="ignore"))

    for entry in measured:
        value = str(entry["value"])
        missing = _numbers(value) - corpus
        for literal, (source, measured_value) in ROUNDED.items():
            if float(literal) not in missing:
                continue
            text = (CONTAINER / source).read_text(encoding="utf-8", errors="ignore")
            decimals = len(literal.partition(".")[2])
            assert float(measured_value) in _numbers(text), f"{measured_value} is not in {source}"
            assert round(float(measured_value), decimals) == float(literal), literal
            missing.discard(float(literal))
        assert not missing, f"{entry['id']}: {sorted(missing)} in no file: {value!r}"


PARAM_LITERAL = re.compile(r"\b1?\d{1,3},\d{3},\d{3}\b|\b\d{2,3},\d{3},\d{3}\b")

#: Every comma-grouped count is either a measured number with its file, or retired.
KNOWN_MEASURED = {
    "191,351,292": "configs/train138m.toml",
    "169,878,605": "research/ROUTER-INERT.md",
    "84,934,689": "research/ROUTER-INERT.md",
    "17,160,879": "research/ROUTER-INERT.md",
    "4,292,608": "research/ROUTER-INERT.md",
    "14,155,776": "research/ROUTER-INERT.md",
    "52,939,260": "research/ROUTER-INERT.md",
    "10,223,639": "configs/sft_agent_v2_lastblock.toml",
    "2,207,079": "configs/sft_merged.toml",
    "2,207,744": "configs/sft_merged.toml",
    "17,783,999": "research/PASS-IDENTITY-SUMMARY.md",
    "17,790,143": "research/PASS-IDENTITY-SUMMARY.md",
    "17,796,287": "research/PASS-IDENTITY-SUMMARY.md",
    "17,833,151": "research/PASS-IDENTITY-SUMMARY.md",
    "18,690,668": "research/SCRATCHPAD-AUDIT.md",
    "26,155,029": "research/DEMO-AUDIT.md",
    "3,141,973": "research/BENCHMARKS.md",
    "399,998,976": "research/BENCHMARKS.md",
    #: Experiment parameter counts reported in research/*.md; each entry names a
    #: config/report that states the literal.
    "1,179,908": "research/EXP-MSA2-RESULT.md",
    "1,376,256": "research/EXP-MSA2-RESULT.md",
    "1,671,232": "research/EXP-MSA2-RESULT.md",
    "1,769,472": "research/EXP-ATTNRES-ALT-RESULT.md",
    "1,770,120": "research/EXP-ATTNRES-ALT-RESULT.md",
    "2,097,152": "research/EXP-NGRAM-PLE-PLAN.md",
    "2,105,344": "research/EXP-NGRAM-PLE-RESULT.md",
    "3,659,437": "research/EXP-ATTENTION-SDA.md",
    "3,737,437": "research/EXP-ATTENTION-SDA.md",
    "4,358,784": "research/EXP-RATE-DISTORTION-RESULT.md",
    "4,474,887": "research/EXP-ADAPTIVE-RESULT.md",
    "4,756,224": "research/EXP-ATTNRES-ALT-RESULT.md",
    "5,567,352": "research/EXP-ATTNRES-ALT-RESULT.md",
    "5,898,240": "research/EXP-SSB-PAL-RESULT.md",
    "8,388,608": "research/EXP-ACT-SCREEN-PLAN.md",
    "10,038,799": "research/EXP-RATE-DISTORTION-RESULT.md",
    "12,571,515": "research/EXP-LOOPS-SCREEN-RESULT.md",
    "12,573,822": "research/EXP-LOOPS-SCREEN-RESULT.md",
    "17,057,280": "research/EXP-HBS-FFN-RESULT.md",
    "19,026,436": "research/EXP-BINDER-RESULT.md",
    "19,141,120": "research/EXP-BINDER-RESULT.md",
    "19,149,312": "research/EXP-BINDER-RESULT.md",
    "19,152,896": "research/EXP-BINDER-RESULT.md",
    "19,153,412": "research/EXP-BINDER-RESULT.md",
    "19,161,088": "research/EXP-BINDER-RESULT.md",
    "19,253,763": "research/EXP-BINDER-RESULT.md",
    "19,255,808": "research/EXP-BINDER-RESULT.md",
    "19,280,388": "research/EXP-BINDER-RESULT.md",
    "19,288,580": "research/EXP-BINDER-RESULT.md",
    "19,425,280": "research/EXP-BINDER-RESULT.md",
    "19,505,152": "research/EXP-BINDER-RESULT.md",
    "19,531,776": "research/EXP-BINDER-RESULT.md",
    "19,539,968": "research/EXP-BINDER-RESULT.md",
    "25,438,208": "research/EXP-BLOCKDIFF-RESULT.md",
    "25,441,792": "research/EXP-ACT-SCREEN-PLAN.md",
    "25,445,888": "research/EXP-BLOCKDIFF-RESULT.md",
    "25,445,952": "research/EXP-INDUCTION-RESULT.md",
    "28,574,720": "research/EXP-HBS-FFN-RESULT.md",
    "30,320,720": "research/EXP-LATENTMOE-RESULT.md",
    "31,002,748": "research/EXP-LATENTMOE-RESULT.md",
    "31,500,412": "research/EXP-LATENTMOE-RESULT.md",
    "31,546,492": "research/EXP-SGTOP1-RESULT.md",
    "31,684,732": "research/EXP-SGTOP1-RESULT.md",
    "32,090,192": "research/EXP-LATENTMOE-RESULT.md",
    "33,554,432": "research/EXP-NGRAM-PLE-RESULT.md",
    "33,834,496": "research/EXP-ACT-SCREEN-RESULT.md",
    "33,838,087": "research/EXP-ADAPTIVE-SCREEN-PLAN.md",
    "35,325,008": "research/EXP-LATENTMOE-PLAN.md",
    "35,336,594": "research/EXP-LATENTMOE-RESULT.md",
    "35,629,136": "research/EXP-LATENTMOE-RESULT.md",
    "35,926,418": "research/EXP-LATENTMOE-RESULT.md",
    "35,933,264": "research/EXP-LATENTMOE-PLAN.md",
    "35,939,840": "research/EXP-NGRAM-PLE-RESULT.md",
    "36,963,328": "research/EXP-HBS-FFN-RESULT.md",
    "38,581,394": "research/EXP-LATENTMOE-RESULT.md",
    "38,587,472": "research/EXP-LATENTMOE-PLAN.md",
    "39,168,080": "research/EXP-LATENTMOE-PLAN.md",
    "39,171,218": "research/EXP-LATENTMOE-RESULT.md",
    "42,707,024": "research/EXP-HBS-FFN-RESULT.md",
    "43,051,264": "research/EXP-RATE-DISTORTION-RESULT.md",
    "46,840,466": "research/EXP-LATENTMOE-RESULT.md",
    "46,854,224": "research/EXP-LATENTMOE-PLAN.md",
    "47,430,290": "research/EXP-LATENTMOE-RESULT.md",
    "47,434,832": "research/EXP-LATENTMOE-PLAN.md",
    "53,740,544": "research/EXP-HBS-FFN-RESULT.md",
    "63,940,688": "research/EXP-HBS-FFN-RESULT.md",
    "81,491,343": "research/EXP-SGTOP1-RESULT.md",
    "81,702,543": "research/EXP-SGTOP1-RESULT.md",
    "84,755,343": "research/EXP-SGTOP1-RESULT.md",
    "97,455,921": "research/ACTSTORE-2B-2026-12-26.md",
    "106,408,016": "research/EXP-HBS-FFN-RESULT.md",
    "142,886,400": "research/EXP-HBS-FFN-RESULT.md",
    "191,351,932": "research/EXP-HBS-FFN-RESULT.md",
    "191,934,619": "research/EXP-SGTOP1-RESULT.md",
    "192,526,555": "research/EXP-LATENTMOE-RESULT.md",
    "193,498,557": "research/EXP-VERIFIER-RESULT.md",
    "193,710,427": "research/EXP-SGTOP1-RESULT.md",
    "195,733,756": "research/EXP-ATTENTION-SDA.md",
    "196,108,156": "research/EXP-ATTENTION-SDA.md",
    "202,349,103": "research/EXP-LOOPS-SCREEN-RESULT.md",
    "202,351,410": "research/EXP-LOOPS-SCREEN-RESULT.md",
    "202,553,777": "research/EXP-ATTNRES-ALT-RESULT.md",
    "203,143,731": "research/EXP-MSA2-RESULT.md",
    "203,733,685": "research/EXP-MSA2-RESULT.md",
    "204,323,897": "research/EXP-ATTNRES-ALT-RESULT.md",
    "207,310,001": "research/EXP-ATTNRES-ALT-RESULT.md",
    "208,121,129": "research/EXP-ATTNRES-ALT-RESULT.md",
    "218,103,808": "research/EXP-HBS-FFN-RESULT.md",
    "256,227,547": "research/EXP-LATENTMOE-RESULT.md",
    "268,435,456": "research/EXP-NGRAM-PLE-RESULT.md",
    "302,269,952": "research/EXP-NGRAM-PLE-RESULT.md",
    "304,375,296": "research/EXP-NGRAM-PLE-RESULT.md",
    "335,854,769": "research/EXP-LATENTMOE-RESULT.md",
    "373,015,025": "research/EXP-LATENTMOE-RESULT.md",
    "373,817,344": "research/EXP-HBS-FFN-RESULT.md",
    "423,538,688": "research/EXP-LATENTMOE-RESULT.md",
    "602,098,176": "research/EXP-RATE-DISTORTION-RESULT.md",
    "638,436,593": "research/EXP-LATENTMOE-RESULT.md",
    "649,638,543": "configs/train600m_run.toml",
    "650,850,789": "research/EXP-SGTOP1-RESULT.md",
    "651,914,817": "research/EXP-UPLOOP-RESULT.md",
    "652,082,277": "research/EXP-SGTOP1-RESULT.md",
    "654,545,253": "research/EXP-SGTOP1-RESULT.md",
    "659,547,023": "research/EXP-DRR-CGW-RESULT.md",
    "685,244,416": "research/EXP-HBS-FFN-RESULT.md",
    "715,702,961": "research/EXP-LATENTMOE-RESULT.md",
}

#: Comma-grouped counts that are not parameter counts at all. In
#: research/REPO-STRUCTURE.md, "1,021,212" is libavcodec's line count in the FFmpeg
#: row (:100), and "7,409,664" is bytes/token (:137; 2,503.9 tok/s x 7,409,664 B =
#: 18.55 GB/s). The rest are token/byte budgets, corpus and context counts,
#: liveness/routing counters, code line references, and regex prefixes of a
#: longer number (PARAM_LITERAL matches the first three comma groups).
KNOWN_NONPARAM = {
    "1,021,212": "research/REPO-STRUCTURE.md",
    "7,409,664": "research/REPO-STRUCTURE.md",
    #: Token/byte budgets, corpus/context counts and liveness counters:
    "1,054,420": "research/EXP-VERIFIER-RESULT.md",
    "1,068,363": "research/EXP-SGTOP1-RESULT.md",
    "1,172,552": "research/EXP-VERIFIER-RESULT.md",
    "1,359,956": "research/EXP-SGTOP1-RESULT.md",
    "1,394,712": "research/EXP-VERIFIER-RESULT.md",
    "1,504,833": "research/EXP-SGTOP1-RESULT.md",
    "1,590,186": "research/EXP-SGTOP1-RESULT.md",
    "1,638,400": "configs/train600m_smoke.toml",
    "1,831,117": "research/EXP-SGTOP1-RESULT.md",
    "1,950,329": "research/EXP-SGTOP1-RESULT.md",
    "2,005,818": "research/EXP-CPU-GATES-RESULT.md",
    "2,064,257": "research/EXP-SGTOP1-RESULT.md",
    "2,254,430": "research/EXP-SGTOP1-RESULT.md",
    "2,402,659": "research/EXP-SGTOP1-RESULT.md",
    "2,552,240": "research/EXP-SGTOP1-RESULT.md",
    "2,815,594": "research/EXP-SGTOP1-RESULT.md",
    "3,019,923": "research/EXP-SGTOP1-RESULT.md",
    "3,563,542": "research/EXP-LATENTMOE-RESULT.md",
    "3,596,177": "research/EXP-SGTOP1-RESULT.md",
    "3,729,101": "research/EXP-CGW-RESULT.md",
    "3,845,472": "research/EXP-LATENTMOE-RESULT.md",
    "3,854,967": "research/EXP-ECRD-RESULT.md",
    "4,194,304": "research/EXP-VERIFIER-RESULT.md",
    "4,660,143": "research/EXP-SGTOP1-RESULT.md",
    "4,734,476": "research/EXP-SGTOP1-RESULT.md",
    "4,997,015": "research/EXP-SGTOP1-RESULT.md",
    "5,611,278": "research/EXP-SGTOP1-RESULT.md",
    "6,553,600": "research/EXP-LATENTMOE-RESULT.md",
    "6,653,944": "research/EXP-SGTOP1-RESULT.md",
    "7,662,963": "research/EXP-SGTOP1-RESULT.md",
    "7,668,064": "research/EXP-SGTOP1-RESULT.md",
    "7,737,825": "research/EXP-SGTOP1-RESULT.md",
    "7,790,437": "research/EXP-SGTOP1-RESULT.md",
    "8,192,000": "research/EXP-LATENTMOE-RESULT.md",
    "8,468,712": "research/EXP-ECRD-RESULT.md",
    "8,688,104": "research/EXP-SGTOP1-RESULT.md",
    "8,814,284": "research/EXP-SGTOP1-RESULT.md",
    "9,112,556": "research/EXP-LATENTMOE-RESULT.md",
    "9,181,831": "research/EXP-SGTOP1-RESULT.md",
    "9,583,958": "research/EXP-SGTOP1-RESULT.md",
    "12,417,943": "research/EXP-CGW-RESULT.md",
    "14,568,927": "research/EXP-CGW-RESULT.md",
    "18,904,873": "research/EXP-CGW-RESULT.md",
    "18,955,232": "research/EXP-CPU-GATES-RESULT.md",
    "20,866,453": "research/EXP-RATE-DISTORTION-RESULT.md",
    "24,576,000": "research/EXP-BINDER-RESULT.md",
    "27,565,225": "research/EXP-CPU-GATES-RESULT.md",
    "30,552,582": "research/EXP-CPU-GATES-RESULT.md",
    "32,767,985": "research/EXP-CPU-GATES-RESULT.md",
    "32,767,993": "research/EXP-CPU-GATES-RESULT.md",
    "32,767,997": "research/EXP-CPU-GATES-RESULT.md",
    "32,768,000": "research/EXP-CGW-RESULT.md",
    "35,192,832": "research/EXP-LATENTMOE-RESULT.md",
    "35,487,744": "research/EXP-LATENTMOE-RESULT.md",
    "35,651,584": "research/EXP-NGRAM-PLE-RESULT.md",
    "39,706,624": "research/EXP-LATENTMOE-RESULT.md",
    "40,452,096": "research/EXP-LATENTMOE-RESULT.md",
    "41,361,408": "research/EXP-LATENTMOE-RESULT.md",
    "57,577,410": "research/EXP-CGW-RESULT.md",
    "60,847,469": "research/EXP-CGW-RESULT.md",
    "70,385,664": "research/EXP-LATENTMOE-RESULT.md",
    "70,975,488": "research/EXP-LATENTMOE-RESULT.md",
    "131,072,000": "research/EXP-MSA2-RESULT.md",
    "146,485,642": "research/EXP-CPU-GATES-RESULT.md",
    "255,733,972": "research/EXP-CPU-GATES-RESULT.md",
    "262,144,000": "research/EXP-KDA-MIX-RESULT.md",
    "293,711,337": "research/EXP-CPU-GATES-RESULT.md",
    "319,775,663": "research/EXP-CPU-GATES-RESULT.md",
    "319,775,671": "research/EXP-CPU-GATES-RESULT.md",
    "319,775,675": "research/EXP-CPU-GATES-RESULT.md",
    "319,775,678": "research/EXP-CGW-RESULT.md",
    "500,000,000": "configs/train600m_run.toml",
    "639,551,356": "research/EXP-CPU-GATES-RESULT.md",
    #: Regex prefixes of longer numbers:
    "1,191,499": "research/EXP-BLOCKDIFF-RESULT.md",
    "1,380,428": "research/EXP-HBS-FFN-RESULT.md",
    "1,380,429": "research/EXP-HBS-FFN-RESULT.md",
    "1,395,772": "research/EXP-LATENTMOE-RESULT.md",
    "1,999,638": "research/ACTSTORE-2B-2026-12-26.md",
    "3,573,640": "research/EXP-LATENTMOE-RESULT.md",
    #: Code line-number lists in `file:a,b,c` refs, not counts:
    "74,263,252": "research/KERNEL-PRIORITY.md",
    "91,179,237": "research/KERNEL-PRIORITY.md",
    "117,288,349": "research/KERNEL-PRIORITY.md",
    "128,172,197": "research/KERNEL-PRIORITY.md",
    "153,174,194": "research/KERNEL-PRIORITY.md",
    "210,227,228": "research/DTYPE-LEDGER.md",
    "222,268,334": "research/KERNEL-PRIORITY.md",
    "268,301,960": "research/KERNEL-PRIORITY.md",
    "284,323,378": "research/EXP-KDA-MIX-RESULT.md",
    "318,321,330": "research/DTYPE-LEDGER.md",
    "346,363,372": "research/DTYPE-LEDGER.md",
    "385,439,863": "research/KERNEL-PRIORITY.md",
    "461,465,467": "research/DTYPE-LEDGER.md",
    "483,667,713": "research/KERNEL-PRIORITY.md",
    "497,506,512": "research/EXP-KDA-MIX-RESULT.md",
    "600,650,655": "research/KERNEL-PRIORITY.md",
    "713,774,667": "research/KERNEL-PRIORITY.md",
    "786,901,948": "research/EXP-KDA-MIX-RESULT.md",
    "863,882,902": "research/KERNEL-PRIORITY.md",
}

#: The retired hand formula and one number that only existed inside it.
KNOWN_STALE = {
    "138,412,032": "the retired hand formula (one FFN per block, a 25M dense table); "
    "the built model is 191,351,292",
    "25,165,824": "the dense embedding the retired formula assumed; the real table is "
    "factored, 4,292,608",
}


def test_no_hand_written_parameter_count() -> None:
    """A new comma-grouped count in a config or a research note fails until sourced."""
    for literal, source in KNOWN_MEASURED.items():
        path = ROOT / source
        assert path.exists(), f"{literal}: source {source} does not exist"
        assert literal in path.read_text(encoding="utf-8"), f"{literal} is not in {source}"
    for literal, source in KNOWN_NONPARAM.items():
        path = ROOT / source
        assert literal in path.read_text(encoding="utf-8"), (
            f"{literal}: non-param entry stale, no longer in {source}"
        )

    violations = []
    for folder, pattern in (("configs", "*.toml"), ("research", "*.md")):
        for path in sorted((ROOT / folder).glob(pattern)):
            for number, line in enumerate(
                path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
            ):
                for match in PARAM_LITERAL.finditer(line):
                    literal = match.group(0)
                    if (
                        literal not in KNOWN_MEASURED
                        and literal not in KNOWN_STALE
                        and literal not in KNOWN_NONPARAM
                    ):
                        violations.append(f"{path.relative_to(ROOT)}:{number}: {literal}")
    assert not violations, "unsourced parameter counts:\n" + "\n".join(violations)


TINY = ModelConfig(
    layers=1,
    d_model=16,
    n_heads=2,
    n_kv_heads=1,
    head_dim=8,
    d_ffn=32,
    vocab=64,
    seq_len=8,
)


def _tiny_run(tmp_path: Path) -> Config:
    """A two-step CPU run over deterministic tokens written next to the journal."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(2048, dtype=np.uint16) % TINY.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(512, dtype=np.uint16) % TINY.vocab).tofile(heldout)
    return Config(
        model=TINY,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=2 * 2 * TINY.seq_len,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
        ),
    )


def test_a_run_records_its_code_identity(tmp_path: Path) -> None:
    """The start record names the commit, the dirty paths and the effective config."""
    config = _tiny_run(tmp_path)
    Trainer(config, steps=2, device="cpu").run()

    start = Journal.open(config.train.out / "run.jsonl").records[0]
    assert start["kind"] == "start"
    for field in ("git_head", "git_dirty", "config_sha"):
        assert field in start, f"the start record has no {field}"
    assert re.fullmatch(r"[0-9a-f]{40}", str(start["git_head"])), start["git_head"]
    assert isinstance(start["git_dirty"], list)
    assert all(isinstance(path, str) for path in start["git_dirty"])
    assert re.fullmatch(r"[0-9a-f]{64}", str(start["config_sha"])), start["config_sha"]
