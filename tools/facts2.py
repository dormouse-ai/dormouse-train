"""Extract real `(entity, attribute, value)` facts from the Wikipedia text.

The previous written-weights test built random token triples, so no fact was real
and the slot was never required. This module reads the corpus' raw text, finds a
relation phrase, keeps the entity before it and the date, number or place after it,
and turns the sentence into a document whose value token span is marked. The span
must occur exactly once in the sentence, so nothing in the document's context
contains the answer.

The document layout is:

    [entity] [attribute] <sentence, span replaced by [SLOT]> </s>
    [entity] [attribute] [SLOT] <value> </s>

The first two tokens are the key; the last three are the question. `build` returns
both the masked document (value absent from the sentence) and the unmasked one
(value in the sentence, the R1 control).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

__all__ = ["ATTRS", "ATTR_BASE", "MARKER", "SEQ", "build", "extract"]

#: The marker is a real, rare token id; the 32 attribute ids sit directly above it.
MARKER = 32735
ATTR_BASE = 32736
N_ATTR = 32
SEQ = 96
EOS = 2

#: The closed relation set. One row per attribute inside an entity block.
ATTRS = (
    "born",
    "died",
    "located",
    "capital",
    "population",
    "released",
    "published",
    "founded",
    "established",
    "created",
    "built",
    "completed",
    "opened",
    "closed",
    "elected",
    "appointed",
    "launched",
    "discovered",
    "invented",
    "written",
    "directed",
    "produced",
    "won",
    "received",
    "became",
    "joined",
    "left",
    "married",
    "moved",
    "served",
    "held",
    "owns",
)
ATTR_ID = {name: index for index, name in enumerate(ATTRS)}

MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = (
    rf"(?:\d{{1,2}}\s+{MONTH}\s+\d{{4}}|{MONTH}\s+\d{{1,2}},\s+\d{{4}}"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)\s+century(?:\s+(?:BC|BCE|AD|CE))?"
    rf"|\b\d{{1,3}}\s+(?:BC|BCE|AD|CE)\b|\b(?:1[0-9]{{3}}|20[0-2][0-9])\b)"
)
PLACE = r"[A-Z][A-Za-z'.-]+(?:\s+(?:[A-Z][A-Za-z'.-]+|of|the|de|la|van|von)){0,4}"
NUM = r"\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand))?"

DATE_RE = re.compile(DATE)
PLACE_RE = re.compile(PLACE)
NUM_RE = re.compile(NUM)

VERBS = "|".join(name for name in ATTRS if name not in ("capital", "population"))
VERB_RE = re.compile(rf"\b(?:was|is|were|are|has been|have been)\s+({VERBS})\b")
CAPITAL_RE = re.compile(r"\b(?:is|was)\s+the\s+capital\s+(?:city\s+)?of\b")
POPULATION_RE = re.compile(r"\b(?:has|had)\s+a\s+population\s+of\b")
PAREN_RE = re.compile(r"\(\s*(born|died|founded|established|released|published)\s+(?:in|on|at)?\s*")
CITY_RE = re.compile(
    r"\b(?:is|was)\s+(?:a|an|the)?\s*"
    r"(?:city|town|village|country|municipality|province|state|region|island|river|"
    r"mountain|settlement|district|county)\b"
)
SITUATED_RE = re.compile(r"\b(?:is|was)\s+(?:situated|found|native)\b|\blies\b")
ENTITY_RE = re.compile(
    r"([A-Z][A-Za-z'.-]+(?:\s+(?:[A-Z][A-Za-z'.-]+|of|the|de|la|van|von)){0,4})\s*$"
)

#: Relations whose value is unambiguous enough to call a fact. `elected`, `held`,
#: `moved` and the like were dropping the office or the destination and keeping the
#: source, which is a false fact even when the sentence is real.
EXTRACT = {
    "born",
    "died",
    "located",
    "capital",
    "population",
    "released",
    "published",
    "founded",
    "established",
    "created",
    "built",
    "completed",
    "opened",
    "closed",
    "launched",
    "discovered",
    "invented",
    "written",
    "directed",
    "produced",
}
#: A place or person value is only a fact if a relation word introduces it.

STOP = {
    "The",
    "A",
    "An",
    "This",
    "That",
    "These",
    "Those",
    "It",
    "He",
    "She",
    "They",
    "We",
    "I",
    "His",
    "Her",
    "Its",
    "Their",
    "In",
    "On",
    "At",
    "By",
    "For",
    "From",
    "With",
    "As",
    "After",
    "Before",
    "During",
    "However",
    "Although",
    "When",
    "While",
    "Since",
    "But",
    "And",
    "Or",
    "If",
    "There",
    "Here",
    "One",
    "Two",
    "Three",
    "First",
    "Second",
}


def _entity_before(sentence: str, start: int) -> str | None:
    """The last capitalised phrase that ends at `start`, if it is a name."""
    window = sentence[max(0, start - 160) : start]
    #: A relative clause or a comma sits between the name and the verb: "Lincoln,
    #: who was born". Strip it so the name is still the subject.
    window = re.sub(r"[,;]?\s*(?:(?:who|which|that)\s*)?$", "", window)
    match = ENTITY_RE.search(window)
    if match is None:
        return None
    entity = match.group(1).strip()
    first = entity.split()[0]
    if first in STOP or len(entity) < 3:
        return None
    return entity


def _value_after(sentence: str, start: int, attribute: str) -> tuple[int, int] | None:
    """The first date, number or place after the relation phrase.

    A place or person value needs a relation word between the phrase and the value:
    "was born Thetis" has no fact in it, and taking the next capitalised word would
    invent one. A date or number can follow directly ("born February 12, 1809").
    """
    tail = sentence[start : start + 90]
    kinds = {
        "located": ((PLACE_RE, "place"),),
        "capital": ((PLACE_RE, "place"),),
        "population": ((NUM_RE, "number"),),
        "born": ((DATE_RE, "date"), (PLACE_RE, "place")),
        "died": ((DATE_RE, "date"), (PLACE_RE, "place")),
        "written": ((DATE_RE, "date"), (PLACE_RE, "place")),
        "directed": ((DATE_RE, "date"), (PLACE_RE, "place")),
        "produced": ((DATE_RE, "date"), (PLACE_RE, "place")),
        "released": ((DATE_RE, "date"),),
        "published": ((DATE_RE, "date"),),
    }.get(attribute, ((DATE_RE, "date"), (NUM_RE, "number"), (PLACE_RE, "place")))
    for pattern, kind in kinds:
        match = pattern.search(tail)
        if match is None or match.start() > 45:
            continue
        span = (start + match.start(), start + match.end())
        gap = sentence[start : span[0]]
        if len(gap) > 25:
            continue
        if attribute in ("capital", "population"):
            return span
        #: A date or number can follow the verb directly: "born 1974". A place or
        #: person cannot: "born Thetis" is the next word, not the birth fact.
        text = gap.strip()
        if not text and kind in ("date", "number"):
            return span
        if re.fullmatch(
            r"(?:in|on|at|of|by|from|to|near|outside)"
            r"(?:\s+(?:the|a|an|late|early|mid|modern|ancient))?",
            text,
        ):
            return span
    return None


def _value_tokens(ids: list[int], offsets: list[tuple[int, int]], span: tuple[int, int]):
    """The token indices overlapping `span`, or None if the boundary is not clean."""
    start, end = span
    hits = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
    if not hits:
        return None
    first, last = hits[0], hits[-1]
    if offsets[first][0] > start or offsets[last][1] < end:
        return None
    tokens = ids[first : last + 1]
    if not 1 <= len(tokens) <= 8:
        return None
    #: The same value must not occur earlier in the sentence; that would be a leak,
    #: not a retrieval.
    occurrences = _count_subsequence(ids, tokens)
    if occurrences != 1:
        return None
    return first, last + 1


def _count_subsequence(ids: list[int], needle: list[int]) -> int:
    """How many times `needle` occurs contiguously in `ids`."""
    width = len(needle)
    return sum(1 for i in range(len(ids) - width + 1) if ids[i : i + width] == needle)


def _relations(sentence: str):
    """`(attribute, start, end)` for every relation phrase in the sentence."""
    found: list[tuple[int, int, str]] = []
    for match in CAPITAL_RE.finditer(sentence):
        found.append((match.start(), match.end(), "capital"))
    for match in POPULATION_RE.finditer(sentence):
        found.append((match.start(), match.end(), "population"))
    for match in VERB_RE.finditer(sentence):
        found.append((match.start(), match.end(), match.group(1)))
    for match in PAREN_RE.finditer(sentence):
        found.append((match.start(), match.end(), match.group(1)))
    for match in CITY_RE.finditer(sentence):
        found.append((match.start(), match.end(), "located"))
    for match in SITUATED_RE.finditer(sentence):
        found.append((match.start(), match.end(), "located"))
    return sorted(found)


def extract(
    path: Path,
    tokenizer: Path,
    *,
    max_facts: int = 120_000,
    max_lines: int | None = None,
    progress: int = 1_000_000,
) -> dict[str, np.ndarray]:
    """Scan the text and return the fact arrays; every fact has a unique key."""
    tok = Tokenizer.from_file(str(tokenizer))
    entities: list[int] = []
    attrs: list[int] = []
    values: list[list[int]] = []
    sentences: list[list[int]] = []
    positions: list[int] = []
    seen: set[tuple[int, int]] = set()
    lines = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            lines += 1
            if max_lines is not None and lines > max_lines:
                break
            if progress and lines % progress == 0:
                print(f"  {lines:,} lines, {len(entities):,} facts", flush=True)
            if not 12 <= len(line) <= 4_000:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                if not 30 <= len(sentence) <= 900:
                    continue
                relations = _relations(sentence)
                if not relations:
                    continue
                encoding = tok.encode(sentence)
                ids = encoding.ids
                if not 8 <= len(ids) <= 200:
                    continue
                offsets = encoding.offsets
                for start, end, attribute in relations:
                    if attribute not in EXTRACT:
                        continue
                    entity = _entity_before(sentence, start)
                    if entity is None:
                        continue
                    span = _value_after(sentence, end, attribute)
                    if span is None:
                        continue
                    located = _value_tokens(ids, offsets, span)
                    if located is None:
                        continue
                    first, stop = located
                    if first < 4 or stop > len(ids):
                        continue
                    entity_tokens = tok.encode(entity).ids
                    if not entity_tokens:
                        continue
                    entity_token = int(entity_tokens[-1])
                    if entity_token >= MARKER or entity_token < 3:
                        continue
                    if len(tok.decode([entity_token]).strip()) < 2:
                        continue
                    attr = ATTR_ID[attribute]
                    key = (entity_token, attr)
                    if key in seen:
                        continue
                    seen.add(key)
                    entities.append(entity_token)
                    attrs.append(attr)
                    values.append(ids[first:stop])
                    sentences.append(ids)
                    positions.append(first)
                    if len(entities) >= max_facts:
                        break
                if len(entities) >= max_facts:
                    break
            if len(entities) >= max_facts:
                break
    width = max((len(s) for s in sentences), default=1)
    value_width = max((len(v) for v in values), default=1)
    sent = np.full((len(sentences), width), EOS, dtype=np.int32)
    for row, ids in enumerate(sentences):
        sent[row, : len(ids)] = ids
    value = np.full((len(values), value_width), EOS, dtype=np.int32)
    for row, ids in enumerate(values):
        value[row, : len(ids)] = ids
    return {
        "sent": sent,
        "sent_len": np.asarray([len(s) for s in sentences], dtype=np.int32),
        "pos": np.asarray(positions, dtype=np.int32),
        "value": value,
        "value_len": np.asarray([len(v) for v in values], dtype=np.int32),
        "entity": np.asarray(entities, dtype=np.int32),
        "attr": np.asarray(attrs, dtype=np.int32),
    }


def build(facts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Turn facts into padded masked and unmasked documents plus their loss masks."""
    count = int(facts["entity"].shape[0])
    masked = np.full((count, SEQ), EOS, dtype=np.int32)
    unmasked = np.full((count, SEQ), EOS, dtype=np.int32)
    masked_mask = np.zeros((count, SEQ), dtype=np.int8)
    unmasked_mask = np.zeros((count, SEQ), dtype=np.int8)
    marker_pos = np.zeros(count, dtype=np.int32)
    for row in range(count):
        ids = facts["sent"][row, : int(facts["sent_len"][row])].tolist()
        pos = int(facts["pos"][row])
        length = int(facts["value_len"][row])
        answer = facts["value"][row, :length].tolist()
        entity = int(facts["entity"][row])
        attr = int(facts["attr"][row]) + ATTR_BASE
        prefix, suffix = ids[:pos], ids[pos + length :]
        #: The unmasked document carries the value twice (sentence and answer), so
        #: it is the tighter budget: head 2 + passage + tail 4 + answer + EOS.
        budget = SEQ - 7 - 2 * length
        keep_suffix = min(len(suffix), max(budget // 4, 0))
        keep_prefix = min(len(prefix), max(budget - keep_suffix, 0))
        keep_suffix = min(len(suffix), max(budget - keep_prefix, 0))
        kept_prefix, kept_suffix = prefix[-keep_prefix:], suffix[:keep_suffix]
        #: A real token in the control range would read the slot at a body position or
        #: collide with the marker. The corpus has a few; drop the document.
        if any(token >= MARKER for token in kept_prefix + kept_suffix):
            continue
        if any(token >= MARKER for token in answer):
            continue
        passage = [*kept_prefix, MARKER, *kept_suffix]
        unmasked_passage = [*kept_prefix, *answer, *kept_suffix]
        head = [entity, attr]
        tail = [EOS, entity, attr, MARKER]
        doc = head + passage + tail + answer + [EOS]
        if len(doc) > SEQ:
            continue
        plain = head + unmasked_passage + tail + answer + [EOS]
        if len(plain) > SEQ:
            continue
        qmark = len(head) + len(passage) + len(tail) - 1
        masked[row, : len(doc)] = doc
        unmasked[row, : len(plain)] = plain
        marker_pos[row] = qmark
        masked_mask[row, qmark : qmark + length] = 1
        plain_mark = len(head) + len(unmasked_passage) + len(tail) - 1
        unmasked_mask[row, plain_mark : plain_mark + length] = 1
    keep = np.flatnonzero(masked_mask.any(axis=1))
    return {
        "masked": masked[keep],
        "unmasked": unmasked[keep],
        "masked_mask": masked_mask[keep],
        "unmasked_mask": unmasked_mask[keep],
        "marker_pos": marker_pos[keep],
        "entity": facts["entity"][keep],
        "attr": facts["attr"][keep],
        "value": facts["value"][keep],
        "value_len": facts["value_len"][keep],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="facts2")
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-facts", type=int, default=120_000)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--progress", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    facts = extract(
        args.text,
        args.tokenizer,
        max_facts=args.max_facts,
        max_lines=args.max_lines,
        progress=args.progress,
    )
    docs = build(facts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **docs)
    meta = {
        "facts": int(docs["masked"].shape[0]),
        "keys": len(set(zip(docs["entity"].tolist(), docs["attr"].tolist(), strict=False))),
        "seq": SEQ,
        "marker": MARKER,
        "attr_base": ATTR_BASE,
        "n_attr": N_ATTR,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
