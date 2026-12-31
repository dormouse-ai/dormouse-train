"""Ask a question whose answer lives only in the causal n-gram store.

The probe takes a real document from the SFT corpus, writes its causal 4-gram keys
and next-token values into the store, then forwards only the question (the tail of
the user turn, ending right before the answer) and reads the store at the final
position. The answer token is nowhere in the forwarded context; it is in the written
cells. Three arms separate a real store from a decorative one:

    store-on    the trained store reads at the final position
    read-zero   the same read, zeroed: the weights and the context are identical
    bits=0      the same checkpoint with no store; the plain model on the same context

The exact-match, the rank of the correct token in the logits, and the counters are
reported for each arm. `top1_cell` reports whether the store's highest-scoring cell
is the one written at the answer's position: the address works even when the decoder
does not.

    python tools/keystore_probe.py --ckpt runs/sft_posttrain_keystore/ckpt.pt \
        --config configs/sft_posttrain_keystore.toml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from dormouse_core.counters import Counters
from tokenizers import Tokenizer

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.data.sft import ASSISTANT, END, _turn_spans
from dormouse_train.model.keystore import causal_ngram
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def find_turn(tok: Tokenizer, ids: np.ndarray) -> tuple[int, int] | None:
    """The last complete assistant turn: `(content_start, span_end)` or None."""
    _, starts, ends = _turn_spans(
        ids,
        assistant_ids=tok.encode(ASSISTANT).ids,
        end_ids=tok.encode(END).ids,
    )
    if starts.size == 0:
        return None
    order = np.argsort(starts)
    for index in order[::-1]:
        start, end = int(starts[index]), int(ends[index])
        if start >= 32 and end <= ids.size - 1 and end - start >= 2:
            return start, end
    return None


def pick_document(
    tok: Tokenizer, tokens: np.ndarray, length: int
) -> tuple[np.ndarray, int, int]:
    """The first window with a complete assistant turn; `(ids, content_start, span_end)`."""
    for offset in range(0, tokens.size - length - 1, length):
        ids = np.asarray(tokens[offset : offset + length], dtype=np.int64)
        turn = find_turn(tok, ids)
        if turn is not None:
            return ids, turn[0], turn[1]
    raise SystemExit(f"no complete {ASSISTANT} turn in any {length}-token window")


def forward_query(
    model: DormouseModel,
    query: torch.Tensor,
    store_on: bool,
    zero_read: bool,
    counters: Counters | None,
) -> tuple[torch.Tensor, int | None]:
    """Run the question through every block but the last, injecting the read there.

    Returns the final logits and the store's top-1 cell (None with no store).
    """
    h = model.embed(query)
    for block in model.blocks[:-1]:
        h = block(h, counters, None)
    top_cell: int | None = None
    if model.keystore is not None and store_on:
        read = model.keystore.read(h[:, -1:], counters=counters)
        if counters is not None and model.keystore.last_scores is not None:
            top_cell = int(model.keystore.last_scores[0, 0].argmax())
        if zero_read:
            read = read * 0.0
        h = torch.cat((h[:, :-1], h[:, -1:] + read), dim=1)
    h = model.blocks[-1](h, counters, None)
    model._aux = []
    logits = model.head(model._finish(h, query, counters, False))
    return logits, top_cell


def rank_of(logits: torch.Tensor, answer: int) -> tuple[int, int, float]:
    """Return `(rank, argmax, logit_of_answer)` at the last position."""
    last = logits[0, -1]
    rank = int((last > last[answer]).sum().item()) + 1
    return rank, int(last.argmax()), float(last[answer])


def probe_arm(
    model: DormouseModel,
    query: torch.Tensor,
    answer: int,
    *,
    store_on: bool,
    zero_read: bool,
    target_cell: int,
    counters: Counters | None = None,
) -> dict[str, object]:
    """One arm: forward the question, rank the answer, report the counters and cell."""
    with torch.no_grad():
        logits, top_cell = forward_query(model, query, store_on, zero_read, counters)
    rank, argmax, logit = rank_of(logits, answer)
    return {
        "exact": int(argmax == answer),
        "rank": rank,
        "argmax": argmax,
        "answer_logit": logit,
        "top1_cell": top_cell,
        "top1_is_answer_cell": int(top_cell == target_cell),
        "counters": counters.snapshot() if counters is not None else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("runs/sft_posttrain_keystore/ckpt.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/sft_posttrain_keystore.toml"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--document-tokens", type=int, default=1024)
    parser.add_argument("--query-tokens", type=int, default=256)
    args = parser.parse_args()

    config = load_config(args.config)
    payload = load(args.ckpt)
    device = torch.device(args.device)
    tok = Tokenizer.from_file(str(config.data.tokenizer))
    tokens = TokenBin(config.data.train, config.data.dtype).tokens

    ids, content_start, span_end = pick_document(tok, tokens, args.document_tokens)
    answer = int(ids[content_start])
    query_ids = ids[max(0, content_start - args.query_tokens) : content_start]
    target_cell = content_start - 1
    text = tok.decode([int(value) for value in ids[:span_end]])

    torch.manual_seed(0)
    model = DormouseModel(config.model).to(device)
    missing, unexpected = model.load_state_dict(payload.model, strict=False)
    #: A base checkpoint carries no `keystore.*`: the store then starts from its
    #: construction values, and this probe reports that as the untrained arm.
    absent_store = [name for name in missing if name.startswith("keystore.")]
    assert not [
        name for name in missing if not name.startswith(("head.", "keystore."))
    ], missing
    assert not unexpected, unexpected
    model.eval()
    store = model.keystore
    assert store is not None, "the probe needs model.keystore_bits > 0"
    store.prepare(1, args.document_tokens, device=device)
    store.eval()

    doc = torch.from_numpy(ids)[None].to(device)
    counters = Counters()
    with torch.no_grad():
        embeddings = model.embed(doc)
        keys = causal_ngram(embeddings)
        values = torch.cat((embeddings[:, 1:], embeddings[:, -1:]), dim=1)
        store.reset(1, device, embeddings.dtype, tokens=len(ids))
        store.write_pair(keys, values, counters)

    query = torch.from_numpy(query_ids)[None].to(device)
    arms: dict[str, dict[str, object]] = {}
    arms["store_on"] = probe_arm(
        model,
        query,
        answer,
        store_on=True,
        zero_read=False,
        target_cell=target_cell,
        counters=counters,
    )
    arms["read_zero"] = probe_arm(
        model,
        query,
        answer,
        store_on=True,
        zero_read=True,
        target_cell=target_cell,
        counters=Counters(),
    )

    no_store = DormouseModel(replace(config.model, keystore_bits=0)).to(device)
    missing, unexpected = no_store.load_state_dict(payload.model, strict=False)
    assert not [
        name for name in missing if not name.startswith(("head.", "keystore."))
    ], missing
    assert not [
        name for name in unexpected if not name.startswith("keystore.")
    ], unexpected
    no_store.eval()
    arms["bits0"] = probe_arm(
        no_store,
        query,
        answer,
        store_on=False,
        zero_read=False,
        target_cell=target_cell,
    )

    record = {
        "kind": "keystore_probe",
        "checkpoint": str(args.ckpt),
        "step": int(payload.step),
        "document_tokens": int(ids.size),
        "query_tokens": len(query_ids),
        "answer_token": answer,
        "answer_text": tok.decode([answer]),
        "answer_cell": target_cell,
        "answer_in_query": int(answer in set(query_ids.tolist())),
        "store_trained": int(not absent_store),
        "document_head": text[:200],
        "document_tail": text[-200:],
        "arms": arms,
    }
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
