"""Addressable slot memory: facts written by key, read by a product-key query.

The claim this module exists to test is that a fact does not have to be trained into
the weights. It can be written into a slot, and the model only has to learn to *read*
a slot. The table is therefore not a parameter: `codes` and `scales` are buffers, the
write path is `torch.no_grad`, and no optimizer state ever sees an inserted fact.

Two address schemes share one table. `product` builds a query from the two token
embeddings at the position, so the same `(previous, current)` pair always names the
same slot: a query trained with the LM loss drifted after every update and made
yesterday's entries unreachable. The keys are frozen for the same reason.

`two_level` addresses a fact by its key instead of by a learned query: the token at
position 0 is the entity and the token at position 1 is the attribute, and the slot
is `entity * n_attr + attribute`. A dense entity id therefore owns a block of
`n_attr` rows, and two distinct facts collide only if they have the same entity and
the same attribute. The product key is a bigram hash and collides at the birthday
bound (12% of 100k facts missed at 2**22 rows); a two-level index with one block per
entity has no birthday term. It costs `vocab * n_attr` rows, which is why `n_attr`
is the size of a closed relation set, not the vocabulary.

The learned part is the read map `out`, which is zero at init so a fresh model is
the model without slots.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

__all__ = ["SlotMemory", "context_key"]

#: The address embedding is drawn once from this seed and never trained.
ADDRESS_SEED = 0x5EED_51A7


def context_key(prev: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
    """A stable non-zero int32 key for one token pair.

    The key is metadata for the hit rate; the slot index comes from the query. A
    different pair that lands in the same slot is a collision, and the hit rate is
    how often that has not happened.
    """
    key = (prev.to(torch.int64) * 1_000_003) ^ (cur.to(torch.int64) * 9_176) ^ 0x9E37_79B9
    return ((key & 0x7FFF_FFFF) + 1).to(torch.int32)


@dataclass(frozen=True)
class WriteReport:
    """What one write batch did: slots touched and keys that had to overwrite."""

    written: int
    unique: int


class SlotMemory(nn.Module):
    """`[2**slot_bits, d_slot]` ternary rows read by a product-key address."""

    #: Registered buffers. Declared here because `register_buffer` does not give mypy a
    #: static type, and `self.key_a.T` then reads as a Module operand.
    addr: torch.Tensor
    key_a: torch.Tensor
    key_b: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    keys: torch.Tensor
    tokens: torch.Tensor

    def __init__(
        self,
        vocab: int,
        d_model: int,
        *,
        slot_bits: int,
        d_slot: int = 0,
        key_dim: int = 64,
        scheme: str = "product",
        n_attr: int = 0,
        attr_base: int = 0,
        marker: int = -1,
    ) -> None:
        """Allocate the table and, for the product scheme, the frozen address maps."""
        super().__init__()
        if scheme not in ("product", "two_level"):
            raise LoudError(
                f"slot scheme={scheme!r} is not a scheme this table has",
                "use 'product' for the bigram query or 'two_level' for entity/attribute keys",
            )
        self.scheme = scheme
        self.attr_base = int(attr_base)
        self.n_attr = int(n_attr)
        self.marker = int(marker)
        self.slot_bits = int(slot_bits)
        self.d_model = int(d_model)
        self.d_slot = int(d_slot) or int(d_model)
        self.key_dim = int(key_dim)
        self.vocab = int(vocab)
        if self.key_dim < 1:
            raise LoudError(f"slot_key_dim={self.key_dim}", "use a positive key width")
        if scheme == "two_level":
            if self.n_attr < 1:
                raise LoudError(
                    f"two_level slots need n_attr >= 1, got {self.n_attr}",
                    "set slot_n_attr to the size of the relation set",
                )
            if self.marker < 0:
                raise LoudError(
                    "two_level slots need a marker token",
                    "set slot_marker to the token that marks a read position",
                )
            self.half_bits = 0
            self.n_half = 0
            self.n_slots = self.vocab * self.n_attr
        else:
            if self.slot_bits < 2 or self.slot_bits % 2:
                raise LoudError(
                    f"slot_bits={self.slot_bits} cannot be split into two half keys",
                    "use an even slot_bits >= 2, or 0 for no slot memory",
                )
            self.half_bits = self.slot_bits // 2
            self.n_slots = 1 << self.slot_bits
            self.n_half = 1 << self.half_bits
        generator = torch.Generator().manual_seed(ADDRESS_SEED)
        if scheme == "product":
            #: Frozen random address maps. They are buffers, not parameters: a query that
            #: moved with the optimizer changed its slot after every step and lost the
            #: entries written before the step.
            addr = (
                torch.randn(vocab, 2 * self.key_dim, generator=generator)
                / (2 * self.key_dim) ** 0.5
            )
            self.register_buffer("addr", addr, persistent=False)
            keys = torch.randn(self.n_half, self.key_dim, generator=generator) / self.key_dim**0.5
            self.register_buffer("key_a", keys, persistent=False)
            self.register_buffer("key_b", keys.clone(), persistent=False)
        #: Ternary storage: one int8 code and one fp16 scale per row. A 2**22-slot,
        #: 256-wide table is 1.0 GiB, which is the index cost the product key exists
        #: to keep off the critical path.
        self.register_buffer(
            "codes", torch.zeros(self.n_slots, self.d_slot, dtype=torch.int8), False
        )
        self.register_buffer("scales", torch.ones(self.n_slots, dtype=torch.float16), False)
        self.register_buffer("keys", torch.zeros(self.n_slots, dtype=torch.int32), False)
        #: The token the stored vector came from. The copy objective needs the label,
        #: and a stored vector alone cannot say which token it was.
        self.register_buffer("tokens", torch.zeros(self.n_slots, dtype=torch.int32), False)
        #: The read map. Zero means the model starts exactly as the arm without slots.
        self.out = nn.Linear(self.d_slot, self.d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    # ------------------------------------------------------------------ address
    def address(self, x: torch.Tensor) -> torch.Tensor:
        """`x [batch, seq]` → the two-level slot of every row, from positions 0 and 1.

        The header is metadata, not text: position 0 holds the entity token id and
        position 1 holds `attr_base + attribute`. The same pair names the same row
        for every position of the row, so a marker anywhere in the document reads
        the fact the header names.
        """
        if self.scheme != "two_level":
            raise LoudError(
                "address() is the two-level scheme",
                "use candidates() for the product key",
            )
        entity = x[:, 0].long().clamp(0, self.vocab - 1)
        attr = (x[:, 1].long() - self.attr_base).clamp(0, self.n_attr - 1)
        return entity * self.n_attr + attr

    def candidates(self, x: torch.Tensor, embed: nn.Module) -> torch.Tensor:
        """`x [batch, seq]` → the slots to probe, in order.

        Product: the top two keys per half give `2 x 2` candidates. A single top-1
        collision lost 7.8% of 100k facts; probing four candidates is what makes the
        write path's claim (one fact, one slot) hold at that scale. Two-level: one
        exact row per row of the batch.
        """
        if self.scheme == "two_level":
            index = self.address(x)
            return index[:, None, None].expand(-1, x.shape[1], 1)
        prev = torch.cat((x[:, :1], x[:, :-1]), dim=1)
        query = (embed(prev) + embed(x)).float()
        cos = torch.nn.functional.normalize(query, dim=-1)
        half = cos.shape[-1] // 2
        left = cos[..., :half]
        right = cos[..., half:]
        if left.shape[-1] != self.key_dim:
            left = left[..., : self.key_dim]
            right = right[..., : self.key_dim]
        scores_a = left @ self.key_a.T
        scores_b = right @ self.key_b.T
        width = min(2, self.n_half)
        index_a = scores_a.topk(width, dim=-1).indices
        index_b = scores_b.topk(width, dim=-1).indices
        out = [
            index_a[..., i] * self.n_half + index_b[..., j]
            for i in range(width)
            for j in range(width)
        ]
        return torch.stack(out, dim=-1)

    def lookup(
        self, x: torch.Tensor, embed: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The addressed value, whether a key matched, and the stored token id."""
        candidates = self.candidates(x, embed)
        if self.scheme == "two_level":
            #: The key is the index plus one, so an all-zero `keys` row is empty and
            #: entity 0 / attribute 0 is still a real fact.
            key = (self.address(x) + 1)[:, None].expand(-1, x.shape[1])
        else:
            prev = torch.cat((x[:, :1], x[:, :-1]), dim=1)
            key = context_key(prev, x)
        value = torch.zeros(*x.shape, self.d_slot, device=x.device, dtype=torch.float32)
        hit = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        token = torch.zeros(x.shape, dtype=torch.int32, device=x.device)
        for position in range(candidates.shape[-1]):
            index = candidates[..., position]
            match = (self.keys[index] == key) & ~hit
            row = self.codes[index].float() * self.scales[index].float().unsqueeze(-1)
            value = torch.where(match.unsqueeze(-1), row, value)
            token = torch.where(match, self.tokens[index], token)
            hit = hit | match
        return value, hit, token

    def read(
        self,
        hidden: torch.Tensor,
        x: torch.Tensor,
        embed: nn.Module,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Add the addressed slot to the head input; a miss adds exactly zero.

        The product scheme reads every position, as it always did. The two-level
        scheme reads only the positions holding the marker: a document names its key
        in the header and asks for it at the marker, so reading the other 90% of the
        positions would only inflate `slot_read`.
        """
        value, hit, _ = self.lookup(x, embed)
        out = cast_like(self.out(value.to(hidden.dtype)), hidden)
        if self.marker >= 0:
            active = x == self.marker
            out = out * active.unsqueeze(-1)
            hit = hit & active
        if counters is not None:
            counters.count(
                "slot_read",
                int(active.sum()) if self.marker >= 0 else int(hidden.shape[0] * hidden.shape[1]),
            )
            counters.count("slot_hit", int(hit.sum()))
        return hidden + out

    def forward(
        self,
        hidden: torch.Tensor,
        x: torch.Tensor,
        embed: nn.Module,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """The module's one operation: read the slot for every position."""
        return self.read(hidden, x, embed, counters)

    # -------------------------------------------------------------------- write
    def copy_loss(
        self,
        x: torch.Tensor,
        embed: nn.Module,
        *,
        sample: int = 64,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Train `out` to reconstruct the token vector stored in a slot.

        The language loss alone learns a *correction* to the base logits, not a copy:
        a 600-step probe read 46.7% of its contexts and still had 0.6% token-copy
        accuracy. Cross-entropy on the read logits overfits the sampled positions for
        the same reason. Reconstruction does not: the target is the unquantised
        embedding of the stored token, so the optimum is a denoising inverse of the
        ternary write. Half the batch is drawn from the codebook rather than from the
        batch's slots, because the slots only cover the tokens the corpus happened to
        write; a fact can name any token.
        """
        value, hit, token = self.lookup(x, embed)
        valid = hit & (token >= 0)
        flat = valid.reshape(-1).nonzero().flatten()
        if flat.numel() > sample:
            flat = flat[torch.randperm(flat.numel(), device=flat.device)[:sample]]
        vectors = value.reshape(-1, self.d_slot)[flat].to(x.device)
        targets = embed(token.reshape(-1)[flat].long()).detach()
        codebook = max(sample - vectors.shape[0], sample // 2)
        ids = torch.randint(0, self.vocab, (codebook,), device=x.device)
        clean = embed(ids).detach()
        scale = clean.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        codes = torch.sign(clean)
        codes = torch.where(clean.abs() < 0.5 * scale, torch.zeros_like(codes), codes)
        vectors = torch.cat((vectors, codes * scale), dim=0)
        targets = torch.cat((targets, clean), dim=0)
        if counters is not None:
            counters.count("slot_copy", int(vectors.shape[0]))
        #: The mean squared error of unit-variance rows is O(1e-3); the factor puts
        #: the read objective on the same scale as the language cross-entropy.
        return F.mse_loss(self.out(vectors).float(), targets.float()) * 1000.0

    @torch.no_grad()
    def write(
        self,
        x: torch.Tensor,
        embed: nn.Module,
        *,
        start: int = 1,
        stop: int | None = None,
        values: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        counters: Counters | None = None,
    ) -> WriteReport:
        """Write the continuation of each `(prev, cur)` context into its slot.

        `values [batch, length, d_slot]` is the vector stored for positions
        `start:stop`; by default it is the embedding of the next token, i.e. the
        one-token continuation of the passage the batch is reading. Nothing here
        touches a parameter or an optimizer: the table is a buffer.
        """
        if x.ndim != 2:
            raise LoudError(
                f"slot write got x of shape {tuple(x.shape)}",
                "pass [batch, seq] token ids",
            )
        if self.scheme == "two_level":
            raise LoudError(
                "write() is the product-key path",
                "use write_keys(entity, attribute, values) for two_level slots",
            )
        _batch, seq = x.shape
        stop = seq if stop is None else min(int(stop), seq)
        if start < 1 or stop <= start:
            raise LoudError(
                f"slot write range [{start}, {stop}) has no context",
                "a slot needs a previous token; start at 1 and stop after it",
            )
        if values is None:
            #: The value is the token *after* the context. The last position of the
            #: range has no next token inside it, so it is not written.
            if stop - start < 2:
                raise LoudError(
                    f"slot write range [{start}, {stop}) has no next token",
                    "widen the range or pass explicit values",
                )
            candidates = self.candidates(x, embed)[:, start : stop - 1].reshape(-1, 4)
            prev = torch.cat((x[:, :1], x[:, :-1]), dim=1)
            key = context_key(prev, x)[:, start : stop - 1].reshape(-1)
            next_ids = x[:, start + 1 : stop].reshape(-1)
            values = embed(next_ids)
            token_ids = next_ids
        else:
            candidates = self.candidates(x, embed)[:, start:stop].reshape(-1, 4)
            prev = torch.cat((x[:, :1], x[:, :-1]), dim=1)
            key = context_key(prev, x)[:, start:stop].reshape(-1)
            values = values.reshape(-1, values.shape[-1])
            if values.shape[0] != candidates.shape[0]:
                raise LoudError(
                    f"slot write got {values.shape[0]} vectors for {candidates.shape[0]} slots",
                    "pass one vector per written position",
                )
            token_ids = token_ids.reshape(-1) if token_ids is not None else torch.full_like(key, -1)
        #: First reuse an entry already holding this key, then take a free candidate;
        #: if all four are another key's, overwrite the query's first choice. The read
        #: scans the same four, so a fact in candidate two is still found.
        index = candidates[:, 0]
        found = torch.zeros(key.shape, dtype=torch.bool, device=key.device)
        for position in range(candidates.shape[1]):
            match = (self.keys[candidates[:, position]] == key) & ~found
            index = torch.where(match, candidates[:, position], index)
            found = found | match
        for position in range(candidates.shape[1]):
            free = (self.keys[candidates[:, position]] == 0) & ~found
            index = torch.where(free, candidates[:, position], index)
            found = found | free
        scale = values.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        #: The stored scale is fp16, so the threshold is decided against the value the
        #: read will multiply by, not the fp32 value it was written from.
        scale = scale.to(torch.float16).float()
        codes = torch.sign(values)
        codes = torch.where(values.abs() < 0.5 * scale, torch.zeros_like(codes), codes)
        self.codes[index] = codes.to(torch.int8)
        self.scales[index] = scale.squeeze(-1).to(torch.float16)
        self.keys[index] = key
        self.tokens[index] = token_ids.to(torch.int32)
        if counters is not None:
            counters.count("slot_written", int(index.numel()))
        unique = int(torch.unique(index).numel())
        return WriteReport(written=int(index.numel()), unique=unique)

    @torch.no_grad()
    def write_keys(
        self,
        entity: torch.Tensor,
        attribute: torch.Tensor,
        values: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        counters: Counters | None = None,
    ) -> WriteReport:
        """Write one value per `(entity, attribute)` key into its exact row.

        This is the two-level write. There is no probe and no eviction: the key names
        the row, so two writes collide only when they name the same key. The cost is
        the table, not a search.
        """
        if self.scheme != "two_level":
            raise LoudError(
                "write_keys() is the two-level path",
                "use write() for the product key, or build the slots with scheme='two_level'",
            )
        if entity.shape != attribute.shape or entity.shape[0] != values.shape[0]:
            raise LoudError(
                f"slot write_keys got {tuple(entity.shape)} keys for {tuple(values.shape)} values",
                "pass one entity, one attribute and one vector per fact",
            )
        index = self.address(torch.stack((entity.long(), attribute.long() + self.attr_base), dim=1))
        key = index + 1
        scale = values.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        #: The stored scale is fp16, so the threshold is decided against the value the
        #: read will multiply by, not the fp32 value it was written from.
        scale = scale.to(torch.float16).float()
        codes = torch.sign(values)
        codes = torch.where(values.abs() < 0.5 * scale, torch.zeros_like(codes), codes)
        self.codes[index] = codes.to(torch.int8)
        self.scales[index] = scale.squeeze(-1).to(torch.float16)
        self.keys[index] = key.to(torch.int32)
        self.tokens[index] = (
            token_ids.to(torch.int32)
            if token_ids is not None
            else torch.full_like(key, -1).to(torch.int32)
        )
        if counters is not None:
            counters.count("slot_written", int(index.numel()))
        unique = int(torch.unique(index).numel())
        return WriteReport(written=int(index.numel()), unique=unique)

    @torch.no_grad()
    def clear(self) -> None:
        """Empty the table without touching a parameter."""
        self.codes.zero_()
        self.scales.fill_(1.0)
        self.keys.zero_()
        self.tokens.zero_()


def cast_like(value: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Keep the added map in the stream's dtype under autocast."""
    return value.to(like.dtype) if value.dtype != like.dtype else value
