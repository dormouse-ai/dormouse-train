"""Facts as indices: an entity block, a relation, and a pointer into deduplicated values.

THE RECORD. A fact is `(entity, relation, value)` and nothing else: 20 bits of entity,
10 of relation, 24 of value pointer. The 768-wide ternary row was 200 bytes because it
stored the value as a vector; the coded store stores a pointer and deduplicates the
value, so "Gomel is a city in Belarus" and "Minsk is a city in Belarus" share one row.

THE INDEX. `entity` is the block address, so it is not stored per fact: `offsets[e]`
starts entity `e`'s block and the block holds `(relation, value_pointer)` entries sorted
by relation. A read is one offset gather, one bounded block gather, one value fetch, and
no matmul. The entry width is arithmetic: `relation_bits + pointer_bits` rounded up to a
byte, 3 bytes for 20 relations and 7,587 values, 5 bytes at the declared 10^3 relations
and 10^7 values. `budget()` reports the packed arithmetic, never `tensor.nbytes`.

THE CODEBOOKS. `EntityTable` and `ValueTable` are the fixed tables. The entity and
relation tables are ternary codebooks at 2 bits a dimension with a per-row scale, packed
with `packed.pack_ternary`; their content is what a router would match against, and the
fact index never touches it. The value table is different on purpose: a value is a
sequence of token ids, and a ternary code cannot reconstruct a token sequence without a
trained decoder, which this store deliberately does not have. The value table therefore
packs token ids losslessly at `bits` each and keeps a per-row length. A scale on integer
token ids would be meaningless; the per-row metadata that matters is how many of the
`max_tokens` ids are real.

THE BUDGET IS NOT THE FILE SIZE. The codebooks are a fixed cost: at 10^6 facts the
entity table dominates (about 39 MB at 200k entities) and the total is tens of bytes a
fact. The 6.75-byte figure is the fact record and the codebook amortises only when facts
outnumber entities by two orders of magnitude. `budget()` reports both lines separately
so the asymptote is not mistaken for the 10^6 measurement.
"""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from dormouse_train.model import packed

__all__ = ["CodedFacts", "EntityTable", "ValueTable"]
__concepts__ = ("EntityTable", "ValueTable", "CodedFacts")


class EntityTable(nn.Module):
    """`n` rows of `dim` ternary codes at `bits` each, plus one fp32 scale a row.

    The write is the same quantisation `memory_rows._row_read` uses: the row's mean
    absolute value is the boundary, the code is `round(row / boundary)` clipped to
    `{-1, 0, +1}`, and the read is `scale * code`. `packed.pack_ternary` owns the
    storage format, so this table cannot drift from the packed weight path.
    """

    codes: torch.Tensor
    scale: torch.Tensor

    def __init__(self, n: int, dim: int, bits: int = 2) -> None:
        """Allocate the packed codes and the per-row scales, zeroed."""
        super().__init__()
        if n < 1 or dim < 1:
            raise LoudError(
                f"EntityTable got n={n}, dim={dim}",
                "give the table at least one row and one dimension",
            )
        if bits != 2:
            raise LoudError(
                f"EntityTable got bits={bits}",
                "the codebook is ternary; use bits=2",
            )
        if dim % 4:
            raise LoudError(
                f"EntityTable got dim={dim}, which the 2-bit packer cannot fold",
                "use a dim divisible by 4 (768 is); pack_ternary stores four codes a byte",
            )
        self.n = n
        self.dim = dim
        self.bits = bits
        self.register_buffer("codes", torch.zeros((n, dim // 4), dtype=torch.uint8))
        self.register_buffer("scale", torch.zeros(n, dtype=torch.float32))

    @torch.no_grad()
    def write(self, index: torch.Tensor, vectors: torch.Tensor) -> None:
        """Set `rows[index] = vectors`; duplicate indices are last-write-wins.

        The write is a buffer assignment, not a matmul. `vectors` is fp32 only for the
        duration of the call; the table keeps the ternary code and its scale.
        """
        index = index.reshape(-1).to(torch.int64)
        if vectors.dim() != 2 or vectors.shape != (index.numel(), self.dim):
            raise LoudError(
                f"EntityTable.write got {tuple(index.shape)} indices and "
                f"{tuple(vectors.shape)} vectors",
                f"pass [n] indices and [n, {self.dim}] vectors",
            )
        if index.numel() == 0:
            return
        if int(index.min()) < 0 or int(index.max()) >= self.n:
            raise LoudError(
                f"EntityTable.write index outside [0, {self.n})",
                "size the table to the entity count before writing",
            )
        order = torch.argsort(index, stable=True)
        ordered = index[order]
        keep = torch.ones_like(ordered, dtype=torch.bool)
        keep[:-1] = ordered[1:] != ordered[:-1]
        rows = vectors[order][keep].detach().float()
        scale = rows.abs().mean(dim=-1).clamp_min(1e-8)
        code = (rows / scale.unsqueeze(-1)).round().clamp(-1.0, 1.0)
        self.codes.index_copy_(0, ordered[keep], packed.pack_ternary(code))
        self.scale.index_copy_(0, ordered[keep], scale)

    @torch.no_grad()
    def read(self, index: torch.Tensor) -> torch.Tensor:
        """Return `scale * code` for `index` as `[n, dim]` fp32."""
        index = index.reshape(-1).to(torch.int64)
        if index.numel() == 0:
            return self.scale.new_zeros((0, self.dim))
        if int(index.min()) < 0 or int(index.max()) >= self.n:
            raise LoudError(
                f"EntityTable.read index outside [0, {self.n})",
                "read only rows the table owns",
            )
        code = packed.unpack_ternary(self.codes.index_select(0, index), self.dim)
        return code * self.scale.index_select(0, index).unsqueeze(-1)

    def budget(self) -> int:
        """Packed bytes: four codes a byte plus one fp32 scale a row."""
        return self.n * (self.dim * self.bits // 8 + 4)


class ValueTable(nn.Module):
    """`n` deduplicated values, each `max_tokens` token ids packed at `bits` each.

    Token ids are exact, so this table is lossless: `intern` maps an identical token
    sequence to the row that already holds it, and `fetch` returns the same ids. The
    per-row length says how many of the `max_tokens` ids are real; the padding is zero.
    """

    packed: torch.Tensor
    lengths: torch.Tensor

    def __init__(self, n: int, max_tokens: int, bits: int = 16) -> None:
        """Allocate `n` rows; `bits` must hold the corpus' largest token id."""
        super().__init__()
        if n < 1 or max_tokens < 1:
            raise LoudError(
                f"ValueTable got n={n}, max_tokens={max_tokens}",
                "give the table at least one row and one token a value",
            )
        if not 1 <= bits <= 24:
            raise LoudError(
                f"ValueTable got bits={bits}",
                "use 1..24 bits; a token id wider than 24 bits is not a token id",
            )
        self.n = n
        self.max_tokens = max_tokens
        self.bits = bits
        self.row_bytes = (max_tokens * bits + 7) // 8
        self.register_buffer("packed", torch.zeros((n, self.row_bytes), dtype=torch.uint8))
        self.register_buffer("lengths", torch.zeros(n, dtype=torch.uint8))
        self._index: dict[tuple[int, ...], int] = {}
        self._used = 0

    @property
    def rows_used(self) -> int:
        """How many deduplicated values the table holds."""
        return self._used

    @torch.no_grad()
    def intern(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Return a pointer per value row, reusing the row of an identical sequence.

        `tokens` is `[m, max_tokens]`, `lengths` is `[m]` (default: all `max_tokens`).
        The deduplication is exact, not a hash: two rows share a pointer only when their
        real token ids are equal. A full table is a `LoudError`, not a silent wrap.
        """
        if tokens.dim() != 2 or tokens.shape[1] != self.max_tokens:
            raise LoudError(
                f"ValueTable.intern got tokens {tuple(tokens.shape)}",
                f"pass [m, {self.max_tokens}] token ids",
            )
        count = tokens.shape[0]
        if lengths is None:
            lengths = torch.full((count,), self.max_tokens, dtype=torch.int64, device=tokens.device)
        lengths = lengths.reshape(-1).to(torch.int64)
        if lengths.numel() != count:
            raise LoudError(
                f"ValueTable.intern got {count} rows and {lengths.numel()} lengths",
                "pass one length a value",
            )
        if count == 0:
            return torch.empty(0, dtype=torch.int64, device=tokens.device)
        if int(lengths.min()) < 0 or int(lengths.max()) > self.max_tokens:
            raise LoudError(
                f"ValueTable.intern length outside [0, {self.max_tokens}]",
                "a value cannot be longer than the table's max_tokens",
            )
        tokens = tokens.to(torch.int64)
        if int(tokens.min()) < 0 or int(tokens.max()) >= 1 << self.bits:
            raise LoudError(
                f"ValueTable.intern token outside [0, {1 << self.bits}) at bits={self.bits}",
                f"raise value_bits above {int(tokens.max()).bit_length()} for this vocabulary",
            )
        pointers = torch.empty(count, dtype=torch.int64, device=tokens.device)
        new_rows: list[int] = []
        new_pointers: list[int] = []
        new_lengths: list[int] = []
        for row in range(count):
            length = int(lengths[row])
            key = tuple(tokens[row, :length].tolist())
            pointer = self._index.get(key)
            if pointer is None:
                if self._used + len(new_rows) >= self.n:
                    raise LoudError(
                        f"ValueTable is full at {self.n} values",
                        "size the table to the deduplicated value count",
                    )
                pointer = self._used + len(new_rows)
                self._index[key] = pointer
                new_rows.append(row)
                new_pointers.append(pointer)
                new_lengths.append(length)
            pointers[row] = pointer
        if new_rows:
            rows = torch.tensor(new_rows, dtype=torch.int64, device=self.packed.device)
            destination = torch.tensor(new_pointers, dtype=torch.int64, device=self.packed.device)
            self.packed.index_copy_(0, destination, self._pack(tokens.index_select(0, rows)))
            self.lengths.index_copy_(
                0,
                destination,
                torch.tensor(new_lengths, dtype=torch.uint8, device=self.packed.device),
            )
            self._used += len(new_rows)
        return pointers

    @torch.no_grad()
    def fetch(self, pointer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `[m, max_tokens]` token ids and `[m]` lengths for `pointer`."""
        pointer = pointer.reshape(-1).to(torch.int64)
        if pointer.numel() == 0:
            empty = self.packed.new_zeros((0, self.max_tokens), dtype=torch.int64)
            return empty, self.lengths.new_zeros(0, dtype=torch.int64)
        if int(pointer.min()) < 0 or int(pointer.max()) >= self._used:
            raise LoudError(
                f"ValueTable.fetch pointer outside [0, {self._used})",
                "intern the value before a fact points at it",
            )
        tokens = self._unpack(self.packed.index_select(0, pointer))
        lengths = self.lengths.index_select(0, pointer).to(torch.int64)
        return tokens, lengths

    def _pack(self, codes: torch.Tensor) -> torch.Tensor:
        """`[m, max_tokens]` ids -> `[m, row_bytes]`, little-endian within a row."""
        count = codes.shape[0]
        out = torch.zeros((count, self.row_bytes), dtype=torch.uint8, device=codes.device)
        mask = (1 << self.bits) - 1
        for token in range(self.max_tokens):
            start = token * self.bits
            byte, shift = divmod(start, 8)
            wide = (codes[:, token] & mask) << shift
            for offset in range((shift + self.bits + 7) // 8):
                out[:, byte + offset] |= ((wide >> (8 * offset)) & 0xFF).to(torch.uint8)
        return out

    def _unpack(self, packed_rows: torch.Tensor) -> torch.Tensor:
        """`[m, row_bytes]` -> `[m, max_tokens]` ids; the exact inverse of `_pack`."""
        count = packed_rows.shape[0]
        out = torch.zeros((count, self.max_tokens), dtype=torch.int64, device=packed_rows.device)
        mask = (1 << self.bits) - 1
        for token in range(self.max_tokens):
            start = token * self.bits
            byte, shift = divmod(start, 8)
            wide = torch.zeros(count, dtype=torch.int64, device=packed_rows.device)
            for offset in range((shift + self.bits + 7) // 8):
                wide |= packed_rows[:, byte + offset].to(torch.int64) << (8 * offset)
            out[:, token] = (wide >> shift) & mask
        return out

    def budget(self) -> int:
        """Packed bytes: `row_bytes` plus one length byte a row."""
        return self.n * (self.row_bytes + 1)


class CodedFacts(nn.Module):
    """A fact store indexed by `(entity, relation)` with a deduplicated value table.

    `write(facts)` takes `[n, 3]` rows `(entity, relation, value_pointer)` and stores
    `(relation, pointer)` in the entity's block. `read(query)` takes `[m, 2]` rows
    `(entity, relation)` and returns the value tokens and lengths. Both are exact:
    a missing key is a `LoudError`, never a nearest match. Duplicate keys are
    last-write-wins, so a second write to a key replaces its value.
    """

    offsets: torch.Tensor
    entries: torch.Tensor

    def __init__(
        self,
        entities: int,
        relations: int,
        values: int,
        *,
        dim: int = 768,
        max_tokens: int = 8,
        value_bits: int = 16,
        bits: int = 2,
    ) -> None:
        """Build the two codebooks, the value table and an empty fact index."""
        super().__init__()
        if entities < 1 or relations < 1 or values < 1:
            raise LoudError(
                f"CodedFacts got entities={entities}, relations={relations}, values={values}",
                "every table needs at least one row",
            )
        self.n_entities = entities
        self.n_relations = relations
        self.n_values = values
        self.relation_bits = max(1, (relations - 1).bit_length())
        self.pointer_bits = max(1, (values - 1).bit_length())
        self.entry_bytes = (self.relation_bits + self.pointer_bits + 7) // 8
        self.entity_table = EntityTable(entities, dim, bits)
        self.relation_table = EntityTable(relations, dim, bits)
        self.value_table = ValueTable(values, max_tokens, value_bits)
        self.register_buffer("offsets", torch.zeros(entities + 1, dtype=torch.int32))
        self.register_buffer("entries", torch.zeros((0, self.entry_bytes), dtype=torch.uint8))

    @property
    def capacity(self) -> int:
        """How many distinct `(entity, relation)` keys the index can hold."""
        return self.n_entities * self.n_relations

    @torch.no_grad()
    def write(self, facts: torch.Tensor, counters: Counters | None = None) -> int:
        """Store `[n, 3]` facts and return the number of distinct keys now held.

        `facts` is `(entity, relation, value_pointer)`. The write merges with what is
        already stored: a key written again keeps its last value. The index is rebuilt
        from the merged rows, which is the cost of an exact sparse index; this store is
        for bulk loads, not for a per-token update loop.
        """
        if facts.dim() != 2 or facts.shape[1] != 3:
            raise LoudError(
                f"CodedFacts.write got facts {tuple(facts.shape)}",
                "pass [n, 3] rows (entity, relation, value_pointer)",
            )
        if facts.device != self.offsets.device:
            raise LoudError(
                f"CodedFacts.write got facts on {facts.device}",
                f"move the store or the facts to one device ({self.offsets.device})",
            )
        facts = facts.to(torch.int64)
        written = int(facts.shape[0])
        if written:
            entity, relation, value = facts[:, 0], facts[:, 1], facts[:, 2]
            if int(entity.min()) < 0 or int(entity.max()) >= self.n_entities:
                raise LoudError(
                    f"CodedFacts.write entity outside [0, {self.n_entities})",
                    "size the entity table to the entities before writing",
                )
            if int(relation.min()) < 0 or int(relation.max()) >= self.n_relations:
                raise LoudError(
                    f"CodedFacts.write relation outside [0, {self.n_relations})",
                    "size the relation table to the relations before writing",
                )
            if int(value.min()) < 0 or int(value.max()) >= self.n_values:
                raise LoudError(
                    f"CodedFacts.write value pointer outside [0, {self.n_values})",
                    "intern the value before writing the fact",
                )
        if self.entries.shape[0]:
            facts = torch.cat((self._decode(), facts), dim=0)
        stored = self._build(facts)
        if counters is not None:
            counters.count("coded_facts_write", written)
        return stored

    @torch.no_grad()
    def read(
        self, query: torch.Tensor, counters: Counters | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the values for `[m, 2]` `(entity, relation)` queries.

        One offset gather, one block gather bounded by the entity's fact count, one
        value fetch. The relation is found by comparison inside the block, not by a
        matmul and not by a learned router. A key that was never written raises.
        """
        if query.dim() != 2 or query.shape[1] != 2:
            raise LoudError(
                f"CodedFacts.read got query {tuple(query.shape)}",
                "pass [m, 2] rows (entity, relation)",
            )
        if query.device != self.offsets.device:
            raise LoudError(
                f"CodedFacts.read got a query on {query.device}",
                f"move the store or the query to one device ({self.offsets.device})",
            )
        query = query.to(torch.int64)
        count = int(query.shape[0])
        if count == 0:
            return self.value_table.fetch(torch.zeros(0, dtype=torch.int64, device=query.device))
        entity, relation = query[:, 0], query[:, 1]
        if int(entity.min()) < 0 or int(entity.max()) >= self.n_entities:
            raise LoudError(
                f"CodedFacts.read entity outside [0, {self.n_entities})",
                "read only entities the table owns",
            )
        if int(relation.min()) < 0 or int(relation.max()) >= self.n_relations:
            raise LoudError(
                f"CodedFacts.read relation outside [0, {self.n_relations})",
                "read only relations the table owns",
            )
        start = self.offsets.index_select(0, entity).to(torch.int64)
        stop = self.offsets.index_select(0, entity + 1).to(torch.int64)
        size = stop - start
        width = int(size.max())
        if width == 0:
            raise LoudError(
                f"CodedFacts.read got {count} facts that were never written",
                "write the fact before reading it; a read is exact, not a guess",
            )
        position = torch.arange(width, device=query.device).unsqueeze(0)
        index = start.unsqueeze(1) + position
        live = position < size.unsqueeze(1)
        index = index.clamp(max=self.entries.shape[0] - 1)
        record = self._unpack(self.entries.index_select(0, index.reshape(-1))).reshape(count, width)
        match = ((record >> self.pointer_bits) == relation.unsqueeze(1)) & live
        missing = int((~match.any(dim=1)).sum())
        if missing:
            raise LoudError(
                f"CodedFacts.read got {missing} of {count} facts that were never written",
                "write the fact before reading it; a read is exact, not a guess",
            )
        choice = match.to(torch.int64).argmax(dim=1)
        chosen = record[torch.arange(count, device=query.device), choice]
        pointer = chosen & ((1 << self.pointer_bits) - 1)
        tokens, lengths = self.value_table.fetch(pointer)
        if counters is not None:
            counters.count("coded_facts_read", count)
        return tokens, lengths

    def intern(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor | None = None,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Intern value token rows and return their pointers; see `ValueTable.intern`."""
        pointer = self.value_table.intern(tokens, lengths)
        if counters is not None:
            counters.count("coded_facts_intern", int(pointer.numel()))
        return pointer

    def enable(self, counters: Counters) -> None:
        """Bind the read and write counters, so `Counters.check` can prove they ran."""
        counters.enable(
            "coded_facts_read",
            counter="coded_facts_read",
            why="a read must report the facts it fetched; zero means the store was "
            "built and never queried",
        )
        counters.enable(
            "coded_facts_write",
            counter="coded_facts_write",
            why="a write must report the facts it stored; zero means the store is empty",
        )

    def budget(self) -> dict[str, float | int]:
        """Packed arithmetic for the fact index and the fixed codebooks, in bytes."""
        facts = int(self.entries.shape[0])
        fact_bytes = int(self.entries.numel()) + int(self.offsets.numel()) * 4
        entity_bytes = self.entity_table.budget()
        relation_bytes = self.relation_table.budget()
        value_bytes = self.value_table.budget()
        table_bytes = entity_bytes + relation_bytes + value_bytes
        return {
            "facts": facts,
            "fact_bytes": fact_bytes,
            "bytes_per_fact": fact_bytes / facts if facts else 0.0,
            "entity_bytes": entity_bytes,
            "relation_bytes": relation_bytes,
            "value_bytes": value_bytes,
            "table_bytes": table_bytes,
            "total_bytes": fact_bytes + table_bytes,
            "total_bytes_per_fact": (fact_bytes + table_bytes) / facts if facts else 0.0,
            "entry_bytes": self.entry_bytes,
            "entry_bits": self.relation_bits + self.pointer_bits,
            "key_capacity": self.capacity,
        }

    def _build(self, facts: torch.Tensor) -> int:
        """Sort by key, keep the last row of each key, and rebuild offsets and entries."""
        if facts.shape[0] == 0:
            self.entries = self.entries.new_zeros((0, self.entry_bytes))
            self.offsets = torch.zeros(
                self.n_entities + 1, dtype=torch.int32, device=self.offsets.device
            )
            return 0
        key = facts[:, 0] * self.n_relations + facts[:, 1]
        order = torch.argsort(key, stable=True)
        key = key[order]
        keep = torch.ones_like(key, dtype=torch.bool)
        keep[:-1] = key[1:] != key[:-1]
        facts = facts[order][keep]
        entity = facts[:, 0]
        counts = torch.bincount(entity, minlength=self.n_entities)
        total = int(counts.sum())
        if total > 2**31 - 1:
            raise LoudError(
                f"CodedFacts holds {total} facts, beyond its int32 offsets",
                "the declared 1.8e9 facts fit; a larger store needs int64 offsets",
            )
        self.offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.int32, device=self.offsets.device),
                torch.cumsum(counts, dim=0).to(torch.int32),
            )
        )
        self.entries = self._pack(facts[:, 1], facts[:, 2])
        return int(facts.shape[0])

    def _decode(self) -> torch.Tensor:
        """Rebuild `[n, 3]` facts from the index, for the merge in `write`."""
        counts = (self.offsets[1:] - self.offsets[:-1]).to(torch.int64)
        entity = torch.repeat_interleave(
            torch.arange(self.n_entities, dtype=torch.int64, device=self.offsets.device),
            counts,
        )
        record = self._unpack(self.entries)
        relation = record >> self.pointer_bits
        value = record & ((1 << self.pointer_bits) - 1)
        return torch.stack((entity, relation, value), dim=1)

    def _pack(self, relation: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """`[n]` relation and pointer -> `[n, entry_bytes]` little-endian records."""
        record = (relation << self.pointer_bits) | value
        out = torch.zeros(
            (record.numel(), self.entry_bytes), dtype=torch.uint8, device=record.device
        )
        for byte in range(self.entry_bytes):
            out[:, byte] = ((record >> (8 * byte)) & 0xFF).to(torch.uint8)
        return out

    def _unpack(self, entries: torch.Tensor) -> torch.Tensor:
        """`[n, entry_bytes]` -> `[n]` records; the exact inverse of `_pack`."""
        record = torch.zeros(entries.shape[0], dtype=torch.int64, device=entries.device)
        for byte in range(self.entry_bytes):
            record |= entries[:, byte].to(torch.int64) << (8 * byte)
        return record
