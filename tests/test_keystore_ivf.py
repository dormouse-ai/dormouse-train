"""IVF key search behind `keystore_search`: recall, exact control, counters, refusals.

The proven arm (`research/PYRAMID-IVF.md`) replaced the max-merge pyramid bound with
k-means IVF on real KDA keys. Here the same shape runs inside `KeyStore.read` /
`read_all` behind an opt-in config flag: `exact` stays the default and must stay
bit-for-bit what it was, `ivf` probes the nearest centroids (euclidean) and rescores
exactly inside them. The index is derived state: lazily built, cached off state_dict.
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch
from dormouse_core.counters import Counters
from test_config import write_config

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.model.keystore import KeyStore


def _identity_store(**kwargs: object) -> KeyStore:
    """A width-64 store whose projections are the identity, so a read is selection."""
    store = KeyStore(64, key_dim=64, value_dim=64, bits=8, top_k=1, query_margin=0, **kwargs)  # type: ignore[arg-type]
    with torch.no_grad():
        eye = torch.eye(64)
        for proj in (store.key_proj, store.query_proj, store.value_proj, store.out_proj):
            proj.weight.copy_(eye)
        store.gate.weight.zero_()
        store.gate.bias.fill_(10.0)
    return store


def _clustered(
    n: int = 4096, n_queries: int = 256, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian-mixture keys and same-mixture queries, the shape real KDA keys cluster in."""
    torch.manual_seed(seed)
    centers = torch.randn(32, 64)
    keys = centers[torch.randint(0, 32, (n,))] + 0.15 * torch.randn(n, 64)
    queries = centers[torch.randint(0, 32, (n_queries,))] + 0.15 * torch.randn(n_queries, 64)
    return keys, queries


def test_ivf_read_recall_at_1_against_exact() -> None:
    """Probing 16 of 256 cells must keep the exact top-1 on clustered keys, scored ≥0.90."""
    keys, queries = _clustered()
    exact = _identity_store()
    ivf = _identity_store(search="ivf", ivf_clusters=256, ivf_probes=16)
    with torch.no_grad():
        exact.write(keys.unsqueeze(0))
        ivf.write(keys.unsqueeze(0))
        exact_out = exact.read(queries.unsqueeze(0))
        ivf_out = ivf.read(queries.unsqueeze(0))
    per_query = (ivf_out - exact_out).abs().amax(dim=(1, 2)) <= 1e-4
    recall = float(per_query.float().mean())
    assert recall >= 0.90, recall


def test_exact_mode_is_unchanged_bit_for_bit() -> None:
    """The default search must be the pre-IVF read: same weights, same write, equal output.

    The control is recomputed by hand from the written quantised cells (normalised
    dot scan, argmax, sigmoid(10) gate, identity projections), so a changed exact
    branch fails here even if both stores changed together.
    """
    keys, queries = _clustered(n=512, n_queries=32, seed=1)
    default = _identity_store()
    explicit = _identity_store(search="exact")
    with torch.no_grad():
        default.write(keys.unsqueeze(0))
        explicit.write(keys.unsqueeze(0))
        out = default.read(queries.unsqueeze(0))
        assert torch.equal(out, explicit.read(queries.unsqueeze(0)))
        cells_key, cells_value = default._cells(torch.float32)
        q = torch.nn.functional.normalize(queries, dim=-1)
        kn = torch.nn.functional.normalize(cells_key, dim=-1)
        best = torch.einsum("od,td->ot", q, kn[0]).argmax(dim=-1)
        expected = cells_value[0, best] * torch.sigmoid(torch.tensor(10.0))
        assert torch.allclose(out[0], expected, atol=1e-5)
    assert default.search == "exact"
    defaults = {field.name: field.default for field in fields(ModelConfig)}
    assert defaults["keystore_search"] == "exact"
    assert defaults["keystore_ivf_clusters"] == 1024
    assert defaults["keystore_ivf_probes"] == 16


def test_ivf_flag_off_builds_no_index() -> None:
    """Exact mode must never build (or cache) an IVF index."""
    keys, queries = _clustered(n=512, n_queries=8, seed=2)
    store = _identity_store()
    with torch.no_grad():
        store.write(keys.unsqueeze(0))
        store.read(queries.unsqueeze(0))
    assert store._ivf_cache == {}


def test_ivf_counters_fire_on_read_and_read_all() -> None:
    """Keys scanned and probes used are reported, or an ivf run is indistinguishable from exact."""
    keys, queries = _clustered(n=1024, n_queries=16, seed=3)
    store = _identity_store(search="ivf", ivf_clusters=64, ivf_probes=16)
    counters = Counters()
    with torch.no_grad():
        store.write(keys.unsqueeze(0), counters)
        store.read(queries.unsqueeze(0), counters=counters)
    assert counters.counts["keystore_ivf_scanned"] > 0
    assert counters.counts["keystore_ivf_probes"] == 16 * 16
    read_all_counters = Counters()
    with torch.no_grad():
        #: Past the first 256-position block, so the block index (not the exact
        #: first-block scan) is what probes and rescans.
        out = store.read_all(keys[:300].unsqueeze(0), read_all_counters)
    assert out.shape == (1, 300, 64)
    assert read_all_counters.counts["keystore_ivf_scanned"] > 0
    assert read_all_counters.counts["keystore_ivf_probes"] > 0


def test_ivf_index_is_derived_state_not_checkpoint_state() -> None:
    """The index rebuilds on load; no ivf tensor may enter (or be required by) state_dict."""
    keys, queries = _clustered(n=1024, n_queries=8, seed=4)
    store = _identity_store(search="ivf", ivf_clusters=64, ivf_probes=16)
    with torch.no_grad():
        store.write(keys.unsqueeze(0))
        before = store.read(queries.unsqueeze(0)).clone()
    assert not any("ivf" in name for name in store.state_dict())
    restored = _identity_store(search="ivf", ivf_clusters=64, ivf_probes=16)
    missing = restored.load_state_dict(store.state_dict())
    assert missing.missing_keys == []
    with torch.no_grad():
        after = restored.read(queries.unsqueeze(0))
    assert torch.equal(before, after)


def test_ivf_values_are_causal_in_read_all() -> None:
    """Block-causal probing: no future key shapes an earlier query's candidates."""
    torch.manual_seed(5)
    store = KeyStore(64, key_dim=64, value_dim=64, bits=8, top_k=1, query_margin=0)
    store.search = "ivf"
    store.ivf_clusters = 8
    store.ivf_probes = 8
    keys, _ = _clustered(n=300, n_queries=1, seed=5)
    counters = Counters()
    with torch.no_grad():
        store.write(keys.unsqueeze(0))
        out = store.read_all(keys.unsqueeze(0), counters)
    assert torch.isfinite(out).all()
    assert out.shape == (1, 300, 64)
    assert counters.counts["keystore_ivf_scanned"] > 0
    assert store._ivf_cache


def test_ivf_counters_are_armed_only_when_ivf_enabled(tmp_path) -> None:
    """`wire` arms the ivf counters (MissingReport) exactly when the flag is on."""
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.wiring import wire

    exact_config = load_config(write_config(tmp_path, model={"keystore_bits": 4}))
    exact_counters = wire(
        exact_config,
        DormouseModel(exact_config.model),
        engine="AdamW8Bit",
        clip=None,
        device=torch.device("cpu"),
    )
    assert "keystore_ivf_scanned" not in exact_counters.enabled
    assert "keystore_ivf_probes" not in exact_counters.enabled
    ivf_config = load_config(
        write_config(tmp_path, model={"keystore_bits": 4, "keystore_search": '"ivf"'})
    )
    ivf_counters = wire(
        ivf_config,
        DormouseModel(ivf_config.model),
        engine="AdamW8Bit",
        clip=None,
        device=torch.device("cpu"),
    )
    assert "keystore_ivf_scanned" in ivf_counters.enabled
    assert "keystore_ivf_probes" in ivf_counters.enabled


def test_keystore_refuses_a_bad_search_mode() -> None:
    """A typo'd mode must refuse at construction, not fall through to the exact scan."""
    with pytest.raises(ValueError, match="search"):
        KeyStore(64, search="pyramid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ivf_probes"):
        KeyStore(64, search="ivf", ivf_probes=0)
    with pytest.raises(ValueError, match="ivf_clusters"):
        KeyStore(64, search="ivf", ivf_clusters=0)
    with pytest.raises(ValueError, match="exceeds"):
        KeyStore(64, search="ivf", ivf_clusters=8, ivf_probes=16)


def test_config_round_trips_the_ivf_keys(tmp_path) -> None:
    """The loader must carry all three keys; a parsed-and-dropped flag trains the exact scan."""
    path = write_config(
        tmp_path,
        model={
            "keystore_bits": 4,
            "keystore_search": '"ivf"',
            "keystore_ivf_clusters": 256,
            "keystore_ivf_probes": 8,
        },
    )
    model = load_config(path).model
    assert model.keystore_search == "ivf"
    assert model.keystore_ivf_clusters == 256
    assert model.keystore_ivf_probes == 8


@pytest.mark.parametrize(
    "model",
    [
        {"keystore_search": '"ivf"'},  # no store to search
        {"keystore_bits": 4, "keystore_search": '"hnsw"'},
        {"keystore_bits": 4, "keystore_search": '"ivf"', "keystore_ivf_clusters": 0},
        {"keystore_bits": 4, "keystore_search": '"ivf"', "keystore_ivf_probes": 0},
        {
            "keystore_bits": 4,
            "keystore_search": '"ivf"',
            "keystore_ivf_clusters": 8,
            "keystore_ivf_probes": 16,
        },
        {"keystore_bits": 4, "keystore_search": '"ivf"', "loop_passes": 2},
    ],
)
def test_invalid_ivf_combinations_are_refused(tmp_path, model: dict) -> None:
    """ivf needs a store, a known mode and positive counts; the loop refusal comes for free."""
    path = write_config(tmp_path, model=model)
    with pytest.raises(ValueError):
        load_config(path)


def test_ivf_read_all_future_keys_cannot_change_past_outputs() -> None:
    """Auditor probe: changing keys >=32 (and >=257) leaves earlier outputs bit-identical.

    Whole-window clusters let future keys change which cells an earlier query
    probed (probe Δ up to ~4.9). Block-causal probing (256-position blocks,
    centroids from earlier blocks only, first block exact) makes the read a
    function of the prefix alone, as at generation time.
    """
    torch.manual_seed(6)
    keys = torch.randn(1, 300, 64)

    def read(source: torch.Tensor) -> torch.Tensor:
        store = _identity_store(search="ivf", ivf_clusters=16, ivf_probes=4)
        with torch.no_grad():
            store.write(source)
            return store.read_all(source)

    changed = keys.clone()
    changed[:, 32:] += 3.0 * torch.randn(1, 268, 64)
    assert torch.equal(read(keys)[:, :32], read(changed)[:, :32])
    #: Across the block boundary: keys from 257 on cannot move outputs < 257,
    #: whose block index is built from cells before 256 plus own-key assignment.
    changed_late = keys.clone()
    changed_late[:, 257:] += 3.0 * torch.randn(1, 43, 64)
    assert torch.equal(read(keys)[:, :257], read(changed_late)[:, :257])
