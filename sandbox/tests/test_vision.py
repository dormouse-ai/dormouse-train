"""The vision interface, tested outside the engine stack.

The engine used to build the projector inside `DormouseModel` and mask the
placeholder positions in the loss. The mechanism now lives in the sandbox, so the
harness supplies `projector`, `vision_tokens` and `config.d_model`; the invariants
ported here are the ones that belong to the interface itself: placeholders are
replaced, the tail is untouched, the counter reports, and a missing or mistyped
feature tensor is refused by name. The engine-side integration tests (state-dict
keys, loss masking) moved out with the integration.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from dormouse_sandbox.vision import Projector, project_vision

D_MODEL = 32
TOKENS = 2


def harness() -> SimpleNamespace:
    """The attributes `project_vision` reads, on a plain object."""
    return SimpleNamespace(
        projector=Projector(D_MODEL),
        vision_tokens=TOKENS,
        config=SimpleNamespace(d_model=D_MODEL),
    )


def test_the_projector_maps_a_pair_back_to_the_stream_width() -> None:
    projector = Projector(D_MODEL)
    out = projector(torch.randn(2, TOKENS, 2 * D_MODEL))
    assert out.shape == (2, TOKENS, D_MODEL)


def test_project_vision_replaces_only_the_placeholders() -> None:
    torch.manual_seed(0)
    model = harness()
    h = torch.randn(2, 16, D_MODEL)
    features = torch.randn(2, TOKENS, D_MODEL)
    out = project_vision(model, h, features, None)
    assert out.shape == h.shape
    assert not torch.allclose(out[:, :TOKENS], h[:, :TOKENS])
    assert torch.equal(out[:, TOKENS:], h[:, TOKENS:])


def test_the_vision_branch_reports_its_tokens() -> None:
    torch.manual_seed(14)
    model = harness()
    counters = Counters()
    h = torch.randn(2, 16, D_MODEL)
    project_vision(model, h, torch.randn(2, TOKENS, D_MODEL), counters)
    assert counters.counts["vision_tokens"] == 2 * TOKENS
    counters.check()


def test_vision_on_without_features_is_refused() -> None:
    with pytest.raises(LoudError, match="no vision features"):
        project_vision(harness(), torch.randn(2, 16, D_MODEL), None, None)


def test_vision_features_must_match_the_placeholders() -> None:
    with pytest.raises(LoudError, match="placeholders want"):
        project_vision(
            harness(), torch.randn(2, 16, D_MODEL), torch.zeros(2, TOKENS + 1, D_MODEL), None
        )
