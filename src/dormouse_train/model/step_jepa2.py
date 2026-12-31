"""Faithful StepJEPA (arXiv:2611.40377v3, §2 + Fig. 3/6, App. A) on a real backbone.

Experimental only: nothing here is wired into DormouseModel, the config, or
any production training path. ``FaithfulStepJEPA`` wraps an existing
``DormouseModel`` and makes the *same* backbone play the encoder,
predictor, decoder and readout roles in separate batched passes, separated
by learned role embeddings and by the pass construction itself (causal
ordering inside each pass realizes the paper's structured masks, §A.1 /
Fig. 6, without a mask tensor; see the module docstring of the experiment
in ``research/JEPA-FAITHFUL.md`` for the mapping and the simplifications).

Design points that differ from the earlier bolt-on head
(``model/step_jepa.py``):

* roles: ``e_prob, e_step, e_lat, e_draft, e_canv, e_ans`` (paper §2.1,
  including ``e_canv`` for step-decoding canvas tokens) added to the
  respective token/latent embeddings at the input layer;
* encoder: K learned attention-pooling queries over a step's token hidden
  states, pooled vector projected by ``W_out`` and put on the
  zero-mean/unit-variance sphere by a parameter-free LayerNorm;
* predictor: prior latents enter as ``W_in z + e_lat`` after the prompt
  tokens under a block-causal (causal-ordered) pass; K private draft slots
  start from learned vectors ``+ e_draft``, are projected out to a
  candidate ``LN(W_out h)``, projected back as ``W_in zhat + e_draft`` and
  re-run for M=2 inner passes; a halting logit is read from the mean-pooled
  final draft hidden state;
* decoder: ``W_in z + e_lat`` prepended to step tokens (``+ e_canv``,
  teacher-forced/shifted) through the same backbone; the tied head scores
  the step tokens. This pass *is* role D, not a side MLP;
* readout: ``[prompt; W_in zhat_1:T + e_lat]`` at the input layer, then one
  ``e_ans`` canvas token whose hidden state predicts the answer. V2 adds a
  chunked/Markov readout (``readout_chunked_*``): the answer is emitted as a
  token sequence in chunks of <=4 tokens; each chunk is a fresh backbone
  pass conditioning on the problem plus the latent chain plus only the last
  2 emitted chunks, with emitted-token RoPE positions restarting per pass
  (window-local), so emitted history never grows with chain depth;
* positioning: latent step blocks share one RoPE base position
  (``|x| + delta`` plus intra-block slot offsets, ``delta`` jittered in
  training, 0 at eval), so mask order carries step order and rotary phase
  does not drift with depth (paper §2.3 / A.1). DormouseModel does not
  thread RoPE positions or masks through ``_hidden`` (GQA is
  ``is_causal=True`` with implicit arange positions), so this module runs
  the plain blocks directly with an explicit ``positions`` tensor; a unit
  test pins parity with ``_hidden(embedded=True)`` at arange positions.

Loss assembly (paper eq. 1, unit weights) lives with the experiment
harness: ``L_JEPA`` (slot MSE vs stop-gradient gold) + SIGReg
(Epps-Pulley quadrature, App. A, on gold and predicted latents) +
``w_dec (L_rec + L_pdec)`` + ``L_done`` + ``L_ans``, with ``S_ro``
differentiable self-rollout passes feeding predicted latents back before
the readout.

Latent width: the paper keeps ``z in R^{K x d}`` (slot width = backbone
width, overhead ``2 d^2``). At this experiment's 3-layer d=384 backbone
that alone is ~6% of parameters, so the slot width ``d_z`` is a constructor
argument (default 64, overhead ~1%) and the projections are
``W_in: d_z -> d`` / ``W_out: d -> d_z`` slot-wise. The roles, passes,
masks-by-construction and losses are unchanged; only the slot width is
compressed. This is stated, not hidden.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from .block import Block
from .model import DormouseModel

__all__ = ["FaithfulStepJEPA", "sigreg_loss"]

#: Role embedding rows, in order.
ROLE_PROB, ROLE_STEP, ROLE_LAT, ROLE_DRAFT, ROLE_CANV, ROLE_ANS = range(6)
N_ROLES = 6

#: Epps-Pulley quadrature grid (paper App. A: 17 points on [-4, 4]).
SIGREG_XI = torch.linspace(-4.0, 4.0, 17)


def _ln(z: torch.Tensor) -> torch.Tensor:
    """Parameter-free LayerNorm over the last dim: the latent sphere map."""
    return F.layer_norm(z, (z.shape[-1],))


def sigreg_loss(v: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Epps-Pulley SIGReg for ``v [N, d]`` against ``N(0, 1)`` (App. A).

    ``directions [D_u, d]`` are fixed random unit vectors; the 1-D
    projections ``a = v @ u`` must match the standard normal characteristic
    function ``exp(-xi^2/2)`` in the weighted squared distance
    ``int |ECF(xi) - exp(-xi^2/2)|^2 exp(-xi^2/2) dxi`` over the 17-point
    quadrature grid. Uses cos/sin sums (ECF is real+imag), trapezoid rule.
    """
    if v.shape[0] < 2:
        return v.new_zeros(())
    xi = SIGREG_XI.to(device=v.device, dtype=torch.float32)  # [G]
    a = v.float() @ directions.float().T  # [N, Du]
    ang = a.unsqueeze(-1) * xi.view(1, 1, -1)  # [N, Du, G]
    ecf_re = ang.cos().mean(dim=0)  # [Du, G]
    ecf_im = ang.sin().mean(dim=0)
    target_cf = torch.exp(-0.5 * xi * xi)  # [G]
    dist = (ecf_re - target_cf.view(1, -1)) ** 2 + ecf_im**2  # [Du, G]
    weight = target_cf.view(1, -1)
    # Trapezoid over xi with spacing 0.5; endpoints half-weighted.
    trap = torch.full_like(xi, 0.5)
    trap[1:-1] = 1.0
    return (dist * weight * trap.view(1, -1)).sum(dim=-1).mean() * 0.5


class FaithfulStepJEPA(nn.Module):
    """One shared DormouseModel backbone in the E/P/D/R roles (Fig. 3)."""

    def __init__(
        self,
        backbone: DormouseModel,
        *,
        latent_dim: int = 64,
        slots: int = 2,
        draft_passes: int = 2,
        jitter_max: int = 16,
        sigreg_dirs: int = 128,
    ) -> None:
        super().__init__()
        cfg = backbone.config
        refused = [
            name
            for name, bad in (
                ("loop_passes != 1", backbone.loop_passes != 1),
                ("token_merge", backbone.token_merge is not None),
                ("keystore", backbone.keystore is not None),
                ("slot memory", backbone.slots is not None),
                ("vision projector", backbone.projector is not None),
                ("delta experts", backbone.experts is not None),
                ("MoD/MoR routing", backbone.mod or backbone.mor),
                ("factored embedding", not isinstance(backbone.embed, nn.Embedding)),
                ("patcher/local tokens", cfg.patch_size != 1),
            )
            if bad
        ]
        if refused:
            raise LoudError(
                f"FaithfulStepJEPA needs a plain single-pass GQA backbone; refused: {refused}",
                "the role passes run the blocks directly with explicit RoPE "
                "positions; loops/merges/stores would change the function",
            )
        for block in backbone.blocks:
            if not isinstance(block, Block) or not block.is_gqa:
                raise LoudError(
                    "FaithfulStepJEPA needs plain GQA blocks (explicit RoPE "
                    "positions are a GQA-only path); got a non-GQA block",
                    "build the tiny backbone with attn_pattern all 'gqa'",
                )
        self.backbone = backbone
        self.d_model = int(cfg.d_model)
        self.latent_dim = int(latent_dim)
        self.slots = int(slots)
        self.draft_passes = int(draft_passes)
        self.jitter_max = int(jitter_max)
        d, dz, k = self.d_model, self.latent_dim, self.slots
        #: Role embeddings (paper §2.1): one row per role, added at input.
        self.roles = nn.Parameter(torch.randn(N_ROLES, d) * 0.02)
        #: Encoder attention-pooling queries q_1..q_K in R^d (App. A eq.).
        self.pool_queries = nn.Parameter(torch.randn(k, d) * 0.02)
        #: Private draft slot initial vectors u^(0) (Fig. 7a).
        self.draft_init = nn.Parameter(torch.randn(k, d) * 0.02)
        #: Representation-space projections (paper: W_in, W_out in R^{d x d};
        #: here slot-wise between d_z and d, see module docstring).
        self.w_in = nn.Linear(dz, d, bias=False)
        self.w_out = nn.Linear(d, dz, bias=False)
        #: Halting head on mean-pooled draft hidden state (§2.1 item 2).
        self.halt_head = nn.Linear(d, 1)
        #: Fixed SIGReg sketch directions (unit vectors in R^{d_z}).
        g = torch.Generator().manual_seed(20261211)
        dirs = torch.randn(sigreg_dirs, dz, generator=g)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        self.register_buffer("sigreg_directions", dirs)

    # ------------------------------------------------------------------ utils
    @property
    def extra_params(self) -> int:
        """Parameters beyond the shared backbone (paper counts the same set)."""
        mods: tuple[nn.Module | torch.Tensor, ...] = (
            self.roles,
            self.pool_queries,
            self.draft_init,
            self.w_in,
            self.w_out,
            self.halt_head,
        )
        total = 0
        for m in mods:
            if isinstance(m, nn.Module):
                total += sum(int(p.numel()) for p in m.parameters())
            else:
                total += int(m.numel())
        return total

    def backbone_pass(self, embeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Run the plain backbone on embedded vectors with given RoPE positions.

        ``embeds [B, S, d]``, ``positions [B, S]`` long. Mirrors
        ``DormouseModel._hidden(embedded=True)`` for a plain config (see
        parity test); the explicit positions are what carry the shared
        latent RoPE base + jitter of §2.3.
        """
        if int(positions.max()) >= self.backbone.config.seq_len:
            raise LoudError(
                f"RoPE position {int(positions.max())} exceeds seq_len "
                f"{self.backbone.config.seq_len}",
                "shorten the pass or raise the backbone seq_len",
            )
        h = embeds
        for block in self.backbone.blocks:
            h = block(h, None, positions)
        return cast(torch.Tensor, self.backbone.norm(h))

    def _embed_tokens(self, ids: torch.Tensor, role: int) -> torch.Tensor:
        return cast(torch.Tensor, self.backbone.embed(ids)) + self.roles[role]

    def _latent_slots(self, z: torch.Tensor, role: int) -> torch.Tensor:
        """``[..., K, d_z]`` -> ``[..., K, d]`` via W_in + role (slot-wise)."""
        return cast(torch.Tensor, self.w_in(z)) + self.roles[role]

    # --------------------------------------------------------------- encoder E
    def encode_steps(
        self, step_ids: torch.Tensor, token_valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """E: ``step_ids [B, N, L]`` -> gold latents ``[B, N, K, d_z]``.

        Each step is an independent batched pass (block-diagonal encoder
        mask: a step's tokens pool only over that step), tokens tagged
        ``e_step`` at arange positions. Pooling follows App. A:
        ``alpha_{k,l} = softmax_l(q_k . h_l / sqrt(d))`` over valid tokens,
        ``z_k = LN(W_out sum_l alpha_{k,l} h_l)``.
        """
        b, n, length = step_ids.shape
        ids = step_ids.reshape(b * n, length)
        emb = self._embed_tokens(ids, ROLE_STEP)
        pos = torch.arange(length, device=ids.device).unsqueeze(0).expand(b * n, length)
        h = self.backbone_pass(emb, pos)  # [B*N, L, d]
        if token_valid is None:
            valid = torch.ones(b * n, length, dtype=torch.bool, device=ids.device)
        else:
            valid = token_valid.reshape(b * n, length)
        scores = torch.einsum("kd,bld->bkl", self.pool_queries, h) / self.d_model**0.5
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        # Fully-padded step rows: softmax(-inf) is NaN; pooled vector is 0 there
        # (callers mask those steps out of every loss).
        alpha = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        pooled = torch.einsum("bkl,bld->bkd", alpha, h)  # [B*N, K, d]
        z = _ln(self.w_out(pooled))
        return z.view(b, n, self.slots, self.latent_dim)

    # ------------------------------------------------------------- predictor P
    def predict_step(
        self,
        prompt_ids: torch.Tensor,
        prior_z: torch.Tensor | None,
        action_ids: torch.Tensor,
        delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One predictor step with M inner draft passes.

        ``prompt_ids [B, Px]`` (``e_prob``), ``prior_z [B, P, K, d_z]`` gold
        or predicted blocks (``W_in z + e_lat``, all sharing RoPE base
        ``Px + delta``), ``action_ids [B, A]`` conditioning tokens for this
        step (``e_prob``), then K draft slots. Returns ``(zhat [B,K,d_z],
        halt_logit [B], draft_hidden [B,K,d])`` after the final draft pass.
        Causal order inside the pass is the block-causal mask: draft slots
        read prompt, prior blocks, the action spec and earlier draft slots,
        and nothing reads a later step.
        """
        b, px = prompt_ids.shape
        dev = prompt_ids.device
        if delta is None:
            delta = torch.zeros(b, dtype=torch.long, device=dev)
        k = self.slots
        seqs: list[torch.Tensor] = [self._embed_tokens(prompt_ids, ROLE_PROB)]
        poss: list[torch.Tensor] = [torch.arange(px, device=dev).unsqueeze(0).expand(b, px)]
        base = px + delta  # [B] shared latent RoPE base
        if prior_z is not None and prior_z.shape[1] > 0:
            pblocks = prior_z.shape[1]
            lat = self._latent_slots(prior_z, ROLE_LAT).reshape(b, pblocks * k, self.d_model)
            slot_off = torch.arange(k, device=dev).repeat(pblocks)
            lat_pos = base.unsqueeze(1) + slot_off.unsqueeze(0)
            seqs.append(lat)
            poss.append(lat_pos)
        act_pos = base.unsqueeze(1) + k + torch.arange(action_ids.shape[1], device=dev).unsqueeze(0)
        seqs.append(self._embed_tokens(action_ids, ROLE_PROB))
        poss.append(act_pos)
        draft_pos = (
            base.unsqueeze(1) + k + action_ids.shape[1] + torch.arange(k, device=dev).unsqueeze(0)
        )
        prefix = torch.cat(seqs, dim=1)
        prefix_pos = torch.cat(poss, dim=1)
        candidate: torch.Tensor | None = None
        h_draft: torch.Tensor | None = None
        for m in range(self.draft_passes):
            if m == 0:
                draft_in = (
                    self.draft_init.unsqueeze(0).expand(b, k, self.d_model) + self.roles[ROLE_DRAFT]
                )
            else:
                assert candidate is not None
                draft_in = self._latent_slots(candidate, ROLE_DRAFT)
            seq = torch.cat([prefix, draft_in], dim=1)
            pos = torch.cat([prefix_pos, draft_pos], dim=1)
            h = self.backbone_pass(seq, pos)
            h_draft = h[:, -k:, :]
            candidate = _ln(self.w_out(h_draft))
        assert candidate is not None and h_draft is not None
        halt_logit = self.halt_head(h_draft.mean(dim=1)).squeeze(-1)
        return candidate, halt_logit, h_draft

    def predict_from_chain(
        self,
        prompt_ids: torch.Tensor,
        source_z: torch.Tensor,
        action_ids: torch.Tensor,
        delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Jacobi-style pass: predict every step from a source latent chain.

        ``source_z [B, T+1, K, d_z]`` (gold for teacher forcing, or
        ``[z0; zhat^(s-1)]`` for a self-rollout pass); step t reads blocks
        ``0..t`` of the source. Returns ``(zhat [B,T,K,d_z], halt [B,T])``.
        """
        _b, tmax, _ = action_ids.shape
        preds: list[torch.Tensor] = []
        halts: list[torch.Tensor] = []
        for t in range(tmax):
            cand, halt, _ = self.predict_step(
                prompt_ids, source_z[:, : t + 1], action_ids[:, t], delta
            )
            preds.append(cand)
            halts.append(halt)
        return torch.stack(preds, dim=1), torch.stack(halts, dim=1)

    def rollout_sequential(
        self,
        prompt_ids: torch.Tensor,
        action_ids: torch.Tensor,
        z0: torch.Tensor,
        delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference-style closed loop (§2.3): each committed candidate feeds
        the next step's prior chain. ``z0 [B,K,d_z]`` is the encoded initial
        state. Returns ``(zhat [B,T,K,d_z], halt [B,T])``."""
        _b, tmax, _ = action_ids.shape
        chain = z0.unsqueeze(1)
        preds: list[torch.Tensor] = []
        halts: list[torch.Tensor] = []
        for t in range(tmax):
            cand, halt, _ = self.predict_step(prompt_ids, chain, action_ids[:, t], delta)
            preds.append(cand)
            halts.append(halt)
            chain = torch.cat([chain, cand.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1), torch.stack(halts, dim=1)

    def rollout_scheduled(
        self,
        prompt_ids: torch.Tensor,
        action_ids: torch.Tensor,
        z0: torch.Tensor,
        gold_z: torch.Tensor,
        self_prob: float,
        delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequential rollout with scheduled sampling (v4 training form).

        ``z0 [B,K,d_z]`` is the encoded initial state, ``gold_z [B,T,K,d_z]``
        the gold transition latents aligned with ``action_ids``. At step t
        each prior block is the model's own prediction with per-row
        probability ``self_prob`` and the gold block otherwise, so
        ``self_prob=0`` reproduces teacher forcing (``predict_from_chain``
        on gold) and ``self_prob=1`` reproduces ``rollout_sequential``
        exactly. Chosen own predictions keep their graph: gradients flow
        through predictions fed back as priors at every later step.
        """
        b, tmax, _ = action_ids.shape
        preds: list[torch.Tensor] = []
        halts: list[torch.Tensor] = []
        for t in range(tmax):
            blocks = [z0.unsqueeze(1)]
            for i in range(t):
                use_self = torch.rand(b, device=prompt_ids.device) < float(self_prob)
                chosen = torch.where(use_self.view(b, 1, 1), preds[i], gold_z[:, i])
                blocks.append(chosen.unsqueeze(1))
            cand, halt, _ = self.predict_step(
                prompt_ids, torch.cat(blocks, dim=1), action_ids[:, t], delta
            )
            preds.append(cand)
            halts.append(halt)
        return torch.stack(preds, dim=1), torch.stack(halts, dim=1)

    # --------------------------------------------------------------- decoder D
    def decode_steps(self, z: torch.Tensor, step_ids: torch.Tensor) -> torch.Tensor:
        """D: reconstruct step tokens from latents through the backbone.

        ``z [..., K, d_z]``, ``step_ids [..., L]`` -> logits ``[..., L, V]``.
        Input is ``[W_in z + e_lat; shifted step tokens + e_canv]`` (BOS at
        the first canvas slot), teacher-forced; the head reads canvas
        positions. Gold ``z`` gives L_rec, predicted ``zhat`` gives L_pdec.
        """
        lead = z.shape[:-2]
        length = step_ids.shape[-1]
        zf = z.reshape(-1, self.slots, self.latent_dim)
        ids = step_ids.reshape(-1, length)
        bos = torch.full_like(ids[:, :1], 1)  # BOS token id (vocab layout of harness)
        shifted = torch.cat([bos, ids[:, :-1]], dim=1)
        seq = torch.cat(
            [self._latent_slots(zf, ROLE_LAT), self._embed_tokens(shifted, ROLE_CANV)],
            dim=1,
        )
        pos = (
            torch.arange(self.slots + length, device=z.device)
            .unsqueeze(0)
            .expand(zf.shape[0], self.slots + length)
        )
        h = self.backbone_pass(seq, pos)
        logits = cast(torch.Tensor, self.backbone.head(h[:, self.slots :, :]))
        return logits.view(*lead, length, -1)

    # ------------------------------------------------------- auxiliary L_cot
    def trace_step_ce(self, prompt_ids: torch.Tensor, steps_chain: torch.Tensor) -> torch.Tensor:
        """Explicit-trace LM cross-entropy (paper ``L_cot``, eq. 1 term iii).

        Plain causal pass ``[prompt (e_prob); step tokens (e_step)]`` through
        the shared backbone; returns per-token CE ``[B, N, L]`` for the step
        tokens (each predicted from the preceding position). The paper's
        trace also carries the answer; here the readout loss covers the
        answer, so this auxiliary grounds only step-token computation in the
        backbone hidden states the encoder pools. Training only.
        """
        b, px = prompt_ids.shape
        n, length = steps_chain.shape[1], steps_chain.shape[2]
        seq = torch.cat(
            [
                self._embed_tokens(prompt_ids, ROLE_PROB),
                self._embed_tokens(steps_chain.reshape(b, n * length), ROLE_STEP),
            ],
            dim=1,
        )
        pos = torch.arange(px + n * length, device=prompt_ids.device).unsqueeze(0).expand(b, -1)
        h = self.backbone_pass(seq, pos)
        logits = self.backbone.head(h[:, px - 1 : px - 1 + n * length, :])
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            steps_chain.reshape(-1).to(prompt_ids.device),
            reduction="none",
        )
        return ce.view(b, n, length)

    # --------------------------------------------------------------- readout R
    def readout_logits(
        self,
        prompt_ids: torch.Tensor,
        z_chain: torch.Tensor,
        ans_token: int,
    ) -> torch.Tensor:
        """R: answer logits from ``[prompt; W_in zhat_1:T + e_lat; e_ans]``.

        ``z_chain [B, T, K, d_z]`` (predicted at test time, §2.1 item 4).
        Latent blocks share RoPE base ``|x|`` (+ slot offset); the answer
        canvas token sits at ``|x| + K``. Returns ``[B, V]``.
        """
        b, px = prompt_ids.shape
        tmax, k = z_chain.shape[1], self.slots
        dev = prompt_ids.device
        lat = self._latent_slots(z_chain, ROLE_LAT).reshape(b, tmax * k, self.d_model)
        ans_emb = (
            self.backbone.embed(torch.full((b, 1), ans_token, dtype=torch.long, device=dev))
            + self.roles[ROLE_ANS]
        )
        seq = torch.cat([self._embed_tokens(prompt_ids, ROLE_PROB), lat, ans_emb], dim=1)
        slot_off = torch.arange(k, device=dev).repeat(tmax)
        pos = torch.cat(
            [
                torch.arange(px, device=dev).unsqueeze(0).expand(b, px),
                (px + slot_off).unsqueeze(0).expand(b, tmax * k),
                torch.full((b, 1), px + k, dtype=torch.long, device=dev),
            ],
            dim=1,
        )
        h = self.backbone_pass(seq, pos)
        return cast(torch.Tensor, self.backbone.head(h[:, -1:, :])).squeeze(1)

    # ------------------------------------------- chunked readout R (v2 iter)
    def _chunked_pass(
        self,
        prompt_ids: torch.Tensor,
        blocks: torch.Tensor,
        window_ids: torch.Tensor,
        canvas_ids: torch.Tensor,
    ) -> torch.Tensor:
        """One chunked-readout backbone pass.

        ``prompt_ids [B,Px]`` (e_prob), ``blocks [B,Bc,K,d_z]`` latent blocks
        (e_lat, shared RoPE base ``Px`` + slot offset, as in the whole-chain
        readout), ``window_ids [B,W]`` already-emitted answer tokens
        (e_ans, last <=2 chunks), ``canvas_ids [B,C]`` shifted current-chunk
        tokens (e_ans; first token is the ANS canvas id). Window/canvas RoPE
        positions are window-local: they restart at ``Px+K`` every pass, so
        nothing in the emitted history carries an absolute position that
        grows with the number of chunks (the length-position overfit the
        chunked design removes). Returns hidden ``[B, Px+Bc*K+W+C, d]``.
        """
        b, px = prompt_ids.shape
        dev = prompt_ids.device
        k = self.slots
        bc = blocks.shape[1]
        lat = self._latent_slots(blocks, ROLE_LAT).reshape(b, bc * k, self.d_model)
        seqs = [self._embed_tokens(prompt_ids, ROLE_PROB), lat]
        slot_off = torch.arange(k, device=dev).repeat(bc)
        poss = [
            torch.arange(px, device=dev).unsqueeze(0).expand(b, px),
            (px + slot_off).unsqueeze(0).expand(b, bc * k),
        ]
        wlen = window_ids.shape[1]
        if wlen:
            seqs.append(self._embed_tokens(window_ids, ROLE_ANS))
            poss.append((px + k + torch.arange(wlen, device=dev)).unsqueeze(0).expand(b, wlen))
        clen = canvas_ids.shape[1]
        seqs.append(self._embed_tokens(canvas_ids, ROLE_ANS))
        poss.append((px + k + wlen + torch.arange(clen, device=dev)).unsqueeze(0).expand(b, clen))
        return self.backbone_pass(torch.cat(seqs, dim=1), torch.cat(poss, dim=1))

    def readout_chunked_logits(
        self,
        prompt_ids: torch.Tensor,
        z_chain: torch.Tensor,
        emitted_ids: torch.Tensor,
        ans_token: int,
        *,
        chunk_tokens: int = 4,
        window_chunks: int = 2,
        full_chain: bool = True,
    ) -> torch.Tensor:
        """Teacher-forced chunked readout: logits ``[B,T,V]`` per emitted token.

        ``z_chain [B,T,K,d_z]``, ``emitted_ids [B,T]`` = answer-space tokens
        ``v_1..v_T`` (register value after each latent block; the last one is
        the answer). Emitted tokens are produced in chunks of <=``chunk_tokens``;
        chunk c is one pass conditioning on prompt + latent blocks + the last
        ``window_chunks`` emitted chunks (teacher-forced). ``full_chain=True``
        feeds the whole latent chain to every chunk pass (the paper-appendix
        design as charged); ``False`` feeds only chunk c's <=4 blocks, the
        strictly Markov variant whose per-pass block count stays in the
        training distribution at any depth. Canvas is ANS-shifted chunk
        tokens, so canvas position j predicts emitted token j of the chunk.
        """
        b = prompt_ids.shape[0]
        tmax = z_chain.shape[1]
        dev = prompt_ids.device
        outs: list[torch.Tensor] = []
        for lo in range(0, tmax, chunk_tokens):
            hi = min(lo + chunk_tokens, tmax)
            blocks = z_chain if full_chain else z_chain[:, lo:hi]
            win_lo = max(0, lo - window_chunks * chunk_tokens)
            window = emitted_ids[:, win_lo:lo]
            ans_col = torch.full((b, 1), ans_token, dtype=torch.long, device=dev)
            canvas = torch.cat([ans_col, emitted_ids[:, lo : hi - 1]], dim=1)
            h = self._chunked_pass(prompt_ids, blocks, window, canvas)
            outs.append(self.backbone.head(h[:, -(hi - lo) :, :]))
        return torch.cat(outs, dim=1)

    def readout_chunked_generate(
        self,
        prompt_ids: torch.Tensor,
        z_chain: torch.Tensor,
        ans_token: int,
        *,
        chunk_tokens: int = 4,
        window_chunks: int = 2,
        full_chain: bool = True,
    ) -> torch.Tensor:
        """Greedy chunked emission: returns emitted tokens ``[B,T]``.

        Chunk by chunk; within a chunk tokens are generated autoregressively
        by re-running the pass with the growing canvas (chunk <=4 tokens, so
        <=4 passes per chunk). Between chunks only the last ``window_chunks``
        chunks are kept as window context, positions restarting per pass.
        The caller reads the answer as the last emitted token.
        """
        b = prompt_ids.shape[0]
        tmax = z_chain.shape[1]
        dev = prompt_ids.device
        done = torch.empty(b, 0, dtype=torch.long, device=dev)
        for lo in range(0, tmax, chunk_tokens):
            hi = min(lo + chunk_tokens, tmax)
            blocks = z_chain if full_chain else z_chain[:, lo:hi]
            window = done[:, max(0, done.shape[1] - window_chunks * chunk_tokens) :]
            canvas = torch.full((b, 1), ans_token, dtype=torch.long, device=dev)
            for _ in range(hi - lo):
                h = self._chunked_pass(prompt_ids, blocks, window, canvas)
                nxt = self.backbone.head(h[:, -1:, :]).argmax(dim=-1)
                canvas = torch.cat([canvas, nxt], dim=1)
            done = torch.cat([done, canvas[:, 1:]], dim=1)
        return done
