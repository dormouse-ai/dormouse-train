"""Config schema: one TOML file, validated once at load.

Every field lives here and nowhere else. A literal `32768` under `model/` would be a
second answer to the same question; `DEFAULT_VOCAB` is the only one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ADDED_TOKENS",
    "ATTENTION_KINDS",
    "CHAT_VOCAB",
    "DEFAULT_VOCAB",
    "FFN_ACTS",
    "AntiHallucConfig",
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "expand_pattern",
    "switch_deepest",
]

#: The only base vocabulary the BPE was trained to.
DEFAULT_VOCAB = 32_768

#: Role and stop markers appended as added tokens (ids 32768..32772). They are not
#: BPE merges: each is one id, so `<|end|>` is a single-token stop signal.
ADDED_TOKENS = 5
CHAT_VOCAB = DEFAULT_VOCAB + ADDED_TOKENS

#: Names an `attn_pattern` entry may take. `gqa` is the dense baseline slot;
#: `parallax` is GQA plus the `W_R` probe of arXiv:2605.29157.
ATTENTION_KINDS: tuple[str, ...] = ("gqa", "kda", "parallax")

#: FFN gates: `swiglu` is `silu(g)·u`; `situ` is `g·tanh(sigmoid(g))·u`.
FFN_ACTS: tuple[str, ...] = ("swiglu", "situ")

#: Five sections of one file, declared as concepts because `config.py` holds five.
__concepts__ = ("ModelConfig", "DataConfig", "TrainConfig", "AntiHallucConfig", "Config")


@dataclass(frozen=True)
class ModelConfig:
    """The stack the trainer builds."""

    layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ffn: int
    vocab: int
    seq_len: int
    #: `ternary_native` reads `scale·{-1,0,+1}` from step 0, with the fp32 weights kept
    #: as the optimizer's shadow; `int4_native` reads per-row INT4. `none` is the dense
    #: reference and is refused unless `train.research` marks the run as non-product.
    #: An omitted key gets the ternary arm, the same arm the loader hands an old file.
    weight_qat: str = "ternary_native"
    #: Anneal the quantised body from four bits to ternary over the run:
    #: `"4:0.8,3:0.9,2:1.0"` reads 4 bits to 80% of the budget, 3 bits to 90%, ternary
    #: after. Empty is the fixed `weight_qat` width. Needs `weight_qat=ternary_native`.
    weight_bits_schedule: str = ""
    #: Arithmetic for the ternary projections' forward GEMM: `off` is the dense bf16
    #: read, `nvfp4` is an opt-in throughput arm. Four-bit activations are a different
    #: function, not a rounding of the dense one: the quantiser's own error is 11.5% L2
    #: per projection, and on the diverged 100M demo checkpoint the same weights scored
    #: 6.765 with it against 10.183 dense, 3.42 nats. Training, eval and the CPU anchor
    #: must read the same arithmetic, so the default is off; a throughput arm names
    #: `nvfp4` explicitly and does not publish its loss as a model measurement.
    lowbit_mode: str = "off"
    #: Which of the backward's two products run four-bit: `off` keeps the dense bf16
    #: pair, `dx` is `g·W`, `dw` is `gᵀ·x`, `both` runs the pair. Measured at 4.2-5.6x
    #: per GEMM in isolation; the net step delta is what a run must report.
    lowbit_backward: str = "off"
    #: What a checkpointed segment stores: `bf16`, `fp8` or `fp4`. `fp4` is the E2M1
    #: grid with a bf16 scale per 32 values; it needs the per-parameter clip to survive
    #: the KDA spikes (200 finite steps at 0 BPB, 4.05 GiB against bf16's 5.13).
    #: The default stays bf16: four-bit storage needs a checkpointed segment, and most
    #: files predate the key. `configs/production.toml` asks for fp4 explicitly.
    activation_store: str = "bf16"
    #: `>0` stores each FFN projection as the factor pair `u·v` of that rank.
    ffn_tsct_rank: int = 0
    #: Width of the FFN factor read: `2` is ternary, `4` is per-row INT4 absmean.
    factor_bits: int = 2
    #: `>0` stores the token table as `a[vocab, rank] @ b[rank, d_model]`; the head
    #: reuses the same two factors. `0` keeps the dense tied `nn.Embedding`.
    embed_rank: int = 0
    #: Width of a separate residual output head, `logits = tied(h) + sigmoid(gate) ·
    #: up(down(h))` with `up` zero-initialised. `0` builds nothing and the model is the
    #: tied one; `>0` teaches a format without moving the shared table.
    format_rank: int = 0
    #: Logits the correction head may emit. Zero means the base's own vocabulary; a larger
    #: value lets the head answer with tokens the base was never trained on, which is what
    #: a single-token end marker needs when the base's table predates it.
    format_vocab: int = 0
    #: BitNet v2 activation width for the attention output and FFN down projections:
    #: `0` keeps full precision, `4` rotates with a Hadamard transform and quantises
    #: the activation to INT4 with a per-token absmean scale.
    hbit_bits: int = 0
    #: Apply RoPE to GQA q/k. `False` is NoPE; KDA carries no rotation either way.
    rope: bool = True
    #: FFN gate activation, one of `FFN_ACTS`.
    ffn_act: str = "swiglu"
    #: Addressed FFN: rows in the sharded value table; 0 keeps the dense SwiGLU. The
    #: query probes two frozen 4096x64 key tables and reads the top-2 per half.
    memory_ffn_rows: int = 0
    #: Contiguous row shards. The forward routes each candidate to one shard and never
    #: concatenates shards, so the same code runs with one shard per device.
    memory_ffn_shards: int = 8
    #: `false` is `act(Σ w·v)`; `true` is `Σ w·act(v)`, the arm that tests whether the
    #: activation belongs before the candidate mix.
    memory_ffn_act_before: bool = False
    #: Keep the dense FFN and mix the read behind a per-channel sigmoid gate:
    #: `g⊙memory + (1-g)⊙ffn`. `false` is the replace arm that failed at 2.057 BPB.
    memory_ffn_hybrid: bool = False
    #: Routed full SwiGLU experts in each block; 0 keeps the single dense FFN.
    moe_experts: int = 0
    #: How a routed FFN dispatches tokens: `eager` gathers each expert's exact rows with
    #: `nonzero`, which is a data-dependent shape and cannot be captured; `capacity`
    #: sorts the assignments and reads a fixed number of slots per expert, which is
    #: capture-safe and drops the overflow past `moe_capacity` (zero in practice at the
    #: default 6-sigma slack).
    moe_dispatch: str = "eager"
    #: Fixed slots per expert for `moe_dispatch=capacity`; 0 derives `mean + 6*sqrt(mean)`
    #: rounded up to a multiple of 8 from the forward's token count.
    moe_capacity: int = 0
    #: Experts a token reads. Top-k softmax over the selected logits, renormalised.
    moe_topk: int = 2
    #: Always-on shared experts beside the routed ones; 0 is a pure sparse MoE.
    moe_shared: int = 1
    #: Shared-block recurrence over the middle of the stack. Fractions, not layer
    #: indices, so the same architecture scales with depth without a code change.
    loop_passes: int = 1
    #: Carry this many states through the window in parallel: `loop_passes` sequential
    #: passes become `loop_passes // loop_streams` passes with one exchange halfway. The
    #: streams share the block weights; 1 is the plain loop. Two streams are batched into
    #: one block call, so the dependency chain halves without doubling the work.
    loop_streams: int = 1
    loop_start_frac: float = 0.25
    loop_end_frac: float = 0.75
    #: Stop an inference pass once the gate writes less than the threshold.
    adaptive_loop: bool = False
    adaptive_threshold: float = 0.5
    #: Logit bias the trainer moves over the run, so exposure grows gradually.
    loop_bias_start: float = -2.2
    loop_bias_end: float = 2.2
    #: Sample a random pass count in `[1, loop_passes]` every step, so the model learns to
    #: work at any depth and inference can stop early. Refused with `cuda_graph`, which
    #: captures one fixed number of passes.
    loop_depth_sampling: bool = False
    #: Lowest pass count sampled while `loop_depth_sampling` is on. The published finding
    #: (2611.29704) is that including one collapses the gates to small corrections, so the
    #: useful range starts at two.
    loop_depth_min: int = 2
    #: Depth cascade: passes every token runs before the per-token entropy gate.
    #: `0` is off. With `1`, pass 1 runs for every token, the low-entropy
    #: `cascade_easy_frac` quantile stops, and only the rest reach `loop_passes`.
    loop_depth_cascade: int = 0
    #: Fraction of tokens, by pass-1 entropy, that stop after the guaranteed passes.
    cascade_easy_frac: float = 0.85
    #: Window-level cascade: mean per-token entropy over the window, after pass 1.
    #: Below this value the whole window finishes at 2 passes instead of
    #: `loop_passes`. `0` is off. One decision per batch, so nothing is gathered.
    cascade_entropy_threshold: float = 0.0
    #: Passes that receive their own loss. Zero means all of them; a small number keeps the
    #: gradient and drops the activation memory that blocks a larger batch.
    loop_loss_passes: int = 0
    #: Delta experts after the loop: capacity through routing, a few percent of extra bytes.
    delta_experts: int = 0
    #: Rank of each delta expert.
    delta_rank: int = 32
    #: How many experts a token is routed to.
    delta_topk: int = 1
    #: Weight of the load-balancing term that keeps the router from collapsing.
    delta_balance: float = 0.01
    #: Each loop pass reads the whole trajectory through a small attention (Anderson-style
    #: acceleration); costs four `d_model` projections and no sequence-wide work.
    pass_attention: bool = False
    #: Bounded per-pass scale and bias, so a shared block can differ between passes.
    loop_pass_film: bool = False
    #: Per-pass identity signal on the plain loop: `off` shares one function, `embed`
    #: adds a learned vector per pass before the blocks, `film` applies a zero-init
    #: per-pass scale and shift to the pass output, `adapter` adds a zero-init rank-4
    #: delta. Every arm is the exact identity at step 0.
    loop_pass_signal: str = "off"
    #: Rank of the `adapter` signal. Four is the measured arm; sixteen asks whether a
    #: wider delta makes the passes differ more. Ignored by `off`, `embed` and `film`.
    loop_pass_rank: int = 4
    #: Learned mixing over earlier passes: the mHC idea at 144 numbers per model.
    #: Leading blocks kept at 4-bit weights while the rest stay ternary. The sensitivity
    #: map puts 48% of the 2-bit damage in block 0, so a few thousand extra bytes there can
    #: recover most of what two bits cost.
    hi_precision_blocks: int = 0
    #: Bytes covered by one transformer position. One is byte-by-byte; four is the patch
    #: size where the literature reports parity at a quarter of the positions.
    #: Pass `p` predicts the token `p` further ahead instead of the same next token.
    loop_stagger: bool = False
    #: Extra future tokens scored with the same tied head: 0 is next-token only, 2 also
    #: asks for t+2 and t+3. Parameter cost is zero; the head is applied once per chunk.
    mtp_tokens: int = 0
    #: `shared` scores every horizon on the existing tied head. `separate` builds one
    #: untied full-vocabulary head per horizon; it costs parameters and a head GEMM each,
    #: so it is the fallback only when the shared head fails.
    mtp_mode: str = "shared"
    #: How much more the last pass is weighted than the first: 0 keeps every pass equal.
    loop_loss_late_boost: float = 0.0
    #: Fraction of training over which the stagger ramps from 1 to `loop_stagger_max`.
    loop_stagger_ramp: float = 0.0
    #: Cosine similarity of two consecutive pass states above which the loop may stop at
    #: inference; 1.0 leaves the rule off so a plain loop runs every pass.
    loop_agree_stop: float = 1.0
    #: Normalise the state before the per-pass head, as the main loss does.
    loop_loss_norm: bool = True
    #: Tokens of context on each side of a scan slice, so full attention can cross the seam.
    loop_scan_halo: int = 0
    #: Run the full-attention layers only every Nth pass; 1 runs them every pass.
    loop_gqa_every: int = 1
    #: Each pass reads its own slice of the window with the carry moved forward, instead of
    #: re-reading the same slice.
    loop_scan: bool = False
    #: Mechanisms the scan cannot run, by name. Empty keeps the built-in set in
    #: `config_validate`; a config may narrow it once a mechanism is moved onto the shared
    #: path, and an unknown name is refused rather than silently matching nothing.
    loop_scan_incompatible: tuple[str, ...] = ()
    #: Step size for the direction-adding (Krylov) loop form.
    loop_krylov_step: float = 0.5
    #: Rescale the skip-free state to unit RMS between passes; without it the map collapses
    #: the state to a constant.
    loop_pure_norm: bool = True
    #: Successive over-relaxation for the pure loop: one learned scalar per extra pass,
    #: `h = h + omega_p * (B(h) - h)`, initialised at this value. `0` is the plain map.
    #: At `omega = 2` the relaxed iteration has eigenvalue `2*lambda - 1`, so a mode the
    #: map damps is extrapolated and the iteration does not settle on the input-independent
    #: fixed point. The learned values are reported; one near one says the model prefers
    #: convergence.
    loop_omega: float = 0.0
    #: Convex damping: `h = (1 - lambda_p) * B(h) + lambda_p * x0`, where
    #: `lambda_p = sigmoid(theta_p)` is one learned scalar per pass initialised at this
    #: value. `0` leaves the pass a pure contraction; `1` is a passthrough.
    loop_anchor: float = 0.0
    #: Cells on the loop's external tape; 0 turns the tape off.
    tape_cells: int = 0
    #: How the read is scaled before it joins the state. `add` is the raw read, whose
    #: measured share of a 2M-norm state is 0.03%; `unit` rescales each row to that row's
    #: state norm (the visibility test); `learned` does the same with a per-pass learned
    #: scalar initialised at `tape_read_alpha`; `clip` normalises to state RMS and caps the
    #: read at one state norm, so the tape cannot dominate.
    tape_read_mode: str = "add"
    #: Initial value of the learned per-pass scale for `tape_read_mode="learned"`.
    tape_read_alpha: float = 0.0
    #: Tape addressing: `shift` (the default) is the stock per-position bank, where
    #: every token keeps its own `tape_cells` cells across passes and `move()` blends
    #: a shift with content addressing. `content` is one shared bank per sequence:
    #: position s writes cell s (see `Tape.write_sequential`) and every position
    #: reads all causally-visible cells by cosine content (`Tape.read_all`), so
    #: information crosses tokens through the tape instead of only through
    #: attention. In `content` mode `tape_cells` counts the one shared bank, not
    #: a per-position bank. No new parameters either way: the content path reuses
    #: the tape's existing `key` and `add` projections.
    tape_address_mode: str = "shift"
    #: Lag-one scratchpad cells between loop passes; 0 is off. Pass t writes cell t and
    #: adds cell t-1 back, so the next pass is handed a different tensor by construction.
    #: The address is the pass index, so this adds no parameters.
    scratch_cells: int = 0
    patch_size: int = 1
    #: Width of the local encoder and decoder that surround the patch positions.
    patch_width: int = 128
    loop_pass_mix: bool = False
    #: A learned predictor of how much loss the next pass saves; the exit criterion.
    loop_halt_head: bool = False
    loop_halt_weight: float = 0.1
    loop_halt_threshold: float = 0.0
    #: Distill the converged pass's own distribution into the earlier passes (KL), so a
    #: shallow pass learns to imitate the deep one; no external teacher is involved.
    loop_self_distill: float = 0.0
    #: Supervise every loop pass with its own loss, so a pass must improve the answer
    #: rather than merely perturb it; `0` trains only the final state.
    loop_loss_weight: float = 0.0
    #: Stop an inference pass when the relative change of the state falls below this;
    #: `0` runs the configured number of passes regardless. Inference only, no gradient.
    loop_residual_stop: float = 0.0
    #: Keep the pure window's measured Lipschitz constant at or below this value by
    #: scaling the block output every `loop_lipschitz_every` steps; `0` disables it.
    loop_lipschitz: float = 0.0
    #: Steps between two Lipschitz calibrations.
    loop_lipschitz_every: int = 200
    #: Run the looped window as a pure map (`mlp(norm(attn(norm(x))))`) with no skips, the
    #: only form whose Jacobian can be bounded below one.
    loop_no_skip: bool = False
    #: Loop form: `residual` adds the block write to the state, `pure` replaces the state
    #: with the block output, which is the only form whose Jacobian can fall below one.
    loop_form: str = "residual"
    #: Per-matrix spectral cap applied to the looped blocks after every optimizer step;
    #: `0` disables the bound, a value in (0, 1] keeps the repeated pass contractive.
    loop_spectral: float = 0.0
    #: Extra damping on the loop write: `1.0` keeps the learned gate untouched, below one
    #: shrinks every pass, which is the contraction the error bound needs.
    loop_contract: float = 1.0
    #: Measure the held-out loss after every loop pass, not only the last.
    loop_log_pass_loss: bool = False
    #: Weight of the expected-FLOPs penalty, in nats per unit share of the hand-set
    #: stack's compute. `-1` builds no gates; `0` builds them and charges nothing, the
    #: control for the beta sweep. Each gate below 0.5 skips its block or extra pass.
    self_cost: float = -1.0
    #: Weight on the permanent parameter term of the cost. 0 keeps the old FLOP-only
    #: objective; 1 charges every kept parameter once, independent of the pass count.
    self_cost_param_weight: float = 0.0
    #: Weight on the loop term, per pass. 1 charges a pass at its full FLOPs; 0.5 is the
    #: asymmetric rule that makes a pass half the price of an equivalent parameter.
    self_cost_loop_weight: float = 1.0
    #: `log` is the measured-ratio objective the trainer anchors; `linear` is the
    #: asymmetric parameter-plus-pass cost normalised to zero at the reference.
    self_cost_form: str = "log"
    #: One period of the attention slot, tiled to `layers`. Empty is the dense GQA
    #: baseline; `("kda",)*14 + ("gqa",)*4` is the 100M-v2 hybrid.
    attn_pattern: tuple[str, ...] = ()
    #: Switch this many of the deepest `gqa` layers to Parallax. 0 is the control.
    #: The switch runs after `attn_pattern` is tiled, so the last four GQA layers of
    #: the 100M-v2 hybrid become Parallax with `attn_parallax = 4`.
    attn_parallax: int = 0
    #: KDA's q/kv bottleneck. 0 means `d_model`, i.e. the compression turned off.
    c_lat: int = 0
    #: KDA's chunk length; `seq_len` must tile it.
    kda_chunk: int = 64
    #: Eager Γ window. `0` keeps the legacy `min(kda_chunk, GAMMA_WINDOW)` cap; a
    #: larger window halves the per-chunk carry loop while the recurrence is identical.
    kda_gamma: int = 0
    #: Offline-recurrence "sleep": split the window into this many chunks, re-run
    #: the stack on each and carry KDA's `S`. 0 is off (the single-window path).
    sleep_chunks: int = 0
    #: Mixture-of-Depths: every `mod_every`-th block routes top-k tokens through
    #: itself and skips the rest. `mod_capacity` is the top-k fraction C/S.
    mod: bool = False
    mod_capacity: float = 0.5
    mod_every: int = 2
    mod_aux_coef: float = 0.01
    #: Mixture-of-Recursions over the middle-window loop: per-token recursion
    #: counts, shared first-pass KV. Needs `loop_passes >= 2`.
    mor: bool = False
    mor_aux_coef: float = 0.01
    #: Multimodal interface without encoder weights. On builds a `Projector` and
    #: fills the first `vision_tokens` positions of each row from features passed
    #: to `forward`/`loss`; off creates neither and keeps the text-only stack.
    vision: bool = False
    #: Placeholder slots per row, taken from the left. Only meaningful with `vision`.
    vision_tokens: int = 0
    #: Native patch encoder (model/vision_encoder.py), research/NATIVE-MULTIMODAL.md.
    #: Default off: production configs build neither the encoder nor its marker span,
    #: and the text-only state dict is unchanged. Mutually exclusive with `vision`.
    vision_encoder: bool = False
    #: The `<|image|>` marker id; the patch span starts right after it. -1 = unset
    #: (refused with `vision_encoder`, refused set without it). Production 64k plan:
    #: 65526 (base BPE 65526 + 10 markers = 65536, design doc §1.3 DECISION); the
    #: 32k smoke uses 32773, the first reserved row past the special tokenizer.
    vision_marker: int = -1
    #: Square rendered image edge and patch edge; patch tokens = (size/patch)^2.
    vision_image_size: int = 512
    vision_patch: int = 16
    #: Mixer width and depth inside the encoder; the out-projection maps to `d_model`.
    vision_encoder_dim: int = 256
    vision_encoder_layers: int = 2
    #: log2 of the addressable slot table; 0 turns the slot memory off. The table is
    #: ternary, written by key at zero training cost, and read by a product key.
    slot_bits: int = 0
    #: Width of a stored slot value; 0 means `d_model`.
    slot_dim: int = 0
    #: Width of each half of the product key.
    slot_key_dim: int = 64
    #: Rewrite a slice of the slots from every training batch. Off is arm B: the
    #: table is present but empty until facts are written after pretraining.
    slot_corpus_write: bool = False
    #: Weight of the supervised copy objective on written slots. Zero is arm C: the
    #: read map is shaped only by the language loss, which learns a correction, not a
    #: copy. A positive value trains `out` to turn the stored token vector into that
    #: token, which is the operation a written fact needs.
    slot_copy_weight: float = 0.0
    #: Positions sampled per step for the copy objective.
    slot_copy_sample: int = 64
    #: Weight of the StepJEPA auxiliary objective (`model/step_jepa.py`):
    #: predict the next assistant turn's latent slots from the previous
    #: turn's, MSE to a stop-gradient target plus VICReg terms. `0` (the
    #: default, every shipped config) builds no head and leaves the loss
    #: path untouched; `> 0` is an experiment, scored in the journal as
    #: `step_jepa_loss` with a `step_jepa_loss` counter that must fire.
    step_jepa_weight: float = 0.0
    #: Weights of the StepJEPA anti-collapse terms (`model/step_jepa.py`): the
    #: VICReg variance hinge and covariance penalty on the predicted slots.
    #: Kept small so they regularise without dominating: at init their weighted
    #: sum is at most ~25% of the total JEPA loss (the raw decomposition is
    #: journalled per step as `step_jepa_mse/var/cov`).
    step_jepa_var_weight: float = 0.01
    step_jepa_cov_weight: float = 0.02
    #: Weight of the StepJEPA InfoNCE term (`model/step_jepa.py`): prediction
    #: vs stop-gradient target, in-batch negatives, temperature 0.2. Default
    #: 0.0 (off, every shipped config); the iteration-C arm sets 0.1.
    step_jepa_contrast_weight: float = 0.0
    #: Address scheme: `product` is the frozen bigram query; `two_level` reads the
    #: entity at position 0 and the attribute at position 1 and names the row
    #: `entity * slot_n_attr + attribute`. The two-level table is `vocab * n_attr`
    #: rows, so it exists to hold a closed relation set without a birthday term.
    slot_scheme: str = "product"
    #: Rows per entity block in the two-level scheme.
    slot_n_attr: int = 0
    #: Added to the attribute id in the document header, so attributes do not have to
    #: be the vocabulary's first N tokens.
    slot_attr_base: int = 0
    #: Only positions holding this token read the slot; -1 reads every position.
    slot_marker: int = -1
    #: Bits per dimension of the causal 4-gram key/value store wired before the final
    #: block; 0 builds no store. The retrieval experiment measured 2, 4 and 8 bits, and
    #: 4 is the arm the pretrain A/B runs against a no-store control.
    keystore_bits: int = 0
    #: How the keystore searches its cells: `exact` (the default full scan) or `ivf`,
    #: a k-means inverted file probed by nearest centroid and rescored exactly
    #: (`model/ivf.py`, `research/PYRAMID-IVF.md`). `ivf` needs `keystore_bits > 0`
    #: and does not run under a captured graph step, whose lazy build it cannot replay.
    #: `read_soft` stays exact in both modes: it exists to keep every cell in the graph.
    keystore_search: str = "exact"
    #: IVF centroids over the written keys (`model.ivf.TwoLevelIndex.build`).
    keystore_ivf_clusters: int = 1024
    #: Nearest centroids probed per query before the exact rescore.
    keystore_ivf_probes: int = 16
    #: Fraction of positions removed before the blocks by causal token merging; 0 is off.
    #: The window is split into even/odd slots and the odd slots are matched to an earlier
    #: even slot by cosine similarity. A value above 0.5 removes more tokens than the odd
    #: half holds and is refused.
    token_merge_ratio: float = 0.0
    #: Positions per matching window. Even, at least 4, and no longer than `seq_len`.
    token_merge_window: int = 64

    @property
    def loop_factor(self) -> float:
        """Step FLOP multiplier from the shared-block passes; 1.0 when off."""
        fraction = max(0.0, min(1.0, self.loop_end_frac - self.loop_start_frac))
        return 1.0 + (self.loop_passes - 1) * fraction

    def mtp_conflict(self) -> str | None:
        """Why multi-token prediction cannot run with this config, or None.

        One source for both the loader and the builder: a flag that is parsed and then
        silently ignored is the defect this project keeps paying for.
        """
        if self.mtp_tokens < 0:
            return f"mtp_tokens={self.mtp_tokens} is not a horizon count"
        if self.mtp_mode not in ("shared", "separate"):
            return f"mtp_mode={self.mtp_mode!r} is not shared or separate"
        if self.mtp_tokens == 0:
            return None
        if self.mtp_tokens >= self.seq_len:
            return (
                f"mtp_tokens={self.mtp_tokens} needs a window longer than the horizon "
                f"(seq_len={self.seq_len})"
            )
        refused = [
            ("patch_size > 1", self.patch_size > 1, "patch mode supervises the local decoder"),
            (
                "sleep_chunks > 1",
                self.sleep_chunks > 1,
                "a horizon would cross a sleep chunk boundary the chunk never saw",
            ),
            (
                "loop_stagger",
                self.loop_stagger and self.loop_passes > 1,
                "the loop already assigns future tokens to later passes",
            ),
            (
                "token_merge_ratio > 0",
                self.token_merge_ratio > 0.0,
                "merging drops positions, so t+k is not k steps along the hidden stream",
            ),
            (
                "loop_scan",
                self.loop_scan and self.loop_passes > 1,
                "a scan pass reads its own slice, not the flat stream the head scores",
            ),
        ]
        for name, on, why in refused:
            if on:
                return f"mtp_tokens > 0 and {name}: {why}"
        return None


@dataclass(frozen=True)
class DataConfig:
    """Where the tokens and the tokenizer live."""

    train: Path
    heldout: Path
    tokenizer: Path
    #: Raw token width; required in the loader because reading a uint32 corpus as
    #: uint16 yields silent garbage rather than an error.
    dtype: str
    kind: str = "pretrain"
    #: The pretraining stream sampled into every SFT window. `None` trains SFT alone.
    #: The base distribution is what the gate measures: a format pass that forgets it
    #: is the failure this key exists to prevent.
    replay: Path | None = None
    #: Fraction of each batch drawn from `replay`; the mask marks those rows
    #: unsupervised so replay tokens teach the language, not the assistant objective.
    replay_fraction: float = 0.0
    #: The pretraining held-out split. The gate scores this stream, not the SFT
    #: held-out, because the question is whether the base language survived.
    base_heldout: Path | None = None


@dataclass(frozen=True)
class TrainConfig:
    """How long and how loudly the run trains."""

    tokens: int
    batch: int
    lr: float
    warmup: float
    schedule: str
    seed: int
    out: Path
    eval_batches: int
    eval_every: int
    ckpt_every: int
    grad_clip: float
    bytes_per_token: float
    grad_checkpoint: bool
    #: Refuse to start when the quantised file would exceed this many megabytes.
    #: `0` disables the gate; the model is built and measured before the first step.
    max_file_mb: float = 0.0
    #: Micro-batches summed per optimizer step; token batch = batch * seq_len * accum.
    accum: int = 1
    #: Fraction of peak at step 0 of the linear warmup; the paper's 0.01.
    warmup_start: float = 0.0
    #: Fraction of peak the cosine lands on; the paper's 0.1.
    min_lr_ratio: float = 0.0
    init_from: Path | None = None
    #: Which parameters may move. `all` is pretraining; `last_block` freezes everything
    #: except the final block, the norms and the head, which is how a format is taught
    #: without overwriting the language the base already has. Full supervision of a
    #: small model on a small corpus measured a held-out regression from 1.93 to 5.5
    #: BPB, so a run that intends to add a format must name a narrower set.
    trainable: str = "all"
    optimizer: str = "adamw"
    #: A separate rate for the token-table rows a grown vocabulary appended (ids at or
    #: above 32,768), in absolute units; 0 keeps the whole table on `lr`. A zero row has
    #: no gradient of its own, so at a continuation rate it would not move: 2607.15232
    #: measures fresh rows peaking above the body, and the published post-tokenizer-change
    #: runs (2608.03494, 2610.15373) use 1e-5 or more. Refused unless the table is grown.
    row_lr: float = 0.0
    #: Storage of the master weights: the product is `bf16`, which halves the weight and
    #: gradient bill and needs stochastic rounding in the optimizer, because a 1e-5 update
    #: is below one bf16 ulp. `fp32` is a test-local reference refused by `load_config`.
    shadow_dtype: str = "fp32"
    #: Mark a run whose arm is not the shipping product (a dense-weight control, a
    #: test-local fp32 shadow). A config cannot select such an arm without this marker,
    #: and the journal records it, so a research number is never read as a product one.
    research: bool = False
    lr_muon: float = 2.5e-4
    lr_adamw: float = 2e-4
    #: FlipOpt: decay of the signed evidence EMA. The analogue of Adam's beta1,
    #: because the sign of accumulated gradient is what decides a flip.
    flip_gamma: float = 0.9
    #: Flip threshold in units of the tensor's first-step `mean|gradient|`. One
    #: dimensionless value covers every matrix, whose gradients differ in scale.
    flip_tau: float = 1.0
    #: At most this many code flips per tensor per step; 0 is no cap. The cautious
    #: budget: only the elements with the largest evidence move.
    flip_budget: int = 0
    #: Require the current gradient to agree with the evidence before a flip. Off
    #: keeps the plain rule; on is the cautious variant for the thrash test.
    flip_cautious: bool = False
    #: ADana's weight-decay scale; the paper's 4.0.
    omega: float = 4.0
    #: `torch.compile(model.loss)`, the whole forward and backward.
    torch_compile: bool = False
    #: Record one step as a CUDA graph and replay it; AdamW only. Measured 4.8-12x
    #: over the eager step on this card. Off by default: a capture fixes shapes and
    #: refuses several loop and MoE arms, so a config asks for it explicitly.
    cuda_graph: bool = False
    #: Documents packed end to end into one window: a step reads `pack_docs * seq_len`
    #: tokens per batch row, and every layer treats each document as its own sequence.
    #: `1` is the unpacked path, bit for bit. Measured 5.8x tokens/s at 8 documents;
    #: the default stays 1 because SFT masks and the capture-safe arms need it.
    pack_docs: int = 1
    #: Cap each parameter's gradient at this multiple of its own decaying maximum;
    #: `0` turns the cap off. Measured 0 BPB and a 5.13 -> 4.05 GiB peak, and it is
    #: what keeps the KDA spikes from poisoning the four-bit activation path.
    param_clip: float = 4.0
    #: One-pole decay of the per-parameter maximum; a spike moves the reference by at
    #: most `1 - decay` of the ceiling, so it cannot disarm the next clip.
    param_clip_decay: float = 0.99
    #: Exponential weight average used at eval and save: `0` disables it, otherwise
    #: the per-step decay. The measured exp-8 recipe is -0.0183 BPB against the newest
    #: checkpoint after re-encoding, and costs one pass over the weights.
    #: Peak rate for the self-cost gates. A gate logit has to travel from +3 to below
    #: zero to prune a slot; at the task rate (1e-4) Adam moves it 0.1 in 1,000 steps,
    #: which would make the sweep measure the learning rate instead of the objective.
    gate_lr: float = 1.0e-2
    weight_average: float = 0.995
    #: Fraction of the run before the average starts; early weights are not noise
    #: around the answer, they are the wrong answer.
    weight_average_start: float = 0.5
    #: Steps between base-held-out gate measurements; `0` turns the gate off. The
    #: gate is the only guard that sees forgetting before the run is over: it aborts
    #: when the pretraining held-out loss rises past the baseline by more than 2%, more
    #: than 1.5x in one measurement, or when the tied table's norm moves more than 1%.
    gate_every: int = 0


@dataclass(frozen=True)
class AntiHallucConfig:
    """Anti-hallucination switches; every mechanism is off unless asked for.

    `eval`/`verifier`/`sft_grounding` name which pipeline the run is expected to
    use; `hallucination_steering` is the one that changes the trained model, so it
    also carries its calibration file and hook placement.
    """

    #: Run the abstention eval set before trusting the run.
    eval: bool = False
    #: The IFEval-shaped JSONL set `eval` scores.
    eval_set: Path | None = None
    #: Require grounded/refusal assistant turns in the SFT mix.
    sft_grounding: bool = False
    #: Check claims against cited context instead of trusting the answer.
    verifier: bool = False
    #: Add the calibrated direction to one block's output during training/eval.
    hallucination_steering: bool = False
    steering_strength: float = 1.0
    #: Block index; -1 is the last block.
    steering_layer: int = -1
    #: `.npz` with `honest` and `hallucinated` `[items, d_model]` activations.
    calibration: Path | None = None


@dataclass(frozen=True)
class Config:
    """The whole file."""

    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    antihalluc: AntiHallucConfig = field(default_factory=AntiHallucConfig)


def expand_pattern(pattern: Sequence[str], layers: int) -> tuple[str, ...]:
    """Tile one period of the attention slot to `layers`; empty is dense GQA."""
    if not pattern:
        return ("gqa",) * layers
    unknown = [name for name in pattern if name not in ATTENTION_KINDS]
    if unknown:
        raise ValueError(f"attn_pattern names {unknown[0]!r}, which is not an attention mechanism")
    if layers % len(pattern):
        raise ValueError(
            f"layers={layers} is not a multiple of the {len(pattern)}-layer attention "
            f"pattern {list(pattern)}: {layers % len(pattern)} layers are left over"
        )
    return tuple(pattern) * (layers // len(pattern))


def switch_deepest(kinds: Sequence[str], count: int) -> tuple[str, ...]:
    """Turn the `count` deepest `gqa` slots into `parallax`; `count=0` is a no-op."""
    if count < 0:
        raise ValueError(f"attn_parallax must be >= 0, got {count}")
    if count == 0:
        return tuple(kinds)
    available = [index for index, kind in enumerate(kinds) if kind == "gqa"]
    if count > len(available):
        raise ValueError(
            f"attn_parallax={count} needs {count} gqa layers, the pattern has {len(available)}"
        )
    chosen = set(available[-count:])
    return tuple("parallax" if index in chosen else kind for index, kind in enumerate(kinds))
