"""Read one TOML file into the config dataclasses, refusing what cannot run.

The schema lives in `config.py`; this module is the parser. It is separate so the
schema stays one screen and the validation order stays one function.
"""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from .config import (
    AntiHallucConfig,
    Config,
    DataConfig,
    ModelConfig,
    TrainConfig,
)
from .config_validate import validate

__all__ = ["load_config"]


def _table(raw: dict[str, object], name: str) -> dict[str, object]:
    """Return one TOML table, naming the table when it is missing."""
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config: missing [{name}] table")
    return value


def _field(table: dict[str, object], section: str, key: str) -> object:
    """Return one required key, naming the path when it is missing."""
    if key not in table:
        raise ValueError(f"config: missing {section}.{key}")
    return table[key]


def _int(table: dict[str, object], section: str, key: str) -> int:
    value = _field(table, section, key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be an integer, got {value!r}")
    return value


def _float(table: dict[str, object], section: str, key: str) -> float:
    value = _field(table, section, key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be a number, got {value!r}")
    return float(value)


def _str(table: dict[str, object], section: str, key: str) -> str:
    value = _field(table, section, key)
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return value


def _bool(table: dict[str, object], section: str, key: str) -> bool:
    value = _field(table, section, key)
    if not isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be true or false, got {value!r}")
    return value


def _flag(table: dict[str, object], key: str, default: bool) -> bool:
    """Read an optional switch; an absent key leaves the mechanism off."""
    return _bool(table, "antihalluc", key) if key in table else default


def _shadow_dtype(train: dict[str, object]) -> str:
    """The master-weight store: bf16 in the product, fp32 only as an omitted legacy key."""
    if "shadow_dtype" not in train:
        return "fp32"
    value = _str(train, "train", "shadow_dtype")
    if value == "fp32":
        raise LoudError(
            "train.shadow_dtype='fp32' is not a product mode",
            "the product stores bf16 master weights and needs optimizer='adamw8bit'; "
            "fp32 is a test-local reference and cannot be selected by a config",
        )
    return value


def _str_list(table: dict[str, object], section: str, key: str) -> tuple[str, ...]:
    """Return one TOML array of strings as a tuple."""
    value = _field(table, section, key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"config: {section}.{key} must be an array of strings, got {value!r}")
    return tuple(value)


def _path(table: dict[str, object], section: str, key: str) -> Path:
    return Path(_str(table, section, key))


def _optional_path(table: dict[str, object], section: str, key: str) -> Path | None:
    """Return a path when the key is present, None when it is absent."""
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return Path(value)


def load_config(path: str | Path) -> Config:
    """Read one TOML file and refuse anything the trainer cannot use."""
    source = Path(path)
    if not source.exists():
        raise ValueError(f"config does not exist: {source}")
    raw = tomllib.loads(source.read_text(encoding="utf-8"))
    _refuse_unknown(raw)
    model = _table(raw, "model")
    data = _table(raw, "data")
    train = _table(raw, "train")
    anti_value = raw.get("antihalluc", {})
    if not isinstance(anti_value, dict):
        raise ValueError("config: [antihalluc] must be a table")
    anti = anti_value
    config = Config(
        model=ModelConfig(
            layers=_int(model, "model", "layers"),
            d_model=_int(model, "model", "d_model"),
            n_heads=_int(model, "model", "n_heads"),
            n_kv_heads=_int(model, "model", "n_kv_heads"),
            head_dim=_int(model, "model", "head_dim"),
            d_ffn=_int(model, "model", "d_ffn"),
            vocab=_int(model, "model", "vocab"),
            seq_len=_int(model, "model", "seq_len"),
            #: The product builds ternary or int4 weights; a config that omits the key
            #: gets the ternary arm, and the dense reference needs `train.research`.
            weight_qat=(
                _str(model, "model", "weight_qat") if "weight_qat" in model else "ternary_native"
            ),
            weight_bits_schedule=(
                _str(model, "model", "weight_bits_schedule")
                if "weight_bits_schedule" in model
                else ""
            ),
            lowbit_mode=(_str(model, "model", "lowbit_mode") if "lowbit_mode" in model else "off"),
            lowbit_backward=(
                _str(model, "model", "lowbit_backward") if "lowbit_backward" in model else "off"
            ),
            #: A config that omits the key keeps the old bf16 store: four-bit storage
            #: needs a checkpointed segment, and most existing files train without one.
            #: `configs/production.toml` sets fp4 explicitly.
            activation_store=(
                _str(model, "model", "activation_store") if "activation_store" in model else "bf16"
            ),
            hbit_bits=(_int(model, "model", "hbit_bits") if "hbit_bits" in model else 0),
            ffn_tsct_rank=(
                _int(model, "model", "ffn_tsct_rank") if "ffn_tsct_rank" in model else 0
            ),
            factor_bits=(_int(model, "model", "factor_bits") if "factor_bits" in model else 2),
            embed_rank=(_int(model, "model", "embed_rank") if "embed_rank" in model else 0),
            format_rank=(_int(model, "model", "format_rank") if "format_rank" in model else 0),
            format_vocab=(_int(model, "model", "format_vocab") if "format_vocab" in model else 0),
            rope=_bool(model, "model", "rope") if "rope" in model else True,
            ffn_act=_str(model, "model", "ffn_act") if "ffn_act" in model else "swiglu",
            memory_ffn_rows=(
                _int(model, "model", "memory_ffn_rows") if "memory_ffn_rows" in model else 0
            ),
            memory_ffn_shards=(
                _int(model, "model", "memory_ffn_shards") if "memory_ffn_shards" in model else 8
            ),
            memory_ffn_act_before=(
                _bool(model, "model", "memory_ffn_act_before")
                if "memory_ffn_act_before" in model
                else False
            ),
            memory_ffn_hybrid=(
                _bool(model, "model", "memory_ffn_hybrid")
                if "memory_ffn_hybrid" in model
                else False
            ),
            moe_experts=(_int(model, "model", "moe_experts") if "moe_experts" in model else 0),
            moe_topk=(_int(model, "model", "moe_topk") if "moe_topk" in model else 2),
            moe_shared=(_int(model, "model", "moe_shared") if "moe_shared" in model else 1),
            moe_dispatch=(
                _str(model, "model", "moe_dispatch") if "moe_dispatch" in model else "eager"
            ),
            moe_capacity=(_int(model, "model", "moe_capacity") if "moe_capacity" in model else 0),
            loop_passes=(_int(model, "model", "loop_passes") if "loop_passes" in model else 1),
            self_cost=(_float(model, "model", "self_cost") if "self_cost" in model else -1.0),
            self_cost_param_weight=(
                _float(model, "model", "self_cost_param_weight")
                if "self_cost_param_weight" in model
                else 0.0
            ),
            self_cost_loop_weight=(
                _float(model, "model", "self_cost_loop_weight")
                if "self_cost_loop_weight" in model
                else 1.0
            ),
            self_cost_form=(
                _str(model, "model", "self_cost_form") if "self_cost_form" in model else "log"
            ),
            loop_streams=(_int(model, "model", "loop_streams") if "loop_streams" in model else 1),
            loop_no_skip=(
                _bool(model, "model", "loop_no_skip") if "loop_no_skip" in model else False
            ),
            loop_form=(_str(model, "model", "loop_form") if "loop_form" in model else "residual"),
            loop_loss_weight=(
                _float(model, "model", "loop_loss_weight") if "loop_loss_weight" in model else 0.0
            ),
            loop_self_distill=(
                _float(model, "model", "loop_self_distill") if "loop_self_distill" in model else 0.0
            ),
            #: The cap is off unless a file asks for it, as the dataclass documents.
            loop_spectral=(
                _float(model, "model", "loop_spectral") if "loop_spectral" in model else 0.0
            ),
            loop_start_frac=(
                _float(model, "model", "loop_start_frac") if "loop_start_frac" in model else 0.25
            ),
            loop_end_frac=(
                _float(model, "model", "loop_end_frac") if "loop_end_frac" in model else 0.75
            ),
            adaptive_loop=(
                _bool(model, "model", "adaptive_loop") if "adaptive_loop" in model else False
            ),
            adaptive_threshold=(
                _float(model, "model", "adaptive_threshold")
                if "adaptive_threshold" in model
                else 0.5
            ),
            loop_bias_start=(
                _float(model, "model", "loop_bias_start") if "loop_bias_start" in model else -2.2
            ),
            loop_bias_end=(
                _float(model, "model", "loop_bias_end") if "loop_bias_end" in model else 2.2
            ),
            loop_log_pass_loss=(
                _bool(model, "model", "loop_log_pass_loss")
                if "loop_log_pass_loss" in model
                else False
            ),
            attn_pattern=(
                _str_list(model, "model", "attn_pattern") if "attn_pattern" in model else ()
            ),
            attn_parallax=(
                _int(model, "model", "attn_parallax") if "attn_parallax" in model else 0
            ),
            c_lat=_int(model, "model", "c_lat") if "c_lat" in model else 0,
            kda_chunk=_int(model, "model", "kda_chunk") if "kda_chunk" in model else 64,
            kda_gamma=_int(model, "model", "kda_gamma") if "kda_gamma" in model else 0,
            sleep_chunks=(_int(model, "model", "sleep_chunks") if "sleep_chunks" in model else 0),
            mod=_bool(model, "model", "mod") if "mod" in model else False,
            mod_capacity=(
                _float(model, "model", "mod_capacity") if "mod_capacity" in model else 0.5
            ),
            mod_every=_int(model, "model", "mod_every") if "mod_every" in model else 2,
            mod_aux_coef=(
                _float(model, "model", "mod_aux_coef") if "mod_aux_coef" in model else 0.01
            ),
            mor=_bool(model, "model", "mor") if "mor" in model else False,
            mor_aux_coef=(
                _float(model, "model", "mor_aux_coef") if "mor_aux_coef" in model else 0.01
            ),
            vision=_bool(model, "model", "vision") if "vision" in model else False,
            vision_tokens=(
                _int(model, "model", "vision_tokens") if "vision_tokens" in model else 0
            ),
            vision_encoder=(
                _bool(model, "model", "vision_encoder") if "vision_encoder" in model else False
            ),
            vision_marker=(
                _int(model, "model", "vision_marker") if "vision_marker" in model else -1
            ),
            vision_image_size=(
                _int(model, "model", "vision_image_size") if "vision_image_size" in model else 512
            ),
            vision_patch=(_int(model, "model", "vision_patch") if "vision_patch" in model else 16),
            vision_encoder_dim=(
                _int(model, "model", "vision_encoder_dim") if "vision_encoder_dim" in model else 256
            ),
            vision_encoder_layers=(
                _int(model, "model", "vision_encoder_layers")
                if "vision_encoder_layers" in model
                else 2
            ),
            slot_bits=_int(model, "model", "slot_bits") if "slot_bits" in model else 0,
            slot_dim=_int(model, "model", "slot_dim") if "slot_dim" in model else 0,
            slot_key_dim=(_int(model, "model", "slot_key_dim") if "slot_key_dim" in model else 64),
            slot_corpus_write=(
                _bool(model, "model", "slot_corpus_write")
                if "slot_corpus_write" in model
                else False
            ),
            slot_copy_weight=(
                _float(model, "model", "slot_copy_weight") if "slot_copy_weight" in model else 0.0
            ),
            slot_copy_sample=(
                _int(model, "model", "slot_copy_sample") if "slot_copy_sample" in model else 64
            ),
            slot_scheme=(
                _str(model, "model", "slot_scheme") if "slot_scheme" in model else "product"
            ),
            slot_n_attr=(_int(model, "model", "slot_n_attr") if "slot_n_attr" in model else 0),
            slot_attr_base=(
                _int(model, "model", "slot_attr_base") if "slot_attr_base" in model else 0
            ),
            slot_marker=(_int(model, "model", "slot_marker") if "slot_marker" in model else -1),
            keystore_bits=(
                _int(model, "model", "keystore_bits") if "keystore_bits" in model else 0
            ),
            keystore_search=(
                _str(model, "model", "keystore_search") if "keystore_search" in model else "exact"
            ),
            keystore_ivf_clusters=(
                _int(model, "model", "keystore_ivf_clusters")
                if "keystore_ivf_clusters" in model
                else 1024
            ),
            keystore_ivf_probes=(
                _int(model, "model", "keystore_ivf_probes")
                if "keystore_ivf_probes" in model
                else 16
            ),
            step_jepa_weight=(
                _float(model, "model", "step_jepa_weight") if "step_jepa_weight" in model else 0.0
            ),
            step_jepa_var_weight=(
                _float(model, "model", "step_jepa_var_weight")
                if "step_jepa_var_weight" in model
                else 0.01
            ),
            step_jepa_cov_weight=(
                _float(model, "model", "step_jepa_cov_weight")
                if "step_jepa_cov_weight" in model
                else 0.02
            ),
            step_jepa_contrast_weight=(
                _float(model, "model", "step_jepa_contrast_weight")
                if "step_jepa_contrast_weight" in model
                else 0.0
            ),
            loop_halt_head=(
                _bool(model, "model", "loop_halt_head") if "loop_halt_head" in model else False
            ),
            loop_halt_weight=_float(model, "model", "loop_halt_weight")
            if "loop_halt_weight" in model
            else 0.1,
            loop_halt_threshold=_float(model, "model", "loop_halt_threshold")
            if "loop_halt_threshold" in model
            else 0.0,
            hi_precision_blocks=(
                _int(model, "model", "hi_precision_blocks") if "hi_precision_blocks" in model else 0
            ),
            loop_loss_passes=(
                _int(model, "model", "loop_loss_passes") if "loop_loss_passes" in model else 0
            ),
            loop_depth_min=(
                _int(model, "model", "loop_depth_min") if "loop_depth_min" in model else 2
            ),
            loop_depth_cascade=(
                _int(model, "model", "loop_depth_cascade") if "loop_depth_cascade" in model else 0
            ),
            cascade_easy_frac=(
                _float(model, "model", "cascade_easy_frac")
                if "cascade_easy_frac" in model
                else 0.85
            ),
            cascade_entropy_threshold=(
                _float(model, "model", "cascade_entropy_threshold")
                if "cascade_entropy_threshold" in model
                else 0.0
            ),
            loop_loss_norm=_bool(model, "model", "loop_loss_norm")
            if "loop_loss_norm" in model
            else True,
            loop_scan_halo=(
                _int(model, "model", "loop_scan_halo") if "loop_scan_halo" in model else 0
            ),
            loop_gqa_every=(
                _int(model, "model", "loop_gqa_every") if "loop_gqa_every" in model else 1
            ),
            loop_scan=_bool(model, "model", "loop_scan") if "loop_scan" in model else False,
            loop_scan_incompatible=(
                _str_list(model, "model", "loop_scan_incompatible")
                if "loop_scan_incompatible" in model
                else ()
            ),
            loop_krylov_step=(
                _float(model, "model", "loop_krylov_step") if "loop_krylov_step" in model else 0.5
            ),
            loop_pure_norm=_bool(model, "model", "loop_pure_norm")
            if "loop_pure_norm" in model
            else True,
            loop_omega=(_float(model, "model", "loop_omega") if "loop_omega" in model else 0.0),
            loop_anchor=(_float(model, "model", "loop_anchor") if "loop_anchor" in model else 0.0),
            loop_stagger=_bool(model, "model", "loop_stagger")
            if "loop_stagger" in model
            else False,
            mtp_tokens=(_int(model, "model", "mtp_tokens") if "mtp_tokens" in model else 0),
            mtp_mode=(_str(model, "model", "mtp_mode") if "mtp_mode" in model else "shared"),
            loop_loss_late_boost=(
                _float(model, "model", "loop_loss_late_boost")
                if "loop_loss_late_boost" in model
                else 0.0
            ),
            loop_stagger_ramp=(
                _float(model, "model", "loop_stagger_ramp") if "loop_stagger_ramp" in model else 0.0
            ),
            loop_agree_stop=(
                _float(model, "model", "loop_agree_stop") if "loop_agree_stop" in model else 1.0
            ),
            loop_contract=(
                _float(model, "model", "loop_contract") if "loop_contract" in model else 1.0
            ),
            loop_residual_stop=(
                _float(model, "model", "loop_residual_stop")
                if "loop_residual_stop" in model
                else 0.0
            ),
            loop_lipschitz=(
                _float(model, "model", "loop_lipschitz") if "loop_lipschitz" in model else 0.0
            ),
            loop_lipschitz_every=(
                _int(model, "model", "loop_lipschitz_every")
                if "loop_lipschitz_every" in model
                else 200
            ),
            tape_cells=_int(model, "model", "tape_cells") if "tape_cells" in model else 0,
            tape_read_mode=(
                _str(model, "model", "tape_read_mode") if "tape_read_mode" in model else "add"
            ),
            tape_read_alpha=(
                _float(model, "model", "tape_read_alpha") if "tape_read_alpha" in model else 0.0
            ),
            tape_address_mode=(
                _str(model, "model", "tape_address_mode")
                if "tape_address_mode" in model
                else "shift"
            ),
            scratch_cells=(
                _int(model, "model", "scratch_cells") if "scratch_cells" in model else 0
            ),
            patch_width=(_int(model, "model", "patch_width") if "patch_width" in model else 128),
            patch_size=(_int(model, "model", "patch_size") if "patch_size" in model else 1),
            loop_pass_mix=(
                _bool(model, "model", "loop_pass_mix") if "loop_pass_mix" in model else False
            ),
            loop_pass_film=(
                _bool(model, "model", "loop_pass_film") if "loop_pass_film" in model else False
            ),
            loop_pass_signal=(
                _str(model, "model", "loop_pass_signal") if "loop_pass_signal" in model else "off"
            ),
            loop_pass_rank=(
                _int(model, "model", "loop_pass_rank") if "loop_pass_rank" in model else 4
            ),
            pass_attention=(
                _bool(model, "model", "pass_attention") if "pass_attention" in model else False
            ),
            loop_depth_sampling=(
                _bool(model, "model", "loop_depth_sampling")
                if "loop_depth_sampling" in model
                else False
            ),
            delta_experts=(
                _int(model, "model", "delta_experts") if "delta_experts" in model else 0
            ),
            delta_rank=(_int(model, "model", "delta_rank") if "delta_rank" in model else 32),
            delta_topk=(_int(model, "model", "delta_topk") if "delta_topk" in model else 1),
            delta_balance=(
                _float(model, "model", "delta_balance") if "delta_balance" in model else 0.01
            ),
            token_merge_ratio=(
                _float(model, "model", "token_merge_ratio") if "token_merge_ratio" in model else 0.0
            ),
            token_merge_window=(
                _int(model, "model", "token_merge_window") if "token_merge_window" in model else 64
            ),
        ),
        data=DataConfig(
            train=_path(data, "data", "train"),
            heldout=_path(data, "data", "heldout"),
            tokenizer=_path(data, "data", "tokenizer"),
            dtype=_str(data, "data", "dtype"),
            kind=_str(data, "data", "kind") if "kind" in data else "pretrain",
            replay=_optional_path(data, "data", "replay"),
            replay_fraction=(
                _float(data, "data", "replay_fraction") if "replay_fraction" in data else 0.0
            ),
            base_heldout=_optional_path(data, "data", "base_heldout"),
        ),
        train=TrainConfig(
            tokens=_int(train, "train", "tokens"),
            batch=_int(train, "train", "batch"),
            lr=_float(train, "train", "lr"),
            warmup=_float(train, "train", "warmup"),
            schedule=_str(train, "train", "schedule"),
            seed=_int(train, "train", "seed"),
            out=Path(_str(train, "train", "out")),
            eval_batches=_int(train, "train", "eval_batches"),
            eval_every=_int(train, "train", "eval_every"),
            ckpt_every=_int(train, "train", "ckpt_every"),
            max_file_mb=(_float(train, "train", "max_file_mb") if "max_file_mb" in train else 0.0),
            grad_clip=_float(train, "train", "grad_clip"),
            bytes_per_token=_float(train, "train", "bytes_per_token"),
            grad_checkpoint=_bool(train, "train", "grad_checkpoint"),
            accum=_int(train, "train", "accum") if "accum" in train else 1,
            warmup_start=(
                _float(train, "train", "warmup_start") if "warmup_start" in train else 0.0
            ),
            min_lr_ratio=(
                _float(train, "train", "min_lr_ratio") if "min_lr_ratio" in train else 0.0
            ),
            init_from=_optional_path(train, "train", "init_from"),
            optimizer=_str(train, "train", "optimizer") if "optimizer" in train else "adamw",
            #: Read explicitly for the same reason as `trainable`: a config that sets the
            #: grown rows' rate and is parsed as 0.0 trains them at the body's rate.
            row_lr=(_float(train, "train", "row_lr") if "row_lr" in train else 0.0),
            #: Without this line the field parses as its default and a run that names a
            #: frozen slice silently trains every weight. This project has shipped four
            #: mechanisms whose config key was read nowhere; the test in
            #: `tests/test_freeze.py` pins the round trip.
            trainable=_str(train, "train", "trainable") if "trainable" in train else "all",
            #: `fp32` is a test-local reference, not a product mode: a config that names
            #: it is refused here. An omitted key keeps the legacy default so the archive
            #: still loads; every shipped config states bf16 explicitly.
            shadow_dtype=_shadow_dtype(train),
            research=(_bool(train, "train", "research") if "research" in train else False),
            lr_muon=_float(train, "train", "lr_muon") if "lr_muon" in train else 2.5e-4,
            lr_adamw=_float(train, "train", "lr_adamw") if "lr_adamw" in train else 2e-4,
            omega=_float(train, "train", "omega") if "omega" in train else 4.0,
            flip_gamma=(_float(train, "train", "flip_gamma") if "flip_gamma" in train else 0.9),
            flip_tau=_float(train, "train", "flip_tau") if "flip_tau" in train else 1.0,
            flip_budget=(_int(train, "train", "flip_budget") if "flip_budget" in train else 0),
            flip_cautious=(
                _bool(train, "train", "flip_cautious") if "flip_cautious" in train else False
            ),
            torch_compile=(
                _bool(train, "train", "torch_compile") if "torch_compile" in train else False
            ),
            #: A file that predates the defaults keeps its old run shape; the production
            #: config names both explicitly, and the dataclass default is the same off.
            cuda_graph=_bool(train, "train", "cuda_graph") if "cuda_graph" in train else False,
            pack_docs=_int(train, "train", "pack_docs") if "pack_docs" in train else 1,
            param_clip=(_float(train, "train", "param_clip") if "param_clip" in train else 4.0),
            param_clip_decay=(
                _float(train, "train", "param_clip_decay") if "param_clip_decay" in train else 0.99
            ),
            weight_average=(
                _float(train, "train", "weight_average") if "weight_average" in train else 0.995
            ),
            weight_average_start=(
                _float(train, "train", "weight_average_start")
                if "weight_average_start" in train
                else 0.5
            ),
            gate_lr=(_float(train, "train", "gate_lr") if "gate_lr" in train else 1.0e-2),
            gate_every=(_int(train, "train", "gate_every") if "gate_every" in train else 0),
        ),
        antihalluc=AntiHallucConfig(
            eval=_flag(anti, "eval", False),
            eval_set=_optional_path(anti, "antihalluc", "eval_set"),
            sft_grounding=_flag(anti, "sft_grounding", False),
            verifier=_flag(anti, "verifier", False),
            hallucination_steering=_flag(anti, "hallucination_steering", False),
            steering_strength=(
                _float(anti, "antihalluc", "steering_strength")
                if "steering_strength" in anti
                else 1.0
            ),
            steering_layer=(
                _int(anti, "antihalluc", "steering_layer") if "steering_layer" in anti else -1
            ),
            calibration=_optional_path(anti, "antihalluc", "calibration"),
        ),
    )
    validate(config)
    return config


def _refuse_unknown(raw: dict[str, object]) -> None:
    """Refuse a key no table declares: a typo must not become a silent no-op."""
    tables: dict[str, type[Any]] = {
        "model": ModelConfig,
        "data": DataConfig,
        "train": TrainConfig,
        "antihalluc": AntiHallucConfig,
    }
    unknown_tables = sorted(set(raw) - set(tables))
    if unknown_tables:
        raise LoudError(
            f"config: unknown table(s) {', '.join(unknown_tables)}",
            f"the file declares {', '.join(tables)}",
        )
    declared = {
        name: {field.name for field in dataclasses.fields(cls)} for name, cls in tables.items()
    }
    for name, allowed in declared.items():
        table = raw.get(name)
        if not isinstance(table, dict):
            continue
        extra = sorted(set(table) - allowed)
        if extra:
            owners = [
                other for other, keys in declared.items() if other != name and set(extra) & keys
            ]
            if owners:
                escape = f"{', '.join(extra)} is declared under [{owners[0]}], not [{name}]"
            else:
                escape = f"[{name}] declares: {', '.join(sorted(allowed))}"
            raise LoudError(f"config: unknown key(s) in [{name}]: {', '.join(extra)}", escape)
