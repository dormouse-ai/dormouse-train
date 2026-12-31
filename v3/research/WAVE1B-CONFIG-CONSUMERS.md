# WAVE1B config consumers — M8 universe (187) vs 10 branch refs (git grep on refs, src only; consumer = `.field` attr access outside config.py/config_load.py/config_validate.py)
| section | fields | consumed in all 10 branches | consumed in 0 branches |
|---|---|---|---|
| model | 132 | 116 | 16 |
| data | 8 | 8 | 0 |
| train | 39 | 38 | 1 |
| antihalluc | 8 | 6 | 2 |
Distribution is bimodal: 168 fields consumed in 10/10 branches, 19 in 0/10, 0 partial (1-9).
Validator-only recount = 18 (exact match to deadcode audit): antihalluc.eval_set, antihalluc.sft_grounding, train.research, model.loop_scan_incompatible + 14 Phase1: tape_address_mode, keystore_search, keystore_ivf_clusters, keystore_ivf_probes, step_jepa_weight, step_jepa_var_weight, step_jepa_cov_weight, step_jepa_contrast_weight, vision_encoder, vision_encoder_dim (definition-only, not even validator), vision_encoder_layers (definition-only), vision_image_size, vision_marker, vision_patch.
Integration-dead (in universe, consumed by NO branch, textual `git grep -w` all 10 refs src): same 18 names above.
Attr-only note: loop_scan_halo has no `.field` access but is consumed via `getattr(model.config,"loop_scan_halo")` model/scan.py:46 in all 10 branches, so textual dead = 18, attr dead = 19.
Integration-break (consumed by branches, absent in M8 universe): NOTHING FOUND (0). Evidence: every branch's own config dataclass fields ⊆ M8 (branch-only = ∅ on all 10; M8-only = the 14 Phase1 above, i.e. old 173 ⊂ 187); `cfg.<section>.X` chain sweep: 34 distinct candidates, all import paths (`dormouse_train.model.*`) or nn.Module attrs (`self.model.config/.loop_start/.grad_checkpoint`), identical set on all branches except serve-only nn attrs `_aux`/`generate`; AST getattr/attr sweep branch-rare hits = `checkpoint_id/path` (getattr on nn model, m9) and conveyor-dict keys `get('seed'/'stage_timeouts'/...)` (m10 own dict, not Config) — none are Config fields.
TOML orphans (m8 branch configs, keys not in universe): shipped 19 files = 0 orphans; archive 183 files = 0 orphans; top-level tables ⊆ {model,data,train,antihalluc}. 107/187 fields absent from shipped TOMLs (dataclass defaults, not orphans).
Coverage: 187 fields × 10 branches attribute-grep (1,870 field-branch cells) + textual `-w` grep for all 19 attr-dead × 10 + full attr/AST candidate sweeps over 107-111 src files per branch (1,080 files) + 202 TOML files parsed.
Verdict: BREAK = 0, DEAD = 18 known Phase1/validator-only fields; no integration surprise.
