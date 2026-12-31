# M9 fix record — wiring-site corrections (canonical fix doc: /home/sehaxe/dormouse2/research/M9-FIX.md)

## Correction note 2026-12-13 (re-debugger B) — supersedes wiring snippets in the canonical doc

Verified by reading wt/v3-m9-serve tools files and wt/v3-m7-trainer src
(read-only) on 2026-12-13. Docs only; no code touched. Superseded snippets
are marked ~~like this~~ and must not be used.

### 1. tools/serve_openai.py generate() site — snippet corrected

- ~~`AgentSession(..., checkpoint_id=str(checkpoint))` at :379~~ — invalid:
  `checkpoint` is not in scope in `Engine.generate()`.
- Correct: `AgentSession(self.model, max_seq=self.seq_len, batch=1,
  checkpoint_id=str(self.checkpoint_path))` — verified attribute at
  tools/serve_openai.py:304 (`self.checkpoint_path = checkpoint`), site :379
  (`session = AgentSession(...)` in generate). Equally valid: rely on the
  model attribute set at :284 (bind fallback reads `model.checkpoint_id`).

### 2. tools/agentic/evaluate.py episode site — snippet corrected, site moved

- ~~`AgentSession(..., checkpoint_id=str(args.checkpoint))` at :347~~ —
  invalid: `episode()` (tools/agentic/evaluate.py:299) has no `args`/
  `checkpoint` parameter.
- Correct site: set identity once in `load_model`
  (tools/agentic/evaluate.py:457 `def load_model(config_path, checkpoint,
  device)`, `checkpoint: Path` in scope) right after
  `warm_start(model, state["model"])` at :472:
  `model.checkpoint_id = str(checkpoint)`. This covers both :347 and :599.

### 3. M7 sites — checkpoint.py:336 relabelled, real loaders named

- ~~`src/dormouse_train/train/checkpoint.py:336 load()` as model loader~~ —
  wrong: `load()` at :336 is the Checkpoint **reader** (returns a Checkpoint
  dataclass; it never builds/loads a model).
- Real M7-owned sites, verified in **/home/sehaxe/dormouse2/wt/v3-m7-trainer**
  (not wt-v3): `src/dormouse_train/cli.py:108`
  `model.load_state_dict(load(checkpoint).model)` in `_evaluate` — set
  `model.checkpoint_id = str(checkpoint)` after it;
  `src/dormouse_train/train/trainer.py:206`
  `warm_start(model, load(initial, ...).model)` (model built at
  trainer.py:187-190; re-debugger cited :188) — set
  `model.checkpoint_id = str(initial)` after it.
  `checkpoint.py:446 warm_start(model, state)` itself has no path parameter,
  so identity cannot be set inside it without a signature change.

### 4. Omitted site added: tools/chat_eval.py

- tools/chat_eval.py:142 `AgentSession(model, ...)` plus its loader at
  :214 (`torch.load(args.checkpoint, ...)`) / :217 (`warm_start(...)`) belong
  on the wiring list for completeness. Harmless today: verified no
  `prefill_cached`/`PrefixCache` callsite exists in wt tools/src outside
  decode.py, so no stale-hit risk until a caller adopts the cache there.

### 5. AGREE sites unchanged (re-verified 2026-12-13)

- tools/serve_openai.py:284 `self.model.load_state_dict(state["model"])` —
  `checkpoint: Path` param in scope (Engine.__init__, :246); setting
  `self.model.checkpoint_id = str(checkpoint)` there is valid.
- tools/agentic/evaluate.py:599 warm-prefill `AgentSession(...)` — `args` in
  scope, `args.checkpoint` consumed at :592
  (`load_model(args.config, args.checkpoint, device)`); the :472 load_model
  fix in (2) already covers this site.
