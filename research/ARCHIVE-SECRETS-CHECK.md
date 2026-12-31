# ARCHIVE-SECRETS-CHECK: pre-archive secret-filename check (2026-12-13)

Scope: the 39 ARCHIVE-CANDIDATE repos under `sehaxe` in `research/INFRA-BEST.md`
section 10.2 (exact names as listed there). Read-only check of HEAD tree
filenames only; no file contents were fetched, no archive call was made,
no code was edited. This file is separate from INFRA-BEST.md by design.

## Method

- Per repo: `gh api repos/sehaxe/<name>/git/trees/HEAD?recursive=1` and
  inspection of `.tree[].path` values only (paths, plus the API `truncated`
  flag and entry count).
- Flagged when a path matched, case-insensitively, any of: `.env` (incl.
  `.env.*`), `secret`, `credential`, `token`, `apikey`/`api_key`/`api-key`,
  suffix `.pem`, `id_rsa`/`id_ed25519`, suffix `.key`, `auth.json`,
  `opencode.json` (also matches `opencode.jsonc`), `.npmrc`, `.pypirc`,
  `service-account*.json`, `*connection*string*`.
- Verdicts: CLEAN = no flagged path; FLAGGED = at least one flagged path
  (names listed below); UNCHECKABLE = tree API error (verbatim).
- Retries: the first parallel pass hit repeated
  `net/http: TLS handshake timeout` errors (15 repos). Those repos were
  retried sequentially until they answered; the final pass resolved all
  39. No successful response had `truncated: true`, so no repo verdict
  rests on a truncated listing.
- Caveat for the manager: the literal substring rules flag ordinary source
  filenames too (e.g. `tokenizer.rs`, `credential.ts`, design-token CSS).
  FLAGGED below means "name matched the rule", not "a secret is present".
  Contents were not read, so this check cannot confirm or clear any
  individual file. Directory entries returned by the tree API are
  listed the same way as file entries.

## Counts

- Checked: 39
- CLEAN: 33
- FLAGGED: 6
- UNCHECKABLE: 0
- Truncated trees: 0
- Window (UTC): first pass 2026-12-12T21:48:36Z, last resolution
  2026-12-12T21:54:49Z (all times from the machine clock, UTC).

## FLAGGED (keep open for owner rotation review; do not archive on this check)

### sehaxe/Vesktop (1 flagged path(s), 219 tree entries)

- `.env.example` (match: .env)

### sehaxe/burn (3 flagged path(s), 2515 tree entries)

- `crates/burn-remote/src/transport/iroh/secret.rs` (match: secret)
- `examples/text-classification/src/data/tokenizer.rs` (match: token)
- `examples/text-generation/src/data/tokenizer.rs` (match: token)

### sehaxe/opencode-setup (1 flagged path(s), 93 tree entries)

- `config/opencode.json` (match: opencode.json)

### sehaxe/aria (5 flagged path(s), 77 tree entries)

- `rust_tokenizer` (match: token)
- `rust_tokenizer/Cargo.lock` (match: token)
- `rust_tokenizer/Cargo.toml` (match: token)
- `rust_tokenizer/src` (match: token)
- `rust_tokenizer/src/lib.rs` (match: token)

### sehaxe/opencode-desktop-tauri (26 flagged path(s), 6976 tree entries)

- `.opencode/opencode.jsonc` (match: opencode.json)
- `infra/secret.ts` (match: secret)
- `packages/console/app/src/style/token` (match: token)
- `packages/console/app/src/style/token/color.css` (match: token)
- `packages/console/app/src/style/token/font.css` (match: token)
- `packages/console/app/src/style/token/space.css` (match: token)
- `packages/console/core/migrations/20260518181630_secret_strong_guy` (match: secret)
- `packages/console/core/migrations/20260518181630_secret_strong_guy/migration.sql` (match: secret)
- `packages/console/core/migrations/20260518181630_secret_strong_guy/snapshot.json` (match: secret)
- `packages/console/core/script/create-api-key.ts` (match: apikey)
- `packages/core/src/credential.ts` (match: credential)
- `packages/core/src/credential` (match: credential)
- `packages/core/src/credential/sql.ts` (match: credential)
- `packages/core/src/database/migration/20260611035744_credential.ts` (match: credential)
- `packages/core/src/util/token.ts` (match: token)
- `packages/core/test/credential.test.ts` (match: credential)
- `packages/llm/test/fixtures/recordings/gemini-cache/reports-cachedcontenttokencount-on-identical-second-call.json` (match: token)
- `packages/llm/test/fixtures/recordings/openai-responses-cache/reports-cached-tokens-on-identical-second-call.json` (match: token)
- `packages/opencode/src/util/token.ts` (match: token)
- `packages/opencode/test/server/negative-tokens-regression.test.ts` (match: token)
- `packages/protocol/src/groups/credential.ts` (match: credential)
- `packages/schema/src/credential.ts` (match: credential)
- `packages/server/src/handlers/credential.ts` (match: credential)
- `packages/slack/.env.example` (match: .env)
- `packages/tui/src/theme/assets/opencode.json` (match: opencode.json)
- `packages/ui/src/theme/themes/opencode.json` (match: opencode.json)

### sehaxe/tetoscriber (1 flagged path(s), 49 tree entries)

- `.env.example` (match: .env)

## CLEAN (no flagged path at HEAD)

| repo | HEAD tree entries | truncated |
|---|---:|---|
| sehaxe/vibe-coding | 120 | false |
| sehaxe/oaiplab2 | 6 | false |
| sehaxe/OAiP-Laba2 | 25 | false |
| sehaxe/OAiP-Laba1 | 47 | false |
| sehaxe/bulbamarket | 169 | false |
| sehaxe/aria-chat | 61 | false |
| sehaxe/cubecl-fix | 149 | false |
| sehaxe/guitarte | 247 | false |
| sehaxe/burn-fused | 368 | false |
| sehaxe/cubek | 1293 | false |
| sehaxe/cubecl | 1101 | false |
| sehaxe/burn-msa | 26 | false |
| sehaxe/burn-attnres | 9 | false |
| sehaxe/burn-rope | 10 | false |
| sehaxe/burn-mhc | 9 | false |
| sehaxe/burn-bitnet | 10 | false |
| sehaxe/burn-situ | 9 | false |
| sehaxe/burn-sct | 18 | false |
| sehaxe/burn-nope | 9 | false |
| sehaxe/burn-kda | 14 | false |
| sehaxe/burn-gdn2 | 28 | false |
| sehaxe/burn-mtp | 9 | false |
| sehaxe/burn-es | 9 | false |
| sehaxe/burn-swiglu | 9 | false |
| sehaxe/burn-antihall | 9 | false |
| sehaxe/burn-jepa | 9 | false |
| sehaxe/burn-engram | 9 | false |
| sehaxe/burn-rmsnorm | 9 | false |
| sehaxe/burn-fastblt | 9 | false |
| sehaxe/burn-ttt | 9 | false |
| sehaxe/burn-dspark | 9 | false |
| sehaxe/bulb | 94 | false |
| sehaxe/prismlauncher-cracked-pkgbuild | 5 | false |

## UNCHECKABLE

None. Every candidate answered the tree API on retry (see Method).

## Notes

- `sehaxe/opencode-setup` flags `config/opencode.json` by the name-only
  `opencode.json` rule; contents were not read here, so whether it embeds
  tokens is for the owner review, not this check.
- `.env.example` hits (Vesktop, tetoscriber, opencode-desktop-tauri slack
  package) are flagged by the `.env` rule; name-only check, contents unread.
- Manager rule from the brief: archive only CLEAN repos; FLAGGED and
  UNCHECKABLE stay open. There are no UNCHECKABLE repos in this run.
