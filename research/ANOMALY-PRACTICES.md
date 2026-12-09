# Anomaly engineering practice — what we can adopt

Read from the repositories at these commits, not from memory:

| repo | commit | date |
|---|---|---|
| `anomalyco/opencode` | `48967cd446652837ad4c3fea52b08d9c11de831d` | 2026-12-09 |
| `anomalyco/psychoscript` | `7d682a3275adadeb48cf32629fc6f0649ac9a8bc` | 2026-12-09 |
| `anomalyco/opentui` | `5cbcc0598cc6159b6491369536ea52b202b0ffe1` | 2026-12-08 |

The opencode tree has 21 `AGENTS.md` files, 10 skills under `.opencode/skills`, and 25 workflows
under `.github/workflows`. The quotes below are the files themselves.

## Table

| practice | what they do | what we should do | effort |
|---|---|---|---|
| Dependency direction is a rule, not a diagram | Schema → Core/Protocol → Server; Client never imports Core or Server | Write the allowed import edges into `train/AGENTS.md` and enforce with a test like `tests/test_conventions.py` | S |
| One `AGENTS.md` per package | Root rules plus 20 package-level files, each with local commands and boundaries | Add `train/`, `app/`, `core/` sections with their own test commands; load only the relevant one | S |
| Skills instead of a giant prompt | 10 task skills (unit, TUI, e2e, PR) read on demand | Keep our 20-skill cap; point each directory's AGENTS.md at the one skill that applies | S |
| Short-lived branches, `dev` is the base | ≤3 hyphenated words, no `feat/` prefix, PRs diff against `origin/dev`, worktrees used | Keep `master` as mainline, branch `agent-<task>-<n>`, never share a checkout between agents | S |
| One logical change per PR | "review automation closes oversized multi-feature PRs" | Split executor work by seam; reject a diff that touches two subsystems | S |
| Machine-enforced PR hygiene | title regex, linked issue, template sections, `needs:*` labels | Add a `scripts/check_pr.py` only if we move to PRs; local commits use the same title regex | S |
| Two-tier CI | PR: lint + official `tsc` + affected unit tests. Push/nightly: Windows, compiled builds, Playwright | Keep `make check` as the PR gate, `make regression` as the pre-merge gate; run full suite nightly | M |
| Affected-only tests | `bun turbo test --affected` on PRs, full suite on dev | Our suite is small; skip affected selection until runtime > 10 min | L |
| Generated artifacts are checked | client/OpenAPI regeneration is a CI step | Regenerate `api.txt`/tokenizer artifacts and diff them in the same job | S |
| Tests never run from root | root `test` exits 1 with "do not run tests from root" | Keep per-directory test entrypoints; root Makefile calls them | S |
| No Changesets | versions and `CHANGELOG.md` are edited by the release job | Keep `CHANGELOG.md` + a release script; do not add a second version source | S |
| Release commit only bumps versions | commit `release: v<version>`, fails if any other file changed | `make release VERSION=x` that touches only version files + changelog, then tags | S |
| Gate before tag | stable release runs the full check-test suite before `tag` | Tag only after `make check` and `make regression` pass on the same commit | S |
| Build, sign, publish separated | build jobs get no secrets; sign/publish run in the release environment and treat artifacts as data | Build wheel in CI, publish from a protected job with the token; never run repo code in the publish job | M |
| Tool schema is a type | `Tool.make({ description, input, output, execute })` with Effect Schema or raw JSON Schema | Declare every agent tool once in a typed table; derive prompt text and validation from it | M |
| Signature is rendered from the schema | `toTypeScript` turns JSON Schema into the model-visible signature | Generate the prompt's tool block from the same declaration, never hand-write both | M |
| Schema does not validate; decoder does | "CodeMode does not validate values against these schemas" | JSON Schema for the prompt, Pydantic/Effect decoder at execution; reject extra fields | S |
| Only host-given functions exist | psychoscript programs call only `Host` functions; `tools`/`search` are the globals | Allowlist tool names at the executor; no `eval`, no dynamic import, no shell outside the workspace | M |
| Budgets are first-class | `maxToolCalls`, timeout, `maxOutputBytes`, max value depth | Add `--max-tool-calls`/`--timeout` to the episode runner and show the count in the TUI | S |
| Durable/idempotent calls | a call has a stable `<runId>:<callId>` key and can re-run after resume | Key every tool call, make read/check idempotent, never re-run a write without the key check | L |

## Evidence

### How they keep many agents from colliding

Root `AGENTS.md` fixes the base and the branch shape:

- `AGENTS.md:4` — "The default branch is `dev`. Base branches and worktrees on `origin/dev`, target PRs at `dev`,
  and diff against `origin/dev` unless told otherwise."
- `AGENTS.md:35` — "Use a short branch name of at most three words, separated by hyphens. Do not use slashes or type
  prefixes such as `feat/` or `fix/`."
- `AGENTS.md:52` — "Keep each PR focused on one logical change. Split large or multi-feature diffs before opening;
  review automation closes oversized multi-feature PRs."

Local rules live next to the code, not in one prompt. `packages/codemode/AGENTS.md:3` says the language is a separate
package and "Language changes go there, get published, and are then bumped here", and names the boundary test:
"imports only `psychoscript`'s package entry (`test/language-boundary.test.ts`)". The root file also sends agents to a
skill by task (`AGENTS.md:202`): "Before writing or changing tests, read the matching skill in `.opencode/skills`:
`unit-tests` (bun test), `tui-tests`..., `app-e2e-tests`...".

Automation enforces the parts a human would otherwise police:

- `triage-pr-standards.yml:100` — `const titlePattern = /^(feat|fix|docs|chore|refactor|test)\s*(\([a-zA-Z0-9-]+\))?\s*:/;`
- `triage-pr-standards.yml:159` — `if (!hasLinkedIssue) { await addLabel('needs:issue') ... }`
- `triage-pr-standards.yml:236` — required sections are checked by regex, and an empty "What does this PR do?" is
  rejected at `:246`.
- `triage-slop.yml:57-63` closes an AI-slop PR and clears its title/body so it cannot mislead reviewers.
- `check-bot-scope.yml:3-5` confines the auto-merging Nix bot to `bot/nix-hashes`: "this fails that branch unless it
  changes nothing but a valid nix/hashes.json. Every other branch passes."

### What CI gates before merge

`check.yml:30-35` is the PR gate:

```yaml
      - name: Lint
        run: bun run lint
      # Local `bun run check` uses `bun check`; CI keeps the official TypeScript compiler as the source of truth.
      - name: Typecheck (TypeScript 7.1)
        run: bun run typecheck:tsc
```

and `check.yml:39-43` adds a warn-level lint on every changed GUI file. Tests are a second workflow with explicit
tiers (`check-test.yml:3-6`):

> "Pull requests run the fast tier: the affected unit tests on Linux. The full tier — unit tests on Windows, the
> compiled builds, and the Playwright suites on both OSes — runs on pushes to dev and beta and on nightly and manual
> runs."

The affected selection is `check-test.yml:45-48` (`AFFECTED`, `TURBO_SCM_BASE`), consumed at `:128-132`:

```bash
if [ "$AFFECTED" = "true" ]; then
  GITHUB_ACTIONS=false bun turbo test --affected --concurrency=3
```

Generated code is not allowed to drift: `check-test.yml:151-159` runs `bun run check:generated` in `packages/client`
and `packages/protocol`. The codemode package is packed and installed as a consumer would at `:136-139`.

### How they version and release

There is exactly one version source and one changelog. `AGENTS.md:3`:

> "This repository does not use Changesets. Do not add `.changeset` files; follow the existing release workflow
> instead."

`release.yml:13-15` decides the version from the event, and `:84-99` runs the full suite as a gate before anything is
published. `tag` waits for it (`release.yml:103-105`). The release commit is written by `tag-release.sh`:

- `tag-release.sh:19` rewrites `"version"` in every `package.json` except the separately versioned process daemon.
- `tag-release.sh:33-35` — "The release commit may only change versions and the changelog":
  `if git diff --name-only | grep -vE '(^|/)package\.json$|^bun\.lock$|^CHANGELOG\.md$'; then die ...`
- `tag-release.sh:40` — `commit --no-verify -q -am "release: $tag"`, then `:50` pushes only `refs/tags/$tag`.
- Reruns are idempotent: `:43-48` reuses an existing tag only when its tree matches.

Secrets are kept out of build jobs by construction (`release.yml:4-15`):

> "build-* jobs run repository code ... with no environment, secrets or id-token. sign-* and publish-* jobs run in the
> release environment, check out only .github/release/, and run those scripts on verified artifacts, which they treat
> as data. They never execute repository code."

### How a tool schema is declared and confined (psychoscript)

The declaration is one typed object (`packages/codemode/src/codemode/tool.ts:176-191`): `Tool.make` takes
`description`, `input`, `output`, `execute`. `tool.ts:5-8` draws the line we should copy:

> "JSON Schema subset for model-visible signatures. CodeMode does not validate values against these schemas."

Validation is the decoder's job (`tool.ts:179-181`): "Effect Schemas validate values; JSON Schemas only shape the
model-visible signature." The prompt signature is derived, not written by hand
(`tool-schema.ts:230-242` `toTypeScript`, then `tool-runtime.ts:184-189`):

```ts
return (signature ??= [
  toolExpression(visible.path),
  stringParameter(visible.tool)?.signature ??
    (isEmptyInput(visible.tool) ? "()" : `(${inputTypeScript(visible.tool, true)})`),
  `: Promise<${outputTypeScript(visible.tool, true)}>`,
].join(""))
```

Confinement is the interpreter's contract, not a prompt instruction. `psychoscript/AGENTS.md:3-4`:

> "This repo is only the language ... No tool-specific code; hosts expose functions through `Host` and run programs
> with `Runtime.make`."

At run time `codemode.ts:289` builds the set of legal globals (`const bound = new Set([...globalNames, "tools", "search"])`)
and `:312-325` passes only those to `Language.make({ globals: (run) => ({ ...ToolRuntime.globals(...) }) })`. Arguments
cross as JSON in `host.ts:89-102`: "Its arguments cross to the host now ... `__proto__` is dropped" (the drop is at
`tool-runtime.ts:968-977`). Budgets are checked before a host call: `tool-runtime.ts:727-741` counts calls per
`runId` and throws `ToolCallLimitExceeded`; `codemode.ts:257-261` resolves `timeoutMs`, `maxToolCalls`,
`maxOutputBytes`.

### Our gaps, concretely

1. `tools/agentic/evaluate.py:112-119` runs model-authored `bash -c` with only `cwd=workspace` and a timeout. A
   command with an absolute path escapes. Adopt psychoscript's shape: an allowlist of tools, JSON-only arguments, a
   path guard for every file argument, and (for the demo) `bwrap`/`unshare` around shell.
2. `tools/agentic/protocol.py:25-33` is a hand-written `TOOLS` table and `:35-42` a hand-written `SYSTEM` string. These
   drift. Generate both from one declaration, as `toTypeScript` does.
3. The serving path has no request budget. Add `max_tool_calls`, wall-clock, and output caps to the server config and
   surface them in the TUI header.

The cost of not doing 1-3 is not elegance: it is a demo that cannot say whether the model or the harness failed.
