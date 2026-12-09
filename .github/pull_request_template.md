## What

One logical change. If this touches two things, split it.

## Why

Link the measurement or the issue. A number with no journal path is deleted.

## Evidence

```
command:
output:
```

## Gates

- [ ] `make check` is green locally
- [ ] no test deleted, skipped, or weakened (`git diff -- tests` shows additions only)
- [ ] any new number has a journal path and a counter proving the mechanism ran
- [ ] no file over 660 lines
- [ ] no secret, token, or absolute path from a private machine

## Files

Use `git worktree add ../wt/<task> -b <branch> origin/main`. Do not edit a file another
agent has modified. If one is already dirty, stop and say so.
