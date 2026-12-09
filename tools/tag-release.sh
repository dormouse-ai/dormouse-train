#!/bin/sh
# Release is a tag, not a branch. Commits only version + changelog, pushes only the tag.
set -eu
v="${1:?usage: tag-release.sh v0.2.0}"
git diff --quiet || { echo "dirty tree: commit or stash first" >&2; exit 1; }
git tag -a "$v" -m "$v"
git push origin "$v"
echo "tagged $v; no branch was pushed"
