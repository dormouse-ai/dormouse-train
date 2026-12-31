#!/usr/bin/env bash
# Wrapper for fastchess: export SF_EVO_* key=value args, then exec stockfish-evo.
# Example: fastchess ... -engine cmd=scripts/sf_evo_env.sh args="SF_EVO_LMR_BASE=950" name=Evo ...
# or invoke directly: scripts/sf_evo_env.sh SF_EVO_LMR_BASE=950 bench
set -euo pipefail
dir=$(cd "$(dirname "$0")/.." && pwd)
while [[ $# -gt 0 && "$1" == SF_EVO_*=* ]]; do
  export "$1"
  shift
done
exec "$dir/bin/stockfish-evo" "$@"
