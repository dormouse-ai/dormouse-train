#!/usr/bin/env bash
# Run a fastchess match with the CPU-chess research defaults.
# Usage: OUT=results/mymatch [SPRT="elo0=0 elo1=10 alpha=0.05 beta=0.05 model=logistic"] \
#          OPTS_A="option.Hash=16 option.Threads=1" OPTS_B="option.Hash=64 option.Threads=1" \
#          ROUNDS=500 CONCURRENCY=42 TC=2+0.02 ./scripts/run_match.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ENGINE_A=${ENGINE_A:-$PWD/bin/stockfish-sf19}
ENGINE_B=${ENGINE_B:-$PWD/bin/stockfish-sf19}
OPTS_A=${OPTS_A:-"option.Hash=16 option.Threads=1"}
OPTS_B=${OPTS_B:-"option.Hash=16 option.Threads=1"}
ROUNDS=${ROUNDS:-500}
GAMES=${GAMES:-2}
TC=${TC:-2+0.02}
CONCURRENCY=${CONCURRENCY:-42}
OPENINGS=${OPENINGS:-$PWD/openings/random4ply_1000.epd}
SRAND=${SRAND:-20261224}
OUT=${OUT:?set OUT=results/prefix}
SPRT=${SPRT:-}
PENTA=${PENTA:-false}
RATINGINTERVAL=${RATINGINTERVAL:-100}
PGN=${PGN:-0}
mkdir -p "$(dirname "$OUT")"
read -r -a a_opts <<< "$OPTS_A"
read -r -a b_opts <<< "$OPTS_B"
cmd=("$PWD/bin/fastchess"
  -engine cmd="$ENGINE_A" name=EngineA "${a_opts[@]}"
  -engine cmd="$ENGINE_B" name=EngineB "${b_opts[@]}"
  -each tc="$TC" -concurrency "$CONCURRENCY" -rounds "$ROUNDS" -games "$GAMES"
  -openings file="$OPENINGS" format=epd order=random -srand "$SRAND" -recover
  -report penta="$PENTA" -ratinginterval "$RATINGINTERVAL")
if [[ -n "$SPRT" ]]; then
  read -r -a sprt_opts <<< "$SPRT"
  cmd+=(-sprt "${sprt_opts[@]}")
fi
if [[ "$PGN" == "1" ]]; then
  cmd+=(-pgnout file="${OUT}.pgn")
fi
start=$(date +%s)
"${cmd[@]}" > "${OUT}.log" 2>&1
rc=$?
end=$(date +%s)
echo "WALL_SECONDS=$((end - start)) RC=$rc" >> "${OUT}.log"
tail -20 "${OUT}.log"
