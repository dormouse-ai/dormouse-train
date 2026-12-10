#!/usr/bin/env bash
# End-to-end agentic pipeline. The two model servers are started by the scripts:
#   base_fanout.sh starts the four dormouse servers on 8124..8127.
#   8092 is the Bonsai llama-server used for distillation.
set -euo pipefail
cd "$(dirname "$0")/../.."

python3 tools/agentic/tasks.py --validate
python3 tools/agentic/oracle.py

if [ "${RUN_BASE:-1}" = "1" ]; then
  bash tools/agentic/base_fanout.sh 4 "${BASE_RUNS:-3}"
fi

python3 tools/agentic/run.py --label bonsai --model local/bonsai --agent runner \
  --runs 4 --workers 4 --resume

.venv/bin/python tools/agentic/sft.py --label bonsai
python3 tools/agentic/pack.py --label bonsai --label base
python3 tools/agentic/report.py --base base --distill bonsai
