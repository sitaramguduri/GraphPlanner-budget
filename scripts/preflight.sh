#!/usr/bin/env bash
# Run before every training / evaluation run. Stops with FAIL if the scorer, the data or any
# served model is broken, so problems are caught in ~5 minutes instead of after a 4-hour run.
#
#   bash scripts/preflight.sh            # offline scorer check + live check of all 9 models
#   bash scripts/preflight.sh offline    # scorer/data only (no servers needed)
#
# 1. scripts/check_scorer.py   (offline, ~4 min): every train/test question scored with known
#    right and wrong answers, plus every answer style that was ever mis-scored (REGRESSION list).
# 2. scripts/diagnose_models.py --gate   (live, ~2 min): 8 test questions per task per model with
#    the exact training prompts; fails on request errors, empty / unreadable / cut-off answers,
#    refusals, or multiple-choice scores below random guessing.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-~/miniforge3/envs/graphplanner/bin/python}
LOG=~/storage/graphplanner/logs/preflight_$(date +%Y%m%d_%H%M%S).log

echo "== 1/2 scorer + data check (offline)" | tee "$LOG"
echo "   (takes ~4 min: runs every HumanEval/MBPP solution; results print at the end)"
$PY -u scripts/check_scorer.py 2>&1 | grep -v -i warning | tee -a "$LOG"
s1=$?
[ "${1:-}" = "offline" ] && { echo "PREFLIGHT (offline): $([ $s1 = 0 ] && echo PASS || echo FAIL)  log: $LOG"; exit $s1; }

echo -e "\n== 2/2 live model check" | tee -a "$LOG"
[ -z "$LOCAL_LLM_ENDPOINTS" ] && source scripts/paper9_env.sh
$PY -u scripts/diagnose_models.py --gate 2>&1 | tee -a "$LOG"
s2=$?

echo -e "\nPREFLIGHT: scorer $([ $s1 = 0 ] && echo PASS || echo FAIL), models $([ $s2 = 0 ] && echo PASS || echo FAIL)   log: $LOG"
[ $s1 = 0 ] && [ $s2 = 0 ]
