#!/usr/bin/env bash
# Phase-1 hard cut, final answer only (as scripts/run_final_only_p1.sh), with a BUDGET-AWARE FINAL STEP:
# the final answer (forced or the workflow's own) may only use a model whose estimated cost
# (exact input length x price + mean final-answer output x price) fits the remaining budget; among
# those the frozen policy's top model; none fits -> the cheapest. experiments/budget_degradation_phase1/
# final_only_env_p1.py (HardCutFinalFitEnvP1). Results: budget_p1/<S>_hardcut_finalfit/
#
#   tmux new -d -s ffit "BUDGETS=1000 bash scripts/run_final_fit_p1.sh d1w3; exec bash"
# Env: BUDGETS (default 1000), RESERVE (default: median final-answer cost, as run_final_only_p1.sh), OUTSUF
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
S=${1:-d1w3}
case $S in
  d1w3) D=1; W=3 ;;
  d2w2) D=2; W=2 ;;
  *) echo "usage: $0 [d1w3|d2w2]"; exit 1 ;;
esac
BUDGETS=${BUDGETS:-1000}
TEST=data/router_data_test_paper.csv
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
MODEL=$G/checkpoints_p1clean_$S/p1clean_${S}_best.pt
CAL=$G/budget_p1/${S}_calib
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $G/budget_p1 $LOGS
[ -f $CAL/probe_steps.csv ] || { echo "missing calibration $CAL/probe_steps.csv"; exit 1; }
R=${RESERVE:-$($PY -c "
import pandas as pd
s = pd.read_csv('$CAL/policy_steps.csv'); s = s[s.source == 'policy'] if 'source' in s else s
print(round(s[s.phase == 'final'].cost.median()))")}
echo "=== $(date '+%F %T')  $S: hard cut, final answer only, budget-aware final step; reserve $R, budgets $BUDGETS"
$PY experiments/budget_degradation_phase1/run_final_only_p1.py hardcut_fit --calib_dir $CAL \
  --model $MODEL --llm_file $PAPER9 --depth $D --width $W --budgets $BUDGETS --reserve $R $ENVF \
  --questions $TEST --batch_size 128 --out_dir $G/budget_p1/${S}_hardcut_finalfit${OUTSUF:-} \
  2>&1 | tee $LOGS/budget_p1_${S}_hardcut_finalfit${OUTSUF:-}.log || { echo "HARD CUT FAILED ($S)"; exit 1; }
echo "=== $(date '+%F %T')  done. Results: $G/budget_p1/${S}_hardcut_finalfit${OUTSUF:-}/"
