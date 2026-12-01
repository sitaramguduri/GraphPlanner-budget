#!/usr/bin/env bash
# Phase 2 (v16clean, clean split) hard cut and online whose cut ends with the FINAL ANSWER only
# (experiments/online_budget/final_only_env.py), like Phase 1's run_final_only_p1.sh / run_final_fit_p1.sh.
# Existing code and results untouched (new folders *_final, *_finalfit).
#
#   bash scripts/run_final_only_v16.sh hardcut_fit   # hard cut + budget check on the final answer
#   bash scripts/run_final_only_v16.sh online        # online, final answer only (T = 6, eta 0.5)
#   bash scripts/run_final_only_v16.sh hardcut       # hard cut without the check
#   bash scripts/run_final_only_v16.sh online_admit  # online + admission check before every call
#   bash scripts/run_final_only_v16.sh hardcut_admit # hard cut + check before every call (stops, never switches)
# Env: BUDGETS (default 927 1257 1706 = p25, median, p75 of v16clean's no-budget cost), HORIZON (6 = v16clean's
#      mean calls 5.6), ETAS (0.5), RESERVE (default: median final-answer cost of the policy, calibration), OUTSUF
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
TAG=${TAG:-v16clean}
MODEL=${MODEL:-$G/checkpoints_v16clean/v16clean_best_model.pth}
TEST=${TEST:-data/router_data_test_paper.csv}
BUDGETS=${BUDGETS:-"927 1257 1706"}
HORIZON=${HORIZON:-6}
ETAS=${ETAS:-0.5}
CAL=$G/budget/${TAG}_calib
V16="--max_tokens ${MAXTOK:-1024} --full_task_context 1 --require_plan_first 1"
RUN="$PY experiments/online_budget/run_final_only.py"
STEP=${1:-}
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $G/budget $G/logs
[ -f $CAL/calibration.json ] && [ -f $CAL/probe_steps.csv ] || { echo "missing calibration $CAL"; exit 1; }
R=${RESERVE:-$($PY -c "
import pandas as pd
s = pd.read_csv('$CAL/policy_steps.csv'); s = s[s.source == 'policy'] if 'source' in s else s
print(round(s[s.final == True].cost.median()))")}
case $STEP in
  hardcut)     OUT=${TAG}_hardcut_final; EX="--eta 0" ;;
  hardcut_fit) OUT=${TAG}_hardcut_finalfit; EX="--eta 0 --calib_dir $CAL" ;;
  online)      OUT=${TAG}_onlinecut_final; EX="--eta $ETAS" ;;
  hardcut_admit) OUT=${TAG}_hardcut_admit; EX="--eta 0 --calib_dir $CAL" ;;   # hard cut + check before every call
  online_admit) OUT=${TAG}_onlinecut_admit; EX="--eta $ETAS --calib_dir $CAL" ;;   # + admission check before every call
  *) echo "usage: $0 hardcut|hardcut_fit|hardcut_admit|online|online_admit"; exit 1 ;;
esac
OUT=$OUT${OUTSUF:-}
echo "=== $TAG: $STEP, final answer only; reserve R = $R (median final-answer cost), budgets $BUDGETS, T = $HORIZON"
for B in $BUDGETS; do
  echo "=== $(date '+%F %T')  $TAG: $STEP, budget $B"
  $RUN $STEP --model $MODEL --llm_file ${LLMF:-$PAPER9} --calib $CAL/calibration.json --budget $B \
    --horizon $HORIZON $EX --eta_schedule const --reserve $R --questions $TEST --test_batch_size 128 $V16 \
    --out_dir $G/budget/$OUT/b$B 2>&1 | tee $G/logs/budget_${OUT}_b$B.log || { echo "FAILED ($STEP, budget $B)"; exit 1; }
done
echo "=== $(date '+%F %T')  done ($STEP). Results: $G/budget/$OUT/b<B>/"
