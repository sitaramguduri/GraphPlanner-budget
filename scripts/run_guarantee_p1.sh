#!/usr/bin/env bash
# Phase 1: guaranteed per-question budget (experiments/online_budget_phase1/guarantee_env_p1.py).
# Feasibility check before every call (guaranteed cost from enforced output caps + reserve for the
# cheapest guaranteed final answer); final-answer ending; mu frozen. Existing code and results untouched
# (new folders budget_p1/<S>_guar_<method>/).
#
#   bash scripts/run_guarantee_p1.sh d1w3 all        # hardcut, greedy, online at every budget
#   bash scripts/run_guarantee_p1.sh d2w2 online     # one method
#   bash scripts/run_guarantee_p1.sh d1w3 nobudget   # frozen policy with the caps, no budget (reference)
# Env: BUDGETS (default p10 p25 p50 p75 p90), HORIZON (D1W3 6, D2W2 11), ETA (0.5), REPEATS (1),
#      CAPS (planner=256,executor=512,final=256,summarizer=1024), OUTSUF
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
S=${1:-d1w3}
STEP=${2:-all}
case $S in
  d1w3) D=1; W=3; DEF_B="354 553 971 1796 2662"; DEF_T=6 ;;
  d2w2) D=2; W=2; DEF_B="1803 2819 4815 6545 7715"; DEF_T=11 ;;
  *) echo "usage: $0 [d1w3|d2w2] [all|hardcut|greedy|online|nobudget]"; exit 1 ;;
esac
case $STEP in
  all) METHODS="hardcut greedy online" ;;
  hardcut|greedy|online) METHODS=$STEP ;;
  nobudget) METHODS=nobudget ;;
  *) echo "usage: $0 [d1w3|d2w2] [all|hardcut|greedy|online|nobudget]"; exit 1 ;;
esac
BUDGETS=${BUDGETS:-$DEF_B}
HORIZON=${HORIZON:-$DEF_T}
ETA=${ETA:-0.5}
REPEATS=${REPEATS:-1}
CAPS=${CAPS:-planner=256,executor=512,final=256,summarizer=1024}
TEST=data/router_data_test_paper.csv
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
MODEL=$G/checkpoints_p1clean_$S/p1clean_${S}_best.pt
CAL=$G/budget_p1/${S}_calib
RUN="$PY experiments/online_budget_phase1/run_guarantee_p1.py"
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $G/budget_p1 $LOGS
[ -f $CAL/calibration.json ] && [ -f $CAL/probe_steps.csv ] || { echo "missing calibration $CAL"; exit 1; }
echo "=== $S: guaranteed budget, methods $METHODS, budgets $BUDGETS, T = $HORIZON, eta $ETA, caps $CAPS"

for M in $METHODS; do
  if [ "$M" = nobudget ]; then
    OUT=${S}_guar_nobudget${OUTSUF:-}
    $RUN --method greedy --budget none --model $MODEL --llm_file $PAPER9 --calib $CAL/calibration.json \
      --depth $D --width $W --horizon $HORIZON --caps $CAPS --repeats $REPEATS --questions $TEST \
      --batch_size 128 $ENVF --out_dir $G/budget_p1/$OUT 2>&1 | tee $LOGS/${OUT}.log \
      || { echo "FAILED ($S, nobudget)"; exit 1; }
    continue
  fi
  OUT=${S}_guar_${M}${OUTSUF:-}
  for B in $BUDGETS; do
    echo "=== $(date '+%F %T')  $S: $M, budget $B"
    $RUN --method $M --budget $B --model $MODEL --llm_file $PAPER9 --calib $CAL/calibration.json \
      --depth $D --width $W --horizon $HORIZON --eta $ETA --caps $CAPS --repeats $REPEATS --questions $TEST \
      --batch_size 128 $ENVF --out_dir $G/budget_p1/$OUT/b$B 2>&1 | tee $LOGS/${OUT}_b$B.log \
      || { echo "FAILED ($S, $M, budget $B)"; exit 1; }
  done
done
echo "=== $(date '+%F %T')  done ($S, $STEP). Results: $G/budget_p1/${S}_guar_<method>${OUTSUF:-}/b<B>/summary.csv"
