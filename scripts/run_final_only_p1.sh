#!/usr/bin/env bash
# Phase-1 hard cut and online (no pacing) whose cut ends with the FINAL ANSWER only (executor), no
# forced summary (experiments/budget_degradation_phase1/final_only_env_p1.py). Same setup as
# scripts/run_summary_final_p1.sh otherwise; existing code and results untouched (folders *_final).
#
#   tmux new -d -s fop1 "bash scripts/run_final_only_p1.sh d1w3; exec bash"   # hard cut, then online
#   bash scripts/run_final_only_p1.sh d1w3 hardcut | online
# Env: BUDGETS (default: 1000 1400 1800 for d1w3), ETAS (0.5), HORIZON (6 = D1W3's calls; D2W2: 11),
#      RESERVE (override R), OUTSUF (output-folder suffix)
# Reserve R = median final-answer cost per call (calibration, policy pass).
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
S=${1:-d1w3}
STEP=${2:-all}
case $S in
  d1w3) D=1; W=3; DEF_B="1000 1400 1800"; DEF_T=6 ;;
  d2w2) D=2; W=2; DEF_B="2819 4815 6545"; DEF_T=11 ;;
  *) echo "usage: $0 [d1w3|d2w2] [all|hardcut|online]"; exit 1 ;;
esac
BUDGETS=${BUDGETS:-$DEF_B}
ETAS=${ETAS:-0.5}
HORIZON=${HORIZON:-$DEF_T}
TEST=data/router_data_test_paper.csv
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
MODEL=$G/checkpoints_p1clean_$S/p1clean_${S}_best.pt
CAL=$G/budget_p1/${S}_calib
RUN="$PY experiments/budget_degradation_phase1/run_final_only_p1.py"
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $G/budget_p1 $LOGS
[ -f $CAL/policy_steps.csv ] || { echo "missing calibration $CAL"; exit 1; }
R=${RESERVE:-$($PY -c "
import pandas as pd
s = pd.read_csv('$CAL/policy_steps.csv'); s = s[s.source == 'policy'] if 'source' in s else s
print(round(s[s.phase == 'final'].cost.median()))")}
echo "=== $S: reserve R = $R (median final-answer cost), budgets $BUDGETS"

if [ "$STEP" = hardcut ] || [ "$STEP" = all ]; then
  echo "=== $(date '+%F %T')  $S: hard cut, final answer only"
  $RUN hardcut --model $MODEL --llm_file $PAPER9 --depth $D --width $W --budgets $BUDGETS \
    --reserve $R $ENVF --questions $TEST --batch_size 128 --out_dir $G/budget_p1/${S}_hardcut_final${OUTSUF:-} \
    2>&1 | tee $LOGS/budget_p1_${S}_hardcut_final${OUTSUF:-}.log || { echo "HARD CUT FAILED ($S)"; exit 1; }
fi
if [ "$STEP" = online ] || [ "$STEP" = all ]; then
  for B in $BUDGETS; do
    echo "=== $(date '+%F %T')  $S: online (no pacing), final answer only, budget $B, T = $HORIZON, eta $ETAS"
    $RUN online --model $MODEL --llm_file $PAPER9 --depth $D --width $W --calib $CAL/calibration.json \
      --budget $B --horizon $HORIZON --eta $ETAS --eta_schedule const --reserve $R \
      --questions $TEST --batch_size 128 $ENVF --out_dir $G/budget_p1/${S}_onlinecut_final${OUTSUF:-}/b$B \
      2>&1 | tee $LOGS/onlinecut_final${OUTSUF:-}_p1_${S}_b$B.log || { echo "ONLINE FAILED ($S, budget $B)"; exit 1; }
  done
fi
echo "=== $(date '+%F %T')  done ($S, $STEP). Results: $G/budget_p1/${S}_{hardcut,onlinecut}_final${OUTSUF:-}/"
