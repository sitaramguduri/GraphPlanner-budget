#!/usr/bin/env bash
# Router-KNN* under per-question budgets, with the hard cut's rules (experiments/router_knn/
# knn_budget_env_p1.py): same budgets, same reserve R (from the hard cut's calibration), same endings.
# Needs the paper9 servers and step 1's labels (router_knn/labels.csv).
#
#   bash experiments/router_knn/run_knn_budget.sh d2w2 summary
#   bash experiments/router_knn/run_knn_budget.sh d2w2 final
# Budgets (override with BUDGETS="..."):
#   d1w3: 354 553 971 1796 2662 (both endings)
#   d2w2: summary 1803 2819 4815 6545 7715; final 1803 2819 4815 6545
# R: summary = calibrated median summarizer cost (288 / 451), final = median final-answer cost (306 / 791)
# Env: BUDGETS, K (5), MODE (label), TIE (cheapest), EMB (csv), BATCH (128), REPEATS (1), OUTSUF
set -o pipefail
cd "$(dirname "$0")/../.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
S=${1:-d2w2}
E=${2:-summary}
case $S in
  d1w3) D=1; W=3; BS="354 553 971 1796 2662"; BF="354 553 971 1796 2662" ;;
  d2w2) D=2; W=2; BS="1803 2819 4815 6545 7715"; BF="1803 2819 4815 6545" ;;
  *) echo "usage: $0 d1w3|d2w2 summary|final"; exit 1 ;;
esac
CAL=$G/budget_p1/${S}_calib
LABELS=$G/router_knn/labels.csv
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
[ -f $LABELS ] || { echo "missing $LABELS (run step 1 first)"; exit 1; }
[ -f $CAL/calibration_policy.json ] || { echo "missing calibration $CAL"; exit 1; }
case $E in
  summary)
    B=${BUDGETS:-$BS}; NAME=hardcut_summarize
    R=$($PY -c "import json; print(round(json.load(open('$CAL/calibration_policy.json'))['summ_reserve_median']))")
    EXTRA="" ;;
  final)
    B=${BUDGETS:-$BF}; NAME=hardcut_finalfit
    R=$($PY -c "
import pandas as pd
s = pd.read_csv('$CAL/policy_steps.csv'); s = s[s.source == 'policy'] if 'source' in s else s
print(round(s[s.phase == 'final'].cost.median()))")
    EXTRA="--calib_dir $CAL" ;;
  *) echo "usage: $0 d1w3|d2w2 summary|final"; exit 1 ;;
esac
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
OUT=$G/router_knn/${S}_${NAME}${OUTSUF:-}
mkdir -p $OUT $LOGS
echo "=== $(date '+%F %T')  Router-KNN* + hard cut: $S, $E ending, reserve $R, budgets $B"
$PY experiments/router_knn/run_knn_budget_p1.py --ending $E --budgets $B --reserve $R $EXTRA \
  --labels $LABELS --llm_file $PAPER9 --model $G/checkpoints_p1clean_$S/p1clean_${S}_best.pt \
  --depth $D --width $W --k ${K:-5} --mode ${MODE:-label} --tie ${TIE:-cheapest} --embedding ${EMB:-csv} \
  --batch_size ${BATCH:-128} --repeats ${REPEATS:-1} $ENVF --out_dir $OUT \
  2>&1 | tee $LOGS/router_knn_${S}_${NAME}${OUTSUF:-}.log || { echo "FAILED ($S, $E)"; exit 1; }
echo "=== $(date '+%F %T')  done. Results: $OUT/summary.csv"
