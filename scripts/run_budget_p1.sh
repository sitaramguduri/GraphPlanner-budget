#!/usr/bin/env bash
# Budget degradation (hard cut) for the Phase-1 policies trained by scripts/run_p1.sh, set up like
# Phase 2 (scripts/run_budget_v16.sh, step "summ"):
#   * frozen policy, never sees the budget; full test set (clean split, 538 questions), batch 128
#   * same environment fixes as training: --full_task_context 1 --max_tokens 1024 --summarizer_role 1
#   * cut at spent >= B - R; the LAST STEP IS A SUMMARIZER over everything produced so far (no direct
#     final answer); the frozen policy picks its LLM; the summary is scored (--cut_mode summarize)
#   * R = median cost of one summarizer call of that policy on training questions (calibration pass 1,
#     20 questions per task of the clean training split), like Phase 2's 170
#   * no "none" run: the no-budget reference is the Phase-1 test itself (p1clean_<setting>_test.csv)
#
#   tmux new -d -s budp1 "bash scripts/run_budget_p1.sh; exec bash"     # both settings
#   bash scripts/run_budget_p1.sh d1w3 | d2w2                             # one setting
# Budgets = median and p25 of each setting's no-budget test cost (override: B_D1W3=..., B_D2W2=...).
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
STEP=${1:-all}
B_D1W3=${B_D1W3:-"971 553"}       # D1W3 no-budget cost: median 971, p25 553
B_D2W2=${B_D2W2:-"4815 2819"}     # D2W2 no-budget cost: median 4815, p25 2819
TRAIN=data/router_data_train_paper.csv
TEST=data/router_data_test_paper.csv
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $G/budget_p1 $LOGS

run() {   # run <depth> <width> <setting> <budgets>
  local D=$1 W=$2 S=$3 B=$4
  local MODEL=$G/checkpoints_p1clean_$S/p1clean_${S}_best.pt
  local CAL=$G/budget_p1/${S}_calib
  if [ ! -f $CAL/calibration_policy.json ]; then
    echo "=== $(date '+%F %T')  $S: calibration pass 1 (training questions, no budget)"
    $PY experiments/online_budget_phase1/calibrate_p1.py --model $MODEL --llm_file $PAPER9 \
      --depth $D --width $W --train_file $TRAIN --policy_only 1 $ENVF --out_dir $CAL \
      2>&1 | tee $LOGS/budget_p1_${S}_calib.log || { echo "CALIBRATION FAILED ($S)"; exit 1; }
  fi
  local R=$($PY -c "import json; print(round(json.load(open('$CAL/calibration_policy.json'))['summ_reserve_median']))")
  echo "=== $(date '+%F %T')  $S: hard cut, last step = summarizer (reserve $R), budgets $B"
  $PY experiments/budget_degradation_phase1/run_budget_sweep_p1.py --model $MODEL --llm_file $PAPER9 \
    --depth $D --width $W --budgets $B --cut_mode summarize --reserve $R $ENVF \
    --questions $TEST --batch_size 128 --out_dir $G/budget_p1/${S}_hardcut_summarize \
    2>&1 | tee $LOGS/budget_p1_${S}_hardcut.log || { echo "HARD CUT FAILED ($S)"; exit 1; }
}

[ "$STEP" = d1w3 ] || [ "$STEP" = all ] && run 1 3 d1w3 "$B_D1W3"
[ "$STEP" = d2w2 ] || [ "$STEP" = all ] && run 2 2 d2w2 "$B_D2W2"
echo "=== $(date '+%F %T')  done ($STEP). Results: $G/budget_p1/<setting>_hardcut_summarize/summary.csv"
