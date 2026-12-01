#!/usr/bin/env bash
# Router-KNN*, both steps in one go (experiments/router_knn/). Needs the paper9 LLM servers.
#
#   bash experiments/router_knn/run_knn_all.sh            # D2W2
#   bash experiments/router_knn/run_knn_all.sh d1w3
#
# Step 1  collect the routing data (every LLM x training questions). If any call failed, step 1 is
#         run again (it only redoes the missing pairs), up to MAX_PASSES times. If calls are still
#         missing after that, the script STOPS and does not run step 2 (no router on incomplete data).
# Step 2  Router-KNN* on the Phase-1 workflow (test set, no budget).
# Env: WORKERS (128), PER_TASK (200; 0 = all 4892), MAX_PASSES (3), K (5), MODE (label),
#      TIE (cheapest), EMB (csv), BATCH (128), REPEATS (1), OUTSUF
set -o pipefail
cd "$(dirname "$0")/../.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
OUT=$G/router_knn
LOGS=$G/logs
S=${1:-d2w2}
case $S in
  d1w3) D=1; W=3 ;;
  d2w2) D=2; W=2 ;;
  *) echo "usage: $0 [d2w2|d1w3]"; exit 1 ;;
esac
WORKERS=${WORKERS:-128}
PER_TASK=${PER_TASK:-200}
MAX_PASSES=${MAX_PASSES:-3}
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $OUT $LOGS

# ---------------------------------------------------------------- step 1
ok=0
for pass in $(seq 1 $MAX_PASSES); do
  LOG=$LOGS/router_knn_collect_pass$pass.log
  echo "=== $(date '+%F %T')  step 1, pass $pass/$MAX_PASSES: routing data ($WORKERS parallel, $PER_TASK per task)"
  $PY experiments/router_knn/collect_labels.py --llm_file $PAPER9 --workers $WORKERS --per_task $PER_TASK \
    $ENVF --out_dir $OUT 2>&1 | tee $LOG || { echo "STEP 1 CRASHED (pass $pass), see $LOG"; exit 1; }
  nfail=$(grep -c "FAILED" $LOG)
  echo "=== pass $pass: $nfail failed calls"
  if [ "$nfail" -eq 0 ]; then ok=1; break; fi
done
if [ $ok -ne 1 ]; then
  echo "=== calls still failing after $MAX_PASSES passes: NOT running step 2."
  echo "    Check the servers, then run this script again (finished calls are kept)."
  exit 1
fi

# ---------------------------------------------------------------- step 2
echo "=== $(date '+%F %T')  step 2: Router-KNN* on $S (test set, no budget)"
$PY experiments/router_knn/run_knn_p1.py --labels $OUT/labels.csv --llm_file $PAPER9 \
  --model $G/checkpoints_p1clean_$S/p1clean_${S}_best.pt --depth $D --width $W \
  --k ${K:-5} --mode ${MODE:-label} --tie ${TIE:-cheapest} --embedding ${EMB:-csv} \
  --batch_size ${BATCH:-128} --repeats ${REPEATS:-1} $ENVF --out_dir $OUT/$S${OUTSUF:-} \
  2>&1 | tee $LOGS/router_knn_$S${OUTSUF:-}.log || { echo "STEP 2 FAILED ($S)"; exit 1; }
echo "=== $(date '+%F %T')  done. Results: $OUT/$S${OUTSUF:-}/summary.csv"
