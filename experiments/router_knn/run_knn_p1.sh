#!/usr/bin/env bash
# Router-KNN* baseline for Phase 1 (experiments/router_knn/). Needs the paper9 LLM servers.
#
#   bash experiments/router_knn/run_knn_p1.sh collect      # step 1: every LLM x every training question
#   bash experiments/router_knn/run_knn_p1.sh d1w3         # step 2: Router-KNN* on D1W3 (test set)
#   bash experiments/router_knn/run_knn_p1.sh d2w2         #         ... on D2W2
# Env: PER_TASK (collect: questions per task, 0 = all 4892), K (5), MODE (label | correctness),
#      TIE (cheapest | accuracy), EMB (csv | mpnet), REPEATS (1), OUTSUF
set -o pipefail
cd "$(dirname "$0")/../.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
OUT=$G/router_knn
LOGS=$G/logs
STEP=${1:-collect}
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $OUT $LOGS

case $STEP in
  collect)
    $PY experiments/router_knn/collect_labels.py --llm_file $PAPER9 --per_task ${PER_TASK:-0} $ENVF \
      --out_dir $OUT 2>&1 | tee $LOGS/router_knn_collect.log ;;
  d1w3|d2w2)
    [ $STEP = d1w3 ] && { D=1; W=3; } || { D=2; W=2; }
    [ -f $OUT/labels.csv ] || { echo "missing $OUT/labels.csv: run the collect step first"; exit 1; }
    $PY experiments/router_knn/run_knn_p1.py --labels $OUT/labels.csv --llm_file $PAPER9 \
      --model $G/checkpoints_p1clean_$STEP/p1clean_${STEP}_best.pt --depth $D --width $W \
      --k ${K:-5} --mode ${MODE:-label} --tie ${TIE:-cheapest} --embedding ${EMB:-csv} \
      --repeats ${REPEATS:-1} $ENVF --out_dir $OUT/$STEP${OUTSUF:-} 2>&1 | tee $LOGS/router_knn_$STEP${OUTSUF:-}.log ;;
  *) echo "usage: $0 [collect|d1w3|d2w2]"; exit 1 ;;
esac
