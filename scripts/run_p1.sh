#!/usr/bin/env bash
# Phase 1 (fixed workflow, paper Table 2) with all fixes, on the CLEAN paper split (scripts/make_paper_split.py):
# train data/router_data_train_paper.csv (4892), test data/router_data_test_paper.csv (538, paper Table 8),
# no question in both. 9-model paper pool. (The released split leaks GPQA/HumanEval/MBPP test questions
# into training; set TRAIN/TEST inside the tmux command to use other files.)
#
#   tmux new -d -s p1 "bash scripts/run_p1.sh; exec bash"     # D1W3 then D2W2 (train + full test each)
#   bash scripts/run_p1.sh smoke                               # 2 iterations of D1W3, no test (~5 min)
#   bash scripts/run_p1.sh d1w3 | d2w2                         # one setting only
#
# Fixes (experiments/phase1/train_phase1.py + p1_env_changes.py; router_planner/ is not edited):
#   released-code bugs fixed earlier: policy scored only LLM 0; PPO scored each choice with the wrong role
#   --snapshot_memory 1   PPO: no outcome leak through the shared local memory table      (= Phase 2 v15)
#   --on_policy 1         PPO: update on the newest iteration only, then clear the buffer  (= Phase 2 v15)
#   --full_task_context 1 prompts as in the paper templates / Phase-2 code (full task, parent query)  (= fix B)
#   --max_tokens 1024     answer limit 512 -> 1024                                          (= fix D)
#   --summarizer_role 1   summarizer steps use the policy's summarizer block (role 2)       (Phase 1 only)
#   --cache_embeddings 1  exact speed-up (default)
# Paper settings: gamma 0.99, eps 0.2, k 4, lr 3e-4 (value 2x), grad clip 0.5, hidden 32, ~1000 episodes
# (63 x batch 16), best model by running reward, greedy test. Same choices as v16: batch 16, seed 0,
# entropy coef 0, accuracy-only reward.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
STEP=${1:-all}
TRAIN=${TRAIN:-data/router_data_train_paper.csv}
TEST=${TEST:-data/router_data_test_paper.csv}
source scripts/paper9_env.sh
export WANDB_MODE=offline WANDB_DIR=$G
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7      # router on GPU 7 (GPU 0 is full)
FIXES="--snapshot_memory 1 --on_policy 1 --full_task_context 1 --max_tokens 1024 --summarizer_role 1"
HP="--lr 3e-4 --k_epochs 4 --gamma 0.99 --grad_clip 0.5 --seed 0"

run() {   # run <depth> <width> <name> <extra args...>
  local D=$1 W=$2 NAME=$3; shift 3
  echo "=== $(date '+%F %T')  Phase 1 D${D}W${W}: $NAME  (log: $LOGS/${NAME}.log)"
  $PY experiments/phase1/train_phase1.py --llm_file $PAPER9 --depth $D --width $W \
    --query_file $TRAIN --test_query_file $TEST \
    --batch_size 16 --max_episodes 63 --test_every_n_episodes 100000 --test_before_train 0 \
    $HP $FIXES --final_test_file $TEST --final_test_batch_size 128 \
    --save_dir $G/checkpoints_$NAME --experiment_name $NAME "$@" \
    2>&1 | tee $LOGS/${NAME}.log || { echo "PHASE 1 $NAME FAILED"; exit 1; }
}

if [ "$STEP" = smoke ]; then
  run 1 3 p1clean_smoke --max_episodes 2 --final_test 0
  grep -E "environment changes|on-policy update|best checkpoint|training done" $LOGS/p1clean_smoke.log
  echo "SMOKE RUN OK"; exit 0
fi
if [ -z "$SKIP_PREFLIGHT" ]; then          # SKIP_PREFLIGHT=1 inside the tmux command to skip
  echo "=== $(date '+%F %T')  preflight"
  bash scripts/preflight.sh || { echo "PREFLIGHT FAILED: not training. See the FAIL lines above."; exit 1; }
fi
[ "$STEP" = d1w3 ] || [ "$STEP" = all ] && run 1 3 p1clean_d1w3
[ "$STEP" = d2w2 ] || [ "$STEP" = all ] && run 2 2 p1clean_d2w2
echo "=== $(date '+%F %T')  done ($STEP). Test results: $G/checkpoints_p1clean_*/p1clean_*_test.csv"
