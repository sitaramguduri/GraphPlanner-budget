#!/usr/bin/env bash
# v16 = v15 (PPO fixes) + fix B (planner/sub-answerers see the full task) + fix D (1024-token answers)
# + option 2 (planning required at the first step, in training and test) -> every question is planned.
# fixed scorer / TriviaQA labels / GSM8K prompt / ChatQA template. Preflight -> train -> full test.
#
#   tmux new -d -s v16 "bash scripts/run_v16.sh; exec bash"
#   bash scripts/run_v16.sh smoke     # 2 iterations with the real models, no preflight / test (~5 min)
# Clean paper split (scripts/make_paper_split.py; no test question in training), set inside the tmux command:
#   NAME=v16clean TRAIN=data/router_data_train_paper.csv TEST=data/router_data_test_paper.csv bash scripts/run_v16.sh
# Watch while it trains (one line per iteration: entropy + what the router chooses):
#   grep -E "mix [0-9]+:|update [0-9]+:" ~/storage/graphplanner/logs/v16_plan_train.log | tail -n 12
#
# Paper settings used: PPO gamma 0.99, eps_clip 0.2 (code default), k_epochs 4, lr 3e-4 (value 2x),
# grad clip 0.5, hidden 32 / state 768 / candidate 1536 (code defaults), 1000 episodes
# (63 iterations x batch 16 = 1008; faster than 125 x 8, same episode budget), early stop when policy entropy < threshold (paper gives no value: 0.1),
# best model by running reward, greedy test, alpha 0 (accuracy-only reward, Table 3).
# Not in the paper, chosen by us: batch 16 (paper: "multi-threaded rollout", no size), P_max 2,
# seed 0. No forced-planning warm-up (not in the paper).
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
NAME=${NAME:-v16_plan}
TRAIN=${TRAIN:-data/router_data_train.csv}                     # released split (leaks GPQA/HumanEval/MBPP)
TEST=${TEST:-data/router_data_test.csv}
INTRAIN_TEST=${INTRAIN_TEST:-$( [ "$TEST" = data/router_data_test.csv ] && echo ~/storage/graphplanner/router_data_test_small.csv || echo $TEST )}
CK=~/storage/graphplanner/checkpoints_$NAME
EV=~/storage/graphplanner/eval_$NAME
LOGS=~/storage/graphplanner/logs
V16="--max_tokens ${MAXTOK:-1024} --full_task_context 1 --require_plan_first 1"   # also passed to the test
# MAXTOK (answer limit, default 1024) and LLMF (model config, default $PAPER9) can be set in the tmux command,
# e.g. MAXTOK=512 LLMF=config/llm_descriptions_paper9_price.json (Gemma-2 price 0.20 as in the paper, Table 10)
SMOKE=""
if [ "${1:-}" = "smoke" ]; then      # quick end-to-end check of the fixed training code
  NAME=v16_smoke; CK=~/storage/graphplanner/checkpoints_$NAME; SMOKE="--max_episodes 2"
fi

source scripts/paper9_env.sh
export WANDB_MODE=offline WANDB_DIR=~/storage/graphplanner
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7      # router on GPU 7 (GPU 0 is full)
COMMON="--llm_file ${LLMF:-$PAPER9} --agent_file config/agent_roles_with_embeddings.json --max_planner_calls 2
  --gnn_backbone dblayer --wandb_project graphplanner_dynamic --query_file $TRAIN"

if [ -z "$SMOKE" ] && [ -z "$SKIP_PREFLIGHT" ]; then      # SKIP_PREFLIGHT=1 if nothing changed since it last passed
echo "=== $(date '+%F %T')  preflight"
bash scripts/preflight.sh || { echo "PREFLIGHT FAILED: not training. See the FAIL lines above."; exit 1; }
fi

echo "=== $(date '+%F %T')  training  (log: $LOGS/${NAME}_train.log)"
$PY experiments/collapse_fix/train_fix.py $COMMON \
  --test_query_file $INTRAIN_TEST \
  --batch_size 16 --max_episodes 63 --test_every_n_episodes 100000 \
  --lr 3e-4 --k_epochs 4 --gamma 0.99 --grad_clip 0.5 --entropy_stop 0.1 --seed 0 --snapshot_memory 1 --on_policy 1 $V16 $SMOKE \
  --save_dir $CK --experiment_name $NAME \
  2>&1 | tee $LOGS/${NAME}_train.log || { echo "TRAINING FAILED"; exit 1; }
if [ -n "$SMOKE" ]; then
  grep -E "PPO fixes|on-policy update|update [0-9]+:|mix [0-9]+:" $LOGS/${NAME}_train.log
  echo "SMOKE RUN OK: training code with both fixes works end to end"; exit 0
fi

echo "=== $(date '+%F %T')  test on the full test set ($TEST)  (log: $LOGS/eval_${NAME}.log)"
$PY experiments/collapse_fix/train_fix.py $COMMON --test_query_file $TEST \
  --max_episodes 0 --test_before_train 1 --test_batch_size 128 --log_responses 1 --log_policy 1 $V16 \
  --load_best_model_path $CK/${NAME}_best_model.pth \
  --save_dir $EV --experiment_name eval_$NAME \
  2>&1 | tee $LOGS/eval_${NAME}.log || { echo "TEST FAILED"; exit 1; }

echo "=== $(date '+%F %T')  done. Results: $EV/eval_${NAME}_test_initial.csv"
