# Router collapse experiments (Phase 2, dynamic router)

The v2 run (released code, batch 3, 334 iterations) routes **every** test query to a
single `executor:qwen2.5-7b-instruct` call (54.3% vs the paper's 63.6%).
These scripts test whether that collapse is a training problem and whether it can be fixed.
They do not modify the original code.

| File | What it does |
|---|---|
| `single_model_oracle.py` | Each of the 5 LLMs answers every test query in one call (same prompt as the router's 1-call route). Prints per-model accuracy, best-model-per-task and the **oracle** (best model per query). ~15 min, no training. |
| `train_fix.py` | Runs `dynamic_router/train.py` with extra flags: `--entropy_coef`, `--lr`, `--k_epochs`, `--gamma`, `--seed`, `--log_policy`. Without them it behaves like the original. |

## Step 1: is there anything to fix?

```bash
cd ~/research/graphplanner/GraphPlanner && conda activate graphplanner
python experiments/collapse_fix/single_model_oracle.py --out_dir ~/storage/graphplanner/oracle
```
- oracle ≈ Qwen (~54%): collapsing onto Qwen is near-optimal for 1-call routing.
- oracle ≫ Qwen: routing has room, and the collapse is a training problem. Go to step 2.

## Step 2: anti-collapse training runs (each in its own tmux, separate folders)

Common setup:
```bash
cd ~/research/graphplanner/GraphPlanner && conda activate graphplanner
export WANDB_MODE=offline WANDB_DIR=~/storage/graphplanner CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export HF_HOME=~/storage/graphplanner/hf_cache
COMMON="--query_file data/router_data_train.csv \
  --test_query_file $HOME/storage/graphplanner/router_data_test_small.csv \
  --llm_file config/llm_descriptions_with_embeddings.json \
  --agent_file config/agent_roles_with_embeddings.json \
  --max_planner_calls 2 --gnn_backbone dblayer \
  --batch_size 3 --max_episodes 334 --test_every_n_episodes 100000 \
  --wandb_project graphplanner_dynamic"
```

| Run | Extra flags | Tests |
|---|---|---|
| `fix_paperhp` | `--lr 3e-4 --k_epochs 4 --gamma 0.99 --seed 0` | paper's stated hyperparameters only |
| `fix_ent01` | `--lr 3e-4 --k_epochs 4 --gamma 0.99 --entropy_coef 0.01 --seed 0` | + exploration bonus |
| `fix_ent05` | `--lr 3e-4 --k_epochs 4 --gamma 0.99 --entropy_coef 0.05 --seed 0` | stronger bonus |
| `fix_ent01_plan` | same as `fix_ent01` + `--force_planner_episodes 50` | + forced planning early on |

```bash
RUN=fix_ent01
python experiments/collapse_fix/train_fix.py $COMMON \
  --lr 3e-4 --k_epochs 4 --gamma 0.99 --entropy_coef 0.01 --seed 0 \
  --save_dir ~/storage/graphplanner/checkpoints_$RUN --experiment_name $RUN \
  2>&1 | tee ~/storage/graphplanner/logs/$RUN.log
```

## Step 3: evaluate with policy logging

```bash
RUN=fix_ent01
python experiments/collapse_fix/train_fix.py $COMMON \
  --test_query_file data/router_data_test.csv --test_batch_size 128 \
  --load_best_model_path ~/storage/graphplanner/checkpoints_$RUN/${RUN}_best_model.pth \
  --test_before_train 1 --max_episodes 0 --log_policy 1 \
  --save_dir ~/storage/graphplanner/eval_$RUN --experiment_name eval_$RUN \
  2>&1 | tee ~/storage/graphplanner/logs/eval_$RUN.log
```
(The later `--test_query_file` overrides the one in `$COMMON`.)
`--log_policy 1` adds `policy_top3` (top-3 actions and probabilities at every step) to the
test CSV and prints, per task, how sure the router is and what its second choice was.
That shows whether the router learned query-specific preferences that greedy argmax hides.
You can also add `--log_policy 1` to the v2 checkpoint to diagnose the existing collapse.

Success = the evaluated router uses more than one model or route **and** beats 54.3%.
Then repeat the best setting with `--seed 1` and `--seed 2`.
