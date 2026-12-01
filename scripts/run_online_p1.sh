#!/usr/bin/env bash
# Online budget control (online-v1, reserve hard check) for a Phase-1 policy, set up like Phase 2
# (scripts/run_budget_v16.sh, step "online"): eta 0.5 (constant), T = 15, same budgets as the Phase-1
# hard cut, full clean test set (538), same environment fixes as training. The first call is always a
# plan; a forced final answer with no sub-answer gets the plan (experiments/online_budget_phase1/).
#
#   tmux new -d -s onp1 "bash scripts/run_online_p1.sh; exec bash"      # Depth 1, Width 3 (setting 1)
#   bash scripts/run_online_p1.sh d2w2                                   # Depth 2, Width 2
#   MODE=cut bash scripts/run_online_p1.sh      # online routing WITHOUT the per-call hard check; at B - reserve
#   MODE=cut PACE=1 HORIZON=11 OUTSUF=_pace bash scripts/run_online_p1.sh d2w2   # + pacing check (T = 11 calls)
#                                              # the last step is a summarizer, like the hard cut -> <S>_onlinecut/
# 1. calibration: pass 1 (policy, training questions) is reused from the hard cut if it exists;
#    pass 2 (probe: every model in every step, 4 questions per task) gives mu, C_ref and the bounds O_m
# 2. online at each budget. ETAS / HORIZON / BUDGETS can be set inside the tmux command.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=~/miniforge3/envs/graphplanner/bin/python
G=~/storage/graphplanner
LOGS=$G/logs
S=${1:-d1w3}
case $S in
  d1w3) D=1; W=3; DEF_B="971 553" ;;       # D1W3 no-budget test cost: median 971, p25 553
  d2w2) D=2; W=2; DEF_B="4815 2819" ;;     # D2W2: median 4815, p25 2819
  *) echo "usage: $0 [d1w3|d2w2]"; exit 1 ;;
esac
BUDGETS=${BUDGETS:-$DEF_B}
ETAS=${ETAS:-0.5}
HORIZON=${HORIZON:-15}
MODE=${MODE:-reserve}                    # reserve (worst-case check per call) | cut (summarizer at B - reserve)
OUTN=$([ "$MODE" = cut ] && echo onlinecut || echo online)${OUTSUF:-}   # OUTSUF: output suffix, e.g. _pace
PACE=${PACE:-0}                          # 1 = pacing check (cut mode): remove models with expected cost > b_t / (T - t)
TRAIN=data/router_data_train_paper.csv
TEST=data/router_data_test_paper.csv
ENVF="--full_task_context 1 --max_tokens 1024 --summarizer_role 1"
MODEL=$G/checkpoints_p1clean_$S/p1clean_${S}_best.pt
CAL=$G/budget_p1/${S}_calib
source scripts/paper9_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 HF_HOME=$G/hf_cache
mkdir -p $G/budget_p1 $LOGS

if [ ! -f $CAL/calibration.json ]; then
  echo "=== $(date '+%F %T')  $S: calibration (pass 1 reused if present, then the probe pass)"
  $PY experiments/online_budget_phase1/calibrate_p1.py --model $MODEL --llm_file $PAPER9 \
    --depth $D --width $W --train_file $TRAIN $ENVF --out_dir $CAL \
    2>&1 | tee $LOGS/online_p1_${S}_calib.log || { echo "CALIBRATION FAILED ($S)"; exit 1; }
fi

for B in $BUDGETS; do
  echo "=== $(date '+%F %T')  $S: online ($MODE), budget $B, T = $HORIZON, eta $ETAS"
  $PY experiments/online_budget_phase1/run_online_p1.py --model $MODEL --llm_file $PAPER9 \
    --depth $D --width $W --calib $CAL/calibration.json --budget $B --horizon $HORIZON \
    --eta $ETAS --eta_schedule const --questions $TEST --batch_size 128 $ENVF --budget_mode $MODE --pace_check $PACE \
    --out_dir $G/budget_p1/${S}_$OUTN/b$B 2>&1 | tee $LOGS/${OUTN}_p1_${S}_b$B.log \
    || { echo "ONLINE FAILED ($S, budget $B)"; exit 1; }
done
echo "=== $(date '+%F %T')  done ($S, $MODE). Results: $G/budget_p1/${S}_$OUTN/b<B>/summary.csv"
