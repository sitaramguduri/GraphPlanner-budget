# Budget degradation baseline (hard cut), Phase 1

The baseline the Phase-1 online method (`experiments/online_budget_phase1/`) is compared with.
It applies the Phase-2 rule (`experiments/budget_degradation/budget_env.py`, cost budget) to the
fixed Depth × Width workflow.

- The frozen Phase-1 policy runs unchanged and never sees the budget (argmax choices, as in the
  online runs' `unlimited` reference).
- After each call, if the question has spent ≥ B − 50, the rest of the workflow is dropped and one
  more call writes the final answer. Its context is the sub-answers completed so far, built the
  same way as the online method's forced finish (`OnlineEnvP1.force_finish`).
- That final call has no cost limit, so a question can end over budget (`pct_over_budget`).
- If B ≤ 50, the question gets one direct answer (`pct_cut_at_start`).

| File | What it does |
|---|---|
| `hardcut_env_p1.py` | `HardCutEnvP1(OnlineEnvP1)`: the cut rule |
| `run_budget_sweep_p1.py` | Runs the budgets × repeats and writes per-question CSVs, `summary.csv`, and with `--compare`, `compare_online.csv` |

The CSV columns are the same as the online runs', so the two can be compared directly.

```bash
source scripts/paper8_env.sh
python experiments/budget_degradation_phase1/run_budget_sweep_p1.py \
  --model ~/storage/graphplanner/checkpoints_p1_d2w2_paper8_ent01_bs8/p1_d2w2_paper8_ent01_bs8_best.pt \
  --budgets 500 300 --repeats 3 \
  --out_dir ~/storage/graphplanner/budget_p1/d2w2_paper8 \
  --compare ~/storage/graphplanner/online_p1/d2w2_paper8/unlimited \
            ~/storage/graphplanner/online_p1/d2w2_paper8/b500 \
            ~/storage/graphplanner/online_p1/d2w2_paper8/b300
```
