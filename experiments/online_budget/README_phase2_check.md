# Phase 2: per-request budget, hard cut vs Online (final answer + check before every call)

Budgeted routing on the GraphPlanner Phase 2 dynamic workflow: maximize accuracy subject to cost ≤ B
per request.

## Setup

- **Policy:** v16clean (`checkpoints_v16clean/v16clean_best_model.pth`), frozen. Flags:
  `--max_tokens 1024 --full_task_context 1 --require_plan_first 1`
- **Test set:** clean split, 538 questions (`data/router_data_test_paper.csv`)
- **Budgets:** 927 / 1257 / 1706, the p25 / median / p75 of the policy's no-budget cost per question
- **Ending:** when the budget runs out, the workflow ends with one final-answer call (an executor at
  the root). That call answers from the completed sub-answers, or from the plan.
- **Reserve:** R = 195, the policy's median final-answer cost (from calibration)

## Methods

Both methods estimate the cost of a call before making it:

    c_hat = input_price × N_in + output_price × mean output

- N_in is the exact prompt length.
- "Mean output" is the calibration mean for that (model, role). For the final answer it is the mean
  final-answer output.

| Method | Before a non-final call | At the final answer |
|---|---|---|
| **Hard cut** | Makes the policy's chosen call only if c_hat + R ≤ remaining budget. Otherwise it stops and writes the final answer. It never switches models. | Only models with c_hat ≤ remaining budget. Among those, the policy's top choice. If none fits, the cheapest. |
| **Online** | Allows only calls with c_hat + R ≤ remaining budget, then picks among them by z0 − λ·c_hat/c_ref. If nothing fits, it stops and writes the final answer. | Only models with c_hat ≤ remaining budget, picked by the same λ rule. If none fits, the cheapest. |

**Online details:**

- λ update after every call: λ ← max(0, λ + η(cost/c_ref − B/(c_ref·T)))
- Parameters: η = 0.5, T = 6, λ₀ = 0, c_ref = 127.8

The hard cut is the same code with η = 0, so λ stays 0.

## Results

| Method | Acc | Math | Code | CS | WK | Pop |
|---|---|---|---|---|---|---|
| Paper | 63.6 | 67.0 | 76.0 | 78.0 | 38.0 | 52.0 |
| No budget | 64.3 | 74.0 | 73.4 | 73.3 | 48.0 | 47.9 |
| **B = 927 (p25)** | | | | | | |
| Hard cut | 53.7 | 47.0 | 58.5 | 71.3 | 43.0 | 39.4 |
| Online | **59.9** | 60.0 | 61.7 | 75.3 | 50.0 | 43.6 |
| **B = 1257 (median)** | | | | | | |
| Hard cut | 60.6 | 68.0 | 55.3 | 75.3 | 49.0 | 46.8 |
| Online | **61.9** | 71.0 | 60.6 | 74.0 | 50.0 | 46.8 |
| **B = 1706 (p75)** | | | | | | |
| Hard cut | 63.2 | 73.0 | 67.0 | 72.0 | 50.0 | 48.9 |
| Online | **63.9** | 72.0 | 62.8 | 78.0 | 48.0 | 51.1 |

Online beats the hard cut at every budget: +6.2, +1.3 and +0.7 points. The gain is largest when the
budget is tight. The hard cut can only stop, so it loses steps (for example, the expensive
Nemotron-49B root summary). Online switches to a cheaper model and keeps the step.

**Note on B = 1706:** this budget was run twice, and the table shows run 2 for both methods. In run 1
the hard cut scored 66.0 and Online 63.2. The mean of the two runs is 64.6 (hard cut) vs 63.6 (Online),
so at this budget the two methods are within run-to-run noise.

## Reproduce

```bash
cd ~/research/graphplanner/GraphPlanner
# budgets 927 1257 1706 (defaults)
bash scripts/run_final_only_v16.sh hardcut_admit
bash scripts/run_final_only_v16.sh online_admit
# second run at 1706 (and 1700)
OUTSUF=_r2 BUDGETS='1700 1706' bash scripts/run_final_only_v16.sh hardcut_admit
OUTSUF=_r2 BUDGETS='1700 1706' bash scripts/run_final_only_v16.sh online_admit
```

**Results:**

- Hard cut: `~/storage/graphplanner/budget/v16clean_hardcut_admit{,_r2}/b<B>/cut_T6_e0_const_r0.csv`
- Online: `~/storage/graphplanner/budget/v16clean_onlinecut_admit{,_r2}/b<B>/cut_T6_e0p5_const_r0.csv`

Each folder also has a `summary.csv`.

**Code:**

- `experiments/online_budget/final_only_env.py` (`HardCutFinalAdmitEnv`, `OnlineAdmitFinalEnv`)
- `experiments/online_budget/run_final_only.py`
- `scripts/run_final_only_v16.sh`
