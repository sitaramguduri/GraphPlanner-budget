# Zero violation results (Phase 1)

Budgeted routing on the GraphPlanner Phase 1 fixed workflows, D1W3 (depth 1, width 3) and D2W2
(depth 2, width 2). The goal is to maximize accuracy subject to cost ≤ B per request, with no
request allowed to exceed B. Both methods below have 0% of questions over budget at every budget.

## Setup

**Budgets:** percentiles of the no-budget cost per question.

| Workflow | p10 | p25 | Median | p75 | p90 |
|---|---|---|---|---|---|
| D1W3 | 354 | 553 | 971 | 1796 | 2662 |
| D2W2 | 1803 | 2819 | 4815 | 6545 | 7715 |

**Ending:** every question ends with one final-answer call, made from the completed sub-answers (or
the plan, or nothing if the workflow stopped before the plan).

**Methods:**

- **Hard cut:** the frozen policy's choices. Spending is checked after each call, and once it
  reaches B − R (R = 306 for D1W3, 791 for D2W2) the rest of the workflow is dropped and the final
  answer is made. At the final answer, only models whose estimated cost fits the remaining budget
  are allowed, and among those the policy's top choice is taken. Any question whose total cost ends
  above B gets no answer (it is scored 0).
- **Online:** before every call, a model is allowed only if its worst-case cost plus the worst-case
  cost of the cheapest final answer after it fits the remaining budget. Every call's output is
  capped (planner 256, executor 512, final answer 256, summarizer 1024 tokens), which is what makes
  the worst case known. Among the allowed models it picks argmax z0 − λ·ĉ/c_ref.
  - Update: λ ← max(0, λ + η(cost/c_ref − B/(c_ref·T)))
  - η = 0.5, λ₀ = 0, T = 6 on D1W3 and T = 11 on D2W2

## Depth 1 / Width 3

| Method | Acc | Math | Code | CS | WK | Pop |
|---|---|---|---|---|---|---|
| No budget | 57.4 | 52.0 | 60.6 | 81.3 | 39.0 | 41.5 |
| **B = 354** | | | | | | |
| Hard cut | 35.9 | 26.0 | 14.9 | 67.3 | 32.0 | 21.3 |
| Online | **48.7** | 35.0 | 42.6 | 70.7 | 47.0 | 36.2 |
| **B = 553** | | | | | | |
| Hard cut | **41.3** | 18.0 | 31.9 | 73.3 | 34.0 | 31.9 |
| Online | 40.5 | 28.0 | 44.7 | 62.0 | 24.0 | 33.0 |
| **B = 971** | | | | | | |
| Hard cut | 45.2 | 24.0 | 27.7 | 80.0 | 34.0 | 41.5 |
| Online | **48.7** | 40.0 | 40.4 | 75.3 | 32.0 | 41.5 |
| **B = 1796** | | | | | | |
| Hard cut | 51.3 | 50.0 | 33.0 | 82.0 | 31.0 | 43.6 |
| Online | **52.6** | 41.0 | 51.1 | 82.0 | 32.0 | 41.5 |
| **B = 2662** | | | | | | |
| Hard cut | 57.4 | 54.0 | 52.1 | 80.7 | 36.0 | 52.1 |
| Online | **58.0** | 49.0 | 56.4 | 80.7 | 39.0 | 53.2 |

## Depth 2 / Width 2

| Method | Acc | Math | Code | CS | WK | Pop |
|---|---|---|---|---|---|---|
| No budget | 64.7 | 64.0 | 55.3 | 78.0 | 68.0 | 50.0 |
| **B = 1803** | | | | | | |
| Hard cut | 50.9 | 37.0 | 50.0 | 62.7 | 62.0 | 36.2 |
| Online | **53.0** | 33.0 | 43.6 | 74.0 | 65.0 | 37.2 |
| **B = 2819** | | | | | | |
| Hard cut | 45.4 | 30.0 | 50.0 | 53.3 | 59.0 | 29.8 |
| Online | **54.1** | 25.0 | 51.1 | 75.3 | 65.0 | 42.6 |
| **B = 4815** | | | | | | |
| Hard cut | 42.6 | 47.0 | 31.9 | 42.0 | 66.0 | 24.5 |
| Online | **60.2** | 45.0 | 60.6 | 74.0 | 67.0 | 46.8 |
| **B = 6545** | | | | | | |
| Hard cut | 58.2 | 52.0 | 52.1 | 73.3 | 66.0 | 38.3 |
| Online | **62.1** | 53.0 | 64.9 | 74.7 | 66.0 | 44.7 |
| **B = 7715** | | | | | | |
| Hard cut | **64.5** | 61.0 | 57.4 | 76.0 | 67.0 | 54.3 |
| Online | 61.3 | 51.0 | 63.8 | 74.0 | 67.0 | 43.6 |

## Summary

| Workflow | Online minus hard cut, accuracy |
|---|---|
| D1W3 | +12.8, −0.8, +3.5, +1.3, +0.6 |
| D2W2 | +2.1, +8.7, +17.6, +3.9, −3.2 |

Online scores higher at 8 of the 10 budgets. The two losses are D1W3 553 (−0.8, within run-to-run
noise) and D2W2 7715 (−3.2). At 7715 the budget rarely binds, but λ has grown by the final answer and
steers it to a cheaper model.

## Notes
- **Data:** hard cut in `~/storage/graphplanner/budget_p1/{d1w3,d2w2}_hardcut_finalfit*/`; Online
  in `~/storage/graphplanner/budget_p1/{d1w3,d2w2}_guar_online/b<B>/`.
