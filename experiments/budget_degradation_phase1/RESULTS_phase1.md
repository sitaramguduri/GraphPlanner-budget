# Phase 1: per-request budget, hard cut vs Online

Budgeted routing on the GraphPlanner Phase 1 fixed workflows, D1W3 (depth 1, width 3) and D2W2
(depth 2, width 2). The goal is to maximize accuracy subject to cost ≤ B per request.

## Setup

**Budgets:** percentiles of the no-budget cost per question.

| Workflow | Budgets |
|---|---|
| D1W3 | 354 (p10), 553 (p25), 971 (median), 1796 (p75), 2662 (p90) |
| D2W2 | 1803 (p10), 2819 (p25), 4815 (median), 6545 (p75); summary ending also 7715 (p90) |




## Depth 1 / Width 3

**Summary ending (Online T = 15)**

| Method | Acc | Math | Code | CS | WK | Pop | Over budget % |
|---|---|---|---|---|---|---|---|
| No budget | 57.4 | 52.0 | 60.6 | 81.3 | 39.0 | 41.5 | – |
| Hard cut, B = 354 | 15.1 | 43.0 | 0.0 | 0.0 | 36.0 | 2.1 | 65.8 |
| Online, B = 354 | **16.9** | 40.0 | 0.0 | 2.0 | 46.0 | 2.1 | 42.8 |
| Hard cut, B = 553 | 20.4 | 37.0 | 0.0 | 17.3 | 42.0 | 5.3 | 59.1 |
| Online, B = 553 | **20.8** | 33.0 | 0.0 | 22.0 | 41.0 | 5.3 | 25.7 |
| Hard cut, B = 971 | 37.2 | 39.0 | 4.3 | 65.3 | 39.0 | 21.3 | 50.7 |
| Online, B = 971 | **43.3** | 42.0 | 13.8 | 78.0 | 37.0 | 25.5 | 13.9 |
| Hard cut, B = 1796 | 52.2 | 52.0 | 23.4 | 82.7 | 36.0 | 50.0 | 25.3 |
| Online, B = 1796 | **53.0** | 49.0 | 45.7 | 78.0 | 36.0 | 42.6 | 1.1 |
| Hard cut, B = 2662 | 54.8 | 55.0 | 52.1 | 79.3 | 33.0 | 41.5 | 10.0 |
| Online, B = 2662 | **57.1** | 51.0 | 53.2 | 81.3 | 39.0 | 47.9 | 0.0 |

**Final-answer ending, hard cut + fit (Online T = 6)**

| Method | Acc | Math | Code | CS | WK | Pop | Over budget % |
|---|---|---|---|---|---|---|---|
| No budget | 57.4 | 52.0 | 60.6 | 81.3 | 39.0 | 41.5 | – |
| Hard cut, B = 354 | 48.1 | 30.0 | 58.5 | 68.0 | 32.0 | 42.6 | 25.8 |
| Online, B = 354 | **51.7** | 53.0 | 58.5 | 69.3 | 35.0 | 33.0 | 40.5 |
| Hard cut, B = 553 | 53.2 | 51.0 | 56.4 | 73.3 | 35.0 | 39.4 | 18.4 |
| Online, B = 553 | **54.6** | 49.0 | 58.5 | 78.0 | 33.0 | 42.6 | 32.7 |
| Hard cut, B = 971 | 55.4 | 50.0 | 55.3 | 80.0 | 35.0 | 43.6 | 20.8 |
| Online, B = 971 | **58.2** | 46.0 | 59.6 | 82.7 | 36.0 | 54.3 | 39.6 |
| Hard cut, B = 1796 | 56.1 | 54.0 | 55.3 | 82.0 | 31.0 | 44.7 | 10.8 |
| Online, B = 1796 | **56.7** | 60.0 | 56.4 | 78.7 | 34.0 | 42.6 | 12.8 |
| Hard cut, B = 2662 | 54.8 | 53.0 | 55.3 | 78.0 | 35.0 | 40.4 | 3.3 |
| Online, B = 2662 | **59.3** | 55.0 | 57.4 | 80.7 | 42.0 | 50.0 | 2.2 |

## Depth 2 / Width 2

**Summary ending (Online T = 15)**

| Method | Acc | Math | Code | CS | WK | Pop | Over budget % |
|---|---|---|---|---|---|---|---|
| No budget | 64.7 | 64.0 | 55.3 | 78.0 | 68.0 | 50.0 | – |
| Hard cut, B = 1803 | **26.6** | 32.0 | 3.2 | 22.0 | 70.0 | 5.3 | 75.5 |
| Online, B = 1803 | 25.5 | 21.0 | 14.9 | 16.7 | 68.0 | 9.6 | 5.9 |
| Hard cut, B = 2819 | 29.4 | 36.0 | 7.4 | 27.3 | 67.0 | 7.4 | 74.0 |
| Online, B = 2819 | **50.9** | 39.0 | 48.9 | 59.3 | 68.0 | 34.0 | 6.7 |
| Hard cut, B = 4815 | 43.7 | 55.0 | 20.2 | 46.7 | 65.0 | 27.7 | 47.4 |
| Online, B = 4815 | **55.2** | 49.0 | 47.9 | 64.0 | 66.0 | 43.6 | 0.9 |
| Hard cut, B = 6545 | 59.3 | 62.0 | 50.0 | 69.3 | 69.0 | 39.4 | 24.7 |
| Online, B = 6545 | **60.8** | 54.0 | 61.7 | 69.3 | 65.0 | 48.9 | 0.0 |
| Hard cut, B = 7715 | 62.1 | 60.0 | 52.1 | 72.7 | 67.0 | 52.1 | 11.3 |
| Online, B = 7715 | **62.3** | 54.0 | 66.0 | 72.0 | 67.0 | 46.8 | 0.0 |

**Final-answer ending, hard cut + fit (Online T = 11)**

| Method | Acc | Math | Code | CS | WK | Pop | Over budget % |
|---|---|---|---|---|---|---|---|
| No budget | 64.7 | 64.0 | 55.3 | 78.0 | 68.0 | 50.0 | – |
| Hard cut, B = 1803 | 58.2 | 46.0 | 58.5 | 72.7 | 63.0 | 42.6 | 11.9 |
| Online, B = 1803 | **58.7** | 38.0 | 55.3 | 74.7 | 63.0 | 54.3 | 4.8 |
| Hard cut, B = 2819 | 54.8 | 35.0 | 67.0 | 64.7 | 64.0 | 38.3 | 16.9 |
| Online, B = 2819 | **56.7** | 48.0 | 48.9 | 71.3 | 63.0 | 43.6 | 28.1 |
| Hard cut, B = 4815 | 61.5 | 52.0 | 58.5 | 78.0 | 67.0 | 42.6 | 28.4 |
| Online, B = 4815 | **62.5** | 52.0 | 62.8 | 73.3 | 68.0 | 50.0 | 3.9 |
| Hard cut, B = 6545 | 62.8 | 59.0 | 63.8 | 77.3 | 63.0 | 42.6 | 13.4 |
| Online, B = 6545 | **64.1** | 57.0 | 64.9 | 76.7 | 67.0 | 47.9 | 1.1 |

## Summary

| Setting | Online vs hard cut, accuracy | Over budget |
|---|---|---|
| D1W3, summary | Online wins at all 5 budgets (+1.8, +0.4, +6.1, +0.8, +2.3) | Online much lower |
| D1W3, final answer | Online wins at all 5 (+3.6, +1.4, +2.8, +0.6, +4.5) | Online higher up to p75 (13–41% vs 11–26%); about equal at 2662 (2.2% vs 3.3%) |
| D2W2, summary | Online wins at 4 of 5 (+21.5 at 2819, +11.5 at 4815, +1.5 at 6545, +0.2 at 7715); loses at 1803 (−1.1) | Online much lower (≤ 7% vs 11–76%) |
| D2W2, final answer | Online wins at all 4 budgets (+0.5, +1.9, +1.0, +1.3) | Online lower, except at 2819 |

**Why the summary ending scores low.** A summary is not runnable code, so Code accuracy falls to
about 0% under tight budgets. The hard cut also goes over budget often, because the summary call
itself is expensive.

**Why Online loses on D2W2 with the final-answer ending at large budgets.** The root summary is
expensive, so λ is about 0.9 just before the final answer. As a result, Online changes the final
model on about 38% of questions, including ones that would have fit under B anyway. It loses on
those questions and wins on the ones where the budget binds.

**These tables use only an after-call check.** The final-answer ending checks spending only after
each call, and the fit rule applies only at the final answer. One expensive call can therefore
still push a question past B, which explains the 33–41% over budget for Online on D1W3. Phase 2
now uses a check before every call (see
`experiments/online_budget/README_phase2_check.md`), so these Phase 1 final-answer rows are not
directly comparable to the Phase 2 check results.
