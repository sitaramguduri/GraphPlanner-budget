# Router-KNN* baseline (Phase 1)

Router-KNN from Shnitzer et al. (2023), *Large Language Model Routing with Benchmark Datasets*
([arXiv:2309.15789](https://arxiv.org/abs/2309.15789)), adapted to the Phase 1 fixed workflow as in
the GraphPlanner paper (Table 2, rows marked \*): the router picks the LLM for every agent of the
workflow. Nothing else changes: same workflow, prompts, 9-model pool (paper9), prices, cost and
scoring as the other Phase 1 runs. No budget.

## How it works

1. **Routing data** (`collect_labels.py`): every LLM answers every training question directly
   (Phase 1 final-answer prompt, empty context), scored with the repo's `eval_perf`.
2. **Router** (`knn_router.py`): embed the question, find its k nearest training questions (cosine),
   and pick an LLM:
   - `--mode label` (default, GraphPlanner's description): each training question is labelled with
     its best LLM; take the majority label of the k neighbours.
   - `--mode correctness` (Shnitzer et al., eq. 11): for each LLM, the fraction of the k neighbours it
     answered correctly; take the highest.
3. **Phase 1 run** (`run_knn_p1.py`): the router sees the original question, so every agent of that
   question (planner, executors, summarizer, final answer) gets the same LLM.

## Choices the papers leave open (defaults)

| Choice | Default | Option |
|---|---|---|
| k | 5 (Shnitzer et al., HELM) | `K=` |
| Best LLM of a training question | the cheapest model that answered correctly | `TIE=accuracy`: the most accurate one |
| Questions no model answered | left out of the vote | – |
| Ties in the vote | higher training accuracy, then cheaper | – |
| Correct | score ≥ 0.5 | `--threshold` |
| Embedding | the data files' `query_embedding` (the one GraphPlanner uses) | `EMB=mpnet`: all-mpnet-base-v2 (Shnitzer et al.) |
| Router input per agent | the original question | – |

## Run

```bash
cd ~/research/graphplanner/GraphPlanner
bash experiments/router_knn/run_knn_p1.sh collect        # step 1 (PER_TASK=100 for a quicker subset)
bash experiments/router_knn/run_knn_p1.sh d1w3           # step 2
bash experiments/router_knn/run_knn_p1.sh d2w2
```

Outputs in `~/storage/graphplanner/router_knn/`: `labels.csv` (step 1), and per workflow
`<d1w3|d2w2>/summary.csv`, the per-question CSV and `routing.csv` (the LLM chosen for each test question).
