"""Step 1 of Router-KNN: ask every LLM of the pool every training question directly, and score it.

This is the "routing data" a single-round router is trained on (GraphPlanner paper, Table 15: every
training query x every LLM). One direct call per (question, model), built exactly like the Phase-1
final answer with an empty context (static_router Env_route.executor, if_final=True), with the same
environment changes as the Phase-1 runs (--max_tokens etc.), scored with the same eval_perf.

Output: <out_dir>/labels.csv  with  qidx, task_name, llm, score, cost
Re-running resumes: (question, model) pairs already in labels.csv are skipped.

    python experiments/router_knn/collect_labels.py --llm_file config/llm_descriptions_paper9.json \
        --full_task_context 1 --max_tokens 1024 --summarizer_role 1 \
        --out_dir ~/storage/graphplanner/router_knn
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "online_budget_phase1"))
import p1_common as P  # noqa: E402  (sets sys.path, os.chdir(REPO), routes LLM calls through llm_calls)
import llm_calls as LC  # noqa: E402
from router_planner.static_router import route_env as SR  # noqa: E402
from router_planner.shared.response_eval import eval_perf  # noqa: E402


def direct_answer(row, llm, llm_data):
    """One direct call: the Phase-1 final-answer prompt with no context."""
    fake_env = SimpleNamespace(current_query=row, llm_data=llm_data)
    response, prompt = SR.Env_route.executor(fake_env, row["query"], llm, if_final=True, context="")
    LC.pop_usage()
    cost = SR.Env_route.compute_cost(fake_env, llm, prompt, response or "")
    try:
        score = float(eval_perf(metric=row["metric"], prediction=response or "", ground_truth=row["gt"],
                                task_name=row["task_name"], task_id=row.get("task_id")))
    except Exception:
        score = 0.0
    return score, cost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default="data/router_data_train_paper.csv", help="training questions")
    p.add_argument("--llm_file", default="config/llm_descriptions_paper9.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--per_task", type=int, default=0, help="questions per task (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=64)
    P.P1E.add_args(p)
    a = p.parse_args()

    print(f"Environment changes: {P.apply_env_changes(a) or 'none'}")
    llm_data = json.load(open(a.llm_file))
    qs = pd.read_csv(a.questions)
    qs["qidx"] = range(len(qs))
    if a.per_task:
        qs = qs.groupby("task_name", group_keys=False).apply(
            lambda g: g.sample(min(len(g), a.per_task), random_state=a.seed))
    out_dir = os.path.expanduser(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "labels.csv")
    done = set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        done = set(zip(prev.qidx, prev.llm))
    jobs = [(r, m) for r in qs.to_dict("records") for m in llm_data if (r["qidx"], m) not in done]
    print(f"{len(qs)} questions x {len(llm_data)} models; {len(done)} pairs done, {len(jobs)} to run")

    lock = threading.Lock()
    new_file = not os.path.exists(out)
    n_done = 0
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as f:
        if new_file:
            f.write("qidx,task_name,llm,score,cost\n")
        futs = {ex.submit(direct_answer, r, m, llm_data): (r, m) for r, m in jobs}
        for fut in as_completed(futs):
            r, m = futs[fut]
            try:
                score, cost = fut.result()
            except Exception as e:                       # a failed call is retried on the next run
                print(f"  FAILED {r['task_name']} q{r['qidx']} {m}: {e}")
                continue
            with lock:
                f.write(f"{r['qidx']},{r['task_name']},{m},{score},{cost}\n")
                f.flush()
                n_done += 1
                if n_done % 500 == 0:
                    print(f"  {n_done}/{len(jobs)}")

    df = pd.read_csv(out)
    print("\nAccuracy of each model on the training questions (direct answer):")
    print((df.groupby("llm").score.mean() * 100).round(1).sort_values(ascending=False).to_string())
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
