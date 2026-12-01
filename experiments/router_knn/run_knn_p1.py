"""Step 2: Router-KNN* on the Phase-1 fixed workflow (GraphPlanner Table 2 setting).

The workflow, prompts, models, prices, cost and scoring are exactly those of the Phase-1 runs; the only
change is who picks the LLM at each agent call. Router-KNN routes on the ORIGINAL question (what it is
trained on), so every agent of a question gets the same LLM: planner, executors, summarizer, final
answer. No budget. The frozen Phase-1 policy is loaded only to drive the same env pipeline (its choice is
recorded as "frozen" in the step log and is not used).

    python experiments/router_knn/run_knn_p1.py --labels ~/storage/graphplanner/router_knn/labels.csv \
        --model ~/storage/graphplanner/checkpoints_p1clean_d1w3/p1clean_d1w3_best.pt --depth 1 --width 3 \
        --full_task_context 1 --max_tokens 1024 --summarizer_role 1 \
        --out_dir ~/storage/graphplanner/router_knn/d1w3
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "online_budget_phase1"))
sys.path.insert(0, HERE)
import p1_common as P  # noqa: E402
from knn_router import KNNRouter  # noqa: E402
from run_online import summarize  # noqa: E402  (Phase-2 summary columns, unchanged)


def make_chooser(choice):
    """choice: question text -> LLM. The env's own decide() only records the policy's choice."""
    def choose(env, z0):
        env.decide(z0)
        llm = choice[env.current_query["query"]]
        a = next(i for i, v in env.action_map.items() if v["llm"] == llm)
        return "act", a
    return choose


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True, help="labels.csv from collect_labels.py")
    p.add_argument("--train", default="data/router_data_train_paper.csv")
    p.add_argument("--questions", default="data/router_data_test_paper.csv")
    p.add_argument("--llm_file", default="config/llm_descriptions_paper9.json")
    p.add_argument("--model", required=True, help="Phase-1 checkpoint (only drives the env pipeline)")
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mode", choices=["label", "correctness"], default="label")
    p.add_argument("--tie", choices=["cheapest", "accuracy"], default="cheapest")
    p.add_argument("--embedding", choices=["csv", "mpnet"], default="csv")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--overwrite", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    P.P1E.add_args(p)
    a = p.parse_args()

    print(f"Environment changes: {P.apply_env_changes(a) or 'none'}")
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    llm_data = json.load(open(a.llm_file))
    router = KNNRouter(a.train, os.path.expanduser(a.labels), llm_data, k=a.k, mode=a.mode, tie=a.tie,
                       embedding=a.embedding, threshold=a.threshold)
    print(router.describe())

    test = pd.read_csv(a.questions)
    routed = router.route(test)
    choice = dict(zip(test["query"], routed))
    share = pd.Series(routed).value_counts(normalize=True) * 100
    print("routed model share on the test questions (%):", share.round(1).to_dict())
    pd.DataFrame({"task_name": test.task_name, "llm": routed}).to_csv(os.path.join(out, "routing.csv"), index=False)

    llm_file = P.padded_llm_file(a.llm_file, out)
    agent, memory = P.load_policy(a.model)
    env = P.make_env(a.questions, llm_file, a.width, a.depth)       # no budget (CTRL None, MODE none)
    missing = set(routed) - {v["llm"] for v in env.action_map.values()}
    if missing:
        raise SystemExit(f"routed models not in the env's action space: {missing}")

    label = f"knn_{a.mode}_k{a.k}" + (f"_{a.tie}" if a.mode == "label" else "") + f"_{a.embedding}"
    rows = []
    for r in range(a.repeats):
        csv = os.path.join(out, f"{label}_r{r}.csv")
        if a.overwrite or not os.path.exists(csv):
            P.run_questions(agent, memory, env, csv, a.batch_size, choose=make_chooser(choice), desc=label)
        else:
            print(f"{label} run {r}: using existing {csv}")
        rows.append(summarize(csv, label, r))
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, "summary_all_runs.csv"), index=False)
    summary = runs.drop(columns="run").groupby("method", sort=False).mean().reset_index()
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    cols = [c for c in summary.columns if c in ("method", "acc", "cost") or c.startswith("acc_")]
    pd.set_option("display.width", 200)
    print(f"\n=== Router-KNN* on Phase 1 (depth {a.depth}, width {a.width}), no budget ===")
    print(summary[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
