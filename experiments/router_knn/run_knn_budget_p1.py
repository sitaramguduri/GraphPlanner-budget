"""Router-KNN* on the Phase-1 workflow under per-question budgets, with the hard cut's budget rules
(knn_budget_env_p1.py). Same questions, reserve, ending, CSV columns and summary as the hard-cut runs
(run_budget_sweep_p1.py), so the rows line up with RESULTS_phase1.md.

    python experiments/router_knn/run_knn_budget_p1.py --ending summary --reserve 451 \
        --budgets 1803 2819 4815 6545 7715 --labels ~/storage/graphplanner/router_knn/labels.csv \
        --model ~/storage/graphplanner/checkpoints_p1clean_d2w2/p1clean_d2w2_best.pt --depth 2 --width 2 \
        --full_task_context 1 --max_tokens 1024 --summarizer_role 1 --out_dir <dir>
    ... --ending final --reserve 791 --calib_dir ~/storage/graphplanner/budget_p1/d2w2_calib ...
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "online_budget_phase1"), os.path.join(HERE, "..", "budget_degradation_phase1"), HERE):
    sys.path.insert(0, _p)
import p1_common as P  # noqa: E402  (sets sys.path, patches the Phase-1 env and policy)
from run_budget_sweep_p1 import COLS, summarize_hardcut  # noqa: E402  (hard-cut summary columns)
from knn_router import KNNRouter, embed  # noqa: E402
from knn_budget_env_p1 import KNNHardCutFinalFitEnvP1, KNNHardCutSummaryEnvP1  # noqa: E402


def rankings(router, df):
    """All LLMs per question in the router's order (same rule as KNNRouter.route, extended to a ranking)."""
    q = embed(df, router.embedding)
    sim = q @ router.x.T
    nn = np.argpartition(-sim, kth=min(router.k, sim.shape[1] - 1), axis=1)[:, :router.k]
    out = []
    for i in range(len(q)):
        if router.mode == "label":
            c = Counter(router.labels[nn[i]])
            score = {m: c.get(m, 0) for m in router.llms}
        else:
            score = dict(zip(router.llms, router.y[nn[i]].mean(0)))
        out.append(sorted(router.llms, key=lambda m: (score[m], router.pref[m]), reverse=True))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ending", choices=["summary", "final"], required=True,
                   help="summary = hard cut with summarizer ending; final = hard cut + fit (final answer)")
    p.add_argument("--budgets", nargs="+", required=True)
    p.add_argument("--reserve", type=float, required=True, help="R: cut when spent >= B - R (same as the hard cut)")
    p.add_argument("--calib_dir", help="calibration folder with probe_steps.csv (final ending: mu_final)")
    p.add_argument("--labels", required=True, help="labels.csv from collect_labels.py")
    p.add_argument("--train", default="data/router_data_train_paper.csv")
    p.add_argument("--questions", default="data/router_data_test_paper.csv")
    p.add_argument("--llm_file", default="config/llm_descriptions_paper9.json")
    p.add_argument("--model", required=True, help="Phase-1 checkpoint (only drives the env pipeline)")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--width", type=int, default=2)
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
    ranks = rankings(router, test)
    assert [r[0] for r in ranks] == router.route(test), "ranking disagrees with KNNRouter.route"
    print("routed model share on the test questions (%):",
          (pd.Series([r[0] for r in ranks]).value_counts(normalize=True) * 100).round(1).to_dict())

    Env = KNNHardCutSummaryEnvP1 if a.ending == "summary" else KNNHardCutFinalFitEnvP1
    Env.RANK = dict(zip(test["query"], ranks))
    Env.RESERVE = a.reserve
    Env.CTRL, Env.MODE = None, "none"
    if a.ending == "final":
        if not a.calib_dir:
            raise SystemExit("--ending final needs --calib_dir (probe_steps.csv for mu_final)")
        s = pd.read_csv(os.path.join(os.path.expanduser(a.calib_dir), "probe_steps.csv"))
        Env.MU_FINAL = s[s.phase == "final"].groupby("llm").n_out.mean().to_dict()
        print("final step: only models with c_hat <= remaining budget; mu_final =",
              {k: round(v) for k, v in Env.MU_FINAL.items()})

    llm_file = P.padded_llm_file(a.llm_file, out)
    agent, memory = P.load_policy(a.model)
    env = Env(query_file=a.questions, test_query_file=a.questions, llm_file=llm_file,
              agent_file=P.AGENT_FILE, width=a.width, depth=a.depth, device=P.S.device)
    env.enable_test_mode()
    missing = {r[0] for r in ranks} - {v["llm"] for v in env.action_map.values()}
    if missing:
        raise SystemExit(f"routed models not in the env's action space: {missing}")

    rows = []
    for b in a.budgets:
        label = f"knn_hardcut_b{b}"
        for r in range(a.repeats):
            csv = os.path.join(out, f"{label}_r{r}.csv")
            if a.overwrite or not os.path.exists(csv):
                Env.BUDGET = float(b)
                print("=" * 70)
                print(f"{label}  (ending {a.ending}, reserve {a.reserve:g})  run {r + 1}/{a.repeats}")
                print("=" * 70)
                P.run_questions(agent, memory, env, csv, a.batch_size, choose=P.policy_chooser, desc=label)
            else:
                print(f"{label} run {r}: using existing {csv}")
            rows.append(summarize_hardcut(csv, label, r))
            pd.DataFrame(rows).to_csv(os.path.join(out, "summary_all_runs.csv"), index=False)

    runs = pd.DataFrame(rows)
    order = list(dict.fromkeys(runs.method))
    g = runs.drop(columns="run").groupby("method", sort=False)
    summary = g.mean().reindex(order)
    summary.insert(1, "acc_std", g.acc.std(ddof=0).reindex(order).values)
    summary.insert(0, "n_runs", g.size().reindex(order).values)
    summary = summary.reset_index()
    summary = summary[[c for c in COLS if c in summary]]
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== Router-KNN* + hard cut ({a.ending} ending), reserve {a.reserve:g}, "
          f"depth {a.depth} width {a.width} ===")
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
