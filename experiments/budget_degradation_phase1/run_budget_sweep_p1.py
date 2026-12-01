"""Budget-degradation baseline (hard cut) for the Phase-1 policy, at one or more budgets.

The frozen Phase-1 policy, the same questions and the same per-question records as the Phase-1
online runs (experiments/online_budget_phase1/run_online_p1.py), so the CSVs and summaries line
up column for column. Rule: see hardcut_env_p1.py (cut at spent >= B - reserve, then one
uncapped final answer from the completed sub-answers).

  source scripts/paper8_env.sh
  python experiments/budget_degradation_phase1/run_budget_sweep_p1.py \
      --model <..._best.pt> --budgets 500 300 --repeats 3 --out_dir <dir> \
      --compare <online unlimited dir> <online b500 dir> <online b300 dir>

--budgets none adds an unlimited run (same as the online "unlimited" reference).
--compare: folders with an online summary.csv, printed next to the hard-cut rows.
Re-running skips finished CSVs unless --overwrite 1.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "online_budget_phase1"))
sys.path.insert(0, HERE)
import p1_common as P  # noqa: E402  (sets sys.path, patches the Phase-1 env and policy)
from run_online import summarize  # noqa: E402  (Phase-2 summary columns, unchanged)
from hardcut_env_p1 import HardCutEnvP1  # noqa: E402

COLS = ["method", "n_runs", "acc", "acc_std", "acc_drop", "cost", "cost_median", "cost_max", "calls",
        "pct_over_budget", "pct_forced", "pct_cut_at_start", "pct_cut_midway", "cut_answer_from_summarizer_pct",
        "acc_Math", "acc_Code", "acc_CS", "acc_WK", "acc_Popular"]


def make_env(questions, llm_file, width, depth):
    env = HardCutEnvP1(query_file=questions, test_query_file=questions, llm_file=llm_file,
                       agent_file=P.AGENT_FILE, width=width, depth=depth, device=P.S.device)
    env.enable_test_mode()
    return env


def summarize_hardcut(csv, label, run):
    row = summarize(csv, label, run)
    df = pd.read_csv(csv)
    cut_at = df.forced_at
    row["pct_cut_at_start"] = (df.forced & (cut_at == 0)).mean() * 100
    row["pct_cut_midway"] = (df.forced & (cut_at > 0)).mean() * 100
    if "answer_from" in df and df.forced.any():
        row["cut_answer_from_summarizer_pct"] = (df.loc[df.forced, "answer_from"] == "summarizer").mean() * 100
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Phase-1 checkpoint (<name>_best.pt) from train_phase1.py")
    p.add_argument("--llm_file", default=P.DEFAULT_LLM_FILE)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--budgets", nargs="+", default=["500", "300"], help="cost budgets, 'none' = unlimited")
    p.add_argument("--reserve", type=float, default=HardCutEnvP1.RESERVE)
    p.add_argument("--cut_mode", choices=["forced_finish", "summarize"], default="forced_finish",
                   help="last call after the cut: final answer (forced_finish) or summarizer (summarize, "
                        "as Phase 2's --cut_mode summarize)")
    p.add_argument("--questions", default=os.path.expanduser("~/storage/graphplanner/router_data_test_small.csv"))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--gnn_backbone", default="dblayer")
    p.add_argument("--overwrite", type=int, default=0)
    p.add_argument("--compare", nargs="*", default=[], help="online run folders (with summary.csv)")
    p.add_argument("--out_dir", required=True)
    P.P1E.add_args(p)    # environment fixes the policy was trained with (train_phase1.py flags)
    a = p.parse_args()

    print(f"Environment changes: {P.apply_env_changes(a) or 'none (original Phase-1 env)'}")
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    HardCutEnvP1.RESERVE = a.reserve
    HardCutEnvP1.CUT_MODE = a.cut_mode
    HardCutEnvP1.CTRL, HardCutEnvP1.MODE = None, "none"      # frozen choices, no online control
    llm_file = P.padded_llm_file(a.llm_file, out)
    agent, memory = P.load_policy(a.model, a.gnn_backbone)
    env = make_env(os.path.expanduser(a.questions), llm_file, a.width, a.depth)

    rows = []
    for b in a.budgets:
        unlimited = b.lower() == "none"
        label = "unlimited" if unlimited else f"hardcut_b{b}"
        for r in range(a.repeats):
            csv = os.path.join(out, f"{label}_r{r}.csv")
            if a.overwrite or not os.path.exists(csv):
                HardCutEnvP1.BUDGET = None if unlimited else float(b)
                print("=" * 70)
                print(f"{label}  (reserve {a.reserve:g})  run {r + 1}/{a.repeats}")
                print("=" * 70)
                P.run_questions(agent, memory, env, csv, a.batch_size, desc=label)
            else:
                print(f"{label} run {r}: using existing {csv}")
            rows.append(summarize_hardcut(csv, label, r))

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, "summary_all_runs.csv"), index=False)
    order = list(dict.fromkeys(runs.method))
    g = runs.drop(columns="run").groupby("method", sort=False)
    summary = g.mean().reindex(order)
    summary.insert(1, "acc_std", g.acc.std(ddof=0).reindex(order).values)
    summary.insert(0, "n_runs", g.size().reindex(order).values)
    summary = summary.reset_index()
    if "unlimited" in order:
        summary["acc_drop"] = summary.acc - summary.loc[summary.method == "unlimited", "acc"].iloc[0]
    summary = summary[[c for c in COLS if c in summary]]
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)

    pd.set_option("display.width", 250)
    print(f"\n=== Phase 1 hard cut ({a.cut_mode}), reserve {a.reserve:g} ({os.path.basename(a.model)}) ===")
    print(summary.round(1).to_string(index=False))

    if a.compare:
        parts = [summary.assign(source="hard cut")]
        for d in a.compare:
            s = pd.read_csv(os.path.join(os.path.expanduser(d), "summary.csv"))
            parts.append(s.assign(source=os.path.basename(os.path.normpath(d))))
        both = pd.concat(parts, ignore_index=True)
        cols = ["source"] + [c for c in COLS if c in both and c not in ("acc_drop", "pct_cut_at_start", "pct_cut_midway")]
        both = both[cols]
        both.to_csv(os.path.join(out, "compare_online.csv"), index=False)
        print("\n=== Hard cut vs online (same questions) ===")
        print(both.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
