"""Run the frozen policy with online score adjustment at a budget (see Design.md).

Every combination of --eta x --eta_schedule is one method; each runs --repeats times, all with
the same horizon T (--horizon, default 15). The policy is never changed. lambda starts at 0 for
every question; the hard check (worst case + final-answer reserve, at most T calls) always applies.

  python experiments/online_budget/run_online.py --model <ckpt> --calib <calibration.json> \
      --budget 300 --horizon 15 --eta 0 0.5 1 --eta_schedule const --repeats 3 --out_dir <dir>

Method names: T<T>_e<eta>_<schedule>   (eta = 0 -> lambda stays 0: hard check only)
  --budget none -> unlimited reference
Re-running skips finished CSVs unless --overwrite 1.
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

import common as C
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "collapse_fix"))
import env_changes as EC  # noqa: E402  (v16: --max_tokens 1024 --full_task_context 1 --require_plan_first 1)
from controller import Controller
from online_env import OnlineEnv
from online_cut_env import OnlineCutEnv


def summarize(csv_path, label, run):
    df = pd.read_csv(csv_path)
    df["domain"] = df.task_name.map(C.T.TASK_TO_DOMAIN).fillna("Other")
    row = {"method": label, "run": run,
           "acc": df.reward.mean() * 100,
           "cost": df.cost.mean(), "cost_median": df.cost.median(), "cost_max": df.cost.max(),
           "calls": df.episode_length.mean(),
           "pct_over_budget": df.over_budget.mean() * 100,
           "pct_failed": df.failed.mean() * 100,
           "pct_forced": df.forced.mean() * 100,
           "cut_answer_from_summarizer_pct": ((df.loc[df.forced, "answer_from"] == "summarizer").mean() * 100
                                              if "answer_from" in df and df.forced.any() else float("nan")),
           "pct_first_plan_forced": df.first_plan_forced.mean() * 100 if "first_plan_forced" in df else float("nan"),
           "pct_switched": (df.n_switched > 0).mean() * 100,
           "pct_over_bound": (df.n_over_bound > 0).mean() * 100 if "n_over_bound" in df else float("nan"),
           "lam_final": df.lam_final.mean()}
    for d in C.T.DOMAIN_ORDER:
        g = df[df.domain == d]
        if len(g):
            row[f"acc_{d}"] = g.reward.mean() * 100
    return row


def fmt(x):
    return ("%g" % x).replace(".", "p")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--calib", required=True, help="calibration.json from calibrate.py")
    p.add_argument("--budget", default="300", help="per-question budget, or 'none'")
    p.add_argument("--horizon", type=int, default=15, help="T: max LLM calls per question; target = B / (C_ref * T)")
    p.add_argument("--eta", nargs="+", type=float, default=[0.0], help="step size(s) of the lambda update")
    p.add_argument("--eta_schedule", nargs="+", default=["const"], choices=["const", "sqrt"],
                   help="const: eta(t) = eta;  sqrt: eta(t) = eta / sqrt(t + 1)")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--questions", default=os.path.expanduser("~/storage/graphplanner/router_data_test_small.csv"))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--test_batch_size", type=int, default=128)
    p.add_argument("--gnn_backbone", default="dblayer")
    p.add_argument("--llm_file", default=None,
                   help="model config (default: the 5-model config used to train v1-v4-bs8)")
    p.add_argument("--overwrite", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--budget_mode", choices=["reserve", "cut"], default="reserve",
                   help="reserve: worst-case hard check before every call (online_env.py). cut: no per-call "
                        "check; at spent >= B - reserve the last step is a summarizer, as the hard cut "
                        "(online_cut_env.py)")
    p.add_argument("--pace_check", type=int, default=0,
                   help="cut mode: 1 = before every call remove actions whose expected cost exceeds "
                        "remaining budget / max(T - t, 1) (T = --horizon); methods are labeled pace_")
    p.add_argument("--finish_after_summary", type=int, default=0,
                   help="cut mode: 1 = if the cut comes right after the workflow's own top-level summary, let "
                        "its normal final answer run instead of a forced summary; methods are labeled ..._fas")
    p.add_argument("--reserve", type=float, default=None,
                   help="cut mode: summarizer reserve (default: summ_reserve_median of --calib)")
    EC.add_args(p)      # the environment changes the policy was trained with (must match training)
    a = p.parse_args()

    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    C.set_llm_file(a.llm_file)
    C.setup()
    print(f"Environment changes: {EC.apply_from_args(a) or 'none (original environment)'}")   # after setup()
    calib_ec = json.load(open(os.path.expanduser(a.calib))).get("env_changes")
    if calib_ec is not None:            # calibration (C_ref, O_m, mu) must come from the same environment
        mine = {k: getattr(a, k) for k in calib_ec}
        if {k: (v or None) for k, v in mine.items()} != {k: (v or None) for k, v in calib_ec.items()}:
            raise SystemExit(f"calibration was made with {calib_ec}, this run uses {mine}")
    prices = C.prices_from_config()
    if a.budget_mode == "cut":
        C.T.Env_route = OnlineCutEnv                   # test loop builds this env instead of OnlineEnv
        OnlineCutEnv.RESERVE = (a.reserve if a.reserve is not None
                                else float(json.load(open(os.path.expanduser(a.calib)))["summ_reserve_median"]))
        print(f"budget mode: cut (no per-call hard check; summarizer at B - {OnlineCutEnv.RESERVE:g})")
        OnlineCutEnv.PACE, OnlineCutEnv.PACE_T = bool(a.pace_check), a.horizon
        OnlineCutEnv.FINISH_AFTER_SUMMARY = bool(a.finish_after_summary)
        if a.finish_after_summary:
            print("finish after summary: a cut right after the workflow's own summary keeps its normal final answer")
        if a.pace_check:
            print(f"pacing check: remove actions with expected cost > remaining budget / max({a.horizon} - t, 1)")
    elif a.pace_check:
        raise SystemExit("--pace_check 1 needs --budget_mode cut")
    agent, memory = C.load_policy(a.model, a.gnn_backbone)
    unlimited = a.budget.lower() == "none"

    if unlimited:
        methods = [("unlimited", 0.0, "const")]
    else:
        pre = ("pace_" if a.pace_check else "cut_") if a.budget_mode == "cut" else ""
        if a.budget_mode == "cut" and a.finish_after_summary:
            pre += "fas_"
        methods = [(f"{pre}T{a.horizon}_e{fmt(e)}_{sch}", e, sch) for e, sch in itertools.product(a.eta, a.eta_schedule)]
        methods = [m for m in methods if not (m[1] == 0 and m[2] != "const")]   # eta = 0: schedule irrelevant
    methods = list(dict.fromkeys(methods))

    rows = []
    for label, e, sch in methods:
        for r in range(a.repeats):
            csv = os.path.join(out, f"{label}_r{r}.csv")
            if a.overwrite or not os.path.exists(csv):
                # fresh controller per run: mu starts from calibration every time
                OnlineEnv.CTRL = Controller.from_file(a.calib, prices, eta=e, eta_schedule=sch,
                                                      horizon=a.horizon, beta=a.beta)
                OnlineEnv.BUDGET = None if unlimited else float(a.budget)
                OnlineEnv.MODE = "none" if unlimited else a.budget_mode
                print("=" * 70)
                print(f"{label}  budget={a.budget}  run {r + 1}/{a.repeats}")
                print("=" * 70)
                C.run_test(agent, memory, a.questions, csv, a.test_batch_size)
            else:
                print(f"{label} run {r}: using existing {csv}")
            rows.append(summarize(csv, label, r))

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, "summary_all_runs.csv"), index=False)
    order = list(dict.fromkeys(runs.method))
    g = runs.drop(columns="run").groupby("method", sort=False)
    summary = g.mean().reindex(order)
    summary.insert(1, "acc_std", g.acc.std(ddof=0).reindex(order).values)
    summary.insert(0, "n_runs", g.size().reindex(order).values)
    summary = summary.reset_index()
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== Online score adjustment, budget {a.budget}, T = {a.horizon} ({os.path.basename(a.model)}) ===")
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
