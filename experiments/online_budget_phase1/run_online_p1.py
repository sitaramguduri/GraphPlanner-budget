"""Run the frozen Phase-1 policy with online score adjustment at a budget (reserve hard check).

Every combination of --eta x --eta_schedule is one method; each runs --repeats times, all with
the same horizon T (--horizon, default 15). The policy is never changed. lambda starts at 0 for
every question and is updated with the fixed target B / (C_ref * T).
Method names: T<T>_e<eta>_<schedule>   (eta = 0 -> lambda stays 0: hard check only)
  --budget none -> unlimited reference (the frozen policy, same questions)
Re-running skips finished CSVs unless --overwrite 1.

  source scripts/paper8_env.sh
  python experiments/online_budget_phase1/run_online_p1.py \
      --model <..._best.pt> --calib <calibration.json> --budget 500 --horizon 15 \
      --eta 0 0.5 1 --eta_schedule const --repeats 3 --out_dir <dir>
"""
import argparse
import itertools
import json
import os

import pandas as pd

import p1_common as P  # sets sys.path, patches the Phase-1 env and policy
from controller import Controller, prices_from_env   # Phase-2 controller (unchanged)
from online_env_p1 import OnlineEnvP1
from online_cut_env_p1 import OnlineCutEnvP1
from run_online import fmt, summarize                # Phase-2 summary columns (unchanged)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Phase-1 checkpoint (<name>_best.pt) from train_phase1.py")
    p.add_argument("--calib", required=True, help="calibration.json from calibrate_p1.py")
    p.add_argument("--llm_file", default=P.DEFAULT_LLM_FILE)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--budget", default="500", help="per-question budget, or 'none'")
    p.add_argument("--horizon", type=int, default=15, help="T: max LLM calls per question; target = B / (C_ref * T)")
    p.add_argument("--eta", nargs="+", type=float, default=[0.0], help="step size(s) of the lambda update")
    p.add_argument("--eta_schedule", nargs="+", default=["const"], choices=["const", "sqrt"],
                   help="const: eta(t) = eta;  sqrt: eta(t) = eta / sqrt(t + 1)")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--questions", default=os.path.expanduser("~/storage/graphplanner/router_data_test_small.csv"))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--gnn_backbone", default="dblayer")
    p.add_argument("--overwrite", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--budget_mode", choices=["reserve", "cut"], default="reserve",
                   help="reserve: worst-case hard check before every call (online_env_p1.py). cut: no per-call "
                        "check; at spent >= B - reserve the last step is a summarizer, as the Phase-1 hard cut "
                        "(online_cut_env_p1.py)")
    p.add_argument("--pace_check", type=int, default=0,
                   help="cut mode: 1 = before every call remove models whose expected cost exceeds remaining "
                        "budget / max(T - t, 1) (T = --horizon; D1W3 makes 6 calls, D2W2 11); labeled pace_")
    p.add_argument("--reserve", type=float, default=None,
                   help="cut mode: summarizer reserve (default: summ_reserve_median of --calib)")
    P.P1E.add_args(p)    # environment fixes the policy was trained with (train_phase1.py flags)
    a = p.parse_args()

    print(f"Environment changes: {P.apply_env_changes(a) or 'none (original Phase-1 env)'}")
    calib_ec = json.load(open(os.path.expanduser(a.calib))).get("env_changes")
    if calib_ec is not None:            # C_ref, O_m and mu must come from the same environment
        mine = {k: getattr(a, k) for k in calib_ec}
        if {k: (v or None) for k, v in mine.items()} != {k: (v or None) for k, v in calib_ec.items()}:
            raise SystemExit(f"calibration was made with {calib_ec}, this run uses {mine}")
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    llm_file = P.padded_llm_file(a.llm_file, out)
    agent, memory = P.load_policy(a.model, a.gnn_backbone)
    if a.budget_mode == "cut":
        OnlineCutEnvP1.RESERVE = (a.reserve if a.reserve is not None
                                  else float(json.load(open(os.path.expanduser(a.calib)))["summ_reserve_median"]))
        print(f"budget mode: cut (no per-call hard check; summarizer at B - {OnlineCutEnvP1.RESERVE:g})")
        OnlineCutEnvP1.PACE, OnlineCutEnvP1.PACE_T = bool(a.pace_check), a.horizon
        if a.pace_check:
            print(f"pacing check: remove models with expected cost > remaining budget / max({a.horizon} - t, 1)")
        env = OnlineCutEnvP1(query_file=os.path.expanduser(a.questions), test_query_file=os.path.expanduser(a.questions),
                             llm_file=llm_file, agent_file=P.AGENT_FILE, width=a.width, depth=a.depth, device=P.S.device)
        env.enable_test_mode()
    else:
        if a.pace_check:
            raise SystemExit("--pace_check 1 needs --budget_mode cut")
        env = P.make_env(os.path.expanduser(a.questions), llm_file, a.width, a.depth)
    prices = prices_from_env(env)
    unlimited = a.budget.lower() == "none"

    if unlimited:
        methods = [("unlimited", 0.0, "const")]
    else:
        pre = ("pace_" if a.pace_check else "cut_") if a.budget_mode == "cut" else ""
        methods = [(f"{pre}T{a.horizon}_e{fmt(e)}_{sch}", e, sch) for e, sch in itertools.product(a.eta, a.eta_schedule)]
        methods = [m for m in methods if not (m[1] == 0 and m[2] != "const")]   # eta = 0: schedule irrelevant
    methods = list(dict.fromkeys(methods))

    rows = []
    for label, e, sch in methods:
        for r in range(a.repeats):
            csv = os.path.join(out, f"{label}_r{r}.csv")
            if a.overwrite or not os.path.exists(csv):
                # fresh controller per run: mu starts from calibration every time
                OnlineEnvP1.CTRL = Controller.from_file(a.calib, prices, eta=e, eta_schedule=sch,
                                                        horizon=a.horizon, beta=a.beta)
                OnlineEnvP1.BUDGET = None if unlimited else float(a.budget)
                OnlineEnvP1.MODE = "none" if unlimited else a.budget_mode
                print("=" * 70)
                print(f"{label}  budget={a.budget}  run {r + 1}/{a.repeats}")
                print("=" * 70)
                P.run_questions(agent, memory, env, csv, a.batch_size, desc=label)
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
    print(f"\n=== Phase 1 online score adjustment, budget {a.budget}, T = {a.horizon} ({os.path.basename(a.model)}) ===")
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
