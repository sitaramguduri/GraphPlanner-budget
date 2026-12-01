"""Run the frozen Phase-1 policy with the guaranteed-budget controller (guarantee_env_p1.py).

  --method online   online primal-dual (eta, T) inside the feasible set
  --method greedy   eta = 0: the frozen policy's top model inside the feasible set
  --method hardcut  the frozen policy's model if it is feasible, else stop (never switches)
  --budget none     the frozen policy with the same output caps, no budget (reference)

Output caps per role (--caps) are enforced on every call (max_tokens). Their guaranteed GPT-2 length is
ceil(kappa_m * K_role), kappa_m = margin x the largest GPT-2 / model-token ratio of model m over the
calibration outputs with >= --ratio_min model tokens (pooled over all models if m has < 10 of them).
mu is frozen (beta = 0). Method label: <method>_T<T>_e<eta>; CSVs <label>_r<run>.csv in --out_dir.

  python experiments/online_budget_phase1/run_guarantee_p1.py --method online --model <..._best.pt> \
      --calib <calib>/calibration.json --budget 971 --horizon 6 --eta 0.5 --depth 1 --width 3 \
      --full_task_context 1 --max_tokens 1024 --summarizer_role 1 --out_dir <dir>
"""
import argparse
import json
import math
import os

import pandas as pd

import p1_common as P  # sets sys.path, patches the Phase-1 env and policy
from controller import Controller, prices_from_env   # Phase-2 controller (unchanged)
from guarantee_env_p1 import GuaranteeEnvP1, install_caps
from run_online import fmt, summarize                # Phase-2 summary columns (unchanged)

ROLES = ("planner", "executor", "summarizer", "final")


def parse_caps(s):
    caps = {}
    for part in s.split(","):
        k, v = part.split("=")
        caps[k.strip()] = int(v)
    missing = set(ROLES) - set(caps)
    if missing:
        raise SystemExit(f"--caps is missing {sorted(missing)}")
    return caps


def output_bounds(calib_dir, llms, caps, margin, ratio_min, max_tokens):
    steps = pd.concat([pd.read_csv(os.path.join(calib_dir, f)) for f in ("policy_steps.csv", "probe_steps.csv")],
                      ignore_index=True)
    steps = steps[steps.n_out_model.fillna(0) > 0].copy()
    steps["ratio"] = steps.n_out / steps.n_out_model
    long = steps[steps.n_out_model >= ratio_min]
    pooled = float(long.ratio.max())
    per = long.groupby("llm").ratio.agg(["max", "size"])
    kappa = {m: margin * (float(per.loc[m, "max"]) if m in per.index and per.loc[m, "size"] >= 10 else pooled)
             for m in llms}
    bound = {m: {r: math.ceil(kappa[m] * min(caps[r], max_tokens)) for r in ROLES} for m in llms}
    # sanity check on the calibration outputs: GPT-2 length of every output that fits a cap vs its bound
    phase_role = steps.phase.map({"planner": "planner", "executor": "executor", "summarizer": "summarizer",
                                  "final": "final"}) if "phase" in steps else steps.role
    viol = {}
    for r in ROLES:
        s = steps[(phase_role == r) & (steps.n_out_model <= caps[r])]
        b = s.llm.map(lambda m: bound.get(m, {}).get(r, float("inf")))
        viol[r] = int((s.n_out > b).sum())
    cut = {r: round(float((steps[phase_role == r].n_out_model > caps[r]).mean() * 100), 2) for r in ROLES}
    return kappa, bound, viol, cut


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["online", "greedy", "hardcut"])
    p.add_argument("--model", required=True, help="Phase-1 checkpoint (<name>_best.pt)")
    p.add_argument("--calib", required=True, help="calibration.json from calibrate_p1.py (its folder has the steps)")
    p.add_argument("--llm_file", default=P.DEFAULT_LLM_FILE)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--budget", default="971", help="per-question budget, or 'none'")
    p.add_argument("--horizon", type=int, default=6, help="T (real number of calls: D1W3 6, D2W2 11)")
    p.add_argument("--eta", type=float, default=0.5)
    p.add_argument("--caps", default="planner=256,executor=512,final=256,summarizer=1024",
                   help="enforced max_tokens per role")
    p.add_argument("--margin", type=float, default=1.1)
    p.add_argument("--ratio_min", type=int, default=128, help="min model tokens of the outputs used for kappa")
    p.add_argument("--questions", required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--gnn_backbone", default="dblayer")
    p.add_argument("--overwrite", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    P.P1E.add_args(p)
    a = p.parse_args()

    print(f"Environment changes: {P.apply_env_changes(a) or 'none (original Phase-1 env)'}")
    install_caps()                                   # after the env changes (they wrap SR.model_prompting)
    calib_path = os.path.expanduser(a.calib)
    calib = json.load(open(calib_path))
    calib_ec = calib.get("env_changes")
    if calib_ec is not None:
        mine = {k: getattr(a, k) for k in calib_ec}
        if {k: (v or None) for k, v in mine.items()} != {k: (v or None) for k, v in calib_ec.items()}:
            raise SystemExit(f"calibration was made with {calib_ec}, this run uses {mine}")
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    llm_file = P.padded_llm_file(a.llm_file, out)
    agent, memory = P.load_policy(a.model, a.gnn_backbone)
    env = GuaranteeEnvP1(query_file=os.path.expanduser(a.questions), test_query_file=os.path.expanduser(a.questions),
                         llm_file=llm_file, agent_file=P.AGENT_FILE, width=a.width, depth=a.depth, device=P.S.device)
    env.enable_test_mode()
    prices = prices_from_env(env)

    caps = parse_caps(a.caps)
    cal_dir = os.path.dirname(calib_path)
    kappa, bound, viol, cut = output_bounds(cal_dir, list(env.llm_data), caps, a.margin, a.ratio_min,
                                            a.max_tokens or 512)
    probe = pd.read_csv(os.path.join(cal_dir, "probe_steps.csv"))
    GuaranteeEnvP1.CAPS, GuaranteeEnvP1.OUT_BOUND = caps, bound
    GuaranteeEnvP1.MU_FINAL = probe[probe.phase == "final"].groupby("llm").n_out.mean().to_dict()
    GuaranteeEnvP1.KIND = a.method
    print(f"method {a.method}; enforced caps (model tokens) {caps}")
    print("kappa (GPT-2 / model tokens, x margin):", {m: round(v, 2) for m, v in kappa.items()})
    print("guaranteed output bound (GPT-2 tokens):", {m: bound[m] for m in list(bound)[:1]}, "... (per model)")
    print("calibration outputs over their bound (should be 0):", viol)
    print("calibration outputs that the caps would cut (%):", cut)

    unlimited = a.budget.lower() == "none"
    eta = a.eta if a.method == "online" else 0.0
    label = "nobudget_caps" if unlimited else f"{a.method}_T{a.horizon}_e{fmt(eta)}"
    rows = []
    for r in range(a.repeats):
        csv = os.path.join(out, f"{label}_r{r}.csv")
        if a.overwrite or not os.path.exists(csv):
            GuaranteeEnvP1.CTRL = Controller.from_file(calib_path, prices, eta=eta, eta_schedule="const",
                                                       horizon=a.horizon, beta=0.0)   # beta 0: mu frozen
            GuaranteeEnvP1.BUDGET = None if unlimited else float(a.budget)
            GuaranteeEnvP1.MODE = "none" if unlimited else "guarantee"
            print("=" * 70)
            print(f"{label}  budget={a.budget}  run {r + 1}/{a.repeats}")
            print("=" * 70)
            P.run_questions(agent, memory, env, csv, a.batch_size, desc=label)
        else:
            print(f"{label} run {r}: using existing {csv}")
        rows.append(summarize(csv, label, r))

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, "summary_all_runs.csv"), index=False)
    g = runs.drop(columns="run").groupby("method", sort=False)
    summary = g.mean()
    summary.insert(1, "acc_std", g.acc.std(ddof=0).values)
    summary.insert(0, "n_runs", g.size().values)
    summary = summary.reset_index()
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== Phase 1 guaranteed budget, {a.method}, budget {a.budget}, T = {a.horizon} "
          f"({os.path.basename(a.model)}) ===")
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
