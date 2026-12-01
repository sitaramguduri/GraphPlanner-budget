"""Calibration for Phase-1 online score adjustment. Training questions only.

Pass 1 (policy): the frozen Phase-1 policy, no budget, on --per_task questions per task.
    -> C_ref (median cost of one call), average workflow cost, z0 gaps, mu for the models it uses.
Pass 2 (probe): the same fixed workflow with one model in every step, for each model in the
    pool, on --probe_per_task questions per task.
    -> mu and output bounds O_m for models the policy rarely uses.
The statistics are computed by the Phase-2 function (online_budget/calibrate.py,
calibration_stats), so both phases use the same rules (O_m = 1.1 x longest answer at the 512 limit).

Output: <out_dir>/calibration.json (+ per-call CSVs). Re-running reuses finished passes.

  source scripts/paper8_env.sh
  python experiments/online_budget_phase1/calibrate_p1.py \
      --model ~/storage/graphplanner/checkpoints_p1_d2w2_paper8_ent01_bs8/p1_d2w2_paper8_ent01_bs8_best.pt \
      --llm_file config/llm_descriptions_paper8.json --width 2 --depth 2 \
      --out_dir ~/storage/graphplanner/online_p1/d2w2_paper8/calib
"""
import argparse
import json
import os

import pandas as pd

import p1_common as P  # sets sys.path, patches the Phase-1 env and policy
from online_env_p1 import OnlineEnvP1
from calibrate import calibration_stats, sample_questions   # Phase-2 calibration (unchanged)


def steps_of(df, source):
    rows = []
    for _, r in df.iterrows():
        for s in json.loads(r.steps):
            rows.append({**s, "task_name": r.task_name, "query_id": r.query_id, "source": source})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Phase-1 checkpoint (<name>_best.pt) from train_phase1.py")
    p.add_argument("--llm_file", default=P.DEFAULT_LLM_FILE)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--train_file", default=os.path.join(P.REPO, "data/router_data_train.csv"))
    p.add_argument("--per_task", type=int, default=20)
    p.add_argument("--probe_per_task", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--gnn_backbone", default="dblayer")
    p.add_argument("--policy_only", type=int, default=0,
                   help="1 = pass 1 only: policy_steps.csv + calibration_policy.json with the median "
                        "summarizer cost (the hard-cut reserve); the probe pass is for the online method")
    P.P1E.add_args(p)    # environment fixes the policy was trained with (train_phase1.py flags)
    a = p.parse_args()
    print(f"Environment changes: {P.apply_env_changes(a) or 'none (original Phase-1 env)'}")
    env_changes = {k: getattr(a, k) for k in ("max_tokens", "full_task_context", "summarizer_role")}
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    llm_file = P.padded_llm_file(a.llm_file, out)

    questions = sample_questions(a.train_file, a.per_task, a.seed, os.path.join(out, "calib_questions.csv"))
    probe_q = sample_questions(a.train_file, a.probe_per_task, a.seed + 1, os.path.join(out, "probe_questions.csv"))
    OnlineEnvP1.CTRL, OnlineEnvP1.BUDGET, OnlineEnvP1.MODE = None, None, "none"
    agent, memory = P.load_policy(a.model, a.gnn_backbone)

    # Pass 1: frozen policy, no budget
    policy_csv = os.path.join(out, "policy_results.csv")
    if not os.path.exists(policy_csv):
        print(f"Pass 1 (policy, no budget): {questions}")
        env = P.make_env(questions, llm_file, a.width, a.depth)
        P.run_questions(agent, memory, env, policy_csv, a.batch_size, desc="Pass 1")
    policy_results = pd.read_csv(policy_csv)
    policy_steps = steps_of(policy_results, "policy")
    policy_steps.to_csv(os.path.join(out, "policy_steps.csv"), index=False)
    # hard-cut reserve (as Phase 2's summ_reserve_median): median cost of one summarizer call, policy pass
    summ = policy_steps[policy_steps.role == "summarizer"].cost
    summ_reserve = float(summ.median()) if len(summ) else None
    if a.policy_only:
        info = {"summ_reserve_median": summ_reserve, "summ_cost_by_llm": policy_steps[policy_steps.role == "summarizer"]
                .groupby("llm").cost.median().round(1).to_dict(),
                "policy_accuracy": float(policy_results.reward.mean()), "n_questions": len(policy_results),
                "avg_workflow_cost_median": float(policy_results.cost.median()), "env_changes": env_changes,
                "width": a.width, "depth": a.depth}
        with open(os.path.join(out, "calibration_policy.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info, indent=2))
        print(f"median summarizer cost per call (hard-cut reserve): {summ_reserve}")
        return

    # Pass 2: one model in every step, for each model
    probe_csv = os.path.join(out, "probe_steps.csv")
    if not os.path.exists(probe_csv):
        env = P.make_env(probe_q, llm_file, a.width, a.depth)
        parts = []
        for idx, info in env.action_map.items():
            print(f"Pass 2 (probe): {info['llm']}")
            df = P.run_questions(agent, memory, env, None, a.batch_size,
                                 choose=P.fixed_model_chooser(idx), desc=f"Probe {info['llm']}")
            parts.append(steps_of(df, "probe"))
        pd.concat(parts, ignore_index=True).to_csv(probe_csv, index=False)
    probe_steps = pd.read_csv(probe_csv)

    stats = calibration_stats(policy_steps, probe_steps, policy_results, max_tokens=a.max_tokens or 512)
    stats["summ_reserve_median"] = summ_reserve
    stats["env_changes"] = env_changes
    stats["phase"] = 1
    stats["width"], stats["depth"] = a.width, a.depth
    stats["avg_workflow_cost_median"] = float(policy_results.cost.median())
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(stats, f, indent=2)

    pd.set_option("display.width", 200)
    print("\n=== Calibration (Phase 1) ===")
    print(f"policy accuracy (calib questions): {100 * stats['policy_accuracy']:.1f}%   "
          f"avg calls {stats['avg_len']:.2f}   avg cost {stats['avg_workflow_cost']:.1f} "
          f"(median {stats['avg_workflow_cost_median']:.1f})   C_ref (median call cost) {stats['c_ref']:.1f}")
    mu = pd.Series(stats["mu"]).rename("mu").to_frame()
    mu["calls"] = pd.Series(stats["n_calls"])
    print("\nmu = mean output length (GPT-2 tokens) per model|role:\n" + mu.round(1).to_string())
    print("\noutput bound O_m (GPT-2 tokens):", stats["out_bound"])
    print("calls that hit the 512 limit:", stats["hit_512"])
    print("z0 gap (top1 - top2 log-prob) quantiles:", {k: round(v, 2) for k, v in stats["z0_gap_quantiles"].items()})
    print(f"\nSaved: {os.path.join(out, 'calibration.json')}")


if __name__ == "__main__":
    main()
