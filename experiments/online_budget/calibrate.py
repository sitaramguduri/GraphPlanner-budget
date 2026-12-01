"""Calibration for online score adjustment (Design.md section 4). Training questions only.

Pass 1 (policy): the frozen policy, no budget, on --per_task questions per task.
    -> C_ref (median cost of one call), avg workflow length, z0 gaps, mu for the models it uses.
Pass 2 (probe): a fixed workflow with each of the 5 models in every role
    (planner at the root -> executor on each sub-question -> summarizer -> final answer)
    on --probe_per_task questions per task.
    -> mu and output bounds for models the policy rarely uses.

Output: <out_dir>/calibration.json (+ per-call CSVs). Re-running reuses finished passes.

  python experiments/online_budget/calibrate.py \
      --model ~/storage/graphplanner/checkpoints/dynamic_local_v1_best_model.pth \
      --out_dir ~/storage/graphplanner/online/v1/calib
A policy trained with environment changes (v16) must be calibrated with the same flags:
      --max_tokens 1024 --full_task_context 1 --require_plan_first 1
(the output bound O_m is then measured at the 1024-token limit).
"""
import argparse
import copy
import json
import math
import os
from multiprocessing.dummy import Pool as ThreadPool

import numpy as np
import pandas as pd
from tqdm import tqdm

import common as C  # sets sys.path and imports the repo
from online_env import OnlineEnv
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "collapse_fix"))
import env_changes as EC  # noqa: E402  (v16: --max_tokens 1024 --full_task_context 1 --require_plan_first 1)


def sample_questions(train_file, per_task, seed, path):
    df = pd.read_csv(train_file)
    out = (df.groupby("task_name", group_keys=False)
             .apply(lambda g: g.sample(min(per_task, len(g)), random_state=seed)))
    out.to_csv(path, index=False)
    return path


def steps_from_csv(csv_path, source):
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        for s in json.loads(r.steps):
            rows.append({**s, "task_name": r.task_name, "query_id": r.query_id, "source": source})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ probe pass
def probe_action(env, llm):
    """Fixed workflow with one model: plan at the root, execute sub-questions, summarize, answer."""
    mask, node = env.action_mask, env.current_node
    want = None
    if node["depth"] == 0 and node["status"] == "pending" and not node["planned"]:
        want = "planner"
    elif any(mask[a] and env.action_map[a]["role"] == "summarizer" for a in env.action_map):
        want = "summarizer"
    else:
        want = "executor"
    for a, info in env.action_map.items():
        if mask[a] and info["role"] == want and info["llm"] == llm:
            return a
    for a, info in env.action_map.items():   # fallback: any valid action with this model
        if mask[a] and info["llm"] == llm:
            return a
    raise RuntimeError(f"no valid action for {llm}")


def probe_one(job):
    env, llm = job
    for _ in range(20):
        _, done, *_ = env.next_step(probe_action(env, llm))
        if done:
            break
    return [{**s, "task_name": env.current_query["task_name"],
             "query_id": env.current_query["query.id"], "source": "probe"} for s in env.online_log]


def run_probe(questions, threads):
    OnlineEnv.CTRL, OnlineEnv.BUDGET, OnlineEnv.MODE = None, None, "none"
    env = OnlineEnv(query_file=questions, test_query_file=questions, llm_file=C.LLM_FILE,
                    agent_file=C.AGENT_FILE, max_planner_calls=2, device=C.T.device)
    env.enable_test_mode()
    n = len(env.test_query_data)
    jobs = []
    for llm in env.llm_data:
        env.current_test_index = 0
        for _ in range(n):
            env.reset()
            jobs.append((copy.copy(env), llm))
    rows = []
    with ThreadPool(threads) as pool:
        for r in tqdm(pool.imap_unordered(probe_one, jobs), total=len(jobs), desc="Probe", ncols=100):
            rows.extend(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ statistics
def calibration_stats(policy_steps, probe_steps, policy_results, max_tokens=512, margin=1.1,
                      long_min=256, min_long=10, bound_rule="at_limit"):
    allsteps = pd.concat([policy_steps, probe_steps], ignore_index=True)
    mu = allsteps.groupby(["llm", "role"]).n_out.mean()
    # Output bound (Design 3.3, revised): only outputs that can reach the 512 limit matter, and
    # short outputs (e.g. a few lines of indented code) have much higher GPT-2/model ratios
    # than long ones. So the ratio is the max over LONG outputs (>= long_min model tokens);
    # a model with fewer than min_long long outputs uses the max over all models' long outputs.
    s = allsteps[allsteps.n_out_model.fillna(0) >= long_min].copy()
    s["ratio"] = s.n_out / s.n_out_model
    pooled = float(s.ratio.max()) if len(s) else 1.5
    per_model = s.groupby("llm").ratio.agg(["max", "size"])
    ratio = {m: (float(per_model.loc[m, "max"]) if m in per_model.index and per_model.loc[m, "size"] >= min_long
                 else pooled) for m in allsteps.llm.unique()}
    out_bound = {m: math.ceil(max_tokens * ratio[m] * margin) for m in allsteps.llm.unique()}
    # "at_limit" (default): O_m is the answer length assumed in the worst-case cost. Answers are
    # never cut in online runs, so O_m must cover what the 512-token request limit allows. Use the
    # longest output actually seen at the 512-token limit (GPT-2 tokens) x margin, per model if it
    # hit the limit >= min_long times, else the max over all models.
    hits = allsteps[allsteps.finish_reason == "length"].groupby("llm").n_out.agg(["max", "size"])
    if bound_rule == "at_limit" and len(hits):
        pooled_hit = float(hits["max"].max())
        out_bound = {m: math.ceil((float(hits.loc[m, "max"]) if m in hits.index and hits.loc[m, "size"] >= min_long
                                   else pooled_hit) * margin) for m in allsteps.llm.unique()}
    gaps = policy_steps.z0_gap.dropna()
    return {
        "mu": {f"{m}|{r}": float(v) for (m, r), v in mu.items()},
        "out_bound": out_bound,
        "c_ref": float(policy_steps.cost.median()),
        "avg_len": float(policy_results.episode_length.mean()),
        "avg_workflow_cost": float(policy_results.cost.mean()),
        "policy_accuracy": float(policy_results.reward.mean()),
        "z0_gap_quantiles": {q: float(gaps.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(gaps) else {},
        "token_ratio_used": ratio,
        "long_outputs_per_model": {m: int(v) for m, v in per_model["size"].items()},
        "max_gpt2_tokens_at_limit": {m: int(v) for m, v in
                                     allsteps[allsteps.finish_reason == "length"].groupby("llm").n_out.max().items()},
        "hit_512": {m: int(v) for m, v in allsteps.assign(hit=allsteps.finish_reason == "length")
                    .groupby("llm").hit.sum().items()},
        "n_calls": {f"{m}|{r}": int(v) for (m, r), v in allsteps.groupby(["llm", "role"]).size().items()},
        "max_tokens": max_tokens, "margin": margin, "bound_rule": bound_rule,
        "out_bound_long_ratio_rule": {m: math.ceil(max_tokens * ratio[m] * margin) for m in allsteps.llm.unique()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--train_file", default=os.path.join(C.REPO, "data/router_data_train.csv"))
    p.add_argument("--per_task", type=int, default=20)
    p.add_argument("--probe_per_task", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test_batch_size", type=int, default=128)
    p.add_argument("--probe_threads", type=int, default=64)
    p.add_argument("--gnn_backbone", default="dblayer")
    p.add_argument("--llm_file", default=None,
                   help="model config (default: the 5-model config used to train v1-v4-bs8)")
    p.add_argument("--bound_rule", choices=["at_limit", "long_ratio"], default="at_limit",
                   help="output bound O_m: longest output seen at the 512 limit (default) or long-output token ratio")
    EC.add_args(p)      # the environment changes the policy was trained with (must match training)
    a = p.parse_args()
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    C.set_llm_file(a.llm_file)
    C.setup()
    print(f"Environment changes: {EC.apply_from_args(a) or 'none (original environment)'}")   # after setup()
    limit = a.max_tokens or 512

    questions = sample_questions(a.train_file, a.per_task, a.seed, os.path.join(out, "calib_questions.csv"))
    probe_q = sample_questions(a.train_file, a.probe_per_task, a.seed + 1, os.path.join(out, "probe_questions.csv"))

    # Pass 1: frozen policy, no budget
    policy_csv = os.path.join(out, "policy_results.csv")
    if not os.path.exists(policy_csv):
        OnlineEnv.CTRL, OnlineEnv.BUDGET, OnlineEnv.MODE = None, None, "none"
        agent, memory = C.load_policy(a.model, a.gnn_backbone)
        print(f"Pass 1 (policy, no budget): {questions}")
        C.run_test(agent, memory, questions, policy_csv, a.test_batch_size)
    policy_results = pd.read_csv(policy_csv)
    policy_steps = steps_from_csv(policy_csv, "policy")
    policy_steps.to_csv(os.path.join(out, "policy_steps.csv"), index=False)

    # Pass 2: probe every model in every role
    probe_csv = os.path.join(out, "probe_steps.csv")
    if not os.path.exists(probe_csv):
        print(f"Pass 2 (probe, every model x {a.probe_per_task} questions/task)")
        run_probe(probe_q, a.probe_threads).to_csv(probe_csv, index=False)
    probe_steps = pd.read_csv(probe_csv)

    stats = calibration_stats(policy_steps, probe_steps, policy_results, max_tokens=limit, bound_rule=a.bound_rule)
    # S for run_requestlevel.py --summ_reserve: median summarizer cost per call (policy pass)
    summ = policy_steps[policy_steps.role == "summarizer"].cost
    stats["summ_reserve_median"] = float(summ.median()) if len(summ) else None
    stats["env_changes"] = {k: v for k, v in vars(a).items()
                            if k in ("max_tokens", "full_task_context", "require_plan_first")}

    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(stats, f, indent=2)

    pd.set_option("display.width", 200)
    print("\n=== Calibration ===")
    print(f"policy accuracy (calib questions): {100 * stats['policy_accuracy']:.1f}%   "
          f"avg calls {stats['avg_len']:.2f}   avg cost {stats['avg_workflow_cost']:.1f}   "
          f"C_ref (median call cost) {stats['c_ref']:.1f}")
    mu = pd.Series(stats["mu"]).rename("mu").to_frame()
    mu["calls"] = pd.Series(stats["n_calls"])
    print("\nmu = mean output length (GPT-2 tokens) per model|role:\n" + mu.round(1).to_string())
    print("\noutput bound O_m (GPT-2 tokens):", stats["out_bound"])
    print("GPT-2/model token ratio used (long outputs):", {k: round(v, 3) for k, v in stats["token_ratio_used"].items()})
    print("long outputs per model:", stats["long_outputs_per_model"])
    print("max GPT-2 tokens of outputs that hit 512:", stats["max_gpt2_tokens_at_limit"])
    print("calls that hit the 512 limit:", stats["hit_512"])
    print("z0 gap (top1 - top2 log-prob) quantiles:", {k: round(v, 2) for k, v in stats["z0_gap_quantiles"].items()})
    print(f"median summarizer cost per call (use as run_requestlevel.py --summ_reserve): "
          f"{stats['summ_reserve_median']}")
    print(f"\nSaved: {os.path.join(out, 'calibration.json')}")


if __name__ == "__main__":
    main()
