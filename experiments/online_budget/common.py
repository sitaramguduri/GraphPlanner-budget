"""Shared setup for calibrate.py and run_online.py.

`setup()` patches the original test loop (train.test_agent_on_dataset) to use OnlineEnv
and `online_subprocess`, without editing any file in router_planner/.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import router_planner.dynamic_router.train as T  # noqa: E402
import llm_calls as LC  # noqa: E402
from online_env import OnlineEnv  # noqa: E402

LLM_FILE = os.path.join(REPO, "config/llm_descriptions_with_embeddings.json")
AGENT_FILE = os.path.join(REPO, "config/agent_roles_with_embeddings.json")


def set_llm_file(path):
    """Use another model config (e.g. config/llm_descriptions_paper7.json) for this process."""
    global LLM_FILE
    if path:
        LLM_FILE = os.path.abspath(os.path.expanduser(path))


def _config_models(llm_file=None):
    """Same model slice as Env_route.__init__."""
    with open(llm_file or LLM_FILE) as f:
        d = json.load(f)
    items = list(d.items())
    return dict(items[:3] + items[4:-8]) if len(items) > 10 else dict(items)


def prices_from_config(llm_file=None):
    return {m: (float(v["input_price"]), float(v["output_price"])) for m, v in _config_models(llm_file).items()}


def served_names(llm_file=None):
    """Config key -> model name sent to vLLM (what llm_calls sees)."""
    return {m: v["model"] for m, v in _config_models(llm_file).items()}


def policy_logprobs(agent, state, local_tables, his_tables, his_index, mask):
    """z0 = log pi_theta0(a|s), masked and renormalized exactly like RouteAgent.select_action."""
    mask_t = torch.tensor(mask, dtype=torch.float32, device=agent.device)
    probs = agent.policy_old(state, local_tables, his_tables, his_index, mask_t)
    probs = probs * mask_t.to(probs.device)
    probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)
    return torch.log(probs.flatten() + 1e-12).cpu().numpy()


def online_subprocess(request):
    """One test question, with the controller choosing each action (replaces the original loop)."""
    agent, env = request["agent"], request["test_env"]
    state, action_mask, his_index = request["state"], request["action_mask"], request["his_index"]
    qe, le = request["query_id_embed"], request["LLM_role_id_embed"]
    his_tables = {"memory_table": request["his_memory_table"], "query_table": qe, "LLM_table": le}
    local_tables = {"memory_table": request["local_memory_table"], "query_table": qe, "LLM_table": le}
    query_info = dict(getattr(env, "current_query", {}) or {})
    reward, trajectory = 0.0, []

    with torch.no_grad():
        state = torch.stack([state]).to(T.device)
        for _ in range(request["max_timesteps"]):
            hi = torch.tensor(his_index).to(T.device)
            z0 = policy_logprobs(agent, state, local_tables, his_tables, hi, action_mask)
            kind, a = env.decide(z0, action_mask)
            if kind == "force":
                env.force_finish()
                action_mask, state = env.action_mask, torch.stack([env.state]).to(T.device)
                z0 = policy_logprobs(agent, state, local_tables, his_tables, hi, action_mask)
                kind, a = env.decide(z0, action_mask)
            if kind == "fail":
                env.failed = True
                break
            info = env.action_map[a]
            trajectory.append(f"{info['role']}:{info['llm']}")
            next_state, done, _, r, _, local_mem, his_index, action_mask = env.next_step(a)
            local_tables = {"memory_table": local_mem, "query_table": qe, "LLM_table": le}
            reward += r
            state = torch.stack([next_state]).to(T.device)
            if done:
                break

    budget = env.BUDGET
    return {
        "reward": 0.0 if env.failed else reward,
        "episode_length": env.n_calls,
        "cost": env.spent,
        "task_name": query_info.get("task_name", "unknown"),
        "query_id": query_info.get("query.id"),
        "trajectory": " -> ".join(trajectory),
        "failed": env.failed,
        "forced": env.forced_at is not None,
        "forced_at": env.forced_at,
        "over_budget": budget is not None and env.spent > budget + 1e-6,
        "n_switched": env.n_switched,
        "n_paced": getattr(env, "n_paced", None),                 # pacing check: calls where actions were removed
        "n_pace_fallback": getattr(env, "n_pace_fallback", None), # calls where nothing fit (cheapest taken)
        "n_over_bound": sum(1 for s in env.online_log if s.get("over_bound")),
        "first_plan_forced": any(s.get("first_plan_forced") for s in env.online_log),
        "answer_from": getattr(env, "answer_from", None),   # cut mode: "summarizer" if the summary was scored
        "lam_final": env.lam,
        "budget": budget,
        "steps": json.dumps(env.online_log),
        "latency_s": 0.0, "router_s": 0.0,   # fields test_agent_on_dataset expects
    }


def setup():
    """Patch the original test loop; returns the train module."""
    LC.install()
    T.Env_route = OnlineEnv
    T.test_agent_on_dataset_subprocess = online_subprocess
    os.chdir(REPO)
    return T


def run_test(agent, memory, questions, results_path, batch_size=128):
    cache = getattr(agent.policy_old.his_dbl, "_history_cache", None)
    if cache is not None:
        cache.clear()   # new run: tables are rebuilt by test_agent_on_dataset
    with torch.no_grad():
        return T.test_agent_on_dataset(
            agent=agent, test_query_file=questions, llm_file=LLM_FILE, agent_file=AGENT_FILE,
            max_planner_calls=2, max_timesteps=500, batch_size=batch_size,
            his_memory=memory, results_path=results_path)


def enable_history_cache(agent):
    """Speed-up, exact: cache the policy's history-table pass (PolicyNetwork.his_dbl).

    At test time the history memory, query table and LLM table are fixed, so his_dbl returns
    the same result on every step of every question, but the original code recomputes it each
    time (thousands of memory entries, Python loops, holds the GIL). The cache is keyed by the
    identity of the three table objects; the objects are kept alive in the cache so an id is
    never reused. Inference only (no gradients).
    """
    import threading
    dbl = agent.policy_old.his_dbl
    orig = dbl.forward
    cache, lock = {}, threading.Lock()

    def forward(tables, reduce="mean"):
        objs = (tables.get("memory_table"), tables.get("query_table"), tables.get("LLM_table"))
        key = tuple(id(o) for o in objs) + (reduce,)
        hit = cache.get(key)
        if hit is not None:
            return hit[1]
        with lock:
            hit = cache.get(key)
            if hit is None:
                with torch.no_grad():
                    hit = cache[key] = (objs, orig(tables, reduce=reduce))
        return hit[1]

    dbl.forward = forward
    dbl._history_cache = cache
    return cache


def load_policy(model_path, gnn_backbone="dblayer", history_cache=True):
    agent, memory = T.load_best_model_with_memory(os.path.expanduser(model_path), gnn_backbone=gnn_backbone)
    if history_cache:
        enable_history_cache(agent)
    return agent, memory
