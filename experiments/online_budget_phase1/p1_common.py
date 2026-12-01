"""Shared setup for calibrate_p1.py and run_online_p1.py (Phase 1, fixed workflow).

Reuses from the Phase-2 online code (experiments/online_budget/), unchanged:
  llm_calls.py  (dry-run prompt lengths, usage of each call, fast GPT-2 token counts)
  controller.py (cost estimates, choice rule, lambda update)
and from the Phase-1 wrapper (experiments/phase1/p1_lib.py): the policy fix (FIX 1) and the
history-table cache. Nothing in router_planner/ is edited; the patches below live in this process.
"""
import copy
import json
import os
import pickle
import sys
from multiprocessing.dummy import Pool as ThreadPool

import pandas as pd
import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(REPO, "experiments", "online_budget"), os.path.join(REPO, "experiments", "phase1"), REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(REPO)

import router_planner.static_router.route_env as SRE  # noqa: E402
import router_planner.static_router.train as S  # noqa: E402
import llm_calls as LC  # noqa: E402
import p1_lib  # noqa: E402
import p1_env_changes as P1E  # noqa: E402  (Phase-1 environment fixes, experiments/phase1/)
from online_env_p1 import OnlineEnvP1  # noqa: E402

AGENT_FILE = os.path.join(REPO, "config/agent_roles_with_embeddings.json")
DEFAULT_LLM_FILE = os.path.join(REPO, "config/llm_descriptions_paper8.json")

p1_lib.install_policy_fix()
SRE.model_prompting = LC._prompting    # all Phase-1 env LLM calls go through llm_calls


def apply_env_changes(a):
    """The environment fixes the policy was trained with (train_phase1.py flags). Call after import
    (it wraps the llm_calls prompting installed above) and before building any env."""
    return P1E.apply_from_args(a)


def padded_llm_file(llm_file, out_dir):
    """The Phase-1 env keeps items[:-5]; append 5 placeholders so it keeps exactly llm_file's models."""
    with open(llm_file) as f:
        pool = json.load(f)
    last = next(reversed(pool.values()))
    padded = dict(pool, **{f"__pad{i}__": last for i in range(5)})
    path = os.path.join(out_dir, "llm_pool_padded.json")
    with open(path, "w") as f:
        json.dump(padded, f)
    return path


def make_env(questions, llm_file, width, depth):
    env = OnlineEnvP1(query_file=questions, test_query_file=questions, llm_file=llm_file,
                      agent_file=AGENT_FILE, width=width, depth=depth, device=S.device)
    env.enable_test_mode()
    return env


def load_policy(model_path, gnn_backbone="dblayer"):
    """Checkpoint written by experiments/phase1/train_phase1.py (<name>_best.pt + _memory.pkl)."""
    path = os.path.expanduser(model_path)
    agent = S.RouteAgent(embed_dim=768, candidate_embed_dim=768 * 2, hidden_dim=32, buffer_size=100,
                         device=S.device, gnn_backbone=gnn_backbone)
    ck = torch.load(path, map_location=agent.device)
    agent.policy.load_state_dict(ck["policy"])
    agent.policy_old.load_state_dict(ck["policy_old"])
    agent.value.load_state_dict(ck["value"])
    agent.eval()
    p1_lib.cache_history_pass(agent.policy_old.his_dbl)
    memory = S.MemoryTable()
    with open(path.replace(".pt", "_memory.pkl"), "rb") as f:
        memory.his_memory_table = pickle.load(f)
    return agent, memory


def policy_logprobs(agent, state, local_tables, his_tables, his_index):
    """z0 = log pi_theta0(model | state) for the current role (what select_action samples from)."""
    probs = agent.policy_old(state, local_tables, his_tables, his_index)
    return torch.log(probs.flatten() + 1e-12).cpu().numpy()


def policy_chooser(env, z0):
    return env.decide(z0)


def fixed_model_chooser(model_index):
    def choose(env, z0):
        env.decide(z0)              # MODE "none": only records the frozen choice
        return "act", model_index
    return choose


def run_one(req):
    agent, env, choose = req["agent"], req["env"], req["choose"]
    qe, le = req["qe"], req["le"]
    his_tables = {"memory_table": req["his"], "query_table": qe, "LLM_table": le}
    local_tables = {"memory_table": req["lm"], "query_table": qe, "LLM_table": le}
    state, his_index = torch.stack([req["state"]]).to(S.device), req["hi"]
    reward, trajectory = 0.0, []
    with torch.no_grad():
        for _ in range(200):
            z0 = policy_logprobs(agent, state, local_tables, his_tables, P1E.role_of(env, his_index))
            kind, a = choose(env, z0)
            if kind == "force":
                env.force_finish()
                his_index, state = env.his_index, torch.stack([env.state]).to(S.device)
                z0 = policy_logprobs(agent, state, local_tables, his_tables, P1E.role_of(env, his_index))
                kind, a = choose(env, z0)
            if kind == "fail":
                env.failed = True
                break
            trajectory.append(f"{env.phase}:{env.action_map[a]['llm']}")
            nxt, done, _, r, _, lm, his_index = env.next_step(a)
            local_tables = {"memory_table": lm, "query_table": qe, "LLM_table": le}
            reward += r
            state = torch.stack([nxt]).to(S.device)
            if done:
                break
    q, budget = env.current_query, env.BUDGET
    return {
        "reward": 0.0 if env.failed else reward,
        "episode_length": env.n_calls,
        "cost": env.spent,
        "task_name": q.get("task_name"),
        "query_id": q.get("query.id"),
        "trajectory": " -> ".join(trajectory),
        "failed": env.failed,
        "forced": env.forced_at is not None,
        "forced_at": env.forced_at,
        "over_budget": budget is not None and env.spent > budget + 1e-6,
        "n_switched": env.n_switched,
        "n_paced": getattr(env, "n_paced", None),                 # pacing check: calls where models were removed
        "n_pace_fallback": getattr(env, "n_pace_fallback", None), # calls where nothing fit (cheapest taken)
        "n_over_bound": sum(1 for s in env.online_log if s.get("over_bound")),
        "first_plan_forced": any(s.get("first_plan_forced") for s in env.online_log),
        "lam_final": env.lam,
        "budget": budget,
        "steps": json.dumps(env.online_log),
        "answer_from": getattr(env, "answer_from", None),   # hard cut: role of the scored answer if cut
    }


def run_questions(agent, memory, env, out_csv=None, batch_size=128, choose=policy_chooser, desc="Questions"):
    """Each question of env's test set once, batch_size questions in parallel (one thread each)."""
    his = memory.get_table()
    n = len(env.test_query_data)
    env.current_test_index = 0
    records = []
    for ii in tqdm(range(0, n, batch_size), desc=desc):
        reqs = []
        for _ in range(ii, min(ii + batch_size, n)):
            st, _emb, qe, le, lm, hi = env.reset()
            reqs.append({"agent": agent, "env": copy.copy(env), "choose": choose, "state": st,
                         "qe": qe, "le": le, "lm": lm, "hi": hi, "his": his})
        with ThreadPool(len(reqs)) as pool:
            records.extend(pool.imap_unordered(run_one, reqs))
    df = pd.DataFrame(records)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df
