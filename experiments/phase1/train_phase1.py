"""Phase 1 (fixed workflow, paper Table 2) training + testing, without editing the original code.

Runs router_planner/static_router/train.py (train_ppo) and adds what it lacks:
  * model pool from --llm_file as-is: the original keeps items[:-5] (the paper's 9 of the
    14-model config). We write a copy of --llm_file with 5 placeholder entries appended, so that
    slice keeps exactly the given pool.
  * checkpoints: best (highest running reward, the same rule as Phase 2) and final, each with
    its memory table. The original saves nothing.
  * a final test of the best checkpoint on --final_test_file: per-question CSV (task, score,
    cost, the LLM chosen at every step), per-domain table, test speed.
  * --entropy_coef --lr --k_epochs --gamma --seed (Phase-1 code defaults: 0 / 3e-4 / 4 / 0.99,
    the paper's values), and an exact speed-up (history cache, as in collapse_fix/train_fix.py).
  * <name>_timing.json and <name>_phase1_args.json in --save_dir.

  * fixes, all off by default (scripts/run_p1.sh turns them on):
      --snapshot_memory 1 --on_policy 1 --grad_clip 0.5          PPO fixes (as Phase 2 v15) + paper clip
      --full_task_context 1 --max_tokens 1024 --summarizer_role 1  environment (p1_env_changes.py)
      --cache_embeddings 1 (default)                              exact speed-up

Accepts all flags of static_router/train.py (--width, --depth, --batch_size, --max_episodes, ...).
Example (D2W2, 8-model paper pool, batch 8 x 125; first `source scripts/paper8_env.sh`):

  python experiments/phase1/train_phase1.py \
      --llm_file config/llm_descriptions_paper8.json --width 2 --depth 2 \
      --batch_size 8 --max_episodes 125 --buffer_size 88 --test_every_n_episodes 100000 \
      --test_query_file ~/storage/graphplanner/router_data_test_small.csv \
      --entropy_coef 0.01 --seed 0 \
      --save_dir ~/storage/graphplanner/checkpoints_p1_d2w2 --experiment_name p1_d2w2

Test an existing checkpoint only: add --max_episodes 0 --load_model <..._best.pt>.
"""
import argparse
import copy
import json
import os
import pickle
import random
import sys
import threading
import time
from multiprocessing.dummy import Pool as ThreadPool

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)

import router_planner.static_router.train as S  # noqa: E402
from p1_lib import cache_history_pass as _cache_history_pass, install_policy_fix  # noqa: E402
import p1_env_changes as P1E  # noqa: E402
from collections import deque  # noqa: E402

TASK_TO_DOMAIN = {"gsm8k": "Math", "math": "Math", "mbpp": "Code", "human_eval": "Code",
                  "commonsense_qa": "CS", "arc_challenge": "CS", "openbook_qa": "CS",
                  "natural_qa": "WK", "trivia_qa": "WK", "mmlu": "Popular", "gpqa": "Popular"}
DOMAIN_ORDER = ["Math", "Code", "CS", "WK", "Popular"]

# ---------------------------------------------------------------- extra flags
fp = argparse.ArgumentParser(add_help=False)
fp.add_argument("--save_dir", required=True)
fp.add_argument("--entropy_coef", type=float, default=None)
fp.add_argument("--lr", type=float, default=None)
fp.add_argument("--k_epochs", type=int, default=None)
fp.add_argument("--gamma", type=float, default=None)
fp.add_argument("--seed", type=int, default=None)
fp.add_argument("--history_cache", type=int, default=1)
fp.add_argument("--buffer_size", type=int, default=None,
                help="PPO buffer in steps (released: 100, a rolling window). Use >= batch_size x steps "
                     "per question (D2W2: 11, D1W3: 6), or older steps of the batch are dropped")
fp.add_argument("--final_test", type=int, default=1)
fp.add_argument("--final_test_file", default=os.path.join(REPO, "data/router_data_test.csv"))
fp.add_argument("--final_test_batch_size", type=int, default=128)
fp.add_argument("--load_model", default=None, help="with --max_episodes 0: checkpoint (.pt) to test")
fp.add_argument("--grad_clip", type=float, default=None, help="clip grad norm before each optimizer step (paper: 0.5)")
fp.add_argument("--snapshot_memory", type=int, default=0,
                help="PPO fix 1: each transition keeps the local memory table as it was when its action was "
                     "chosen (original: all steps share the finished table, which holds the final score)")
fp.add_argument("--on_policy", type=int, default=0,
                help="PPO fix 2: update on exactly the newest iteration's transitions, then empty the buffer "
                     "(original: rolling deque of the last 100 steps, never cleared)")
P1E.add_args(fp)    # --max_tokens --full_task_context --cache_embeddings --summarizer_role
FIX, REST = fp.parse_known_args()
sys.argv = [sys.argv[0]] + REST
ARGS = S.parse_args()
SAVE = os.path.expanduser(FIX.save_dir)
os.makedirs(SAVE, exist_ok=True)
NAME = ARGS.experiment_name
OVERRIDES = {k: getattr(FIX, k) for k in ("entropy_coef", "lr", "k_epochs", "gamma") if getattr(FIX, k) is not None}
STATE = {"agent": None, "memory": None, "best": -float("inf"), "best_episode": None,
         "num_updates": 0, "update_s": 0.0}


# ---------------------------------------------------------------- model pool
def padded_llm_file(llm_file):
    """Copy of llm_file + 5 placeholders, so the original items[:-5] keeps exactly llm_file's models."""
    with open(llm_file) as f:
        pool = json.load(f)
    last = next(reversed(pool.values()))
    padded = dict(pool)
    for i in range(5):
        padded[f"__pad{i}__"] = last
    path = os.path.join(SAVE, f"{NAME}_llm_pool_padded.json")
    with open(path, "w") as f:
        json.dump(padded, f)
    print(f"[phase1] model pool ({len(pool)}): {list(pool)}")
    return path


# ---------------------------------------------------------------- agent / memory patches
class Phase1Agent(S.RouteAgent):
    def __init__(self, *args, **kwargs):
        kwargs.update(OVERRIDES)
        if FIX.buffer_size:
            kwargs["buffer_size"] = FIX.buffer_size     # train_ppo passes 100
        super().__init__(*args, **kwargs)
        self._caches = [_cache_history_pass(self.policy_old.his_dbl)] if FIX.history_cache else []
        if FIX.on_policy:
            self.buffer = deque()                       # no cap: keep the whole iteration
        if FIX.grad_clip is not None:
            for opt, net in ((self.policy_optimizer, self.policy), (self.value_optimizer, self.value)):
                opt.step = self._clipped_step(opt.step, list(net.parameters()), FIX.grad_clip)
        STATE["agent"] = self

    @staticmethod
    def _clipped_step(step, params, max_norm):
        def clipped(*args, **kwargs):
            torch.nn.utils.clip_grad_norm_(params, max_norm)
            return step(*args, **kwargs)
        return clipped

    def is_buffer_full(self):
        if FIX.on_policy:                               # update after every iteration that collected anything
            return len(self.buffer) > 0
        return super().is_buffer_full()

    def clear_cache(self):
        for c in self._caches:
            c.clear()

    def update(self, *args, **kwargs):
        t, n_used = time.time(), len(self.buffer)
        out = super().update(*args, **kwargs)
        if FIX.on_policy:
            self.buffer.clear()                         # never re-use transitions in a later update
            if STATE["num_updates"] < 3:
                print(f"[phase1] on-policy update used {n_used} transitions (buffer cleared)", flush=True)
        STATE["update_s"] += time.time() - t
        STATE["num_updates"] += 1
        self.clear_cache()
        return out


class TrackedMemory(S.MemoryTable):
    def __init__(self):
        super().__init__()
        STATE["memory"] = self


S.RouteAgent = Phase1Agent
S.MemoryTable = TrackedMemory


# ---------------------------------------------------------------- bug fixes in the released Phase-1 code
# FIX 1 (static_router/network.py, PolicyNetwork.forward): the released code scores only one
# LLM, so the policy always picks LLM 0. The fix is in p1_lib.py (shared with the Phase-1
# online budget code); see its docstring.
install_policy_fix()


# FIX 2 (static_router/train.py, operate_global): each stored transition must carry the role index
# used to choose its action. The released code stores the index returned by env.next_step (the
# NEXT step's role), so the PPO update would score e.g. a planner's choice against the executor's
# LLMs. Same function as released except for that one line.
def _operate_global(request):
    agent, env, state = request["agent"], request["env"], request["state"]
    agent_llm_emb = request["agent_llm_emb"]
    query_id_embed, LLM_role_id_embed = request["query_id_embed"], request["LLM_role_id_embed"]
    local_memory_table, his_index = request["local_memory_table"], request["his_index"]
    his_memory_table, max_timesteps = request["his_memory_table"], request["max_timesteps"]
    memory_table_obj = request["memory_table_obj"]

    state = torch.stack([state]).to(S.device)
    his_tables = {"memory_table": his_memory_table, "query_table": query_id_embed, "LLM_table": LLM_role_id_embed}
    local_tables = {"memory_table": local_memory_table, "query_table": query_id_embed, "LLM_table": LLM_role_id_embed}
    episode_reward, episode_entropies, transitions = 0, [], []

    for t in range(max_timesteps):
        role_used = P1E.role_of(env, his_index)                 # FIX 2 (+ summarizer_role): role of this decision
        # PPO fix 1: the local memory table exactly as the policy sees it for this decision
        mem_seen = ({k: list(v) for k, v in local_tables["memory_table"].items()}
                    if FIX.snapshot_memory else None)
        action, log_prob, value, entropy = agent.select_action(
            state, local_tables, his_tables, role_used, greedy=False)
        episode_entropies.append(entropy)
        next_state, done, cost, reward, next_agent_llm_emb, local_memory_table, his_index = (
            env.next_step(action=action))
        next_state_tensor = torch.stack([next_state]).to(S.device)
        local_tables = {"memory_table": local_memory_table, "query_table": query_id_embed,
                        "LLM_table": LLM_role_id_embed}
        transitions.append((state, action, reward, log_prob, value, done,
                            mem_seen if FIX.snapshot_memory else local_memory_table, role_used))
        episode_reward += reward
        state = next_state_tensor
        agent_llm_emb = next_agent_llm_emb
        if done:
            break

    episode_length = t + 1
    if memory_table_obj is not None:
        update_record = {k: local_memory_table[k] for k in local_memory_table
                         if k in ["query.id", "LLM_role.id", "score", "cost", "n_i", "n_o"]}
        if update_record and any(len(v) > 0 if isinstance(v, list) else v is not None
                                 for v in update_record.values()):
            memory_table_obj.update(update_record)
    return {"reward": episode_reward, "entropy": episode_entropies,
            "transitions": transitions, "episode_length": episode_length}


S.operate_global = _operate_global


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(tag):
    agent, mem = STATE["agent"], STATE["memory"]
    torch.save({"policy": agent.policy.state_dict(), "policy_old": agent.policy_old.state_dict(),
                "value": agent.value.state_dict()}, os.path.join(SAVE, f"{NAME}_{tag}.pt"))
    with mem.lock:
        data = {k: list(v) for k, v in mem.his_memory_table.items()}
    with open(os.path.join(SAVE, f"{NAME}_{tag}_memory.pkl"), "wb") as f:
        pickle.dump(data, f)


def load_checkpoint(agent, path):
    ck = torch.load(path, map_location=agent.device)
    agent.policy.load_state_dict(ck["policy"])
    agent.policy_old.load_state_dict(ck["policy_old"])
    agent.value.load_state_dict(ck["value"])
    agent.clear_cache()
    mem = TrackedMemory()
    mp = path.replace(".pt", "_memory.pkl")
    if os.path.exists(mp):
        with open(mp, "rb") as f:
            mem.his_memory_table = pickle.load(f)
    return mem


# The original logs one dict per iteration (with running_reward) via wandb.log: use it to keep
# the best checkpoint, as Phase 2 does.
# wandb.init() rebinds wandb.log to the new run, so replacing wandb.log itself is lost at init
# (that is why earlier runs saved no _best.pt). Instead, the name `wandb` inside
# static_router.train points to this proxy; the wandb package itself is untouched.
class _WandbProxy:
    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def log(self, d, *a, **k):
        rr, ep = d.get("running_reward"), d.get("episode", -1)
        if rr is not None and ep is not None and ep >= 0 and STATE["agent"] is not None:
            if rr > STATE["best"]:
                STATE["best"], STATE["best_episode"] = rr, ep
                save_checkpoint("best")
                print(f"[phase1] best checkpoint saved: iteration {ep}, running reward {rr:.3f}", flush=True)
        return self._real.log(d, *a, **k)


S.wandb = _WandbProxy(S.wandb)


# ---------------------------------------------------------------- final test (per question)
def _one(req):
    agent, env = req["agent"], req["env"]
    qe, le = req["qe"], req["le"]
    his_tables = {"memory_table": req["his"], "query_table": qe, "LLM_table": le}
    local_tables = {"memory_table": req["lm"], "query_table": qe, "LLM_table": le}
    state, his_index = torch.stack([req["state"]]).to(S.device), req["hi"]
    reward, cost, traj, t0 = 0.0, 0.0, [], time.time()
    with torch.no_grad():
        for t in range(500):
            phase = env.phase
            action, _, _, _ = agent.select_action(state, local_tables, his_tables,
                                                  P1E.role_of(env, his_index), greedy=True)
            traj.append(f"{phase}:{env.action_map[action]['llm']}")
            nxt, done, c, r, _, lm, his_index = env.next_step(action=action)
            local_tables = {"memory_table": lm, "query_table": qe, "LLM_table": le}
            reward += r
            cost += c
            state = torch.stack([nxt]).to(S.device)
            if done:
                break
    q = env.current_query
    return {"reward": reward, "episode_length": t + 1, "cost": cost, "task_name": q.get("task_name"),
            "query_id": q.get("query.id"), "trajectory": " -> ".join(traj), "latency_s": time.time() - t0}


def final_test(agent, memory, llm_file, test_file, batch_size, out_csv):
    t0 = time.time()
    his = memory.get_table()
    env = S.Env_route(query_file=test_file, test_query_file=test_file, llm_file=llm_file,
                      agent_file=ARGS.agent_file, width=ARGS.width, depth=ARGS.depth, device=S.device)
    env.enable_test_mode()
    n = len(pd.read_csv(test_file))
    print(f"[phase1] final test on {n} questions ({test_file})")
    records = []
    for ii in tqdm(range(0, n, batch_size), desc="Testing Batches"):
        reqs = []
        for _ in range(ii, min(ii + batch_size, n)):
            st, _emb, qe, le, lm, hi = env.reset()
            reqs.append({"agent": agent, "env": copy.copy(env), "state": st, "qe": qe, "le": le,
                         "lm": lm, "hi": hi, "his": his})
        with torch.no_grad(), ThreadPool(len(reqs)) as pool:
            for r in tqdm(pool.imap_unordered(_one, reqs), total=len(reqs), desc="Processing", ncols=100):
                records.append(r)
    df = pd.DataFrame(records)
    df["domain"] = df.task_name.map(TASK_TO_DOMAIN).fillna("Other")
    df.to_csv(out_csv, index=False)
    wall = time.time() - t0

    print(f"{'Domain':<10}{'Acc':>8}{'Cost':>12}{'LLM calls':>12}")
    for d in DOMAIN_ORDER:
        g = df[df.domain == d]
        if len(g):
            print(f"{d:<10}{100 * g.reward.mean():>7.1f}%{g.cost.mean():>12.1f}{g.episode_length.mean():>12.2f}")
    nowk = df[df.domain != "WK"]
    print(f"Avg (queries) {100 * df.reward.mean():.1f}%   without WK {100 * nowk.reward.mean():.1f}%   "
          f"cost {df.cost.mean():.1f}   LLM calls {df.episode_length.mean():.2f}")
    steps = [s for tr in df.trajectory for s in tr.split(" -> ")]
    mix = pd.Series([s.split(":", 1)[1] for s in steps]).value_counts(normalize=True).round(3)
    print("LLM share over all steps:", mix.to_dict())
    print(f"Test wall time {wall / 60:.1f} min ({wall / n:.2f} s/question, batch {batch_size}); "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    print(f"Per-question results: {out_csv}")
    return {"acc": df.reward.mean(), "acc_no_wk": nowk.reward.mean(), "cost": df.cost.mean(),
            "calls": df.episode_length.mean(), "test_wall_min": wall / 60}


# ---------------------------------------------------------------- main
def main():
    if FIX.seed is not None:
        random.seed(FIX.seed)
        np.random.seed(FIX.seed)
        torch.manual_seed(FIX.seed)
        torch.cuda.manual_seed_all(FIX.seed)
    print(f"[phase1] environment changes: {P1E.apply_from_args(FIX) or 'none (original Phase-1 env)'}  "
          f"PPO fixes: snapshot_memory={FIX.snapshot_memory} on_policy={FIX.on_policy} grad_clip={FIX.grad_clip}")
    llm_file = padded_llm_file(ARGS.llm_file)
    with open(os.path.join(SAVE, f"{NAME}_phase1_args.json"), "w") as f:
        json.dump({**vars(ARGS), **{k: v for k, v in vars(FIX).items()}, "agent_overrides": OVERRIDES}, f, indent=2)
    print(f"[phase1] D{ARGS.depth}W{ARGS.width}  agent overrides: {OVERRIDES or 'none (Phase-1 defaults)'}  "
          f"seed={FIX.seed}  history_cache={FIX.history_cache}")

    t0 = time.time()
    if ARGS.max_episodes > 0:
        agent, _ = S.train_ppo(
            query_file=ARGS.query_file, llm_file=llm_file, agent_file=ARGS.agent_file,
            test_query_file=ARGS.test_query_file, width=ARGS.width, depth=ARGS.depth,
            embed_dim=ARGS.embed_dim, max_episodes=ARGS.max_episodes, max_timesteps=ARGS.max_timesteps,
            update_timestep=ARGS.update_timestep, wandb_project=ARGS.wandb_project,
            experiment_name=NAME, gpu_id=ARGS.gpu_id, test_every_n_episodes=ARGS.test_every_n_episodes,
            batch_size=ARGS.batch_size, test_batch_size=ARGS.test_batch_size,
            test_before_train=ARGS.test_before_train, gnn_backbone=ARGS.gnn_backbone)
        train_min = (time.time() - t0) / 60
        save_checkpoint("final")
        timing = {"experiment_name": NAME, "depth": ARGS.depth, "width": ARGS.width,
                  "batch_size": ARGS.batch_size, "iterations": ARGS.max_episodes,
                  "episodes": ARGS.max_episodes * ARGS.batch_size, "num_updates": STATE["num_updates"],
                  "total_training_min": train_min, "update_min": STATE["update_s"] / 60,
                  "rollout_min": train_min - STATE["update_s"] / 60,
                  "best_running_reward": STATE["best"], "best_iteration": STATE["best_episode"],
                  "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0}
        with open(os.path.join(SAVE, f"{NAME}_timing.json"), "w") as f:
            json.dump(timing, f, indent=2)
        print(f"[phase1] training done in {train_min:.1f} min; best running reward {STATE['best']:.3f} "
              f"at iteration {STATE['best_episode']}")
        best_path = os.path.join(SAVE, f"{NAME}_best.pt")
    else:
        agent = Phase1Agent(embed_dim=768, candidate_embed_dim=768 * 2, hidden_dim=32, buffer_size=100,
                            device=S.device, gnn_backbone=ARGS.gnn_backbone)
        best_path = os.path.expanduser(FIX.load_model) if FIX.load_model else None

    if FIX.final_test:
        if not best_path or not os.path.exists(best_path):
            raise SystemExit(f"no checkpoint to test: {best_path}")
        memory = load_checkpoint(agent, best_path)
        print(f"[phase1] testing {best_path} (memory entries: {len(memory.get_table()['query.id'])})")
        stats = final_test(agent, memory, llm_file, os.path.expanduser(FIX.final_test_file),
                           FIX.final_test_batch_size, os.path.join(SAVE, f"{NAME}_test.csv"))
        with open(os.path.join(SAVE, f"{NAME}_test_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
