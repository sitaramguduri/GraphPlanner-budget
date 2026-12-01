"""Dynamic-router training with anti-collapse options, without editing the original code.

Wraps router_planner/dynamic_router/train.py and accepts all of its flags, plus:

  --entropy_coef  F   entropy bonus in the PPO loss (code default 0.0)
  --lr            F   policy learning rate, value lr = 2x (code default 1e-4; paper 3e-4)
  --k_epochs      N   PPO epochs per update (code default 1; paper 4)
  --gamma         F   discount (code default 0.98; paper 0.99)
  --grad_clip     F   clip policy and value gradient norms (code: none; paper 0.5)
  --entropy_stop  F   stop after the first PPO update with mean policy entropy below F
                      (code: none; paper: "early stopping once policy entropy drops below a
                      threshold", value not given). The best checkpoint is still chosen by running reward.
  --seed          N   seeds python / numpy / torch (original code is unseeded)
  --snapshot_memory 0/1  PPO bug fix 1: each training step keeps the memory table as it was when
                      its action was chosen (original: all steps share the finished table, which
                      contains the final score = the reward)
  --on_policy     0/1 PPO bug fix 2: update on exactly the newest iteration's transitions, then
                      empty the buffer (original: last-50 deque, never cleared, stale re-use)
  --log_policy    0/1 at test time, save the policy's top-3 actions + probabilities per step
                      (shows preferences that greedy argmax hides)

With none of these flags it behaves exactly like the original train.py.

Example (paper Appendix C settings):
  python experiments/collapse_fix/train_fix.py <usual train.py flags> \
      --lr 3e-4 --k_epochs 4 --gamma 0.99 --grad_clip 0.5 --entropy_stop 0.1 --seed 0
Not reproduced: BF16 training and gradient checkpointing (memory/speed only).
"""
import argparse
import json
import os
import random
import sys
import threading
from collections import Counter, deque

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import router_planner.dynamic_router.train as T  # noqa: E402

# ---------------------------------------------------------------- extra flags
fix_parser = argparse.ArgumentParser(add_help=False)
fix_parser.add_argument("--entropy_coef", type=float, default=None)
fix_parser.add_argument("--lr", type=float, default=None)
fix_parser.add_argument("--k_epochs", type=int, default=None)
fix_parser.add_argument("--gamma", type=float, default=None)
fix_parser.add_argument("--seed", type=int, default=None)
fix_parser.add_argument("--grad_clip", type=float, default=None,
                        help="clip the policy and value gradient norm to this value (paper: 0.5; code: none)")
fix_parser.add_argument("--entropy_stop", type=float, default=None,
                        help="stop training after the first PPO update whose mean policy entropy is below "
                             "this (paper: early stop on an entropy threshold, value not given; code: none)")
fix_parser.add_argument("--log_policy", type=int, default=0)
fix_parser.add_argument("--history_cache", type=int, default=1,
                        help="1 = reuse the history-table pass within an iteration (exact speed-up)")
fix_parser.add_argument("--snapshot_memory", type=int, default=0,
                        help="1 = PPO bug fix 1: store, with each training step, a copy of the episode's "
                             "memory table AS IT WAS when the action was chosen. The original code stores "
                             "a reference to the one table the episode keeps appending to, so at update time "
                             "every step (incl. the empty-table first step) is re-scored with the finished "
                             "table, including the final answer's score (= the reward).")
fix_parser.add_argument("--on_policy", type=int, default=0,
                        help="1 = PPO bug fix 2: each update uses exactly the transitions of the newest "
                             "iteration, then empties the buffer (standard on-policy PPO, paper App. C). The "
                             "original keeps a deque of the last 50 transitions that is never cleared: old "
                             "transitions (with stale log-probs) are re-used in several updates, and an "
                             "iteration with > 50 steps loses its first ones.")
fix_parser.add_argument("--cache_embeddings", type=int, default=1,
                        help="1 = parse each stored query embedding (text in the CSV) once and reuse it (exact "
                             "speed-up). The original reset() re-parses all 5116 training embeddings with "
                             "ast.literal_eval for EVERY episode: ~4.3 s per episode, ~70 min of a 1000-episode run.")
fix_parser.add_argument("--max_tokens", type=int, default=None,
                        help="answer limit for every LLM call (original: 512). Workflow test: 1024 removes "
                             "most cut-off answers on planned routes (67%% -> 13%% of runs for Nemotron-49B)")
fix_parser.add_argument("--full_task_context", type=int, default=0,
                        help="1 = the planner and the sub-answerers get the FULL formatted task (answer options, "
                             "MBPP tests, format rules) as their 'Original query', instead of the bare question. "
                             "The final answerer is unchanged (it already gets the formatted task).")
fix_parser.add_argument("--require_plan_first", type=int, default=0,
                        help="1 = at the first step only planner actions are allowed (answering directly is "
                             "removed from M_0), in training AND test: every question is planned")
FIX, REST = fix_parser.parse_known_args()
sys.argv = [sys.argv[0]] + REST  # the original parser sees only its own flags

AGENT_OVERRIDES = {k: getattr(FIX, k) for k in ("entropy_coef", "lr", "k_epochs", "gamma")
                   if getattr(FIX, k) is not None}
TRAIN_CONTROLS = {k: getattr(FIX, k) for k in ("grad_clip", "entropy_stop") if getattr(FIX, k) is not None}
PPO_FIXES = {k: getattr(FIX, k) for k in ("snapshot_memory", "on_policy") if getattr(FIX, k)}
ENV_CHANGES = {k: getattr(FIX, k) for k in ("max_tokens", "full_task_context", "require_plan_first")
               if getattr(FIX, k)}

_tls = threading.local()  # per test thread: list of top-3 (action, prob) per step


def _action_labels():
    """Action index -> 'role:model', in route_env's order (roles x models of --llm_file)."""
    llm_file = next((REST[i + 1] for i, x in enumerate(REST[:-1]) if x == "--llm_file"), None)
    try:
        keys = list(json.load(open(os.path.join(REPO, llm_file) if llm_file else "")))
    except Exception:
        return {}
    if len(keys) > 10:                       # route_env keeps a 10-model subset of large files
        keys = keys[:3] + keys[4:-8]
    short = lambda k: k.replace("-instruct", "").replace("llama-3.3-nemotron-super-", "nemotron-").replace(
        "llama-3.1-nemotron-", "nemotron-").replace("llama3-chatqa-1.5-", "chatqa-").replace("-it", "")
    return {r * len(keys) + j: f"{role}:{short(k)}" for r, role in enumerate(["planner", "executor", "summarizer"])
            for j, k in enumerate(keys)}


ACTION_LABELS = _action_labels()
_iter_lock = threading.Lock()
_iter_stats = {"first": Counter(), "all": Counter()}   # training actions since the last update


def _cache_history_pass(dbl):
    """Exact speed-up for a DBLayer over the history tables (his_dbl of policy_old / value).

    Its output depends only on the network weights and the three table objects. During
    rollouts and tests (no gradients) the history table is a fixed snapshot (MemoryTable.get_table
    copies it) and the weights don't change until the next PPO update, so the result can be
    reused for every step. The cache is bypassed whenever gradients are on (the PPO update) and
    is cleared after every update (FixRouteAgent.update). Keyed by table identity; the tables are
    kept alive in the cache, so an id is never reused while cached.
    """
    orig, cache, lock = dbl.forward, {}, threading.Lock()

    def forward(tables, reduce="mean"):
        if torch.is_grad_enabled():
            return orig(tables, reduce=reduce)
        objs = (tables.get("memory_table"), tables.get("query_table"), tables.get("LLM_table"))
        key = tuple(id(o) for o in objs) + (reduce,)
        hit = cache.get(key)
        if hit is None:
            with lock:
                hit = cache.get(key)
                if hit is None:
                    hit = cache[key] = (objs, orig(tables, reduce=reduce))
        return hit[1]

    dbl.forward = forward
    return cache


class FixRouteAgent(T.RouteAgent):
    """RouteAgent with overridable PPO hyperparameters, optional prob logging and history cache."""

    def __init__(self, *args, **kwargs):
        kwargs.update(AGENT_OVERRIDES)
        super().__init__(*args, **kwargs)
        self._history_caches = []
        if FIX.history_cache:
            self._history_caches = [_cache_history_pass(self.policy_old.his_dbl),
                                    _cache_history_pass(self.value.his_dbl)]
        self.stop_training = False          # read by train.py after each update
        self._n_updates = 0
        if FIX.on_policy:
            self.buffer = deque()           # no 50-transition cap: keep the whole iteration
        if FIX.grad_clip is not None:       # clip before every optimizer step (paper: norm 0.5)
            for opt, net in ((self.policy_optimizer, self.policy), (self.value_optimizer, self.value)):
                opt.step = self._clipped_step(opt.step, list(net.parameters()), FIX.grad_clip)

    @staticmethod
    def _clipped_step(step, params, max_norm):
        def clipped(*args, **kwargs):
            torch.nn.utils.clip_grad_norm_(params, max_norm)
            return step(*args, **kwargs)
        return clipped

    def clear_history_cache(self):
        for c in self._history_caches:
            c.clear()

    def is_buffer_full(self):
        if FIX.on_policy:                   # update after every iteration that collected anything
            return len(self.buffer) > 0
        return super().is_buffer_full()

    def update(self, *args, **kwargs):
        n_used = len(self.buffer)
        out = super().update(*args, **kwargs)
        if FIX.on_policy:
            self.buffer.clear()             # on-policy: never re-use transitions in a later update
            if out != (0, 0, 0) and self._n_updates < 3:
                print(f"[train_fix] on-policy update used {n_used} transitions (buffer cleared)")
        self.clear_history_cache()          # weights changed: cached results are stale
        if out != (0, 0, 0):                # (0, 0, 0) = buffer not full, no update made
            self._n_updates += 1
            ent = out[2]
            print(f"[train_fix] update {self._n_updates}: policy entropy {ent:.4f}")
            self._print_action_mix()
            if FIX.entropy_stop is not None and ent < FIX.entropy_stop:
                print(f"[train_fix] entropy {ent:.4f} < {FIX.entropy_stop}: early stop")
                self.stop_training = True
        return out

    def _print_action_mix(self):
        """One line per update: what the router chose during the episodes since the last update.
        A collapse shows as one first-step action near 100% for many updates in a row."""
        with _iter_lock:
            first, allc = _iter_stats["first"], _iter_stats["all"]
            n_ep, n_steps = sum(first.values()), sum(allc.values())
            _iter_stats["first"], _iter_stats["all"] = Counter(), Counter()
        if not n_ep:
            return
        fmt = lambda c, n: ", ".join(f"{ACTION_LABELS.get(a, a)} {100 * k / n:.0f}%" for a, k in c.most_common(3))
        print(f"[train_fix] mix {self._n_updates}: {n_ep} episodes, {n_steps / n_ep:.1f} calls/episode | "
              f"first step: {fmt(first, n_ep)} | all calls: {fmt(allc, n_steps)}")

    def select_action(self, state_embeddings, local_tables, his_tables, his_index,
                      action_mask=None, greedy=False):
        snaps = getattr(_tls, "memory_snapshots", None)
        if snaps is not None and not greedy:
            # fix 1: the memory table as the policy sees it right now (rows of earlier steps only)
            snaps.append({k: list(v) for k, v in local_tables["memory_table"].items()})
        out = super().select_action(state_embeddings, local_tables, his_tables, his_index,
                                    action_mask=action_mask, greedy=greedy)
        if not greedy:                      # training: count actions for the per-iteration summary
            first = len(local_tables["memory_table"].get("score", [])) == 0
            with _iter_lock:
                _iter_stats["all"][out[0]] += 1
                if first:
                    _iter_stats["first"][out[0]] += 1
        log = getattr(_tls, "policy_log", None)
        if greedy and log is not None:
            # Recompute the masked distribution exactly as the parent does (no grad, cheap)
            with torch.no_grad():
                mask = action_mask
                if mask is not None and not isinstance(mask, torch.Tensor):
                    mask = torch.tensor(mask, dtype=torch.float32, device=self.device)
                probs = self.policy_old(state_embeddings, local_tables, his_tables, his_index, mask)
                if mask is not None:
                    probs = probs * mask.to(probs.device)
                    probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)
                probs = probs.flatten()
                top = torch.topk(probs, k=min(3, probs.numel()))
            log.append([(int(i), float(p)) for p, i in zip(top.values, top.indices)])
        return out


_orig_operate = T.operate_global
_orig_subprocess = T.test_agent_on_dataset_subprocess
_orig_test = T.test_agent_on_dataset


def operate_with_memory_snapshots(request):
    """Fix 1: run one training episode, then give each stored transition the memory-table copy
    taken when its action was chosen (instead of the shared, finished table). operate_global
    calls select_action exactly once per transition, in order."""
    _tls.memory_snapshots = []
    try:
        result = _orig_operate(request)
    finally:
        snaps, _tls.memory_snapshots = _tls.memory_snapshots, None
    trans = result["transitions"]
    if len(snaps) != len(trans):
        raise RuntimeError(f"snapshot_memory: {len(snaps)} snapshots for {len(trans)} transitions")
    # transition = (state, action, reward, log_prob, value, done, local_memory_table, his_index, mask)
    result["transitions"] = [t[:6] + (s,) + t[7:] for t, s in zip(trans, snaps)]
    return result


def subprocess_with_policy_log(request):
    _tls.policy_log = []
    try:
        record = _orig_subprocess(request)
    finally:
        steps, _tls.policy_log = _tls.policy_log, None
    amap = request["test_env"].action_map
    label = lambda i: f"{amap[i]['role']}:{amap[i]['llm']}"
    record["policy_top3"] = json.dumps([[(label(i), round(p, 3)) for i, p in s] for s in steps])
    has2 = bool(steps) and len(steps[0]) > 1
    record["top1_prob_first_step"] = steps[0][0][1] if steps else None
    record["top2_first_step"] = label(steps[0][1][0]) if has2 else None
    record["top2_prob_first_step"] = steps[0][1][1] if has2 else None
    return record


def test_with_policy_summary(*args, **kwargs):
    stats = _orig_test(*args, **kwargs)
    path = kwargs.get("results_path")
    if path and os.path.exists(path):
        df = pd.read_csv(path)
        if "top1_prob_first_step" in df:
            print("\nPolicy at the first step (what greedy argmax hides):")
            print(f"  mean prob of the chosen action: {df.top1_prob_first_step.mean():.3f}")
            first = df.trajectory.str.split(" -> ").str[0]
            summary = pd.DataFrame({"task": df.task_name, "top1": first, "top2": df.top2_first_step,
                                    "p2": df.top2_prob_first_step})
            print(summary.groupby("task").agg(
                top1=("top1", lambda s: s.value_counts().index[0]),
                top1_share=("top1", lambda s: s.value_counts(normalize=True).iloc[0]),
                top2=("top2", lambda s: s.value_counts().index[0]),
                mean_p2=("p2", "mean")).round(3).to_string())
    return stats


# ---------------------------------------------------------------- environment changes (v16)
# Shared with the test / budget tools (experiments/collapse_fix/env_changes.py), so a policy is
# always tested with the same changes it was trained with.
import router_planner.dynamic_router.route_env as RE  # noqa: E402  (same Env_route class train.py uses)
from router_planner.shared import utils as U  # noqa: E402
import env_changes as EC  # noqa: E402

EC.apply(max_tokens=FIX.max_tokens, full_task_context=FIX.full_task_context,
         require_plan_first=FIX.require_plan_first, cache_embeddings=FIX.cache_embeddings)

# ---------------------------------------------------------------- patch + run
T.RouteAgent = FixRouteAgent
if FIX.snapshot_memory:
    T.operate_global = operate_with_memory_snapshots
if FIX.log_policy:
    T.test_agent_on_dataset_subprocess = subprocess_with_policy_log
    T.test_agent_on_dataset = test_with_policy_summary

if FIX.seed is not None:
    random.seed(FIX.seed)
    np.random.seed(FIX.seed)
    torch.manual_seed(FIX.seed)
    torch.cuda.manual_seed_all(FIX.seed)

if __name__ == "__main__":
    print(f"[train_fix] agent overrides: {AGENT_OVERRIDES or 'none (code defaults)'}; "
          f"controls: {TRAIN_CONTROLS or 'none'}; PPO fixes: {PPO_FIXES or 'none'}; "
          f"env changes: {ENV_CHANGES or 'none'}; "
          f"seed={FIX.seed}; log_policy={FIX.log_policy}")
    # Record the fix settings next to the checkpoints
    save_dir = next((REST[i + 1] for i, x in enumerate(REST[:-1]) if x == "--save_dir"), None)
    name = next((REST[i + 1] for i, x in enumerate(REST[:-1]) if x == "--experiment_name"), "run")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, f"{name}_fix_args.json"), "w") as f:
            json.dump({**AGENT_OVERRIDES, **TRAIN_CONTROLS, **PPO_FIXES, **ENV_CHANGES, "seed": FIX.seed,
                       "log_policy": FIX.log_policy,
                       "train_args": REST}, f, indent=2)
    T.main()
