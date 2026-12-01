"""Pieces of the Phase-1 wrapper shared by train_phase1.py and experiments/online_budget_phase1/.

* policy_forward / install_policy_fix: FIX 1 for static_router/network.py (PolicyNetwork.forward).
  The action scores must be computed against the current role's block of LLM embeddings
  (3 roles x K LLMs, role-major, same order as env.action_map). The released code (a) hard-codes
  K = 9 and (b) slices ONE row (local_llm[his_index:his_index+1]) instead of the role's K rows,
  so the policy always has a single action (probability 1) and always picks LLM 0. Fixed:
  K = rows / 3 and the role block local_llm[role*K:(role+1)*K]. Role index as given by the env
  (0 planner, 1 executor; the env also passes 1 for the summarizer and final steps, as released).
* cache_history_pass: exact speed-up. Reuses the history-table pass (his_dbl) while the weights
  and the history snapshot are unchanged; bypassed when gradients are on.
"""
import threading

import torch
import torch.nn.functional as F

from router_planner.static_router import network as N


def policy_forward(self, batch_state_embeddings, local_tables, his_tables, his_index):
    his_llm = self.his_dbl(his_tables, reduce="mean")["LLM_table"]
    local_copy = dict(local_tables)
    llm_copy = dict(local_tables["LLM_table"])
    llm_copy["embedding"] = list(torch.unbind(his_llm, dim=0))
    local_copy["LLM_table"] = llm_copy
    local_llm = self.local_dbl(local_copy, reduce="mean")["LLM_table"]
    k = local_llm.size(0) // 3
    role = int(his_index.item() if isinstance(his_index, torch.Tensor) else his_index)
    role_embs = local_llm[role * k:(role + 1) * k]
    state = self.state_tower(batch_state_embeddings[0])
    return F.softmax(state @ role_embs.T, dim=-1)


def install_policy_fix():
    N.PolicyNetwork.forward = policy_forward


def cache_history_pass(dbl):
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
                    # the objects are kept alive in the cache, so an id is never reused
                    hit = cache[key] = (objs, orig(tables, reduce=reduce))
        return hit[1]

    dbl.forward = forward
    return cache
