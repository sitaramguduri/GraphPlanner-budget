"""Online score adjustment WITHOUT the per-call hard check; the budget is enforced like the hard cut.

  * every call: the controller re-ranks the allowed (role, model) actions by
        log pi0(a|s) - lambda * c_hat(a) / C_ref        (online-v1, as in online_env.py)
    and updates lambda and mu after the call. No worst-case check: every action the env's mask
    allows is a candidate (with --require_plan_first 1 the first call is a plan, from the mask).
  * after every call that didn't end the question: if spent >= B - RESERVE, the workflow stops and the
    last step is a SUMMARIZER over everything produced so far (as the hard cut, budget_env.py
    --cut_mode summarize): answered sub-questions + any summary, or the plan if nothing was answered;
    parent query = the original question. The controller picks the summarizer LLM (same lambda rule),
    and the SUMMARY is scored. RESERVE = calibrated median summarizer cost (Phase 2: 170).
  * like the hard cut, the last summarizer call can take a question over budget (over_budget).

With eta = 0 (lambda stays 0) the choices are the frozen policy's, i.e. this is exactly the hard cut.

Optional pacing check (PACE = True, run_online.py --pace_check 1), as the per-round feasibility check of
budget-paced routers: before every call, an action whose expected cost c_hat (input + mu output tokens)
exceeds the per-call share b_t / max(T - t, 1) of the remaining budget b_t is removed (not penalized);
the forced summary is the last call (share = all of b_t). If no action fits, the cheapest one is taken.

Optional FINISH_AFTER_SUMMARY (run_online.py --finish_after_summary 1): if the cut is reached right
after the workflow's own top-level summary (root status "summarizing": only the final answer is left),
no forced summary is made; the normal final-answer call runs (lambda-adjusted choice) and is scored.
"""
import numpy as np
import torch

import llm_calls as LC
from online_env import OnlineEnv
from router_planner.shared.response_eval import eval_perf


class OnlineCutEnv(OnlineEnv):
    RESERVE = 170.0
    PACE = False      # pacing check: remove actions with c_hat > b_t / max(T - t, 1)
    PACE_T = 15       # T of the pacing check (run_online.py sets it to --horizon)
    FINISH_AFTER_SUMMARY = False   # cut right after the workflow's own top-level summary -> normal final answer

    def reset(self):
        self.n_paced, self.n_pace_fallback, self._pace = 0, 0, None   # before super(): it may force a summary
        out = super().reset()
        self.forced_summary = None
        self.answer_from = None
        if self.BUDGET is not None and self.spent >= self.BUDGET - self.RESERVE:   # tiny budget
            self._force_summary()
            out = (self.state,) + tuple(out[1:6]) + (self.action_mask,)
        return out

    # ------------------------------------------------------------ choice: no hard check
    def decide(self, z0, mask):
        valid = np.asarray(mask) > 0
        frozen = int(np.argmax(np.where(valid, z0, -np.inf)))
        zs = np.sort(z0[valid])[::-1]
        gap = float(zs[0] - zs[1]) if len(zs) > 1 else float("nan")
        idx = np.flatnonzero(valid)
        if self.CTRL is None or self.MODE == "none":
            self._pending = {"frozen": frozen, "z0_gap": gap}
            return "act", frozen

        t = self.n_calls
        if self.forced_summary is not None:            # exact input length of the forced summary
            with LC.dry_run():
                self.summarizer(self.forced_summary or "", self._any_llm(), parent_query=self.root_node["query"])
                n_in = {"summarizer": LC.n_tokens(LC.dry_prompt())}
        else:
            n_in = self.role_prompt_tokens({self.action_map[a]["role"] for a in idx})
        est = np.zeros(self.num_actions)
        for a in idx:
            r, m = self.action_map[a]["role"], self.action_map[a]["llm"]
            est[a] = self.CTRL.est_cost(m, r, n_in[r])
        fit = valid
        if self.PACE and self.BUDGET is not None:
            t_left = 1 if self.forced_summary is not None else max(self.PACE_T - t, 1)
            cap = self.b / t_left
            fit = valid.copy()
            fit[idx] = est[idx] <= cap
            n_fit = int(fit.sum())
            if n_fit < len(idx):
                self.n_paced += 1
            if n_fit == 0:
                self.n_pace_fallback += 1
            self._pace = {"pace_cap": float(cap), "pace_n_fit": n_fit, "pace_n_valid": int(len(idx))}
        if fit.any():
            a, _ = self.CTRL.choose(z0, fit, est, self.lam)
        else:                                           # nothing fits the per-call share: cheapest action
            a = int(idx[np.argmin(est[idx])])
        r = self.action_map[a]["role"]
        self._pending = {"frozen": frozen, "z0_gap": gap, "t": t, "target": self.CTRL.target(self.BUDGET),
                         "eta_t": self.CTRL.eta_at(t), "est": float(est[a]), "bound": None,
                         "n_in": n_in[r], "b_before": self.b, "lam_before": self.lam}
        return "act", a

    # ------------------------------------------------------------ the cut (as budget_env.py summarize)
    def _force_summary(self):
        root = self.root_node
        answers = self._collect_answers(root, [])
        if root.get("summary"):
            answers = [root["summary"]] + answers
        if not answers:                                 # nothing answered yet: the plan
            answers = [s["output"] for s in self.step_log if s.get("output")]
        self.forced_summary = "\n\n".join(answers)
        self.current_node = root
        self.state = (torch.as_tensor(self.embedding_model.get_embedding(self.forced_summary), dtype=torch.float32)
                      .to(self.device) if self.forced_summary
                      else self.to_tensor(self.current_query["query_embedding"]).to(self.device))
        mask = np.zeros(self.num_actions, dtype=np.float32)
        for i, info in self.action_map.items():
            if info["role"] == "summarizer":
                mask[i] = 1.0
        self.action_mask = mask
        if self.forced_at is None:
            self.forced_at = self.n_calls

    def _step_forced_summary(self, action):
        pend, llm = self._pending or {}, self.action_map[action]["llm"]
        root, q = self.root_node, self.current_query
        summary, prompt = self.summarizer(self.forced_summary or "", llm, parent_query=root["query"])
        cost = self.compute_cost(llm, prompt, summary or "")
        self.total_cost += cost
        self.b -= cost
        self.spent += cost
        self.n_calls += 1
        in_tok, out_tok = self._last_io
        usage = LC.pop_usage()
        lam_before = self.lam
        if self.CTRL is not None and self.MODE != "none":
            self.CTRL.update_mu(llm, "summarizer", out_tok)
            if pend.get("t") is not None:
                self.lam = self.CTRL.update_lambda(self.lam, cost, pend["t"], self.BUDGET)
        if pend and action != pend.get("frozen"):
            self.n_switched += 1
        self.step_log.append({"step": len(self.step_log) + 1, "role": "summarizer", "llm": llm,
                              "depth": 0, "node_query": root["query"], "output": summary})
        self.online_log.append({
            "step": self.n_calls, "role": "summarizer", "llm": llm, "final": True, "forced_summary": True,
            "n_in": in_tok, "n_out": out_tok, "n_out_model": usage["completion_tokens"],
            "finish_reason": usage["finish_reason"], "cost": cost, "est": pend.get("est"),
            "b_before": pend.get("b_before"), "t": pend.get("t"), "lam_before": lam_before, "lam_after": self.lam,
            "frozen": (f"{self.action_map[pend['frozen']]['role']}:{self.action_map[pend['frozen']]['llm']}"
                       if pend.get("frozen") is not None else None)})
        self._pending = None
        self.final_prompt, self.final_response, self.answer_from = prompt, summary, "summarizer"
        try:
            reward = float(eval_perf(metric=q["metric"], prediction=summary or "", ground_truth=q["gt"],
                                     task_name=q["task_name"], task_id=q["task_id"]))
        except Exception:
            reward = 0.0
        return (self.state, True, cost, reward, self.current_agent_llm_embedding,
                self.local_memory_table, self.his_index, self.action_mask)

    # ------------------------------------------------------------ step
    def next_step(self, action):
        pace, self._pace, n_log = self._pace, None, len(self.online_log)
        if self.forced_summary is not None:
            result = self._step_forced_summary(action)
        else:
            result = super().next_step(action)          # call + budget / lambda / mu bookkeeping
            if not result[1] and self.BUDGET is not None and self.spent >= self.BUDGET - self.RESERVE:
                if self.FINISH_AFTER_SUMMARY and self.root_node.get("status") == "summarizing":
                    self.answer_from = "final_after_summary"   # only the final answer is left: let it run
                else:
                    self._force_summary()
                    # result = (state, done, step_cost, reward, emb, local_mem, his_index, mask)
                    result = (self.state,) + tuple(result[1:7]) + (self.action_mask,)
        if pace and len(self.online_log) > n_log:       # pacing info of this call into its log entry
            self.online_log[n_log].update(pace)
        return result
