"""Budget-degradation baseline for Phase 1 (fixed workflow): the hard cut.

Same rules as Phase 2 (experiments/budget_degradation/budget_env.py, cost budget). The frozen
policy runs unchanged and never sees the budget (argmax choices). After every call, if the question
has spent >= B - RESERVE, the rest of the workflow is dropped. Then, by CUT_MODE:

  "forced_finish": one more call writes the FINAL ANSWER, with the sub-answers completed so far
      as context (OnlineEnvP1.force_finish, the online method's forced finish).
  "summarize" (Phase 2 --cut_mode summarize): the last step is a SUMMARIZER, not a direct answer.
      Its input is everything produced so far: the root summary if the workflow already reached it,
      plus every completed sub-answer ("Q: ...\\nA: ..."); if nothing was answered yet, the planned
      sub-questions. The frozen policy picks which LLM summarizes (summarizer role), the parent query
      is the original question (as in Phase 2), and the SUMMARY is scored as the answer.
      RESERVE = calibrated median summarizer cost (Phase 2: 170).

That last call has no cost limit, so a question can end over budget (over_budget). If the budget
is already exhausted at the start (B <= RESERVE), the last call is made right away.
"""
import torch

import llm_calls as LC
import p1_env_changes as P1E
from online_env_p1 import OnlineEnvP1
from router_planner.static_router import route_env as SR
from router_planner.shared.response_eval import eval_perf


class HardCutEnvP1(OnlineEnvP1):
    RESERVE = 50.0              # cost kept for the last call (set by the sweep script)
    CUT_MODE = "forced_finish"  # | "summarize"
    PLAN_IN_FORCED = False      # forced_finish mode keeps its original rule (sub-answers only)

    def _exhausted(self):
        return self.BUDGET is not None and self.spent >= self.BUDGET - self.RESERVE

    def reset(self):
        out = list(super().reset())
        self.forced_summary = None
        self.answer_from = None
        if self._exhausted():                       # budget too small for anything else
            self._cut()
            out[0], out[1], out[5] = self.state, self.current_agent_llm_embedding, self.his_index
        return tuple(out)

    def _cut(self):
        if self.CUT_MODE == "summarize":
            self._force_summary()
        else:
            self.force_finish()

    # ------------------------------------------------------------ summarize mode
    def _force_summary(self):
        """Stop the workflow; the only call left is a summarizer over everything produced so far."""
        answers = ([self.final_summary] if self.final_summary else []) + self._completed_answers()
        if not answers:                             # nothing answered yet: the plan (sub-questions)
            answers = ["\n".join(node["child_queries"] + node["leaf_queries"]) for node in self.stack
                       if node["child_queries"] or node["leaf_queries"]]
        self.forced_summary = "\n\n".join(answers)
        self.phase = "summarizer"                   # P1E.role_of -> summarizer role (with --summarizer_role 1)
        self.his_index = 1                          # what the original env passes for summarizer steps
        self.current_agent_llm_embedding = self.agent_llm_embedding["summarizer"]["embedding"].clone()
        self.state = (torch.as_tensor(self.embedding_model.get_embedding(self.forced_summary),
                                      dtype=torch.float32).to(self.device) if self.forced_summary
                      else self.to_tensor(self.current_query["query_embedding"]))
        if self.forced_at is None:
            self.forced_at = self.n_calls

    def _step_forced_summary(self, action):
        llm = self.action_map[action]["llm"]
        q = self.current_query
        if P1E.ACTIVE.get("full_task_context"):     # same prompt as the trained env's summarizer
            prompt = P1E.summarizer_prompt(q["query"], self.forced_summary or "")
            summary = SR.model_prompting(self.llm_data[llm]["model"], prompt)
        else:                                       # original Phase-1 summarizer (no question)
            summary, prompt = self.summarizer(self.forced_summary or "", llm)
        cost = self.compute_cost(llm, prompt, summary or "")
        self.total_cost += cost
        self.spent += cost
        self.b -= cost
        self.n_calls += 1
        in_tok, out_tok = self._last_io
        LC.pop_usage()
        try:
            reward = float(eval_perf(metric=q["metric"], prediction=summary or "", ground_truth=q["gt"],
                                     task_name=q["task_name"], task_id=q["task_id"]))
        except Exception:
            reward = 0.0
        self.answer_from = "summarizer"
        self.online_log.append({"step": self.n_calls, "role": "summarizer", "llm": llm, "final": True,
                                "forced": True, "n_in": in_tok, "n_out": out_tok, "cost": cost})
        self.state = torch.as_tensor(self.embedding_model.get_embedding(summary or ""),
                                     dtype=torch.float32).to(self.device)
        self.phase, self.his_index, self.stack = "done", 2, []
        # (state, done, step_cost, reward, agent_llm_embedding, local_memory_table, his_index)
        return (self.state, True, cost, reward, self.current_agent_llm_embedding,
                self.local_memory_table, self.his_index)

    # ------------------------------------------------------------ step
    def next_step(self, action):
        if self.CUT_MODE == "summarize" and self.forced_summary is not None:
            return self._step_forced_summary(action)
        result = super().next_step(action)
        done = result[1]
        if self.CUT_MODE == "summarize":
            # Phase 2 rule: after any call that didn't end the question (the final answer included)
            if not done and self._exhausted():
                self._force_summary()
                result = (self.state, done, result[2], result[3],
                          self.current_agent_llm_embedding, result[5], self.his_index)
            return result
        # forced_finish: phase "final" = the workflow already finished, the next call is the final answer
        if not done and self.forced_at is None and self.phase != "final" and self._exhausted():
            self.force_finish()
            result = (self.state, done, result[2], result[3],
                      self.current_agent_llm_embedding, result[5], self.his_index)
        return result
