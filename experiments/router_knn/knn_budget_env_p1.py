"""Router-KNN* under a per-question budget B, with the SAME budget rules as the Phase-1 hard cut.

Only the model choice changes: Router-KNN picks the LLM of every call (the routed model of the original
question, as in run_knn_p1.py), instead of the frozen policy. Cut, reserve, ending and the fit rule are
the hard cut's, unchanged (classes inherited from budget_degradation_phase1/):

  KNNHardCutSummaryEnvP1   = HardCutEnvP1, CUT_MODE "summarize" (summary ending): after any call, if
      spent >= B - R the rest of the workflow is dropped and ONE summarizer writes the answer over
      everything produced so far. Its LLM = the routed model.
  KNNHardCutFinalFitEnvP1  = HardCutFinalFitEnvP1 (final-answer ending, hard cut + fit): after any call,
      if spent >= B - R the rest is dropped and the final answer is forced. At the final answer (forced or
      the workflow's own) only models with
          c_hat(m) = input_price(m) * N_in + output_price(m) * MU_FINAL[m]  <=  remaining budget b
      are allowed; among them the router's top-ranked one (the hard cut: the policy's top one); none
      fits -> the cheapest by c_hat. Every other call uses the routed model.

RANK (set by run_knn_budget_p1.py): question text -> all LLMs in the router's order (votes of the k
neighbours, then training accuracy, then cheaper); RANK[q][0] is exactly KNNRouter.route()'s choice.
The frozen policy's choice is still recorded in the step log ("frozen"), never used.
"""
import numpy as np

from hardcut_env_p1 import HardCutEnvP1
from final_only_env_p1 import HardCutFinalFitEnvP1


class KNNChoice:
    RANK = {}

    def _knn_rank(self):
        return self.RANK[self.current_query["query"]]

    def _action(self, llm):
        return next(a for a, v in self.action_map.items() if v["llm"] == llm)

    def decide(self, z0):
        self._pending = {"frozen": int(np.argmax(z0))}
        return "act", self._action(self._knn_rank()[0])


class KNNHardCutSummaryEnvP1(KNNChoice, HardCutEnvP1):
    CUT_MODE = "summarize"


class KNNHardCutFinalFitEnvP1(KNNChoice, HardCutFinalFitEnvP1):
    def decide(self, z0):
        if self.BUDGET is None or self.phase != "final":
            return KNNChoice.decide(self, z0)
        rank = self._knn_rank()
        n_in = self.step_prompt_tokens()
        est = {m: self.llm_data[m]["input_price"] * n_in
               + self.llm_data[m]["output_price"] * self.MU_FINAL.get(m, self.MU_DEFAULT) for m in rank}
        fit = [m for m in rank if est[m] <= self.b]
        m = fit[0] if fit else min(rank, key=lambda x: est[x])
        self._pending = {"frozen": int(np.argmax(z0)), "est": float(est[m]), "b_before": self.b, "n_in": n_in}
        return "act", self._action(m)
