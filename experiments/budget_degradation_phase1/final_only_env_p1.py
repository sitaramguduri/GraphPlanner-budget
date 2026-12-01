"""Phase-1 budget cut whose last step is the FINAL ANSWER only (an executor), no forced summary.

The paper ends every workflow with an executor (Sec. 3: "M_T = {(executor, m)}, enforcing workflow
termination only by execution"). Here, after any call that didn't end the question, once
spent >= B - RESERVE:

  * the workflow already summarized its root (phase "final": only the final answer is left)
        -> nothing is forced, the normal final answer runs           (forced_at stays None: not a cut)
  * otherwise -> the rest of the workflow is dropped; ONE final-answer call (executor) answers the
        original question with the completed sub-answers as context, or the plan (sub-questions) if
        nothing was answered yet, or nothing (direct answer) if there is no plan   (answer_from final_forced)

Nothing before the final answer is constrained or added. RESERVE = median final-answer cost of the
policy (run_final_only_p1.sh). The frozen policy (hard cut) or the lambda rule (online) picks the
LLM of the final answer. That call is uncapped, so a question can end over budget.
This is HardCutEnvP1's "forced_finish" mode, with the plan as context when nothing was answered
(PLAN_IN_FORCED, as the online code), used by both the hard cut and the online cut. Pacing is not
supported (its last-call rule assumes a forced summary). Existing classes are unchanged.
"""
import numpy as np

from hardcut_env_p1 import HardCutEnvP1
from online_cut_env_p1 import OnlineCutEnvP1


class FinalOnly:
    CUT_MODE = "forced_finish"
    PLAN_IN_FORCED = True

    def force_finish(self):
        super().force_finish()
        self.answer_from = "final_forced"


class HardCutFinalEnvP1(FinalOnly, HardCutEnvP1):
    pass


class OnlineCutFinalEnvP1(FinalOnly, OnlineCutEnvP1):
    pass


class HardCutFinalFitEnvP1(HardCutFinalEnvP1):
    """Hard cut, final answer only, with a budget-aware FINAL step (the workflow's own final answer
    and the forced one): only models whose estimated cost fits the remaining budget b are allowed,
        c_hat(m) = input_price(m) * N_in + output_price(m) * MU_FINAL[m]
    (N_in = exact GPT-2 length of this final prompt; MU_FINAL = mean final-answer output tokens of m,
    calibration probe pass). Among those the frozen policy's top model is taken; if none fits, the
    cheapest (logged: est > b_before). Every other step is the frozen policy's, unchanged."""
    MU_FINAL = {}          # set by run_final_only_p1.py (hardcut_fit) from <calib>/probe_steps.csv
    MU_DEFAULT = 50.0

    def decide(self, z0):
        if self.BUDGET is None or self.phase != "final":
            return super().decide(z0)
        frozen = int(np.argmax(z0))
        n_in = self.step_prompt_tokens()
        models = [self.action_map[a]["llm"] for a in range(len(z0))]
        est = np.array([self.llm_data[m]["input_price"] * n_in
                        + self.llm_data[m]["output_price"] * self.MU_FINAL.get(m, self.MU_DEFAULT) for m in models])
        fit = est <= self.b
        a = int(np.argmax(np.where(fit, z0, -np.inf))) if fit.any() else int(np.argmin(est))
        self._pending = {"frozen": frozen, "est": float(est[a]), "b_before": self.b, "n_in": n_in}
        return "act", a
