"""Phase-2 budget cut whose last step is the FINAL ANSWER only (an executor), no forced summary.
Same design as Phase 1 (experiments/budget_degradation_phase1/final_only_env_p1.py), on the Phase-2
dynamic workflow. Existing classes are unchanged; these only add subclasses.

After any call that didn't end the question, once spent >= B - RESERVE:
  * only the final answer is left (root summarized: executor at the root writes the final answer)
        -> nothing is forced, the normal final answer runs               (forced_at stays None)
  * otherwise -> the rest of the workflow is dropped; ONE final-answer call (executor at the root)
        answers the original question from the completed sub-answers (+ any root summary), or the plan
        if nothing was answered yet (OnlineEnv.force_finish)                    (answer_from final_forced)
RESERVE = median final-answer cost of the policy (calibration). That call is uncapped, so a question
can end over budget.

  OnlineCutFinalEnv   online: the lambda rule picks every model, including the final answer's.
                      With eta = 0 lambda stays 0, so every choice is the frozen policy's: the HARD CUT
                      (the test loop is greedy, the same argmax).
  HardCutFinalFitEnv  hard cut (run with eta = 0) with a budget-aware FINAL step (the workflow's own final
                      answer and the forced one): only executors whose estimated cost fits the remaining
                      budget b are allowed,
                          c_hat(m) = input_price(m) * N_in + output_price(m) * MU_FINAL[m]
                      (N_in = exact GPT-2 length of this final prompt; MU_FINAL = mean final-answer output
                      tokens of m from the calibration probe pass). Among those the frozen policy's top
                      model; if none fits, the cheapest. Every other step is the frozen policy's.
"""
import numpy as np

from online_cut_env import OnlineCutEnv


class OnlineCutFinalEnv(OnlineCutEnv):
    def _force_summary(self):
        """Called by OnlineCutEnv at the cut: end with a final answer instead of a summary."""
        if self.is_final_exec():          # only the final answer is left: let it run (not a cut)
            return
        self.force_finish()
        self.answer_from = "final_forced"


class OnlineAdmitFinalEnv(OnlineCutFinalEnv):
    """Online, final answer only, with an ADMISSION CHECK before every call (the check is made before
    the call, so one expensive call can no longer take the question far past B):
      * a non-final action a is allowed only if  c_hat(a) + RESERVE <= b   (room left for the final answer)
      * a final answer (executor at the root) is allowed only if  c_hat(m) <= b
      * the lambda rule picks among the allowed actions, as before
      * nothing allowed: before the final answer -> stop and write the final answer now (force_finish);
        at the final answer -> the cheapest model; first call (plan first, only planners valid) -> plan anyway
    c_hat = input_price * N_in (exact prompt length) + output_price * mean output; for the final answer the
    mean FINAL-answer output (MU_FINAL, as the hard cut's fit rule), else the controller's mu (role level)."""
    MU_FINAL = {}          # set by run_final_only.py (online_admit) from <calib>/probe_steps.csv
    n_admit_blocked = 0

    def reset(self):
        self.n_admit_blocked = 0
        return super().reset()

    def force_finish(self):
        super().force_finish()
        self.answer_from = "final_forced"

    def decide(self, z0, mask):
        if self.BUDGET is None or self.CTRL is None or self.MODE == "none":
            return super().decide(z0, mask)
        valid = np.asarray(mask) > 0
        idx = np.flatnonzero(valid)
        frozen = int(np.argmax(np.where(valid, z0, -np.inf)))
        t = self.n_calls
        final_now = self.is_final_exec()
        n_in = self.role_prompt_tokens({self.action_map[a]["role"] for a in idx})
        est = np.zeros(self.num_actions)                  # only valid actions get a value (ok masks the rest)
        ok = np.zeros(self.num_actions, dtype=bool)
        for a in idx:
            r, m = self.action_map[a]["role"], self.action_map[a]["llm"]
            if r == "executor" and final_now:
                d = self.llm_data[m]
                est[a] = d["input_price"] * n_in[r] + d["output_price"] * self.MU_FINAL.get(m, self.CTRL.mu_of(m, r))
                ok[a] = est[a] <= self.b
            else:
                est[a] = self.CTRL.est_cost(m, r, n_in[r])
                ok[a] = est[a] + self.RESERVE <= self.b
        if ok.sum() < len(idx):
            self.n_admit_blocked += 1
        if not ok.any():
            execs = [a for a in idx if self.action_map[a]["role"] == "executor"]
            if final_now and execs:                       # final answer: nothing fits -> the cheapest
                ok[min(execs, key=lambda i: est[i])] = True
            elif t == 0:                                  # plan first: the first call is a plan anyway
                ok = valid.copy()
            else:                                         # stop here: the final answer comes next
                return "force", None
        a, _ = self.CTRL.choose(z0, ok, est, self.lam)
        r = self.action_map[a]["role"]
        self._pending = {"frozen": frozen, "z0_gap": float("nan"), "t": t, "target": self.CTRL.target(self.BUDGET),
                         "eta_t": self.CTRL.eta_at(t), "est": float(est[a]), "bound": None, "n_in": n_in[r],
                         "b_before": self.b, "lam_before": self.lam}
        return "act", a


class HardCutFinalFitEnv(OnlineCutFinalEnv):
    MU_FINAL = {}          # set by run_final_only.py (hardcut_fit) from <calib>/probe_steps.csv
    MU_DEFAULT = 50.0

    def decide(self, z0, mask):
        valid = np.asarray(mask) > 0
        idx = np.flatnonzero(valid)
        execs = [a for a in idx if self.action_map[a]["role"] == "executor"]
        if self.BUDGET is None or not execs or not self.is_final_exec():
            return super().decide(z0, mask)
        n_in = self.role_prompt_tokens({"executor"})["executor"]
        est = {}
        for a in execs:
            d = self.llm_data[self.action_map[a]["llm"]]
            est[a] = d["input_price"] * n_in + d["output_price"] * self.MU_FINAL.get(self.action_map[a]["llm"],
                                                                                     self.MU_DEFAULT)
        fit = [a for a in execs if est[a] <= self.b]
        cand = [a for a in idx if self.action_map[a]["role"] != "executor"] + (fit or [min(execs, key=est.get)])
        frozen = int(np.argmax(np.where(valid, z0, -np.inf)))
        a = int(max(cand, key=lambda i: z0[i]))
        self._pending = {"frozen": frozen, "z0_gap": float("nan"), "t": self.n_calls,
                         "target": self.CTRL.target(self.BUDGET) if self.CTRL is not None else None,
                         "eta_t": self.CTRL.eta_at(self.n_calls) if self.CTRL is not None else None,
                         "est": float(est[a]), "bound": None, "n_in": n_in, "b_before": self.b,
                         "lam_before": self.lam}
        return "act", a


class HardCutFinalAdmitEnv(HardCutFinalFitEnv):
    """Hard cut (run with eta = 0) with a check BEFORE every call, not only after:
      * before a call other than the final answer: if the frozen policy's chosen call doesn't fit,
            c_hat(chosen) + RESERVE > b,
        the call is NOT made; the workflow stops and the final answer comes next (force_finish, answer from
        the completed sub-answers or the plan). The model is never switched: the hard cut only stops.
      * the final answer: the fit rule of HardCutFinalFitEnv (only models with c_hat <= b, else the cheapest)
      * the first call is always a plan (plan first), as before
    c_hat = input_price * N_in (exact prompt length) + output_price * mean output of that (model, role)
    (controller's mu from calibration; the final answer uses MU_FINAL)."""

    def force_finish(self):
        super().force_finish()
        self.answer_from = "final_forced"

    def decide(self, z0, mask):
        valid = np.asarray(mask) > 0
        idx = np.flatnonzero(valid)
        execs = [a for a in idx if self.action_map[a]["role"] == "executor"]
        if (self.BUDGET is None or self.CTRL is None or self.n_calls == 0
                or (execs and self.is_final_exec())):     # first call (plan) / final answer: as before
            return super().decide(z0, mask)
        frozen = int(np.argmax(np.where(valid, z0, -np.inf)))
        r, m = self.action_map[frozen]["role"], self.action_map[frozen]["llm"]
        n_in = self.role_prompt_tokens({r})[r]
        est = self.CTRL.est_cost(m, r, n_in)
        if est + self.RESERVE > self.b:                   # the policy's next call doesn't fit: stop here
            return "force", None
        self._pending = {"frozen": frozen, "z0_gap": float("nan"), "t": self.n_calls,
                         "target": self.CTRL.target(self.BUDGET), "eta_t": self.CTRL.eta_at(self.n_calls),
                         "est": float(est), "bound": None, "n_in": n_in, "b_before": self.b,
                         "lam_before": self.lam}
        return "act", frozen
