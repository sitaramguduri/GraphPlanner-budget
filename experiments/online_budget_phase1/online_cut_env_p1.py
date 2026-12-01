"""Phase-1 online score adjustment WITHOUT the per-call hard check; the budget is enforced like the
Phase-1 hard cut (summarize mode). Phase-1 counterpart of experiments/online_budget/online_cut_env.py.

  * every call: the role is fixed by the workflow; the controller re-ranks the K models by
        log pi0(model|s) - lambda * c_hat(model) / C_ref        (online-v1, as online_env_p1.py)
    and updates lambda and mu after the call. No worst-case check: every model is a candidate.
  * after every call that didn't end the question: if spent >= B - RESERVE the workflow stops and the
    last step is a SUMMARIZER over everything produced so far (HardCutEnvP1 summarize mode: root summary
    + completed sub-answers, or the plan), parent query = the original question; the controller picks
    the summarizer model (same lambda rule) and the SUMMARY is scored. RESERVE = calibrated median
    summarizer cost of the policy (D1W3: 288). The last call can take a question over budget.

With eta = 0 (lambda stays 0) the choices are the frozen policy's, i.e. this is exactly the hard cut.

Optional pacing check (PACE = True, run_online_p1.py --pace_check 1): before every call, a model whose
expected cost c_hat exceeds the per-call share b_t / max(T - t, 1) of the remaining budget b_t is removed
(not penalized); the forced summary is the last call (share = all of b_t). If no model fits, the cheapest
one is taken. With T = the setting's fixed number of calls (D1W3: 6, D2W2: 11), T - t is exact.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "budget_degradation_phase1"))
import llm_calls as LC  # noqa: E402
import p1_env_changes as P1E  # noqa: E402
from hardcut_env_p1 import HardCutEnvP1  # noqa: E402
from online_env_p1 import ROLE_OF_PHASE


class OnlineCutEnvP1(HardCutEnvP1):
    CUT_MODE = "summarize"
    PACE = False      # pacing check: remove models with c_hat > b_t / max(T - t, 1)
    PACE_T = 15       # T of the pacing check (run_online_p1.py sets it to --horizon)

    def reset(self):
        self.n_paced, self.n_pace_fallback, self._pace = 0, 0, None   # before super(): it may force a summary
        return super().reset()

    def next_step(self, action):
        pace, self._pace, n_log = self._pace, None, len(self.online_log)
        result = super().next_step(action)
        if pace and len(self.online_log) > n_log:       # pacing info of this call into its log entry
            self.online_log[n_log].update(pace)
        return result

    def _forced_summary_tokens(self):
        q = self.current_query["query"]
        with LC.dry_run():
            if P1E.ACTIVE.get("full_task_context"):
                return LC.n_tokens(P1E.summarizer_prompt(q, self.forced_summary or ""))
            self.summarizer(self.forced_summary or "", self._any_llm())
            return LC.n_tokens(LC.dry_prompt())

    def decide(self, z0):
        """z0 = log pi(model | state) over the K models of the current step. Always ("act", a)."""
        frozen = int(np.argmax(z0))
        zs = np.sort(z0)[::-1]
        gap = float(zs[0] - zs[1]) if len(zs) > 1 else float("nan")
        if self.CTRL is None or self.MODE == "none":
            self._pending = {"frozen": frozen, "z0_gap": gap}
            return "act", frozen
        t, role = self.n_calls, ROLE_OF_PHASE[self.phase]
        n_in = self._forced_summary_tokens() if self.forced_summary is not None else self.step_prompt_tokens()
        models = [self.action_map[a]["llm"] for a in range(len(z0))]
        est = np.array([self.CTRL.est_cost(m, role, n_in) for m in models])
        fit = np.ones(len(z0), dtype=bool)
        if self.PACE and self.BUDGET is not None:
            t_left = 1 if self.forced_summary is not None else max(self.PACE_T - t, 1)
            cap = self.b / t_left
            fit = est <= cap
            n_fit = int(fit.sum())
            if n_fit < len(z0):
                self.n_paced += 1
            if n_fit == 0:
                self.n_pace_fallback += 1
            self._pace = {"pace_cap": float(cap), "pace_n_fit": n_fit, "pace_n_valid": int(len(z0))}
        if fit.any():
            a, _ = self.CTRL.choose(z0, fit, est, self.lam)
        else:                                           # nothing fits the per-call share: cheapest model
            a = int(np.argmin(est))
        self._pending = {"frozen": frozen, "z0_gap": gap, "t": t, "target": self.CTRL.target(self.BUDGET),
                         "eta_t": self.CTRL.eta_at(t), "est": float(est[a]), "bound": None,
                         "n_in": n_in, "b_before": self.b, "lam_before": self.lam}
        return "act", a

    def _step_forced_summary(self, action):
        pend, llm = self._pending or {}, self.action_map[action]["llm"]
        result = super()._step_forced_summary(action)   # call, cost, scoring, log entry
        cost, (_, out_tok) = result[2], self._last_io
        lam_before = self.lam
        if self.CTRL is not None and self.MODE != "none":
            self.CTRL.update_mu(llm, "summarizer", out_tok)
            if pend.get("t") is not None:
                self.lam = self.CTRL.update_lambda(self.lam, cost, pend["t"], self.BUDGET)
        if pend and action != pend.get("frozen"):
            self.n_switched += 1
        self.online_log[-1].update({"est": pend.get("est"), "b_before": pend.get("b_before"), "t": pend.get("t"),
                                    "lam_before": lam_before, "lam_after": self.lam,
                                    "frozen": (self.action_map[pend["frozen"]]["llm"]
                                               if pend.get("frozen") is not None else None)})
        self._pending = None
        return result
