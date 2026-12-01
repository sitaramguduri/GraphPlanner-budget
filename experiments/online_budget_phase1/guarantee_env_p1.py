"""Phase 1 (fixed workflow): online primal-dual routing with a GUARANTEED per-question budget.

Every call gets an enforced output cap per role (max_tokens = K_role), so its cost has a guaranteed
maximum. A model is allowed only if, after its call, the cheapest guaranteed final answer still fits.
The primal choice and the lambda update are unchanged (controller.py). Existing classes are unchanged.

For model m at the current step (N = exact GPT-2 prompt length, from a dry run):
    estimate      c_hat(m) = p_in(m) * N + p_out(m) * mu(m, role)            (used to CHOOSE)
                  final answer: mu = MU_FINAL[m] (mean final-answer output, calibration)
    guaranteed    C_max(m) = p_in(m) * N + p_out(m) * OUT_BOUND[m][role]     (used to ALLOW)
                  OUT_BOUND = ceil(kappa_m * K_role) GPT-2 tokens (kappa_m: GPT-2 / model-token ratio
                  from calibration x margin; the call itself is capped at K_role model tokens)
    reserve       R_safe(m) = min_m' [ p_in(m') * N_final(m) + p_out(m') * OUT_BOUND[m'][final] ]
                  N_final(m) = an upper bound on the prompt length of the final answer if the workflow
                  stopped right after this call by m (completed answers + this call's output of up to
                  OUT_BOUND[m][role] tokens; after the root summary: the normal final-answer prompt)

Feasible set:
    a step before the final answer:  F = { m : C_max(m) + R_safe(m) <= b }
    the final answer:                F = { m : C_max(m) <= b }
F empty before the final answer -> stop, final answer from the completed sub-answers (or the plan, or a
direct answer if nothing was done yet); affordable by the previous call's reserve. F empty at the final
answer (only possible at the very start, if even a direct answer doesn't fit) -> fail, no call.
By induction the total cost never exceeds B, as long as every output respects its cap (logged:
over_bound = real cost > C_max).

Choice among F (KIND):
    "online"   argmax z0(m) - lambda * c_hat(m) / C_ref; lambda <- max(0, lambda + eta (C / C_ref - B / (C_ref T)))
    "greedy"   the same with eta = 0 (lambda stays 0): the frozen policy's top model among F
    "hardcut"  before the final answer: the frozen policy's top model if it is in F, else STOP (never
               switches); the final answer: the frozen policy's top model among F
mu is frozen (the runner builds the controller with beta = 0): only lambda changes online.
No exception for the first call (a plan is made only if it fits, else a direct answer); no t + 1 < T rule.
"""
import threading

import numpy as np

import llm_calls as LC
from online_env_p1 import OnlineEnvP1, ROLE_OF_PHASE, SLACK_TOKENS
from router_planner.static_router import route_env as SR

_tls = threading.local()
CAP_KEY = {"planner": "planner", "executor": "executor", "summarizer": "summarizer", "final": "final"}
PLAN_HEADER_SLACK = 16      # "Plan (sub-questions):\n" + separators, GPT-2 tokens


def install_caps():
    """Route every Phase-1 env LLM call through a per-call output cap (thread-local, set by the env
    around each call). Call AFTER the environment changes are applied (they wrap SR.model_prompting)."""
    prev = SR.model_prompting

    def capped(llm_model, prompt, max_token_num=None, temperature=0.1, top_p=0.7):
        cap = getattr(_tls, "cap", None)
        if cap is None:
            return prev(llm_model, prompt, max_token_num=max_token_num, temperature=temperature, top_p=top_p)
        return LC._prompting(llm_model, prompt, max_token_num=int(cap), temperature=temperature, top_p=top_p)
    SR.model_prompting = capped


class GuaranteeEnvP1(OnlineEnvP1):
    KIND = "online"        # "online" | "greedy" | "hardcut"
    CAPS = {}              # role -> enforced max_tokens (model tokens)
    OUT_BOUND = {}         # llm -> role -> guaranteed output length (GPT-2 tokens)
    MU_FINAL = {}          # llm -> mean final-answer output (GPT-2 tokens)
    PLAN_IN_FORCED = True  # stop before anything was answered: the final answer gets the plan

    def reset(self):
        out = super().reset()
        self.answer_from = None
        return out

    def force_finish(self):
        super().force_finish()
        self.answer_from = "final_forced"

    # ------------------------------------------------------------ prompt-length bounds
    def _final_prompt_tokens(self, context):
        with LC.dry_run():
            self.executor(query=self.current_query["query"], llm_name=self._any_llm(), if_final=True,
                          context=context)
            return LC.n_tokens(LC.dry_prompt()) + SLACK_TOKENS

    def _final_tokens_after(self):
        """N_final as a function of this call's guaranteed output length (GPT-2 tokens)."""
        if self.phase == "planner":
            base = self.forced_final_tokens() + PLAN_HEADER_SLACK
        elif self.phase == "executor":
            node = self.stack[-1]
            base = self.forced_final_tokens(node["leaf_queries"][node["leaf_idx"]])
        elif len(self.stack) == 1:          # root summary: next comes the normal final answer
            base = self._final_prompt_tokens("")
        else:                                # inner summary: becomes 'Q: node query / A: summary'
            base = self.forced_final_tokens(self.stack[-1]["query"])
        return lambda out_tokens: base + out_tokens

    def _cmax(self, m, cap_key, n_in):
        d = self.llm_data[m]
        return d["input_price"] * n_in + d["output_price"] * self.OUT_BOUND[m][cap_key]

    # ------------------------------------------------------------ decision
    def decide(self, z0):
        frozen = int(np.argmax(z0))
        zs = np.sort(z0)[::-1]
        gap = float(zs[0] - zs[1]) if len(zs) > 1 else float("nan")
        if self.CTRL is None or self.BUDGET is None or self.MODE == "none":
            self._pending = {"frozen": frozen, "z0_gap": gap}
            return "act", frozen

        t, phase = self.n_calls, self.phase
        role, key, n_in = ROLE_OF_PHASE[phase], CAP_KEY[phase], self.step_prompt_tokens()
        models = [self.action_map[a]["llm"] for a in range(len(z0))]
        final_now = phase == "final"
        if final_now:
            est = np.array([self.llm_data[m]["input_price"] * n_in + self.llm_data[m]["output_price"]
                            * self.MU_FINAL.get(m, self.CTRL.mu_of(m, role)) for m in models])
        else:
            est = np.array([self.CTRL.est_cost(m, role, n_in) for m in models])
        cmax = np.array([self._cmax(m, key, n_in) for m in models])
        if final_now:
            rsafe = np.zeros(len(models))
        else:
            n_final = self._final_tokens_after()
            cheapest_final = lambda n: min(self._cmax(m2, "final", n) for m2 in self.llm_data)
            rsafe = np.array([cheapest_final(n_final(self.OUT_BOUND[m][key])) for m in models])
        ok = cmax + rsafe <= self.b

        if not ok.any():
            return ("fail", None) if final_now else ("force", None)
        if self.KIND == "hardcut":
            if not final_now and not ok[frozen]:     # the policy's call doesn't fit: stop, never switch
                return "force", None
            a = frozen if ok[frozen] else int(np.argmax(np.where(ok, z0, -np.inf)))
        else:                                        # online / greedy (eta = 0: lambda stays 0)
            a, _ = self.CTRL.choose(z0, ok, est, self.lam)

        self._pending = {"frozen": frozen, "z0_gap": gap, "t": t, "target": self.CTRL.target(self.BUDGET),
                         "eta_t": self.CTRL.eta_at(t), "est": float(est[a]), "bound": float(cmax[a]),
                         "rsafe": float(rsafe[a]), "n_ok": int(ok.sum()), "n_in": n_in, "b_before": self.b,
                         "lam_before": self.lam, "first_plan_forced": False}
        return "act", a

    # ------------------------------------------------------------ step (with the enforced cap)
    def next_step(self, action):
        pend, key = self._pending or {}, CAP_KEY.get(self.phase)
        n_log = len(self.online_log)
        _tls.cap = self.CAPS.get(key) if self.CAPS else None
        try:
            result = super().next_step(action)
        finally:
            _tls.cap = None
        if len(self.online_log) > n_log:
            e = self.online_log[n_log]
            e["cap"] = self.CAPS.get(key) if self.CAPS else None
            e["rsafe"], e["n_ok"] = pend.get("rsafe"), pend.get("n_ok")
            e["over_bound"] = pend.get("bound") is not None and e["cost"] > pend["bound"] + 1e-6
        return result
