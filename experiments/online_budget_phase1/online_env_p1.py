"""Budget-aware Phase-1 environment for online score adjustment (see online_budget/Design.md).

Phase 1 runs a fixed workflow (static_router/route_env.py): the role of every step is set by the
workflow, and the router only picks the LLM. The controller therefore re-ranks the K models of
the current step; it can also end the workflow early (forced final answer) when nothing else fits.

  MODE "none"   : no budget (calibration, unlimited reference, probe)
  MODE "reserve": hard check before every call. A non-final model is allowed only if its
                  worst-case cost plus the cheapest worst-case final answer after it fits in the
                  remaining budget, and at least one call is left after it (t + 1 < T); a final
                  answer only needs its own worst case to fit. Nothing allowed: forced final
                  answer; if even that doesn't fit, the question fails (no call). No answer is
                  ever cut: the budget is enforced only before a request is sent.
lambda starts at 0 for every question and is updated with the fixed target B / (C_ref * T).

Same as the Phase-2 online code (experiments/online_budget/online_env.py, 2026-11-22):
  * the first call is always a plan (planner step): if no planner passes the hard check, the
    controller still picks one (logged as first_plan_forced), as the hard cut always plans first
  * a forced final answer with no completed sub-answer gets the plan (the planned sub-questions)
    as context instead of nothing (PLAN_IN_FORCED; the Phase-1 hard cut keeps its own rule)
"""
import threading

import numpy as np
import torch

from router_planner.static_router.route_env import Env_route

import llm_calls as LC

SLACK_TOKENS = 16   # GPT-2 tokens of headroom when joining texts (BPE boundary effects)
ROLE_OF_PHASE = {"planner": "planner", "executor": "executor", "summarizer": "summarizer",
                 "final": "executor"}   # the final answer is an executor call (as in Phase 2's logs)


class OnlineEnvP1(Env_route):
    CTRL = None        # controller.Controller (shared by all questions) or None
    BUDGET = None      # per-question budget B (cost units) or None = unlimited
    MODE = "none"      # "none" | "reserve"
    PLAN_IN_FORCED = True   # forced final answer gets the plan when nothing was answered yet

    _tensor_cache, _tensor_lock = {}, threading.Lock()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._qid = {}

    # ------------------------------------------------------------ speed-ups (exact)
    def to_tensor(self, s):
        """Memoized: reset() re-parses every query embedding of the dataset for each question."""
        t = self._tensor_cache.get(s)
        if t is None:
            with self._tensor_lock:
                t = self._tensor_cache.get(s)
                if t is None:
                    t = self._tensor_cache[s] = super().to_tensor(s).to(self.device)
        return t

    def compute_cost(self, llm_name, input_text, output_text):
        """Same formula as the env; fast GPT-2 tokenizer (identical counts, check_tokenizer.py)."""
        in_tok, out_tok = LC.n_tokens(input_text), LC.n_tokens(output_text)
        self._last_io = (in_tok, out_tok)
        d = self.llm_data[llm_name]
        return in_tok * d["input_price"] + out_tok * d["output_price"]

    # ------------------------------------------------------------ episode state
    def reset(self):
        out = list(super().reset())
        # the query table has the same content for every question: keep one object, so the
        # policy's history-table pass is computed once per run (p1_lib.cache_history_pass)
        key = "test" if self.test_mode else "train"
        if key not in self._qid:
            self._qid[key] = self.query_id_embed
        self.query_id_embed = out[2] = self._qid[key]

        self.b = float("inf") if self.BUDGET is None else float(self.BUDGET)
        self.spent = 0.0
        self.lam = 0.0               # lambda_0 = 0 for every question
        self.n_calls = 0
        self.failed = False
        self.forced_at = None
        self.n_switched = 0          # steps where the controller overrode the frozen choice
        self.online_log = []
        self._pending = None
        self._last_io = (0, 0)
        return tuple(out)

    # ------------------------------------------------------------ prompt lengths
    def _any_llm(self):
        return next(iter(self.llm_data))

    def _summarizer_context(self, node):
        if self._is_leaf_level(node["depth"]):
            return "\n".join(node["leaf_responses"])
        return "\n".join(node["child_summaries"])

    def step_prompt_tokens(self):
        """Exact GPT-2 input length of the current step (prompts don't depend on the model)."""
        llm = self._any_llm()
        node = self.stack[-1] if self.stack else None
        with LC.dry_run():
            if self.phase == "planner":
                self.planner(node["query"], self.width, llm)
            elif self.phase == "executor":
                self.executor(node["leaf_queries"][node["leaf_idx"]], llm)
            elif self.phase == "summarizer":
                self.summarizer(self._summarizer_context(node), llm)
            else:   # final
                self.executor(query=self.current_query["query"], llm_name=llm, if_final=True,
                              context=self.final_summary)
            return LC.n_tokens(LC.dry_prompt())

    def _completed_answers(self):
        """Every finished sub-result on the DFS stack, as 'Q: ...\\nA: ...' (root first).
        A finished sub-tree is represented by its summary in the parent's child_summaries."""
        out = []
        for node in self.stack:
            for q, s in zip(node["child_queries"], node["child_summaries"]):
                out.append(f"Q: {q}\nA: {s}")
            for q, r in zip(node["leaf_queries"], node["leaf_responses"]):
                out.append(f"Q: {q}\nA: {r}")
        return out

    def _forced_context(self):
        """Context of a forced final answer: the completed sub-results; if there are none, the plan."""
        answers = self._completed_answers()
        if not answers and self.PLAN_IN_FORCED:
            plan = [q for node in self.stack for q in node["child_queries"] + node["leaf_queries"]]
            if plan:
                answers = ["Plan (sub-questions):\n" + "\n".join(plan)]
        return answers

    def forced_final_tokens(self, extra_query=None):
        """Input length of the final answer if the workflow were stopped now. extra_query: also
        leave a slot for one more answer to this query (its length is added separately, O_m)."""
        answers = self._forced_context()
        if extra_query is not None:
            answers = answers + [f"Q: {extra_query}\nA: "]
        with LC.dry_run():
            self.executor(query=self.current_query["query"], llm_name=self._any_llm(), if_final=True,
                          context="\n\n".join(answers))
            return LC.n_tokens(LC.dry_prompt()) + SLACK_TOKENS

    # ------------------------------------------------------------ decision
    def decide(self, z0):
        """z0 = log pi(model | state) over the K models for the current step.
        Returns ("act", a) | ("force", None) | ("fail", None)."""
        frozen = int(np.argmax(z0))
        zs = np.sort(z0)[::-1]
        gap = float(zs[0] - zs[1]) if len(zs) > 1 else float("nan")
        if self.CTRL is None or self.MODE == "none":
            self._pending = {"frozen": frozen, "z0_gap": gap}
            return "act", frozen

        t, T = self.n_calls, self.CTRL.horizon
        role, n_in = ROLE_OF_PHASE[self.phase], self.step_prompt_tokens()
        models = [self.action_map[a]["llm"] for a in range(len(z0))]
        est = np.array([self.CTRL.est_cost(m, role, n_in) for m in models])
        bound = np.array([self.CTRL.bound_cost(m, n_in) for m in models])
        affordable = bound <= self.b

        final_now = self.phase == "final"
        if not final_now:
            if t + 1 >= T:                         # no call left after it for the final answer
                affordable[:] = False
            else:                                  # a final answer must still fit afterwards
                cheapest_final = lambda n: min(self.CTRL.bound_cost(m, n) for m in self.llm_data)
                if self.phase == "planner":        # sub-queries only, no new answer text
                    base = self.forced_final_tokens()
                    n_final = [base] * len(models)
                else:                              # adds one answer of up to O_m tokens
                    node = self.stack[-1]
                    q = node["leaf_queries"][node["leaf_idx"]] if self.phase == "executor" else node["query"]
                    with_ans = self.forced_final_tokens(q)
                    n_final = [with_ans + self.CTRL.out_bound[m] for m in models]
                for a in range(len(models)):
                    if affordable[a]:
                        affordable[a] = bound[a] + cheapest_final(n_final[a]) <= self.b

        a, _ = self.CTRL.choose(z0, affordable, est, self.lam)
        first_plan_forced = False
        if a is None and t == 0 and self.phase == "planner":
            # the first call is always a plan (as in Phase 2): the controller picks which planner
            a, _ = self.CTRL.choose(z0, np.ones(len(z0), dtype=bool), est, self.lam)
            first_plan_forced = True
        if a is None:
            return ("fail", None) if final_now else ("force", None)

        self._pending = {"frozen": frozen, "z0_gap": gap, "t": t, "target": self.CTRL.target(self.BUDGET),
                         "eta_t": self.CTRL.eta_at(t), "est": float(est[a]), "bound": float(bound[a]),
                         "n_in": n_in, "b_before": self.b, "lam_before": self.lam,
                         "first_plan_forced": first_plan_forced}
        return "act", a

    def force_finish(self):
        """Drop the rest of the workflow; the final answer gets the completed sub-results as
        context (a direct answer if there are none)."""
        answers = self._forced_context()
        self.final_summary = "\n\n".join(answers)
        self.stack = []
        self.phase = "final"
        self.his_index = 1
        self.current_agent_llm_embedding = self.agent_llm_embedding["executor"]["embedding"].clone()
        if answers:
            self.state = torch.as_tensor(self.embedding_model.get_embedding(self.final_summary),
                                         dtype=torch.float32).to(self.device)
        else:
            self.state = self.to_tensor(self.current_query["query_embedding"])
        if self.forced_at is None:
            self.forced_at = self.n_calls

    # ------------------------------------------------------------ step + online updates
    def next_step(self, action):
        pend, before, phase = self._pending or {}, self.total_cost, self.phase
        role, llm = ROLE_OF_PHASE.get(phase, phase), self.action_map[action]["llm"]
        result = super().next_step(action)
        cost = self.total_cost - before
        self.b -= cost
        self.spent += cost
        self.n_calls += 1
        in_tok, out_tok = self._last_io
        usage = LC.pop_usage()

        lam_before = self.lam
        # Answers are never cut. One longer than the calibrated bound O_m is paid in full and logged.
        over_bound = self.CTRL is not None and out_tok > self.CTRL.out_bound.get(llm, float("inf"))
        if self.CTRL is not None and self.MODE != "none":
            self.CTRL.update_mu(llm, role, out_tok)
            if pend.get("t") is not None:
                self.lam = self.CTRL.update_lambda(self.lam, cost, pend["t"], self.BUDGET)
        if pend and action != pend.get("frozen"):
            self.n_switched += 1

        self.online_log.append({
            "step": self.n_calls, "phase": phase, "role": role, "llm": llm, "final": phase == "final",
            "n_in": in_tok, "n_out": out_tok, "n_out_model": usage["completion_tokens"],
            "finish_reason": usage["finish_reason"], "over_bound": bool(over_bound), "cost": cost,
            "est": pend.get("est"), "bound": pend.get("bound"), "b_before": pend.get("b_before"),
            "t": pend.get("t"), "target": pend.get("target"), "eta_t": pend.get("eta_t"),
            "cost_bar": cost / self.CTRL.c_ref if self.CTRL is not None else None,
            "lam_before": lam_before, "lam_after": self.lam,
            "z0_gap": pend.get("z0_gap"), "first_plan_forced": bool(pend.get("first_plan_forced")),
            "frozen": self.action_map[pend["frozen"]]["llm"] if pend.get("frozen") is not None else None,
        })
        self._pending = None
        return result
