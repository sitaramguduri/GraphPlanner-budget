"""Budget-aware environment for online score adjustment (see Design.md).

The trained policy is never changed. This env adds what the controller needs:
  * per-question remaining budget b_t, price lambda_t (starts at 0), call log
  * exact input length of each candidate role (dry-run prompt builds)
  * the hard check before every call (MODE "reserve"):
      - a non-final action is allowed only if its worst-case cost plus the cheapest worst-case
        final answer after it fits in b_t, and at least one call is left after it (t + 1 < T)
      - a final answer is allowed if its own worst-case cost fits in b_t
      - nothing allowed: force the final answer now (completed sub-answers as context);
        if even the final answer doesn't fit, the question fails (no call is made)
    MODE "none": no budget (calibration / unlimited reference)
  * lambda update after every call with the fixed per-step target B / (C_ref * T)

Configuration is class-level (CTRL, BUDGET, MODE) because train.test_agent_on_dataset
builds its own env from the name `Env_route`, which we patch to this class.
"""
import numpy as np
import torch

from router_planner.dynamic_router.route_env import Env_route

import llm_calls as LC

SLACK_TOKENS = 16   # GPT-2 tokens of headroom when joining texts (BPE boundary effects)


class OnlineEnv(Env_route):
    CTRL = None        # controller.Controller (shared by all questions) or None
    BUDGET = None      # per-question budget B (cost units) or None = unlimited
    MODE = "none"      # "none" | "reserve"

    # ------------------------------------------------------------ episode state
    def reset(self):
        out = super().reset()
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
        return out

    def compute_cost(self, llm_name, input_text, output_text):
        in_tok, out_tok = LC.n_tokens(input_text), LC.n_tokens(output_text)
        self._last_io = (in_tok, out_tok)
        d = self.llm_data[llm_name]
        return in_tok * d["input_price"] + out_tok * d["output_price"]

    # ------------------------------------------------------------ prompt lengths
    def _any_llm(self):
        return next(iter(self.llm_data))

    def is_final_exec(self):
        """True if an executor action now writes the final answer (mirrors _step_executor)."""
        node = self.current_node
        return node is not None and node["depth"] == 0 and (bool(node.get("summary")) or not node["planned"])

    def role_prompt_tokens(self, roles):
        """Exact GPT-2 input length per role at the current node, without calling an LLM."""
        node, llm, out = self.current_node, self._any_llm(), {}
        with LC.dry_run():
            if "planner" in roles:
                self.planner(node["query"], llm, self._get_full_context(node))
                out["planner"] = LC.n_tokens(LC.dry_prompt())
            if "executor" in roles:
                fc = self._get_full_context(node)
                if node["depth"] == 0 and node.get("summary"):
                    self.executor(node["query"], llm, if_final=True, context=node["summary"], full_context=fc)
                elif node["depth"] == 0 and not node["planned"]:
                    self.executor(node["query"], llm, if_final=True, context="", full_context=fc)
                else:
                    self.executor(node["query"], llm, if_final=False, full_context=fc)
                out["executor"] = LC.n_tokens(LC.dry_prompt())
            if "summarizer" in roles:
                ctx = "\n".join(c["response"] for c in node["children"] if c.get("response"))
                self.summarizer(ctx, llm, parent_query=node["query"])
                out["summarizer"] = LC.n_tokens(LC.dry_prompt())
        return out

    def _collect_answers(self, node, out):
        for child in node.get("children", []):
            if child.get("response"):
                out.append(f"Q: {child['query']}\nA: {child['response']}")
            self._collect_answers(child, out)
        return out

    def _forced_answers(self):
        root = self.root_node
        answers = self._collect_answers(root, [])
        if root.get("summary"):
            answers = [root["summary"]] + answers
        if not answers:      # nothing answered yet: give the final answer the plan (as the hard cut does)
            plans = [s["output"] for s in getattr(self, "step_log", []) if s["role"] == "planner" and s.get("output")]
            if plans:
                answers = ["Plan (sub-questions):\n" + "\n".join(plans)]
        return answers

    def forced_final_tokens(self, extra_query=None):
        """Input length of the final answer if we force-finished now.
        extra_query: also include a placeholder for one more answer to this query
        (its answer length is added separately, as O_m tokens)."""
        root, llm = self.root_node, self._any_llm()
        answers = self._forced_answers()
        if extra_query is not None:
            answers = answers + [f"Q: {extra_query}\nA: "]
        fc = self._get_full_context(root)
        with LC.dry_run():
            if answers:
                self.executor(root["query"], llm, if_final=True, context="\n\n".join(answers), full_context=fc)
            else:
                self.executor(root["query"], llm, if_final=True, context="", full_context=fc)
            return LC.n_tokens(LC.dry_prompt()) + SLACK_TOKENS

    # ------------------------------------------------------------ decision
    def decide(self, z0, mask):
        """Return ("act", a) | ("force", None) | ("fail", None). z0 = log pi(a|s) over all actions."""
        valid = np.asarray(mask) > 0
        frozen = int(np.argmax(np.where(valid, z0, -np.inf)))
        zs = np.sort(z0[valid])[::-1]
        gap = float(zs[0] - zs[1]) if len(zs) > 1 else float("nan")
        idx = np.flatnonzero(valid)

        if self.CTRL is None or self.MODE == "none":
            self._pending = {"frozen": frozen, "z0_gap": gap}
            return "act", frozen

        t, T = self.n_calls, self.CTRL.horizon
        roles = {self.action_map[a]["role"] for a in idx}
        n_in = self.role_prompt_tokens(roles)
        est = np.zeros(self.num_actions)
        bound = np.full(self.num_actions, np.inf)
        for a in idx:
            r, m = self.action_map[a]["role"], self.action_map[a]["llm"]
            est[a] = self.CTRL.est_cost(m, r, n_in[r])
            bound[a] = self.CTRL.bound_cost(m, n_in[r])

        # hard check (normalized or raw units give the same comparisons)
        final_now = self.is_final_exec()
        affordable = valid & (bound <= self.b)
        node = self.current_node
        base = with_ans = None
        cheapest_final = lambda n: min(self.CTRL.bound_cost(m, n) for m in self.llm_data)
        for a in idx:
            if not affordable[a]:
                continue
            r, m = self.action_map[a]["role"], self.action_map[a]["llm"]
            if r == "executor" and final_now:
                continue                      # this *is* the final answer
            if t + 1 >= T:                    # no call left after it for the final answer
                affordable[a] = False
                continue
            if r == "planner":                # no new answer text
                base = self.forced_final_tokens() if base is None else base
                n_final = base
            else:                             # adds one answer of up to O_m tokens
                with_ans = self.forced_final_tokens(node["query"]) if with_ans is None else with_ans
                n_final = with_ans + self.CTRL.out_bound[m]
            affordable[a] = bound[a] + cheapest_final(n_final) <= self.b

        a, _ = self.CTRL.choose(z0, affordable, est, self.lam)
        first_plan_forced = False
        if a is None and t == 0 and all(self.action_map[i]["role"] == "planner" for i in idx):
            # plan first (--require_plan_first): the first call is always a plan, as in the hard cut,
            # even if the worst-case check says it doesn't fit; the controller picks which planner
            a, _ = self.CTRL.choose(z0, valid, est, self.lam)
            first_plan_forced = True
        if a is None:
            # fail only if a final answer was itself a valid choice and didn't fit; otherwise
            # (e.g. first step with --require_plan_first, where only planners are valid) force
            # the final answer: force_finish() makes the executors valid
            exec_valid = any(self.action_map[i]["role"] == "executor" for i in idx)
            return ("fail", None) if final_now and exec_valid else ("force", None)

        r = self.action_map[a]["role"]
        self._pending = {"frozen": frozen, "z0_gap": gap, "t": t, "target": self.CTRL.target(self.BUDGET),
                         "eta_t": self.CTRL.eta_at(t), "est": float(est[a]), "bound": float(bound[a]),
                         "n_in": n_in[r], "b_before": self.b, "lam_before": self.lam,
                         "first_plan_forced": first_plan_forced}
        return "act", a

    def force_finish(self):
        """Stop planning; answer from the completed sub-answers (as in budget_env.py)."""
        root = self.root_node
        answers = self._forced_answers()
        if answers:
            root["summary"] = "\n\n".join(answers)
            root["planned"] = True
            root["status"] = "summarizing"     # executor at root with summary -> final answer
            self.state = torch.as_tensor(self.embedding_model.get_embedding(root["summary"]),
                                         dtype=torch.float32).to(self.device)
        else:
            root["summary"] = None
            root["planned"] = False            # executor at an unplanned root -> direct answer
            root["status"] = "pending"
            self.state = self.to_tensor(self.current_query["query_embedding"]).to(self.device)
        self.current_node = root
        mask = np.zeros(self.num_actions, dtype=np.float32)
        for idx, info in self.action_map.items():
            if info["role"] == "executor":
                mask[idx] = 1.0
        self.action_mask = mask
        if self.forced_at is None:
            self.forced_at = self.n_calls

    # ------------------------------------------------------------ step + online updates
    def next_step(self, action):
        pend, before = self._pending or {}, self.total_cost
        final = self.is_final_exec() and self.action_map[action]["role"] == "executor"
        result = super().next_step(action)
        cost = self.total_cost - before
        self.b -= cost
        self.spent += cost
        self.n_calls += 1
        in_tok, out_tok = self._last_io
        usage = LC.pop_usage()
        role, llm = self.action_map[action]["role"], self.action_map[action]["llm"]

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
            "step": self.n_calls, "role": role, "llm": llm, "final": final,
            "n_in": in_tok, "n_out": out_tok, "n_out_model": usage["completion_tokens"],
            "finish_reason": usage["finish_reason"], "over_bound": bool(over_bound), "cost": cost,
            "est": pend.get("est"), "bound": pend.get("bound"), "b_before": pend.get("b_before"),
            "t": pend.get("t"), "target": pend.get("target"), "eta_t": pend.get("eta_t"),
            "cost_bar": cost / self.CTRL.c_ref if self.CTRL is not None else None,
            "lam_before": lam_before, "lam_after": self.lam,
            "z0_gap": pend.get("z0_gap"), "first_plan_forced": bool(pend.get("first_plan_forced")),
            "frozen": (f"{self.action_map[pend['frozen']]['role']}:{self.action_map[pend['frozen']]['llm']}"
                       if pend.get("frozen") is not None else None),
        })
        self._pending = None
        return result
