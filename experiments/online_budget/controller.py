"""Online score adjustment with a fixed per-step target (see Design.md, section 2).

All costs are normalized by C_ref (median cost of one call on the training questions,
from calibration):  C_bar = C / C_ref,  B_bar = B / C_ref,  target = B_bar / T  (fixed per query).

Per question (stored on the env): remaining normalized budget b_t, price lambda_t (starts at 0).
  choice : argmax over allowed actions of log pi0(a|s_t) - lambda_t * c_hat(a) / C_ref
  update : lambda_{t+1} = max(0, lambda_t + eta(t) * (C(a_t) / C_ref - target))

Shared across all questions (one Controller object): prices, output bounds O_m, C_ref,
the horizon T, the step-size rule eta(t), and the output-length estimates mu[(model, role)],
which are updated online.
"""
import json
import threading

import numpy as np

ROLES = ("planner", "executor", "summarizer")


class Controller:
    def __init__(self, calib, prices, eta=0.0, eta_schedule="const", horizon=15, beta=0.1):
        """
        calib        : dict from calibrate.py (mu, out_bound, c_ref)
        prices       : {llm: (input_price, output_price)} from the env config
        eta          : step size of the lambda update (0 = lambda stays 0)
        eta_schedule : "const" -> eta(t) = eta;  "sqrt" -> eta(t) = eta / sqrt(t + 1)
        horizon      : T, the maximum number of LLM calls per question (target = B_bar / T)
        """
        self.prices = prices
        self.mu = {tuple(k.split("|")): float(v) for k, v in calib["mu"].items()}
        self.out_bound = {m: float(v) for m, v in calib["out_bound"].items()}
        self.c_ref = float(calib["c_ref"])
        if eta_schedule not in ("const", "sqrt"):
            raise ValueError(f"unknown eta_schedule {eta_schedule!r}")
        if int(horizon) < 1:
            raise ValueError("horizon T must be >= 1")
        self.eta, self.eta_schedule, self.horizon, self.beta = float(eta), eta_schedule, int(horizon), beta
        self._lock = threading.Lock()
        # fallback for a (model, role) never seen in calibration: mean of that role
        self._role_mean = {r: float(np.mean([v for (m, rr), v in self.mu.items() if rr == r]))
                           for r in ROLES if any(rr == r for (_, rr) in self.mu)}

    @classmethod
    def from_file(cls, path, prices, **kw):
        with open(path) as f:
            return cls(json.load(f), prices, **kw)

    # ------------------------------------------------------------ Eq. 3 / 5
    def mu_of(self, llm, role):
        return self.mu.get((llm, role), self._role_mean.get(role, 200.0))

    def est_cost(self, llm, role, n_in):
        """Eq. 3: c_hat = p_in * N_in + p_out * mu."""
        p_in, p_out = self.prices[llm]
        return p_in * n_in + p_out * self.mu_of(llm, role)

    def bound_cost(self, llm, n_in):
        """Eq. 5 upper bound: c_bar = p_in * N_in + p_out * O_m (O_m = output bound, Design 3.3)."""
        p_in, p_out = self.prices[llm]
        return p_in * n_in + p_out * self.out_bound[llm]

    # ------------------------------------------------------------ Eq. 4
    def update_mu(self, llm, role, n_out):
        with self._lock:
            old = self.mu_of(llm, role)
            self.mu[(llm, role)] = (1 - self.beta) * old + self.beta * n_out

    # ------------------------------------------------------------ choice
    def choose(self, z0, affordable, est_costs, lam):
        """argmax over the affordable (role, model) actions of z0(a) - lam * c_hat(a) / C_ref.

        z0, est_costs: arrays over all actions; affordable: boolean array.
        Returns (action or None, adjusted scores).
        """
        adj = z0 - lam * est_costs / self.c_ref
        adj = np.where(affordable, adj, -np.inf)
        if not np.isfinite(adj).any():
            return None, adj
        return int(np.argmax(adj)), adj

    # ------------------------------------------------------------ lambda update
    def eta_at(self, t):
        """Step size at step t (0-based call index within the question)."""
        return self.eta if self.eta_schedule == "const" else self.eta / np.sqrt(t + 1)

    def target(self, budget):
        """Fixed per-step target in normalized units: B_bar / T = B / (C_ref * T)."""
        return budget / (self.c_ref * self.horizon)

    def update_lambda(self, lam, cost, t, budget):
        """lam <- max(0, lam + eta(t) * (cost / C_ref - B_bar / T)); cost in raw units."""
        return max(0.0, float(lam + self.eta_at(t) * (cost / self.c_ref - self.target(budget))))


def prices_from_env(env):
    return {m: (float(d["input_price"]), float(d["output_price"])) for m, d in env.llm_data.items()}
