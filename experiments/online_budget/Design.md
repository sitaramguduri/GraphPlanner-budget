# Online budget control for a frozen GraphPlanner policy: design

Status: **implemented**; λ update revised on 2026-11-19 (fixed per-step target B̄/T, horizon T, λ₀ = 0, no λ<sub>max</sub>; the previous version with ρ<sub>t</sub> = b<sub>t</sub>/ĥ<sub>t</sub> is archived at `~/storage/graphplanner/archive/online_alg_wrong_update_step_20261119/`). See §8 for implementation notes and how to run. Source method: `Post_Training_Online.pdf`
(Section 2, "Online Score Adjustment"). Nothing in the original `router_planner/` code
is modified; everything lives in `experiments/online_budget/`.

---

## 1. Problem

A trained GraphPlanner policy π<sub>θ₀</sub>(a | s) is **frozen** (θ = θ₀). Each question
gets a hard budget **B**. At step t the controller sees the workflow state s<sub>t</sub>
and the remaining budget b<sub>t</sub> (b₀ = B, b<sub>t+1</sub> = b<sub>t</sub> − c<sub>t</sub>)
and picks an action a = (role r, LLM m).

Goal: maximize final answer quality subject to **Σ c<sub>t</sub> ≤ B for every question**
(not on average). An execution that ends without an answer counts as a failure (score 0).

Baseline to beat: our **baseline degradation** test (`experiments/budget_degradation/`),
where the frozen policy runs unchanged and is cut off when the budget runs out. That
baseline can overshoot B on the final call; this method must not.

## 2. Method (PDF Eq. 3–9)

| Step | Equation | Notes for our code |
|---|---|---|
| Cost estimate | ĉ<sub>t</sub>(a) = p<sup>in</sup><sub>m</sub> N<sup>in</sup><sub>t</sub>(a) + p<sup>out</sup><sub>m</sub> μ<sub>m,r</sub> (Eq. 3) | Our cost units (GPT-2 tokens × config price), the same as Table 3 and the degradation sweep. The PDF's /10⁶ is dropped. |
| Output-length learning | μ<sub>m,r</sub> ← (1−β) μ<sub>m,r</sub> + β N<sup>out</sup><sub>t</sub> (Eq. 4) | After every call, for the (model, role) used |
| Affordable set | F<sub>t</sub> = {a ∈ A(s<sub>t</sub>) : c̄<sub>t</sub>(a) ≤ b<sub>t</sub>} (Eq. 5) | A(s<sub>t</sub>) = the env's `action_mask`; c̄ = guaranteed upper bound (§3.3) |
| Score adjustment | z̃<sub>t</sub>(a) = z₀(s<sub>t</sub>,a) − λ<sub>t</sub> ĉ<sub>t</sub>(a) / C<sub>ref</sub> (Eq. 6) | z₀ = log π<sub>θ₀</sub>(a \| s), so the argmax ordering is the same as with logits |
| Action choice | a<sub>t</sub> = argmax over F<sub>t</sub> of z̃<sub>t</sub>(a) (Eq. 7) | Greedy, like the normal test |
| Normalization | C̄ = C / C<sub>ref</sub>, B̄ = B / C<sub>ref</sub> | C<sub>ref</sub> = median cost of one call on the training (calibration) questions |
| Target spend per call | target = B̄ / T, **fixed for the whole question** | T = `--horizon` (default 15): the maximum number of LLM calls per question (§3.5) |
| Price update | λ₀ = 0;  λ<sub>t+1</sub> = max(0, λ<sub>t</sub> + η(t) · (c<sub>t</sub> / C<sub>ref</sub> − B̄ / T)) | η(t) = η (`--eta_schedule const`) or η / √(t+1) (`sqrt`). A call above the per-step target raises λ, so cheaper actions win; a cheaper call lowers it (not below 0) |

## 3. Design decisions

### 3.1 Frozen policies
1. **v1** first: batch 8, mostly Qwen, about 7 calls per question, with a clean degradation curve.
2. **v3** next: Gemma-only, about 9 calls per question.
3. Later: v4 (1 call, Qwen/Mistral) as a "do no harm" check where the budget doesn't bind, and
   any future policies. Each policy gets its own calibration run (§4).

### 3.2 When nothing is affordable: two variants, both run
- **(A) Reserve.** An action is affordable only if
  c̄(a) + c̄<sub>final</sub> ≤ b<sub>t</sub>, where c̄<sub>final</sub> is the worst-case cost of
  the cheapest final-answer call. Once only the final answer fits, only executor actions are
  allowed: the root gets the completed sub-answers as context (as in the degradation test's
  forced finish), and the frozen policy picks the LLM from the affordable ones. Every question
  gets an answer and none goes over B.
  *(An extension to the PDF.)*
- **Horizon.** A non-final action at step t (0-based) is allowed only if t + 1 < T, so a call
  is always left for the final answer; at step T − 1 only the final answer can be made (forced
  finish if needed). If even the final answer doesn't fit in b<sub>t</sub>, the question fails
  with no call (only possible when B is too small for one direct answer).
- The earlier failure variant (B: stop when nothing is affordable, score 0) was removed.

The original GraphPlanner has no per-question budget, so it has no rule for this case.

### 3.3 Generation limit and the cost upper bound
- **L = 512** output tokens per call: the code's default
  (`model_prompting(max_token_num=512)`; the env never overrides it).
- **Unit mismatch:** vLLM enforces 512 in each model's *own* tokens, but cost is counted in
  *GPT-2* tokens. 512 model tokens can be more than 512 GPT-2 tokens (e.g. Gemma, code), so
  p·(N<sup>in</sup> + 512) is not a guaranteed bound.
- **Fix:** calibration records each output in both GPT-2 tokens and model tokens
  (`completion_tokens`). For each model m:
  O<sub>m</sub> = 1.1 × (largest GPT-2 output count observed when the model hit 512 model tokens).
  Then c̄<sub>t</sub>(a) = p<sup>in</sup><sub>m</sub> N<sup>in</sup><sub>t</sub>(a) + p<sup>out</sup><sub>m</sub> O<sub>m</sub>.
- The **over-budget rate** in every result table checks this bound (expected 0%). If it is
  ever above 0, raise the margin.

### 3.4 Prompt length N<sup>in</sup><sub>t</sub>(a): exact
The three prompt builders (`planner`, `executor`, `summarizer` in `route_env.py`) depend only on
the current node, its context and the role, **not on the LLM**. Every model is counted with
the same GPT-2 tokenizer. So at each step we build the **3 role prompts without sending them**,
count their tokens, and get N<sup>in</sup> for all 15 actions (models differ only in price
and μ). Prompt code is reused, not copied, wherever possible, so the lengths match the real calls exactly.

### 3.5 Horizon T
T (`--horizon`, default 15) is the maximum number of LLM calls per question. It sets the fixed
per-step target B̄ / T used in the λ update and caps the workflow length (§3.2). With the default
it never binds the workflow itself (Phase 2: at most 10 calls; Phase 1 D2W2: 11 calls), so it acts
through the target only. The remaining-calls estimate ĥ<sub>t</sub> of the earlier version is no longer used.

### 3.6 Hyperparameters
| Parameter | How it's set |
|---|---|
| C<sub>ref</sub> | Median cost of a single call in calibration |
| μ<sub>m,r</sub> start values | Mean GPT-2 output length per (model, role) in calibration |
| β | 0.1 (Eq. 4 smoothing) |
| η, η schedule | Small grid on the **calibration split** at the target budget; best accuracy wins (λ₀ = 0 and no upper limit on λ, by design) |
| T | `--horizon`, default 15 |

Hyperparameters are **never** tuned on test questions.

### 3.7 Online state
- **λ starts at 0 for every question** (b₀ = B is per question).
- **μ is shared** across questions and updated online (Eq. 4), starting from the calibrated
  values. Test questions run in parallel threads, so update order isn't deterministic; the
  fixed calibrated start keeps runs comparable.

## 4. Calibration (per policy)

**Data:** about 220 **training** questions (20 per task, fixed seed), separate from the test set.
**Run:** the frozen policy with no budget, logging every call:
role, LLM, depth, N<sup>in</sup> (GPT-2), N<sup>out</sup> (GPT-2), N<sup>out</sup> (model tokens), cost,
whether it hit the 512 limit, and the policy's top two z₀ values.

**Outputs** (`calibration_<policy>.json`):
1. μ<sub>m,r</sub> start values (§3.6)
2. O<sub>m</sub> output bound per model (§3.3)
3. C<sub>ref</sub> (§3.6)
4. average workflow length (reported; no longer used by the controller)
5. distribution of z₀ gaps, to judge which λ values change decisions (§3.6)

Time: about 30 min per policy.

## 5. Evaluation

**Test data:** the 110-question small test set (10 per task), **3 repeats**, the same as the
v1 degradation curve so the results compare directly. Full 556-question runs come later, for the final numbers.

**Budget:** **B = 300** first. (At 500, v1's hard cut loses only 2.7 points, within the noise.
At 300 it loses 6.1, so there's a measurable gap to recover.)

**Methods at B = 300 (v1, then v3):**

| Method | What it isolates | Status (v1) |
|---|---|---|
| Frozen, unlimited | Reference | done: 55.2 ± 2.8% |
| Frozen + hard cut (baseline degradation) | The degradation to beat | done: 49.1 ± 2.0% |
| Affordable set only (λ = 0), reserve | Effect of enforcement alone (Eq. 5) | to run |
| Fixed λ (η = 0), reserve | Effect of the cost penalty without pacing (Eq. 6) | to run |
| **Full method, reserve (A)** | Proposed method | to run |
| **Full method, failure (B)** | PDF rule as written | to run |

**Metrics:** accuracy (mean ± std over repeats) and per-domain accuracy; actual cost
(mean and median); **over-budget rate** (must be 0% for all new methods); **failure rate**
(questions with no answer); LLM calls per question; how often the final action differs from the
frozen policy's own choice.

## 6. Planned files (`experiments/online_budget/`)

| File | Purpose |
|---|---|
| `calibrate.py` | Calibration run and statistics (§4) |
| `online_env.py` | `Env_route` subclass: budget tracking, exact candidate prompt lengths, affordable set with the reserve and the horizon T |
| `controller.py` | Cost estimator (Eq. 3–4), score adjustment and choice (Eq. 6–7), λ update (Eq. 8–9) |
| `run_online_sweep.py` | Loads a checkpoint, runs the methods in §5 with repeats, writes per-question CSVs, `summary.csv`, plot |

Same patching approach as `budget_degradation/` and `collapse_fix/`: subclass and wrap,
never edit the original code.

## 7. Estimated time (v1)

| Step | Time |
|---|---|
| Calibration | about 30 min |
| Tuning (6–9 runs on the calibration split) | about 1–1.5 h |
| Evaluation (4 new methods × 3 repeats) | about 2 h |
| Repeat for v3 | about 3.5–4 h |

## 8. Implementation notes (changes from the design above)

1. **Probe pass in calibration.** v1 sends about 99% of its calls to Qwen, so the policy pass alone
   gives no output lengths for the other models. `calibrate.py` also runs a fixed workflow with
   each model in every role (planner → executors → summarizer → final answer) on
   `--probe_per_task` training questions per task.
2. **Output bound (revised).** The first rule (512 × max GPT-2/model token ratio
   over all outputs × 1.1) gave O = 1,434 for Qwen: the highest ratios come from *short* code
   answers (GPT-2 splits indentation into many tokens), not from answers that reach 512 tokens.
   At B = 300 that made Qwen unaffordable even for one direct answer. Now:
   - **O<sub>m</sub> = 1.1 × the longest output (GPT-2 tokens) seen at the 512-token limit** in
     calibration (per model if it hit the limit ≥ 10 times, else the max over all models).
     For v1: 666 → **O = 733** for all models. (`--bound_rule long_ratio` keeps the
     alternative: ratio over outputs ≥ 256 model tokens.)
   - **No output cutting (changed 2026-11-17).** The budget is enforced only before a request is
     sent: a (role, model) pair whose worst-case cost doesn't fit is not called. The answer that
     comes back is never shortened. The only length limit is the request's own `max_tokens = 512`
     (model tokens), the same as in training and testing. An answer longer than O<sub>m</sub> GPT-2
     tokens is paid in full and logged (`over_bound` per call, `pct_over_bound` in the summary);
     `pct_over_budget` shows whether any question went over budget because of it. Runs before this
     date cut such answers to O<sub>m</sub>.
3. **Reserve check per action.** In the reserve variant a non-final action a is affordable only if
   c̄(a) + c̄<sub>final</sub>(after a) ≤ b<sub>t</sub>, where c̄<sub>final</sub> is the cheapest model's
   worst-case final answer, with a prompt that includes a's output (up to O<sub>m(a)</sub> tokens)
   when a produces an answer, plus 16 tokens of slack. If no non-final action fits, the
   workflow is force-finished (completed sub-answers → final answer) and the frozen policy
   picks the final executor among the affordable ones.
4. **λ update (2026-11-19).** After each call, the call's actual normalized cost c<sub>t</sub> / C<sub>ref</sub>
   is compared with the fixed target B̄ / T. t is the 0-based call index within the question.
5. **η = 0.** λ stays at 0: the hard check alone (frozen choices whenever they are allowed).
6. **Speed (exact, no change in results).**
   - The policy's history-table pass (`his_dbl`, over the whole memory: 5,902 entries for v1) is
     the same at every test step, because the memory is read-only. It's now computed once per
     run and reused (`common.enable_history_cache`). Checked: identical log-probs (max difference
     2e-6) and actions; router call 166 ms → 2 ms.
   - Token counts use the fast GPT-2 tokenizer; checked identical to the env's tokenizer on
     5,859 texts (`check_tokenizer.py`). No measurable speed gain; kept since it's verified identical.

7. **Alternative implementation (archived, not in the repo).** A primal–dual controller following
   `online_algorithm.pdf` was implemented and tested on v4-bs8: GraphPlanner fixes the role and the
   controller picks only the model by score − λ·Ĉ, with λ₁ = 0, λ ← [λ + η(C − B/T)]₊ and T = 10. With
   the reserve it scored 54.2–55.2% for η ≤ 0.01 and 49–50% for η ≥ 0.1 at B = 300. Code:
   `~/storage/graphplanner/archive/online_budget_primal_dual_version_20261117/`; results:
   `~/storage/graphplanner/online/v4bs8/pd_b300*/`. A copy of this version as it was before that
   change is at `~/storage/graphplanner/archive/online_budget_price_version_20261116/`.

### Files and commands
| File | Role |
|---|---|
| `llm_calls.py` | Intercepts the env's LLM calls: dry-run prompt builds and vLLM token usage |
| `controller.py` | Eq. 3–9 |
| `online_env.py` | `Env_route` subclass: budget, exact prompt lengths, hard check (reserve + horizon T), forced finish, call log |
| `common.py` | Patched test loop (the controller picks each action) and shared helpers |
| `calibrate.py` | Calibration (§4 and note 1) → `calibration.json` |
| `run_online.py` | Runs methods (η × η schedule, at horizon T) × repeats at a budget → per-question CSVs, `summary.csv` |

```bash
python experiments/online_budget/calibrate.py --model <ckpt> --out_dir <dir>/calib
python experiments/online_budget/run_online.py --model <ckpt> --calib <dir>/calib/calibration.json \
    --budget 300 --horizon 15 --eta 0 0.5 1 --eta_schedule const --repeats 3 --out_dir <dir>/b300
```
Per-question CSVs include a `steps` column (JSON): every call's role, LLM, input/output tokens,
cost, normalized cost, estimated cost, bound, budget before, step t, target B̄/T, η(t), λ before/after, z₀ gap and the frozen policy's choice.
