"""Environment changes used by v16 (and later runs), shared by training and every test/budget tool.

They are applied by patching the original Env_route class / route_env.model_prompting at run
time; no file in router_planner/ is edited. A policy must be tested with the same changes it
was trained with (v16: --max_tokens 1024 --full_task_context 1 --require_plan_first 1).

  max_tokens          answer limit of every LLM call (original 512)
  full_task_context   1 = the planner and the sub-answerers get the FULL formatted task (answer
                      options, MBPP tests, format rules) as their "Original query"; the final
                      answerer is unchanged (it already gets the formatted task)
  require_plan_first  1 = at the first step only planner actions are allowed (no direct answer).
                      A budget tool that has to cut a workflow (forced finish) still may answer
                      directly: its own executor-only mask replaces this one.
  cache_embeddings    1 = parse each stored query embedding once (exact speed-up; the original
                      reset() re-parses every stored embedding for every episode)

Usage in a script:
    import env_changes as EC
    EC.add_args(parser)                 # adds the four flags
    a = parser.parse_args()
    ...                                 # e.g. llm_calls.install() first, if the tool uses it
    print(EC.apply_from_args(a))        # call AFTER anything else that replaces model_prompting
"""
import threading

import router_planner.dynamic_router.route_env as RE
from router_planner.shared.task_prompting import generate_task_query

_applied = {}


def add_args(p):
    p.add_argument("--max_tokens", type=int, default=None,
                   help="answer limit of every LLM call (original: 512; v16: 1024)")
    p.add_argument("--full_task_context", type=int, default=0,
                   help="1 = planner and sub-answerers see the full formatted task (v16: 1)")
    p.add_argument("--require_plan_first", type=int, default=0,
                   help="1 = planning required at the first step (v16: 1)")
    p.add_argument("--cache_embeddings", type=int, default=1,
                   help="1 = parse stored query embeddings once (exact speed-up)")
    return p


def apply_from_args(a):
    return apply(max_tokens=a.max_tokens, full_task_context=a.full_task_context,
                 require_plan_first=a.require_plan_first, cache_embeddings=a.cache_embeddings)


def apply(max_tokens=None, full_task_context=0, require_plan_first=0, cache_embeddings=1):
    """Patch route_env in place (once per process). Returns the active changes."""
    want = {"max_tokens": max_tokens, "full_task_context": int(bool(full_task_context)),
            "require_plan_first": int(bool(require_plan_first)), "cache_embeddings": int(bool(cache_embeddings))}
    if _applied:
        if _applied != want:
            raise RuntimeError(f"env changes already applied as {_applied}, now asked for {want}")
        return {k: v for k, v in _applied.items() if v}
    _applied.update(want)

    if cache_embeddings:
        orig_to_tensor, cache, lock = RE.Env_route.to_tensor, {}, threading.Lock()

        def to_tensor(self, s):
            # Both callers (reset) do .to(self.device) right after: keep the tensor on that device
            # (the .to() is then a no-op). Same string -> same values, so this is exact.
            key = (s, str(self.device))
            t = cache.get(key)
            if t is None:
                with lock:
                    t = cache.get(key)
                    if t is None:
                        t = cache[key] = orig_to_tensor(self, s).to(self.device)
            return t
        RE.Env_route.to_tensor = to_tensor

    if max_tokens:
        inner = RE.model_prompting     # whatever is installed now (original, or llm_calls' wrapper)

        def model_prompting(llm_model, prompt, max_token_num=None, temperature=0.1, top_p=0.7):
            return inner(llm_model, prompt, max_token_num=max_tokens, temperature=temperature, top_p=top_p)
        RE.model_prompting = model_prompting

    if full_task_context:
        orig_planner, orig_executor = RE.Env_route.planner, RE.Env_route.executor

        def formatted(env):
            return generate_task_query(task_name=env.current_query["task_name"], sample_data=env.current_query)

        def planner(self, query, llm_name="mistral-nemo-12b-instruct", context=None):
            if context is not None:
                context = dict(context, original_query=formatted(self))
            return orig_planner(self, query, llm_name, context)

        def executor(self, query, llm_name="mistral-nemo-12b-instruct", if_final=False, context="",
                     full_context=None):
            if not if_final and full_context is not None:          # sub-answerers only
                full_context = dict(full_context, original_query=formatted(self))
            return orig_executor(self, query, llm_name, if_final=if_final, context=context,
                                 full_context=full_context)
        RE.Env_route.planner, RE.Env_route.executor = planner, executor

    if require_plan_first:
        orig_mask = RE.Env_route._compute_action_mask

        def _compute_action_mask(self, is_first_step=False):
            mask = orig_mask(self, is_first_step=is_first_step)
            if is_first_step:
                plan_only = mask.copy()
                for i, info in self.action_map.items():
                    if info["role"] != "planner":
                        plan_only[i] = 0.0
                if plan_only.sum() > 0:                   # (planner always allowed at the root)
                    return plan_only
            return mask
        RE.Env_route._compute_action_mask = _compute_action_mask

    return {k: v for k, v in _applied.items() if v}
