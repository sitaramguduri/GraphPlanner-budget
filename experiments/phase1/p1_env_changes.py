"""Phase-1 environment changes (static_router/route_env.py), applied by patching at run time.
No file in router_planner/ is edited. A policy must be tested with the changes it was trained with.

  max_tokens          answer limit of every LLM call (original 512)                    [Phase 2: fix D]
  full_task_context   1 = prompts follow the paper's templates (Tables 19-21), as the Phase-2 code does:
                      planner and sub-answerers get "Original query" = the FULL formatted task (answer
                      options, format rules, MBPP tests), the query hierarchy and the previous sibling
                      answers; the summarizer gets its PARENT QUERY (the node's question) next to the
                      child answers. Original Phase-1 code: planner = bare query, sub-answerer = bare
                      sub-question, summarizer = no question at all. The final answer is unchanged
                      (it already gets the formatted task).                             [Phase 2: fix B]
  cache_embeddings    1 = parse each stored query embedding once (exact speed-up; reset() re-parses all
                      stored embeddings for every episode)
  summarizer_role     1 = summarizer steps use the policy's SUMMARIZER block (role 2). The original env
                      passes role 1 (executor) for them, so the summarizer block is never used or trained.
                      Used through role_of(env, his_index) by the training / test loops.

    import p1_env_changes as P1E
    P1E.add_args(parser); a = parser.parse_args(); print(P1E.apply_from_args(a))
"""
import threading

import router_planner.static_router.route_env as SR
from router_planner.shared.task_prompting import generate_task_query

ACTIVE = {}


def add_args(p):
    p.add_argument("--max_tokens", type=int, default=None, help="answer limit per LLM call (original 512)")
    p.add_argument("--full_task_context", type=int, default=0, help="1 = paper prompt templates with full task")
    p.add_argument("--cache_embeddings", type=int, default=1, help="1 = parse stored embeddings once (exact)")
    p.add_argument("--summarizer_role", type=int, default=0, help="1 = summarizer steps use role 2")
    return p


def apply_from_args(a):
    return apply(a.max_tokens, a.full_task_context, a.cache_embeddings, a.summarizer_role)


def role_of(env, his_index):
    """Role index the policy should use for the decision at the current step."""
    if ACTIVE.get("summarizer_role") and env.phase == "summarizer":
        return 2
    return his_index


def _formatted(env):
    return generate_task_query(task_name=env.current_query["task_name"], sample_data=env.current_query)


def summarizer_prompt(parent_query, context):
    """Summarizer prompt with the parent query (paper Table 21; same wording as the Phase-2 code)."""
    return f"""You are a professional summarizer. Synthesize the following child answers into a comprehensive, coherent response that directly addresses the PARENT QUERY.

PARENT QUERY:
{parent_query}

CHILD ANSWERS:
{context}

Instructions:
- Create a complete answer to the parent query based on the child answers
- Maintain all important information from the child answers
- Ensure the response is coherent and well-structured
- This summary will be used as the complete response to the parent query

Summary:"""


def _context_block(env, hierarchy, siblings):
    s = f"Original query: {_formatted(env)}\n"
    if hierarchy:
        s += "Query hierarchy:\n" + "".join(f"  Level {i + 1}: {q}\n" for i, q in enumerate(hierarchy))
    if siblings:
        s += "\nPrevious related responses:\n" + "".join(f"Q: {q}\nA: {r}\n\n" for q, r in siblings)
    return s


def apply(max_tokens=None, full_task_context=0, cache_embeddings=1, summarizer_role=0):
    want = {"max_tokens": max_tokens, "full_task_context": int(bool(full_task_context)),
            "cache_embeddings": int(bool(cache_embeddings)), "summarizer_role": int(bool(summarizer_role))}
    if ACTIVE:
        if ACTIVE != want:
            raise RuntimeError(f"Phase-1 env changes already applied as {ACTIVE}, now asked for {want}")
        return {k: v for k, v in ACTIVE.items() if v}
    ACTIVE.update(want)

    if cache_embeddings:
        orig_to_tensor, cache, lock = SR.Env_route.to_tensor, {}, threading.Lock()

        def to_tensor(self, s):
            # callers do .to(self.device) right after; same string -> same values, so this is exact
            key = (s, str(self.device))
            t = cache.get(key)
            if t is None:
                with lock:
                    t = cache.get(key)
                    if t is None:
                        t = cache[key] = orig_to_tensor(self, s).to(self.device)
            return t
        SR.Env_route.to_tensor = to_tensor

    if max_tokens:
        inner = SR.model_prompting

        def model_prompting(llm_model, prompt, max_token_num=None, temperature=0.1, top_p=0.7):
            return inner(llm_model, prompt, max_token_num=max_tokens, temperature=temperature, top_p=top_p)
        SR.model_prompting = model_prompting

    if full_task_context:
        orig_executor = SR.Env_route.executor

        def planner(self, query, num, llm_name="mistral-nemo-12b-instruct"):
            stack = self.stack
            hierarchy = [n["query"] for n in stack[:-1]]                      # ancestors of this node
            siblings = []
            if len(stack) > 1:                                                 # earlier children of the parent
                par = stack[-2]
                siblings = list(zip(par["child_queries"], par["child_summaries"]))
            prompt = f"""You are a query decomposition assistant.

Your task is to decompose the user's query into exactly {num} atomic and independent sub-queries.
- Keep each sub-query self-contained and non-overlapping.
- Prefer factual, directly answerable units.
- Consider the context and previous responses when decomposing.
- Output EXACTLY {num} lines, one sub-query per line, no numbering or extra words.

Context:
{_context_block(self, hierarchy, siblings)}
User query:
{query}
"""
            resp = SR.model_prompting(self.llm_data[llm_name]["model"], prompt)
            return resp, prompt

        def executor(self, query, llm_name="mistral-nemo-12b-instruct", if_final=False, context=""):
            if if_final:                                                       # final answer: unchanged
                return orig_executor(self, query, llm_name, if_final=True, context=context)
            node = self.stack[-1]
            hierarchy = [n["query"] for n in self.stack]                       # root ... this leaf's node
            siblings = list(zip(node["leaf_queries"], node["leaf_responses"]))  # earlier leaves of this node
            # same wording as the Phase-2 sub-answer prompt (dynamic_router/route_env.py executor)
            prompt = f"""You are a helpful assistant. Given the following context, answer the specific sub-query. You must output according to the output format required in the query and do not output any additional information. Current sub-query to answer:
{query}

Context:
{_context_block(self, hierarchy, siblings)}

Answer:"""
            resp = SR.model_prompting(llm_model=self.llm_data[llm_name]["model"], prompt=prompt)
            return resp, prompt

        def summarizer(self, context, llm_name="mistral-nemo-12b-instruct"):
            parent_query = self.stack[-1]["query"]        # node being summarized (popped only afterwards)
            prompt = summarizer_prompt(parent_query, context)
            resp = SR.model_prompting(self.llm_data[llm_name]["model"], prompt)
            return resp, prompt

        SR.Env_route.planner, SR.Env_route.executor, SR.Env_route.summarizer = planner, executor, summarizer

    return {k: v for k, v in ACTIVE.items() if v}
