"""Intercepts the env's LLM calls (route_env.model_prompting) without editing the original code.

Two jobs, both per thread (each test question runs in its own thread):

1. Dry run: inside `with dry_run():` no LLM is called. The env's own prompt builders
   (Env_route.planner / executor / summarizer) build the exact prompt, we keep it, and
   an empty string is returned. This gives the exact input length of a candidate action
   without spending anything (Design.md 3.4).
2. Usage: real calls go to the same local vLLM client as utils.model_prompting, with the same
   parameters (max_tokens=512, temperature=0.1, top_p=0.7). We also record the model's own
   output token count (`completion_tokens`) and whether the 512 limit was hit (Design.md 3.3).

The answer text is never changed here: the budget is enforced before a request is sent
(OnlineEnv.decide), not by cutting what comes back.
"""
import contextlib
import threading

from router_planner.dynamic_router import route_env as RE
from router_planner.shared import utils as U

_tls = threading.local()
_original = RE.model_prompting

# Fast GPT-2 tokenizer (Rust): same vocabulary and merges as the env's slow GPT2Tokenizer
# (identical counts, checked by check_tokenizer.py), but much faster and it runs outside
# Python's GIL. One copy per thread, to be safe with concurrent use.
from transformers import GPT2TokenizerFast  # noqa: E402
_FAST_BASE = GPT2TokenizerFast.from_pretrained("gpt2")._tokenizer


def _fast():
    tok = getattr(_tls, "fast", None)
    if tok is None:
        import copy
        tok = _tls.fast = copy.deepcopy(_FAST_BASE)
    return tok


def encode(text):
    return _fast().encode(text or "", add_special_tokens=False).ids


def _prompting(llm_model, prompt, max_token_num=512, temperature=0.1, top_p=0.7):
    if getattr(_tls, "dry", False):
        _tls.dry_prompt = prompt
        return ""
    url = U.LOCAL_LLM_ENDPOINTS.get(llm_model)
    if url is None:  # not served locally: original path, no usage info
        text = _original(llm_model, prompt, max_token_num=max_token_num,
                         temperature=temperature, top_p=top_p)
        _tls.usage = {"completion_tokens": None, "finish_reason": None}
        return text
    completion = U._local_clients[url].chat.completions.create(
        model=llm_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_token_num,
        temperature=temperature,
        top_p=top_p,
        stream=False,
    )
    choice = completion.choices[0]
    _tls.usage = {
        "completion_tokens": getattr(completion.usage, "completion_tokens", None),
        "finish_reason": choice.finish_reason,   # "length" = hit max_tokens
    }
    return choice.message.content


def install():
    """Route all env LLM calls through _prompting (idempotent)."""
    RE.model_prompting = _prompting


@contextlib.contextmanager
def dry_run():
    _tls.dry = True
    _tls.dry_prompt = None
    try:
        yield
    finally:
        _tls.dry = False


def dry_prompt():
    return getattr(_tls, "dry_prompt", None)


def pop_usage():
    u = getattr(_tls, "usage", None)
    _tls.usage = None
    return u or {"completion_tokens": None, "finish_reason": None}


def n_tokens(text):
    """GPT-2 token count; identical to the env's len(tokenizer(text)["input_ids"]), but fast."""
    return len(encode(text))
