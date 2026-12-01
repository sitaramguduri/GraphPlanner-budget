"""Diagnostic test of every served model, using the exact prompts and call settings of training.

  source scripts/paper9_env.sh
  python scripts/diagnose_models.py                         # all 9 models, 8 test questions per task
  python scripts/diagnose_models.py --models llama3-chatqa-1.5-70b llama3-chatqa-1.5-8b --per_task 10
  python scripts/diagnose_models.py --system FIX            # also send the proposed ChatQA system prompt

What it does, per model:
  executor  the 1-call route (root executor, final answer): prompt built by Env_route.executor,
            sent with the same settings as model_prompting (max_tokens 512, temperature 0.1,
            top_p 0.7), scored with eval_perf (the training scorer).
  planner   Env_route.planner on 1 question per task; checks the output parses into 1-3 sub-queries.

Flags per answer (any of these points to a problem other than the model's knowledge):
  error       request failed            empty      no text returned
  truncated   hit max_tokens (512)      think      contains <think> (reasoning-mode output)
  refusal     "cannot be found in the context", "I'm sorry", ...
  no_format   MC answer without "(X)", MATH without \\boxed{}, code without [BEGIN], GSM8K without ####
Reports a model x task accuracy table, flag counts, and "below random" multiple-choice tasks.
Writes every prompt / answer / flag to <out_dir>/diag_<time>.csv for inspection.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)  # the code scorer reads data/HumanEval.jsonl, data/mbpp.jsonl

import router_planner.dynamic_router.route_env as RE  # noqa: E402
from router_planner.shared import utils as U  # noqa: E402
from router_planner.shared.response_eval import eval_perf  # noqa: E402

MC_TASKS = {"mmlu", "gpqa", "commonsense_qa", "arc_challenge", "openbook_qa"}
RANDOM_MC = {"mmlu": 25, "gpqa": 25, "arc_challenge": 25, "openbook_qa": 25, "commonsense_qa": 20}
REFUSAL = re.compile(r"cannot be found in the context|not (provided|mentioned) in the context|"
                     r"i'?m sorry|i cannot (answer|help)|as an ai", re.I)
SYSTEM_FIX = ("This is a chat between a user and an artificial intelligence assistant. The assistant gives "
              "helpful, detailed, and accurate answers to the user's questions. The assistant reasons step by "
              "step before giving the final answer, and always writes the final answer in exactly the format "
              "the user asks for: for multiple-choice questions the option letter in parentheses, e.g. (B); "
              "for math questions the final answer inside \\boxed{}; for coding tasks only the code, between "
              "[BEGIN] and [Done].")
MAX_TOKENS, TEMPERATURE, TOP_P = 512, 0.1, 0.7      # = model_prompting defaults used in training


_PATCH_LOCK = threading.Lock()


def capture_prompt(fn, *args, **kwargs):
    """Run an Env_route role method with model_prompting replaced, to get its exact prompt.
    The replacement is a module-wide swap, so it is done under a lock: without it, parallel
    threads overwrite / restore each other's swap (KeyError, or a prompt from another row)."""
    seen = {}

    def fake(llm_model=None, prompt=None, *a, **k):
        seen["prompt"] = prompt
        return ""
    with _PATCH_LOCK:
        orig = RE.model_prompting
        RE.model_prompting = fake
        try:
            fn(*args, **kwargs)
        finally:
            RE.model_prompting = orig
    return seen["prompt"]


def call(model_id, prompt, system):
    url = U.LOCAL_LLM_ENDPOINTS.get(model_id)
    if url is None:
        raise RuntimeError(f"{model_id} not in LOCAL_LLM_ENDPOINTS (source scripts/paper9_env.sh?)")
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    c = U._local_clients[url].chat.completions.create(model=model_id, messages=msgs, max_tokens=MAX_TOKENS,
                                                      temperature=TEMPERATURE, top_p=TOP_P, stream=False)
    ch = c.choices[0]
    return ch.message.content or "", ch.finish_reason, c.usage.completion_tokens if c.usage else None


def answer_flags(task, metric, text, finish):
    f = []
    if not text.strip():
        f.append("empty")
    if finish == "length":
        f.append("truncated")
    if "<think>" in text:
        f.append("think")
    if REFUSAL.search(text):
        f.append("refusal")
    if text.strip():
        # MC: "no_format" = the scorer cannot read ANY option from the reply (same rules as scoring)
        if task in MC_TASKS and not any(eval_perf(metric="em_mc", prediction=text, ground_truth=x, task_name=task)
                                        for x in "ABCDE1234"):
            f.append("no_format")
        elif metric == "MATH" and "\\boxed" not in text:
            f.append("no_format")
        elif metric == "code_eval" and "[BEGIN]" not in text.upper():
            f.append("no_format")
        elif metric == "GSM8K" and "####" not in text:
            f.append("no_format")
    return f


def run_executor(row, key, llm_data, system):
    env = SimpleNamespace(current_query=row, llm_data=llm_data)
    full = {"original_query": row["query"], "parent_queries": [], "sibling_responses": []}
    prompt = capture_prompt(RE.Env_route.executor, env, row["query"], key, if_final=True, context="",
                            full_context=full)
    rec = {"role": "executor", "model": key, "task": row["task_name"], "qid": row["_qid"], "prompt": prompt}
    try:
        text, finish, ntok = call(llm_data[key]["model"], prompt, system)
    except Exception as e:
        return {**rec, "answer": "", "score": 0.0, "flags": "error", "detail": str(e)[:200]}
    try:
        score = float(eval_perf(metric=row["metric"], prediction=text, ground_truth=str(row["gt"]),
                                task_name=row["task_name"], task_id=row.get("task_id")))
    except Exception as e:
        score, text = 0.0, text + f"\n[scorer error: {e}]"
    fl = answer_flags(row["task_name"], row["metric"], text, finish)
    return {**rec, "answer": text, "score": score, "flags": ",".join(fl), "out_tokens": ntok, "detail": ""}


def run_planner(row, key, llm_data, system):
    env = SimpleNamespace(llm_data=llm_data, max_width=3)
    prompt = capture_prompt(RE.Env_route.planner, env, row["query"], key,
                            context={"original_query": row["query"], "parent_queries": [], "sibling_responses": []})
    rec = {"role": "planner", "model": key, "task": row["task_name"], "qid": row["_qid"], "prompt": prompt}
    try:
        text, finish, ntok = call(llm_data[key]["model"], prompt, system)
    except Exception as e:
        return {**rec, "answer": "", "score": None, "flags": "error", "detail": str(e)[:200]}
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    fl = []
    if not lines:
        fl.append("empty")
    if len(lines) > 3:
        fl.append(f"too_many_lines({len(lines)})")     # env merges them into <=3 groups
    if finish == "length":
        fl.append("truncated")
    if "<think>" in text:
        fl.append("think")
    if lines and all(len(x) < 12 for x in lines):
        fl.append("not_subqueries")
    return {**rec, "answer": text, "score": None, "flags": ",".join(fl), "out_tokens": ntok,
            "detail": f"{len(lines)} lines"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm_file", default=os.environ.get("PAPER9", "config/llm_descriptions_paper9.json"))
    p.add_argument("--models", nargs="+", default=None, help="config keys (default: all in --llm_file)")
    p.add_argument("--per_task", type=int, default=8, help="test questions per task for the executor check")
    p.add_argument("--planner_per_task", type=int, default=1)
    p.add_argument("--system", default=None, help="'FIX' = proposed ChatQA system prompt, or custom text")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=os.path.expanduser("~/storage/graphplanner/diagnostics"))
    p.add_argument("--gate", action="store_true",
                   help="print LIVE CHECK: PASS/FAIL and exit 1 on failure (used by scripts/preflight.sh)")
    p.add_argument("--report", default=None, metavar="CSV",
                   help="re-print the tables / gate from a saved diag_*.csv without calling any model")
    a = p.parse_args()
    if a.report:
        return report(pd.read_csv(a.report), a.report, a)
    return run(a)


def run(a):
    system = SYSTEM_FIX if a.system == "FIX" else a.system

    llm_data = json.load(open(a.llm_file))
    keys = a.models or list(llm_data)
    test = pd.read_csv(os.path.join(REPO, "data/router_data_test.csv")).drop(columns=["query_embedding"])
    test["_qid"] = range(len(test))
    rng = random.Random(a.seed)
    ex_rows, pl_rows = [], []
    for task, g in test.groupby("task_name"):
        idx = list(g.index)
        rng.shuffle(idx)
        ex_rows += [test.loc[i].to_dict() for i in idx[:a.per_task]]
        pl_rows += [test.loc[i].to_dict() for i in idx[:a.planner_per_task]]

    jobs = [(run_executor, r, k) for k in keys for r in ex_rows] + [(run_planner, r, k) for k in keys for r in pl_rows]
    print(f"{len(keys)} models x ({len(ex_rows)} executor + {len(pl_rows)} planner prompts) = {len(jobs)} calls"
          + (f"\nsystem message: {system}" if system else ""))
    t0, out = time.time(), []
    with ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(fn, r, k, llm_data, system) for fn, r, k in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 100 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} done ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(out)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"diag_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(path, index=False)
    return report(df, path, a)


def report(df, path, a):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    ex = df[df.role == "executor"].copy()
    print(f"\n=== Executor accuracy (%) per task, {a.per_task} questions each ===")
    acc = (ex.pivot_table(index="model", columns="task", values="score", aggfunc="mean") * 100).round(0)
    acc["ALL"] = (ex.groupby("model").score.mean() * 100).round(1)
    print(acc.sort_values("ALL", ascending=False).to_string())

    print("\n=== Executor flags (% of answers) ===")
    fl = ex.assign(flags=ex["flags"].fillna("").str.split(",")).explode("flags")
    fl = fl[fl["flags"] != ""]
    if len(fl):
        # rows = ALL models (a model with no flags gets 0s), divided by each model's own answer count
        counts = fl.pivot_table(index="model", columns="flags", values="qid", aggfunc="count", fill_value=0)
        counts = counts.reindex(ex.model.unique(), fill_value=0)
        tab = (counts.div(ex.groupby("model").size(), axis=0) * 100).round(0)
        print(tab.to_string())
    else:
        print("no flags")
    print("\n=== Multiple-choice tasks below random guessing (format or prompt problem, not knowledge) ===")
    low = [(m, t, v) for m, row in acc.drop(columns="ALL").iterrows() for t, v in row.items()
           if t in RANDOM_MC and v < RANDOM_MC[t]]
    print("\n".join(f"  {m:36s} {t:15s} {v:.0f}% (random {RANDOM_MC[t]}%)" for m, t, v in low) or "  none")

    pl = df[df.role == "planner"]
    print("\n=== Planner check (output must be 1-3 sub-query lines) ===")
    for m, g in pl.groupby("model"):
        bad = g[g["flags"].fillna("") != ""]
        print(f"  {m:36s} {len(g) - len(bad)}/{len(g)} ok" + (f"   problems: {dict((k, int(v)) for k, v in bad['flags'].value_counts().items())}" if len(bad) else ""))

    rc = 0
    errs = df[df["flags"].fillna("").str.contains("error")]
    if len(errs):
        print(f"\n!!! {len(errs)} failed requests, e.g.: {errs.detail.iloc[0]}")
    if a.gate:
        print("\n=== Gate ===")
        problems = gate_problems(ex, errs)
        print("\n".join(f"  FAIL  {x}" for x in problems) or "  all gates passed")
        print("LIVE CHECK: " + ("FAIL" if problems else "PASS"))
        if problems:
            rc = 1
    print(f"\nAll prompts/answers: {path}")
    print("Look at one model's flagged answers:\n"
          f"  python -c \"import pandas as pd; d=pd.read_csv('{path}'); "
          "x=d[(d.model=='MODEL')&d['flags'].notna()]; [print(r.task, r.flags, '|', str(r.answer)[:300], '\\n') for r in x.itertuples()]\"")
    return rc


GATES = {"empty": 5, "no_format": 40, "truncated": 30, "refusal": 10, "think": 5}   # max % of a model's answers


def gate_problems(ex, errs):
    """Conditions that mean a model / prompt / scorer problem rather than a knowledge gap."""
    out = [f"{len(errs)} failed requests (server down or wrong endpoint?)"] if len(errs) else []
    for m, g in ex.groupby("model"):
        fl = g["flags"].fillna("")
        for flag, limit in GATES.items():
            pct = fl.str.contains(flag).mean() * 100
            if pct > limit:
                out.append(f"{m}: {flag} on {pct:.0f}% of answers (limit {limit}%)")
        for t, gt in g.groupby("task"):
            if t in ("arc_challenge", "openbook_qa", "commonsense_qa", "mmlu") and gt.score.mean() * 100 < RANDOM_MC[t]:
                out.append(f"{m}: {t} {gt.score.mean() * 100:.0f}% is below random guessing ({RANDOM_MC[t]}%)")
        if g.score.mean() == 0:
            out.append(f"{m}: scores 0 on everything")
    return out


if __name__ == "__main__":
    sys.exit(main())
