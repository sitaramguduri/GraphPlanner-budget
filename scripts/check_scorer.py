"""Offline test of the scorer (eval_perf) on every question of the train and test files, with answers
whose correctness is known. No model servers are used.

  python scripts/check_scorer.py

Checks, per task:
  HumanEval  official solution written 3 ways a model writes it, each wrapped in [BEGIN]...[Done]:
             body indented (as Gemma writes it), body not indented, full function (prompt + body,
             often starting with "from typing import"). All must pass. Also shows what the OLD
             scorer logic gave for the same answers.
  MBPP       official solution wrapped in [BEGIN]...[Done]: must pass.
  TriviaQA   "The answer is <main answer>." -> 1;  "I don't know." -> 0;
             another question's answer -> should be 0 (counts false matches).
  other      the ground truth written the way the prompt asks ("(B)", \\boxed{}, "#### n", text) -> 1;
             a wrong answer -> 0.
  regression every real answer style that was ever mis-scored (REGRESSION list at the bottom).
Prints SCORER CHECK: PASS / FAIL and exits 1 on any failure (used by scripts/preflight.sh).
"""
import json
import os
import sys
import textwrap
from collections import defaultdict

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)
from router_planner.shared.response_eval import eval_perf  # noqa: E402
from router_planner.shared.evaluation.human_eval.evaluate_functional_correctness import entry_point_item  # noqa: E402


def wrap(code):
    return f"[BEGIN]\n{code}\n[Done]"


def old_logic(pred, tid):
    """The scorer's HumanEval handling before the fix (for comparison)."""
    import re
    m = re.search(r"\[BEGIN\](.*?)(?:\[DONE\]|\[Done\]|$)", pred, re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip()
    code = raw if raw.lstrip().startswith("def ") else "    " + raw.replace("\n", "\n    ")
    return entry_point_item({"task_id": tid, "completion": code}, "data/HumanEval.jsonl")["pass@1"]


def score(row, pred):
    tid = row["task_id"] if pd.notna(row.get("task_id")) else None
    return float(eval_perf(metric=row["metric"], prediction=pred, ground_truth=str(row["gt"]),
                           task_name=row["task_name"], task_id=tid))


def main():
    data = pd.concat([pd.read_csv(f"data/router_data_{s}.csv").drop(columns=["query_embedding"]).assign(split=s)
                      for s in ("train", "test")], ignore_index=True)
    res = defaultdict(lambda: [0, 0])        # check name -> [passed, total]
    fails = defaultdict(list)

    def record(name, ok, info):
        res[name][0] += ok
        res[name][1] += 1
        if not ok and len(fails[name]) < 3:
            fails[name].append(info)

    # ---- HumanEval (all 164 problems) ----
    he = {j["task_id"]: j for j in map(json.loads, open("data/HumanEval.jsonl"))}
    for tid, j in he.items():
        body = j["canonical_solution"].strip("\n")
        forms = {"HE body indented": body,
                 "HE body not indented": textwrap.dedent(body),
                 "HE full function": (j["prompt"] + j["canonical_solution"]).strip("\n"),
                 "HE full function in ``` fences": "```python\n" + (j["prompt"] + j["canonical_solution"]).strip("\n") + "\n```"}
        row = {"metric": "code_eval", "gt": "", "task_name": "human_eval", "task_id": tid}
        for name, code in forms.items():
            record(name, score(row, wrap(code)) == 1.0, tid)
            record("(old scorer) " + name, old_logic(wrap(code), tid) == 1.0, tid)

    # ---- MBPP (task ids used in our files) ----
    mb = {str(j["task_id"]): j for j in map(json.loads, open("data/mbpp.jsonl"))}
    for _, r in data[data.task_name == "mbpp"].drop_duplicates("task_id").iterrows():
        tid = str(int(float(r["task_id"])))
        if tid in mb:
            code = mb[tid]["code"].replace("\r\n", "\n")
            record("MBPP official solution", score(r, wrap(code)) == 1.0, tid)
            record("MBPP official solution in ``` fences", score(r, wrap("```python\n" + code + "\n```")) == 1.0, tid)

    # ---- TriviaQA ----
    tq = data[data.task_name == "trivia_qa"].reset_index(drop=True)
    for i, r in tq.iterrows():
        al = json.loads(r["gt"])
        record("TriviaQA gt is an alias list", isinstance(al, list) and len(al) > 0, r["query"][:50])
        record("TriviaQA correct answer -> 1", score(r, f"The answer is {al[0]}.") == 1.0, (r["query"][:50], al[0]))
        record("TriviaQA 'I don't know' -> 0", score(r, "I don't know.") == 0.0, r["query"][:50])
        other = json.loads(tq.loc[(i + 1) % len(tq), "gt"])[0]
        record("TriviaQA other question's answer -> 0", score(r, f"The answer is {other}.") == 0.0,
               (r["query"][:50], other))

    # ---- every other task: gold answer -> 1, wrong answer -> 0 ----
    for _, r in data[~data.task_name.isin(["human_eval", "mbpp", "trivia_qa"])].iterrows():
        t, gt = r["task_name"], str(r["gt"])
        if r["metric"] == "em_mc":
            good = f"Reasoning... so the answer is ({gt.strip()})."
            bad = "Reasoning... so the answer is ({}).".format("A" if gt.strip() != "A" else "B")
        elif r["metric"] == "MATH":
            good, bad = f"Steps... {gt}", "Steps... \\boxed{123456789}"
        elif r["metric"] == "GSM8K":
            good, bad = f"Steps... the answer is {gt.split('####')[-1].strip()}", "Steps... the answer is 123456789"
        else:
            good, bad = f"The answer is {gt}.", "I don't know."
        try:
            record(f"{t}: gold -> 1", score(r, good) == 1.0, (gt[:40], good[-60:]))
            record(f"{t}: wrong -> 0", score(r, bad) == 0.0, (gt[:40], bad[-60:]))
        except Exception as e:
            record(f"{t}: scorer crashed", False, f"{gt[:40]}: {e}")

    # ---- regression cases: every real answer style that was mis-scored at some point ----
    for task, metric, pred, gt, want in REGRESSION:
        row = {"metric": metric, "gt": gt, "task_name": task, "task_id": None}
        record("regression cases (known answer styles)", score(row, pred) == want, (task, pred[:50], gt, want))

    print(f"{'check':45s} {'passed':>12s}")
    for name in sorted(res, key=lambda n: (n.startswith("(old"), n)):
        p, n = res[name]
        print(f"{name:45s} {p:>5d}/{n:<5d} {'' if p == n else '  <-- ' + str(round(100 * p / n)) + '%'}")
    real_fails = {k: v for k, v in fails.items() if not k.startswith("(old")}
    if fails:
        print("\nexamples of failures:")
        for name, ex in fails.items():
            print(f"  {name}: {ex}")
    print("\nSCORER CHECK: " + ("FAIL" if real_fails else "PASS"))
    sys.exit(1 if real_fails else 0)


# (task, metric, model reply, ground truth, expected score). Add a line whenever a new answer
# style is found to be mis-scored, so it can never silently come back.
REGRESSION = [
    # multiple choice: "(X)" and bare letters (ChatQA, CodeGemma)
    ("mmlu", "em_mc", "so the answer is (C).", "C", 1), ("mmlu", "em_mc", " D", "D", 1),
    ("mmlu", "em_mc", " D", "C", 0), ("mmlu", "em_mc", "B. Involuntary manslaughter.", "B", 1),
    ("mmlu", "em_mc", "The answer is D. Murder.", "D", 1), ("mmlu", "em_mc", "**Answer:** C", "C", 1),
    ("commonsense_qa", "em_mc", "The correct answer is D) backpack.", "D", 1),
    ("mmlu", "em_mc", "A victim was leaving the bar...", "A", 0),
    ("mmlu", "em_mc", "The answer is a tough one", "A", 0), ("mmlu", "em_mc", "(B) is wrong, the answer is (C)", "C", 1),
    ("arc_challenge", "em_mc", "the answer is (3)", "3", 1), ("arc_challenge", "em_mc", "the answer is (3)", "2", 0),
    # GSM8K: "####", restated numbers after the answer, decimals, commas
    ("gsm8k", "GSM8K", "So, #### 4 is the answer. Three loaves cost $4 more than 2 bagels.", "#### 4", 1),
    ("gsm8k", "GSM8K", "The answer is 18.00", "#### 18", 1), ("gsm8k", "GSM8K", "#### $20,000", "#### 20,000", 1),
    ("gsm8k", "GSM8K", "\\boxed{18}", "#### 18", 1), ("gsm8k", "GSM8K", "#### 17", "#### 18", 0),
    # TriviaQA: accents, Wikipedia tags, whole words only
    ("trivia_qa", "f1_score", "It is the Medellín Cartel.", '["Medellin Colombia", "Medellín"]', 1),
    ("trivia_qa", "f1_score", "The band Nemesis", '["Nemesis (band)"]', 1),
    ("trivia_qa", "f1_score", "Washington", '["Ash"]', 0),
    # MATH
    ("math", "MATH", "\\boxed{0.5}", "\\boxed{\\frac{1}{2}}", 1), ("math", "MATH", "final answer 12", "\\boxed{12}", 0),
]


if __name__ == "__main__":
    main()
