"""Rebuild the train/test split to match the paper's Table 8, with NO question in both sets.

The released data/router_data_{train,test}.csv do not follow Table 8 and leak test questions into
training: GPQA 50/50 and HumanEval 50/50 test questions are also training questions (the whole
benchmark was put in training and the test questions sampled from it), MBPP 19/50 (official splits
mixed). This script writes data/router_data_{train,test}_paper.csv:

  task            train  test   how
  gsm8k, math, commonsense_qa, arc_challenge, openbook_qa, natural_qa, trivia_qa, mmlu
                    500    50   existing rows (no overlap there); test = the existing test questions
                                (MATH: 50 of its 56), train = existing train rows minus any test question
                                or duplicate, sampled down to 500
  human_eval        120    44   164 problems: test = 44 of the existing 50 test problems, train = other 120
  gpqa              400    44   448 questions (GPQA main): test = 44 of the existing 50, train = 400 of the rest
  mbpp           373 (374) 50   OFFICIAL MBPP splits: train = the official training problems (ids 601-974)
                                minus 927, whose tests need setup code the row format can't hold (unsolvable;
                                the released files also leave out 927 and 367),
                                test = 50 from the official test split (ids 11-510), preferring the existing
                                test questions. Official training problems missing from the released files are
                                built from data/mbpp.jsonl (query = text, gt = choices = test_list, as in the
                                released rows) with the repo's Longformer embedding (EmbeddingModel).

Existing rows are reused unchanged (fixed TriviaQA labels, embeddings). Deterministic (--seed).
  python scripts/make_paper_split.py            # writes the two files + prints a check table
"""
import argparse
import ast
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)

TABLE8 = {"gsm8k": (500, 50), "math": (500, 50), "mbpp": (374, 50), "human_eval": (120, 44),
          "commonsense_qa": (500, 50), "arc_challenge": (500, 50), "openbook_qa": (500, 50),
          "natural_qa": (500, 50), "trivia_qa": (500, 50), "mmlu": (500, 50), "gpqa": (400, 44)}
MBPP_TRAIN_IDS = set(range(601, 975))      # official MBPP split (Austin et al. 2021)
MBPP_TEST_IDS = set(range(11, 511))
MBPP_NEEDS_SETUP = {367, 927}               # tests need test_setup_code, which the row format (gt = asserts only)
                                            # can't carry -> unsolvable; the released files leave both out too


def take(df, n, rng):
    if len(df) <= n:
        return df
    return df.iloc[sorted(rng.choice(len(df), n, replace=False))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_in", default="data/router_data_train.csv")
    p.add_argument("--test_in", default="data/router_data_test.csv")
    p.add_argument("--train_out", default="data/router_data_train_paper.csv")
    p.add_argument("--test_out", default="data/router_data_test_paper.csv")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    tr, te = pd.read_csv(a.train_in), pd.read_csv(a.test_in)
    cols = list(tr.columns)
    tr = tr.drop_duplicates(["task_name", "query"])
    te = te.drop_duplicates(["task_name", "query"])
    out_tr, out_te = [], []

    for task, (n_tr, n_te) in TABLE8.items():
        a_tr, a_te = tr[tr.task_name == task], te[te.task_name == task]
        if task == "mbpp":
            pool = pd.concat([a_te, a_tr]).drop_duplicates("task_id")          # existing test rows first
            ids = pool.task_id.astype(int)
            # prefer the existing test questions that are in the official test split, fill from the rest
            train = pool[ids.isin(MBPP_TRAIN_IDS)]
            have = set(train.task_id.astype(int))
            missing = sorted(MBPP_TRAIN_IDS - have - MBPP_NEEDS_SETUP)
            train = pd.concat([train, build_mbpp(missing, cols, pool)])
            # MBPP has a few word-for-word duplicate problems under different ids: a test problem
            # must not have the same text as any training problem
            in_test = pool[ids.isin(MBPP_TEST_IDS - MBPP_NEEDS_SETUP) & ~pool["query"].isin(train["query"])]
            prefer = in_test[in_test.task_id.isin(a_te.task_id)]
            rest = in_test[~in_test.task_id.isin(a_te.task_id)]
            test = pd.concat([take(prefer, n_te, rng), take(rest, max(0, n_te - len(prefer)), rng)])
        elif task in ("human_eval", "gpqa"):
            pool = pd.concat([a_te, a_tr]).drop_duplicates("query")
            test = take(a_te, n_te, rng)
            train = take(pool[~pool["query"].isin(test["query"])], n_tr, rng)
        else:
            test = take(a_te, n_te, rng)
            train = take(a_tr[~a_tr["query"].isin(a_te["query"])], n_tr, rng)
        out_tr.append(train[cols])
        out_te.append(test[cols])

    TR = pd.concat(out_tr, ignore_index=True)
    TE = pd.concat(out_te, ignore_index=True)

    # ---- checks
    rows = []
    for task, (n_tr, n_te) in TABLE8.items():
        x, y = TR[TR.task_name == task], TE[TE.task_name == task]
        overlap = len(set(x["query"]) & set(y["query"]))
        rows.append({"task": task, "train": len(x), "paper_train": n_tr, "test": len(y), "paper_test": n_te,
                     "overlap": overlap})
    chk = pd.DataFrame(rows)
    print(chk.to_string(index=False))
    print(f"total train {len(TR)} (paper 4894), test {len(TE)} (paper 538), "
          f"overlap {len(set(zip(TR.task_name, TR['query'])) & set(zip(TE.task_name, TE['query'])))}")
    m = TR[TR.task_name == "mbpp"].task_id.astype(int)
    assert set(m) == MBPP_TRAIN_IDS - MBPP_NEEDS_SETUP, "MBPP train must be the official training split"
    assert set(TE[TE.task_name == "mbpp"].task_id.astype(int)) <= MBPP_TEST_IDS
    assert chk.overlap.sum() == 0, "a test question is also in training"
    assert TR.query_embedding.notna().all() and TE.query_embedding.notna().all()

    TR.to_csv(a.train_out, index=False)
    TE.to_csv(a.test_out, index=False)
    print(f"wrote {a.train_out} and {a.test_out}")


def build_mbpp(missing, cols, existing):
    """Rows for official MBPP training problems not in the released files, built like the released rows."""
    if not missing:
        return pd.DataFrame(columns=cols)
    import torch
    from router_planner.shared.utils import EmbeddingModel
    src = {int(j["task_id"]): j for j in map(json.loads, open("data/mbpp.jsonl"))}
    for j in src.values():                     # test_list as the released rows store it: a list literal
        if not isinstance(j["test_list"], str):
            j["test_list"] = str(j["test_list"])
    # the released rows follow: query = text, gt = choices = test_list (checked here on every existing row)
    for _, r in existing.iterrows():
        j = src[int(r.task_id)]
        assert r["query"] == j["text"] and ast.literal_eval(r["gt"]) == ast.literal_eval(j["test_list"]), r["task_id"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    em = EmbeddingModel(device=dev)
    rows = []
    for i in missing:
        j = src[i]
        emb = torch.as_tensor(em.get_embedding(j["text"])).float().cpu().flatten()
        rows.append({"task_name": "mbpp", "query": j["text"], "gt": j["test_list"], "metric": "code_eval",
                     "choices": j["test_list"], "query_embedding": str(emb), "task_id": str(i)})
    print(f"built {len(rows)} MBPP training rows from data/mbpp.jsonl (rule checked on {len(existing)} released rows)")
    return pd.DataFrame(rows)[cols]


if __name__ == "__main__":
    main()
