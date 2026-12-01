"""Replace the broken TriviaQA ground truths with the full list of correct answers.

The released router data stores, for each TriviaQA question, ONE alias picked from TriviaQA's
normalized alias list (Wikipedia redirects), e.g. "temz river" (Thames), "haiwii",
"amy 22friedpotato 22 winehouse", "foot sweat" (for "foot"). Contained-match scoring against
such a string fails even for correct answers. This script looks every TriviaQA question up in
the original dataset (mandarjoshi/trivia_qa, rc.nocontext + unfiltered.nocontext) and writes
gt = JSON list [value, alias, alias, ...]. eval_perf scores a list gt with cem_alias_score.

  python scripts/fix_triviaqa_labels.py --dry_run     # report only, writes nothing
  python scripts/fix_triviaqa_labels.py               # update the files below
  python scripts/fix_triviaqa_labels.py --revert      # restore the *_original.csv backups

Files: data/router_data_train.csv, data/router_data_test.csv,
       ~/storage/graphplanner/router_data_test_small.csv
The first run copies each file to <name>_original.csv; later runs always start from that backup,
so the script can be re-run safely. Only the gt of trivia_qa rows changes; every other cell is
written back byte-for-byte (read as text). A match is accepted only if the old gt is one of the
matched question's normalized aliases (confirms it is the same question).
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FILES = [os.path.join(REPO, "data/router_data_train.csv"),
         os.path.join(REPO, "data/router_data_test.csv"),
         os.path.expanduser("~/storage/graphplanner/router_data_test_small.csv")]
ORIG = os.path.expanduser("~/storage/graphplanner/triviaqa_original")


def qkey(q):
    """Question matching key: lowercase letters and digits only (ignores quotes, spacing)."""
    return re.sub(r"[^a-z0-9]", "", str(q).lower())


def backup_of(path):
    return path[:-4] + "_original.csv"


def load_original():
    """qkey -> (aliases list for gt, set of normalized aliases)."""
    table = {}
    files = sorted(glob.glob(os.path.join(ORIG, "rc.nocontext", "*.parquet"))) + \
        sorted(glob.glob(os.path.join(ORIG, "unfiltered.nocontext", "*.parquet")))
    if not files:
        sys.exit(f"no parquet files under {ORIG}")
    for f in files:
        d = pd.read_parquet(f, columns=["question", "answer"])
        for q, a in zip(d["question"], d["answer"]):
            norm = set(a["normalized_aliases"].tolist()) if a["normalized_aliases"] is not None else set()
            if not norm:
                continue                                    # test split: no answers
            k = qkey(q)
            if k in table:
                continue
            seen, out = set(), []
            for x in [a["value"]] + list(a["aliases"]):     # main answer first
                x = str(x).strip()
                if x and x.lower() not in seen:
                    seen.add(x.lower())
                    out.append(x)
            table[k] = (out, norm | {a["normalized_value"]})
        print(f"  loaded {os.path.relpath(f, ORIG)}: {len(d)} questions (table now {len(table)})")
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--revert", action="store_true")
    a = p.parse_args()

    if a.revert:
        for path in FILES:
            if os.path.exists(backup_of(path)):
                shutil.copyfile(backup_of(path), path)
                print(f"restored {path}")
        return

    table = load_original()
    for path in FILES:
        src = backup_of(path) if os.path.exists(backup_of(path)) else path
        df = pd.read_csv(src, dtype=str, keep_default_na=False)
        tq = df.index[df["task_name"] == "trivia_qa"]
        ok, bad = 0, []
        for i in tq:
            hit = table.get(qkey(df.at[i, "query"]))
            if hit and df.at[i, "gt"].strip().lower() in hit[1]:
                df.at[i, "gt"] = json.dumps(hit[0], ensure_ascii=False)
                ok += 1
            else:
                bad.append((df.at[i, "query"][:70], df.at[i, "gt"], "no match" if not hit else "gt not in aliases"))
        n_al = [len(json.loads(df.at[i, "gt"])) for i in tq if df.at[i, "gt"].startswith("[")]
        print(f"\n{os.path.basename(path)}: {ok}/{len(tq)} trivia_qa rows fixed"
              + (f" (aliases per question: median {sorted(n_al)[len(n_al) // 2]}, max {max(n_al)})" if n_al else ""))
        for q, g, why in bad:
            print(f"   kept old gt ({why}): {q!r} -> {g!r}")
        for i in list(tq[:3]):
            print(f"   e.g. {df.at[i, 'query'][:60]!r} -> {df.at[i, 'gt'][:110]}")
        if a.dry_run:
            continue
        if src == path:
            shutil.copyfile(path, backup_of(path))
            print(f"   backup: {backup_of(path)}")
        df.to_csv(path, index=False)
        # every non-gt cell must be unchanged
        new, old = (pd.read_csv(x, dtype=str, keep_default_na=False) for x in (path, backup_of(path)))
        same = new.drop(columns="gt").equals(old.drop(columns="gt"))
        changed = (new["gt"] != old["gt"])
        print(f"   written; other columns identical: {same}; gt changed only in trivia_qa rows: "
              f"{set(new.loc[changed, 'task_name']) <= {'trivia_qa'}}")
    if a.dry_run:
        print("\n(dry run: nothing written)")


if __name__ == "__main__":
    main()
