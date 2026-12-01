"""Accuracy-vs-cost (Pareto) curves for Phase 1: hard cut vs Online, summary and final-answer endings.

One figure, 2 x 2 panels: rows = workflow (D1W3, D2W2), columns = ending (summary, final answer).
Each method is one curve through its budgets (p10 ... p90), x = average real cost per question,
y = accuracy. The star is the frozen policy without a budget. The runs are the ones behind the
rows of RESULTS_phase1.md (same run choices); the script prints the numbers so they can be checked
against the md.

    python experiments/budget_degradation_phase1/plot_pareto_p1.py
    python experiments/budget_degradation_phase1/plot_pareto_p1.py --x budget     # x = the budget B
    python experiments/budget_degradation_phase1/plot_pareto_p1.py --out results/figures/my_name
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

G = os.path.expanduser("~/storage/graphplanner")
P = os.path.join(G, "budget_p1")
PCT = {354: "p10", 553: "p25", 971: "p50", 1796: "p75", 2662: "p90",
       1803: "p10", 2819: "p25", 4815: "p50", 6545: "p75", 7715: "p90"}

# (workflow, ending) -> method -> {budget: csv}; the runs behind RESULTS_phase1.md
RUNS = {
    ("D1W3", "summary"): {
        "Hard cut": {b: f"d1w3_hardcut_summarize/hardcut_b{b}_r0.csv" for b in (354, 553, 971, 1796, 2662)},
        "Online": {**{b: f"d1w3_onlinecut/b{b}/cut_T15_e0p5_const_r0.csv" for b in (354, 553, 971, 1796)},
                   2662: "d1w3_onlinecut_r2/b2662/cut_T15_e0p5_const_r0.csv"},
    },
    ("D1W3", "final"): {
        "Hard cut": {**{b: f"d1w3_hardcut_finalfit/hardcut_b{b}_r0.csv" for b in (354, 553, 971)},
                     1796: "d1w3_hardcut_finalfit_p75p90/hardcut_b1796_r0.csv",
                     2662: "d1w3_hardcut_finalfit_p75p90_r2/hardcut_b2662_r0.csv"},
        "Online": {**{b: f"d1w3_onlinecut_final/b{b}/cut_T6_e0p5_const_r0.csv" for b in (354, 553, 971)},
                   1796: "d1w3_onlinecut_final_r2/b1796/cut_T6_e0p5_const_r0.csv",
                   2662: "d1w3_onlinecut_final_r2/b2662/cut_T6_e0p5_const_r0.csv"},
    },
    ("D2W2", "summary"): {
        "Hard cut": {b: f"d2w2_hardcut_summarize_run1/hardcut_b{b}_r0.csv" for b in (1803, 2819, 4815, 6545, 7715)},
        "Online": {**{b: f"d2w2_onlinecut/b{b}/cut_T15_e0p5_const_r0.csv" for b in (1803, 2819, 4815, 6545)},
                   7715: "d2w2_onlinecut_r2/b7715/cut_T15_e0p5_const_r0.csv"},
    },
    ("D2W2", "final"): {
        "Hard cut": {**{b: f"d2w2_hardcut_finalfit/hardcut_b{b}_r0.csv" for b in (1803, 2819, 4815)},
                     6545: "d2w2_hardcut_finalfit_rep1/hardcut_b6545_r0.csv"},
        "Online": {**{b: f"d2w2_onlinecut_final/b{b}/cut_T11_e0p5_const_r0.csv" for b in (1803, 2819)},
                   4815: "d2w2_onlinecut_final_rep1/b4815/cut_T11_e0p5_const_r0.csv",
                   6545: "d2w2_onlinecut_final_r3/b6545/cut_T11_e0p5_const_r0.csv"},
    },
}
NO_BUDGET = {"D1W3": "checkpoints_p1clean_d1w3/p1clean_d1w3_test.csv",
             "D2W2": "checkpoints_p1clean_d2w2/p1clean_d2w2_test.csv"}
ENDING_TITLE = {"summary": "Summary ending", "final": "Final-answer ending"}

# validated categorical slots 1-2 (dataviz reference palette); markers/line styles as a second cue
STYLE = {"Hard cut": dict(color="#257de0", marker="o", linestyle="-"),
         "Online": dict(color="#f47230", marker="s", linestyle="--")}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def point(csv):
    d = pd.read_csv(csv)
    over = d["over_budget"].astype(bool).mean() * 100 if "over_budget" in d else float("nan")
    return d["reward"].mean() * 100, d["cost"].mean(), over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", choices=["cost", "budget"], default="cost",
                    help="x axis: average real cost per question (default) or the budget B")
    ap.add_argument("--out", default="results/figures/phase1_pareto", help="output path without extension")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    rows = []
    for i, wf in enumerate(("D1W3", "D2W2")):
        nb_acc, nb_cost, _ = point(os.path.join(G, NO_BUDGET[wf]))
        for j, ending in enumerate(("summary", "final")):
            ax = axes[i, j]
            for method, runs in RUNS[(wf, ending)].items():
                pts = []
                for b in sorted(runs):
                    acc, cost, over = point(os.path.join(P, runs[b]))
                    pts.append((b, acc, cost, over))
                    rows.append(dict(workflow=wf, ending=ending, method=method, budget=b, pct=PCT[b],
                                     acc=round(acc, 1), avg_cost=round(cost, 1), over_budget=round(over, 1)))
                xs = [p[2] if a.x == "cost" else p[0] for p in pts]
                ys = [p[1] for p in pts]
                ax.plot(xs, ys, label=method, linewidth=2, markersize=8, zorder=3,
                        markeredgecolor="white", markeredgewidth=1.5, **STYLE[method])
                for (b, acc, cost, _), x in zip(pts, xs):     # budget percentile next to each point
                    dy = 7 if method == "Online" else -12
                    ax.annotate(PCT[b], (x, acc), textcoords="offset points", xytext=(5, dy),
                                fontsize=8, color=INK2)
            nb_x = nb_cost
            ax.scatter([nb_x], [nb_acc], marker="*", s=180, color=INK, zorder=4, label="No budget")
            ax.annotate(f"No budget ({nb_acc:.1f})", (nb_x, nb_acc), textcoords="offset points",
                        xytext=(-8, 8), ha="right", fontsize=8, color=INK)
            ax.set_title(f"{wf}, {ENDING_TITLE[ending].lower()}", fontsize=11, loc="left")
            ax.set_xlabel("Average cost per question" if a.x == "cost" else "Budget B per question")
            ax.set_ylabel("Accuracy (%)")
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
    table = pd.DataFrame(rows)
    table.to_csv(f"{a.out}.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print(f"\nsaved {a.out}.png, {a.out}.pdf and {a.out}.csv")


if __name__ == "__main__":
    main()
