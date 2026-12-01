"""Run the Phase-1 hard cut or online cut whose last step is the final answer only
(final_only_env_p1.py). Uses the existing runners unchanged; only their env class is swapped.

  python experiments/budget_degradation_phase1/run_final_only_p1.py hardcut <run_budget_sweep_p1.py args>
  python experiments/budget_degradation_phase1/run_final_only_p1.py online  <run_online_p1.py args>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "online_budget_phase1")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("hardcut", "hardcut_fit", "online"):
        raise SystemExit("usage: run_final_only_p1.py hardcut|hardcut_fit|online <runner args>"
                         "   (hardcut_fit also needs --calib_dir <calibration folder>)")
    kind = sys.argv.pop(1)
    if kind in ("hardcut", "hardcut_fit"):
        import run_budget_sweep_p1 as R           # imports p1_common first (paths, policy fix)
        from final_only_env_p1 import HardCutFinalEnvP1, HardCutFinalFitEnvP1
        R.HardCutEnvP1 = HardCutFinalEnvP1
        if kind == "hardcut_fit":                 # budget-aware final step
            import pandas as pd
            i = sys.argv.index("--calib_dir")
            cal = os.path.expanduser(sys.argv[i + 1])
            del sys.argv[i:i + 2]
            s = pd.read_csv(os.path.join(cal, "probe_steps.csv"))
            HardCutFinalFitEnvP1.MU_FINAL = s[s.phase == "final"].groupby("llm").n_out.mean().to_dict()
            print("final step: only models with input_price * N_in + output_price * mu_final <= remaining budget;"
                  " mu_final =", {k: round(v) for k, v in HardCutFinalFitEnvP1.MU_FINAL.items()})
            R.HardCutEnvP1 = HardCutFinalFitEnvP1
        if "--cut_mode" not in sys.argv:
            sys.argv += ["--cut_mode", "forced_finish"]
        elif sys.argv[sys.argv.index("--cut_mode") + 1] != "forced_finish":
            raise SystemExit("final answer only = --cut_mode forced_finish")
    else:
        import run_online_p1 as R
        from final_only_env_p1 import OnlineCutFinalEnvP1
        R.OnlineCutEnvP1 = OnlineCutFinalEnvP1
        if "--budget_mode" not in sys.argv:
            sys.argv += ["--budget_mode", "cut"]
        elif sys.argv[sys.argv.index("--budget_mode") + 1] != "cut":
            raise SystemExit("final answer only needs --budget_mode cut")
        if "--pace_check" in sys.argv and sys.argv[sys.argv.index("--pace_check") + 1] != "0":
            raise SystemExit("--pace_check is not supported with the final-answer-only cut")
    print("cut ending: final answer only (no forced summary)  [final_only_env_p1.py]")
    R.main()


if __name__ == "__main__":
    main()
