"""Run the Phase-2 hard cut or online whose cut ends with the final answer only (final_only_env.py).
Uses run_online.py unchanged; only its cut-mode env class is swapped.

  python experiments/online_budget/run_final_only.py online      <run_online.py args>
  python experiments/online_budget/run_final_only.py hardcut     <run_online.py args>   (eta forced to 0)
  python experiments/online_budget/run_final_only.py hardcut_fit --calib_dir <calib folder> <run_online.py args>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _arg(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("hardcut", "hardcut_fit", "hardcut_admit", "online", "online_admit"):
        raise SystemExit("usage: run_final_only.py hardcut|hardcut_fit|hardcut_admit|online|online_admit <run_online.py args>"
                         "   (hardcut_fit, hardcut_admit and online_admit also need --calib_dir <calibration folder>)")
    kind = sys.argv.pop(1)
    import run_online as R
    from final_only_env import OnlineCutFinalEnv, HardCutFinalFitEnv, HardCutFinalAdmitEnv, OnlineAdmitFinalEnv

    cls = OnlineCutFinalEnv
    if kind in ("hardcut_fit", "hardcut_admit", "online_admit"):   # need the mean final-answer output per model
        import pandas as pd
        i = sys.argv.index("--calib_dir")
        cal = os.path.expanduser(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        s = pd.read_csv(os.path.join(cal, "probe_steps.csv"))
        cls = {"hardcut_fit": HardCutFinalFitEnv, "hardcut_admit": HardCutFinalAdmitEnv,
               "online_admit": OnlineAdmitFinalEnv}[kind]
        cls.MU_FINAL = s[s.final == True].groupby("llm").n_out.mean().to_dict()  # noqa: E712
        if kind == "hardcut_fit":
            print("final step: only models with input_price * N_in + output_price * mu_final <= remaining budget")
        elif kind == "hardcut_admit":
            print("check before every call: the policy's call is made only if c_hat + reserve <= b, else stop and"
                  " answer; final step: fit rule")
        else:
            print("admission check before every call: non-final c_hat + reserve <= b, final c_hat <= b")
        print("mu_final =", {k: round(v) for k, v in cls.MU_FINAL.items()})
    if kind in ("hardcut", "hardcut_fit", "hardcut_admit"):        # lambda stays 0: every choice is the frozen policy's
        if "--eta" not in sys.argv:
            sys.argv += ["--eta", "0"]
        else:
            i = sys.argv.index("--eta") + 1
            vals = []
            while i < len(sys.argv) and not sys.argv[i].startswith("--"):
                vals.append(float(sys.argv[i]))
                i += 1
            if vals != [0.0]:
                raise SystemExit("the hard cut runs with --eta 0 only")
    if _arg("--budget_mode") is None:
        sys.argv += ["--budget_mode", "cut"]
    elif _arg("--budget_mode") != "cut":
        raise SystemExit("final answer only needs --budget_mode cut")
    for flag in ("--pace_check", "--finish_after_summary"):
        if _arg(flag) not in (None, "0"):
            raise SystemExit(f"{flag} is not supported with the final-answer-only cut")
    R.OnlineCutEnv = cls
    print(f"cut ending: final answer only (no forced summary)  [final_only_env.py: {cls.__name__}, {kind}]")
    R.main()


if __name__ == "__main__":
    main()
