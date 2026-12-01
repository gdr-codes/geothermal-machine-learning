r"""Shared loader for the Paper 6 producers nb19_m28 / m29 / m30 (2026-11-13).

Never retypes a model: NB13's definitions are executed from run_nb13_v3.py itself (the producer of record,
PROVENANCE `producers.13_uncertainty_conformal_no_scripts`), everything above its "MAIN EXECUTION" banner.
That block only defines the data, preprocessing, models and interval functions; it fits nothing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "github_org_bootstrap/phd-geothermal-ml/manual_bootstrap/step_by_step_notebooks"
NB13_SCRIPT = NB / "13_uncertainty_conformal_no_scripts/run_nb13_v3.py"
NB13_RUNS = NB / "13_uncertainty_conformal_no_scripts/outputs/summary/tables/all_runs_uncertainty_conformal.csv"
NB11_RUNS = NB / "11_other_ensemble_no_scripts/outputs/summary/tables/all_model_protocol_runs.csv"
OUT = ROOT / "06_results/nb19"


def load_nb13():
    src = NB13_SCRIPT.read_text(encoding="utf-8")
    cut = src.index("# MAIN EXECUTION")
    cut = src.rindex("\n# ═", 0, cut)                 # start of the banner line above it
    ns = {"__name__": "nb13_defs"}
    exec(compile(src[:cut], str(NB13_SCRIPT), "exec"), ns)
    for k in ("voting_pipe", "gb_cfg1_pipe", "preprocess", "LGBM_PARAMS", "conformal_interval",
              "cqr_interval", "X_raw", "y_all", "groups_all", "alpha"):
        assert k in ns, f"run_nb13_v3.py no longer defines {k}"
    return ns


def spatial_states(groups):
    c = groups.value_counts()
    return c[c >= 30].index.tolist()                  # run_nb13_v3.py: eligible_groups, same order


def published_nb13(method="split_conformal_voting"):
    a = pd.read_csv(NB13_RUNS)
    return a[(a.method == method) & (a.protocol == "spatial_holdout")].set_index("split_id")


def assert_close(name, got, want, tol=1e-9):
    d = float(np.max(np.abs(np.asarray(got, float) - np.asarray(want, float))))
    print(f"  CONTROL {name}: max|diff| = {d:.2e}  ({'OK' if d <= tol else 'FAIL'})")
    if d > tol:
        raise SystemExit(f"CONTROL FAILED: {name} - nothing written")
