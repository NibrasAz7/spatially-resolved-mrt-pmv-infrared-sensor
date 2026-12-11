"""
run_acf_diagnostic.py
=====================
Residual autocorrelation diagnostic for the 1-h subsampled validation
differences used in the hypothesis tests and TOST analysis.

Motivation: inference assumes (approximate) independence of the
subsampled differences.  If residual autocorrelation remains after
1-h subsampling, confidence intervals are optimistic.

For each validation series (seated uncalibrated all frames; standing
calibrated validation set) we report:
  - ACF of the subsampled differences at lags 1-5
  - Ljung-Box test p-value at lag 5
  - effective sample size  n_eff = n * (1-r1)/(1+r1)  (lag-1 approx)
  - same diagnostics WITHOUT subsampling (step=1) for comparison

Output: outputs/metrological/acf_diagnostic.csv
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.config import POSTURES, grid, DATA_PROC, OUTPUTS, CALIBRATION_SPLIT
from src.data_loader import load_all
from src.calibration import chronological_split
from src.validation import subsample_hourly

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s %(message)s")
logger = logging.getLogger("acf_diagnostic")

OUT_DIR = OUTPUTS / "metrological"


def acf(x, nlags):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    denom = np.sum(x**2)
    return [float(np.sum(x[:-k] * x[k:]) / denom) for k in range(1, nlags + 1)]


def ljung_box(x, lag):
    """Ljung-Box Q test statistic and p-value."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    r = acf(x, lag)
    q = n * (n + 2) * sum(rk**2 / (n - k) for k, rk in enumerate(r, start=1))
    p = 1.0 - sp_stats.chi2.cdf(q, df=lag)
    return float(q), float(p)


def diagnose(diff, label, step):
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    r = acf(diff, 5)
    q, p_lb = ljung_box(diff, 5)
    r1 = r[0]
    n_eff = n * (1.0 - r1) / (1.0 + r1) if abs(r1) < 1 else float(n)
    row = {
        "series": label,
        "stride": step,
        "n": n,
        "acf_lag1": round(r1, 3),
        "acf_lag2": round(r[1], 3),
        "acf_lag3": round(r[2], 3),
        "acf_lag4": round(r[3], 3),
        "acf_lag5": round(r[4], 3),
        "ljungbox_Q_lag5": round(q, 2),
        "ljungbox_p": round(p_lb, 4),
        "n_eff_lag1approx": round(n_eff, 1),
    }
    logger.info("%-45s stride=%d n=%3d r1=%+.3f LB p=%.3f n_eff=%.1f",
                label, step, n, r1, p_lb, n_eff)
    return row


def main():
    logger.info("Loading data …")
    ir_frames, combined_df = load_all()
    ref_col = "PMV_computed" if "PMV_computed" in combined_df.columns else "PMV_station"
    station_pmv = combined_df[ref_col].to_numpy(dtype=np.float64)
    N = len(station_pmv)
    cal_idx, val_idx = chronological_split(N, CALIBRATION_SPLIT)

    npz_path = DATA_PROC / "results.npz"
    raw = np.load(npz_path, allow_pickle=True)
    results = {k: raw[k] for k in raw.files}
    xi, yi = grid.centre_xi, grid.centre_yi

    rows = []
    for pname in POSTURES:
        key = f"{pname}_pmv"
        if key not in results:
            continue
        pmv_centre = results[key][:, xi, yi].astype(np.float64)

        if pname == "standing":
            mbe_cal = float(np.nanmean(pmv_centre[cal_idx] - station_pmv[cal_idx]))
            pmv_centre = pmv_centre - mbe_cal
            eval_idx = val_idx
            label = "standing (calibrated, validation set)"
        else:
            eval_idx = np.arange(N)
            label = "seated (uncalibrated, all frames)"

        pred = pmv_centre[eval_idx]
        ref = station_pmv[eval_idx]

        # subsampled (the inference series, stride=4 per validation.py)
        diff_sub = subsample_hourly(pred) - subsample_hourly(ref)
        rows.append(diagnose(diff_sub, label, step=4))

        # full-resolution for comparison
        diff_full = pred - ref
        rows.append(diagnose(diff_full, label, step=1))

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "acf_diagnostic.csv", index=False)
    print("\n" + df.to_string(index=False) + "\n")
    logger.info("Saved -> %s", OUT_DIR / "acf_diagnostic.csv")


if __name__ == "__main__":
    main()
