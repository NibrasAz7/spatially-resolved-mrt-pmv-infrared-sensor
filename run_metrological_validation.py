"""
run_metrological_validation.py
==============================
Additional metrological validation analyses for the journal manuscript:

1. Direct MRT validation
   Camera-derived MRT at the room centre is compared against the two
   available reference MRT series:
     - T_rad_computed : thermocouple-based (5-wall) reference MRT
     - T_rad_station  : globe-thermometer-derived station MRT
   Reported per posture: MAE, MBE, RMSE, R2, Pearson r, Lin's CCC.

2. TOST equivalence testing
   Two one-sided tests for equivalence of the calibrated standing camera
   PMV vs. the reference PMV on the 30% validation set, using the same
   1-h subsampling as the paired t-test.  Margins: 0.10, 0.20, 0.25 PMV.

3. T_ref train/validation split
   Optimal reflected temperature is selected ONLY on the first 70%
   (calibration) portion, then evaluated on the held-out 30% to test
   whether the T_ref optimum generalises out of sample.

Usage
-----
  python run_metrological_validation.py              # full pipeline run
  python run_metrological_validation.py --load-npz   # use cached results.npz

Outputs (outputs/metrological/)
-------------------------------
  mrt_validation.csv       direct MRT validation metrics
  tost_equivalence.csv     TOST results per margin
  tref_split.csv           train/validation T_ref evaluation
  summary.json             machine-readable summary of all results
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.config import POSTURES, grid, room, sensor, DATA_PROC, OUTPUTS, CALIBRATION_SPLIT
from src.data_loader import load_all
from src.raycasting import compute_label_matrix
from src.mrt_engine import run_pipeline, compute_mrt_point
from src.view_factor import compute_enclosure_factors
from src.calibration import chronological_split
from src.validation import compute_error_metrics, lins_ccc, subsample_hourly
from src.uncertainty.unc_config import SURFACE_ORDER, T_REF_NOMINAL
from src.uncertainty.monte_carlo import extract_surface_temps_array
from src.sensitivity.emissivity_sweep import _pmv_with_correction, NOMINAL_EPS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-25s %(message)s",
)
logger = logging.getLogger("run_metrological")

OUT_DIR = Path(OUTPUTS) / "metrological"


def parse_args():
    p = argparse.ArgumentParser(description="Metrological validation analyses")
    p.add_argument("--load-npz", action="store_true",
                   help="Load cached pipeline results from data/processed/results.npz")
    p.add_argument("--save-npz", action="store_true",
                   help="Save fresh pipeline results to data/processed/results.npz")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Direct MRT validation
# ---------------------------------------------------------------------------

def validate_mrt(surface_temps_arr, combined_df):
    """Camera MRT at room centre vs. reference MRT series, per posture."""
    rows = []
    cx = float(grid.x_pts[grid.centre_xi])
    cy = float(grid.y_pts[grid.centre_yi])

    refs = {}
    if "T_rad_computed" in combined_df.columns:
        refs["T_rad_computed (5-wall thermocouple)"] = \
            combined_df["T_rad_computed"].to_numpy(dtype=np.float64)
    if "T_rad_station" in combined_df.columns:
        refs["T_rad_station (globe)"] = \
            combined_df["T_rad_station"].to_numpy(dtype=np.float64)

    for pname, posture in POSTURES.items():
        factors = compute_enclosure_factors(
            cx, cy, posture.bcog, room.L, room.W, room.H,
            method="hottel", posture=pname,
        )
        mrt_cam = np.empty(len(surface_temps_arr), dtype=np.float64)
        for i in range(len(surface_temps_arr)):
            surf = {s: float(surface_temps_arr[i, j])
                    for j, s in enumerate(SURFACE_ORDER)}
            mrt_cam[i] = compute_mrt_point(surf, factors)

        for ref_label, ref_arr in refs.items():
            em = compute_error_metrics(mrt_cam, ref_arr)
            ccc = lins_ccc(mrt_cam, ref_arr)
            rows.append({
                "posture": pname,
                "reference": ref_label,
                "n": em.n,
                "MAE": round(em.mae, 4),
                "MBE": round(em.mbe, 4),
                "RMSE": round(em.rmse, 4),
                "R2": round(em.r2, 4),
                "Pearson_r": round(em.pearson_r, 4),
                "CCC": round(ccc, 4),
                "camera_mean": round(float(np.nanmean(mrt_cam)), 4),
                "ref_mean": round(float(np.nanmean(ref_arr)), 4),
            })
            logger.info(
                "MRT validation [%s vs %s]: MAE=%.3f K, MBE=%+.3f K, "
                "RMSE=%.3f K, R2=%.3f, CCC=%.3f",
                pname, ref_label, em.mae, em.mbe, em.rmse, em.r2, ccc,
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. TOST equivalence testing
# ---------------------------------------------------------------------------

def tost_paired(diff: np.ndarray, margin: float, alpha: float = 0.05):
    """Two one-sided tests for equivalence of paired differences.

    H01: mean(diff) <= -margin   vs  H11: mean(diff) > -margin
    H02: mean(diff) >= +margin   vs  H12: mean(diff) < +margin

    Equivalence at level alpha requires rejecting both null hypotheses.
    The (1-2*alpha) confidence interval must lie inside (-margin, +margin).
    """
    d = diff[~np.isnan(diff)]
    n = len(d)
    mean_d = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / np.sqrt(n)
    dof = n - 1

    t1 = (mean_d + margin) / se
    t2 = (margin - mean_d) / se
    t_crit = sp_stats.t.ppf(1.0 - alpha, dof)
    p1 = 1.0 - sp_stats.t.cdf(t1, dof)
    p2 = 1.0 - sp_stats.t.cdf(t2, dof)
    p_tost = max(p1, p2)
    equivalent = bool((p1 < alpha) and (p2 < alpha))

    # (1 - 2*alpha) CI — the TOST-equivalent interval
    ci_half = sp_stats.t.ppf(1.0 - alpha, dof) * se
    ci_lo = mean_d - ci_half
    ci_hi = mean_d + ci_half

    return {
        "margin": margin,
        "n": n,
        "mean_diff": round(mean_d, 4),
        "ci90_lo": round(ci_lo, 4),
        "ci90_hi": round(ci_hi, 4),
        "t1": round(float(t1), 3),
        "t2": round(float(t2), 3),
        "p1": float(p1),
        "p2": float(p2),
        "p_tost": float(p_tost),
        "equivalent_at_5pct": equivalent,
    }


def run_tost(results, station_pmv):
    """TOST on hourly-subsampled differences, validation set, both postures."""
    N = len(station_pmv)
    cal_idx, val_idx = chronological_split(N, CALIBRATION_SPLIT)
    xi, yi = grid.centre_xi, grid.centre_yi

    rows = []
    margins = [0.10, 0.20, 0.25]

    for pname in POSTURES:
        key = f"{pname}_pmv"
        if key not in results:
            continue
        pmv_centre = results[key][:, xi, yi].astype(np.float64)

        if pname == "standing":
            # Apply the same calibration workflow as the main pipeline
            mbe_cal = float(np.nanmean(pmv_centre[cal_idx] - station_pmv[cal_idx]))
            pmv_centre = pmv_centre - mbe_cal
            eval_idx = val_idx
            label = "standing (calibrated, validation set)"
        else:
            eval_idx = np.arange(N)
            label = "seated (uncalibrated, all frames)"

        pred = pmv_centre[eval_idx]
        ref = station_pmv[eval_idx]
        diff_sub = subsample_hourly(pred) - subsample_hourly(ref)

        for m in margins:
            res = tost_paired(diff_sub, m)
            res["posture"] = label
            rows.append(res)
            logger.info(
                "TOST [%s, margin=±%.2f]: mean diff=%+.4f, 90%% CI [%.4f, %.4f], "
                "p_tost=%.4f → %s",
                label, m, res["mean_diff"], res["ci90_lo"], res["ci90_hi"],
                res["p_tost"],
                "EQUIVALENT" if res["equivalent_at_5pct"] else "not established",
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. T_ref train/validation split
# ---------------------------------------------------------------------------

def run_tref_split(surface_temps_arr, combined_df, station_pmv):
    """Select optimal T_ref on calibration 70%, evaluate on held-out 30%."""
    N = len(station_pmv)
    cal_idx, val_idx = chronological_split(N, CALIBRATION_SPLIT)
    cx = float(grid.x_pts[grid.centre_xi])
    cy = float(grid.y_pts[grid.centre_yi])

    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)
    t_ref_values = np.linspace(12.0, 45.0, 67)

    rows = []
    for pname, posture in POSTURES.items():
        factors = compute_enclosure_factors(
            cx, cy, posture.bcog, room.L, room.W, room.H,
            method="hottel", posture=pname,
        )

        # Sweep on the full series once; split indices afterwards
        rmse_cal, rmse_val = [], []
        uncorrected = _pmv_with_correction(
            surface_temps_arr, ta_arr, rh_arr, factors, posture,
            {s: 1.0 for s in SURFACE_ORDER}, T_REF_NOMINAL,
        )
        for tref in t_ref_values:
            pmv_t = _pmv_with_correction(
                surface_temps_arr, ta_arr, rh_arr, factors, posture,
                NOMINAL_EPS, float(tref),
            )
            rmse_cal.append(
                compute_error_metrics(pmv_t[cal_idx], station_pmv[cal_idx]).rmse
            )
            rmse_val.append(
                compute_error_metrics(pmv_t[val_idx], station_pmv[val_idx]).rmse
            )

        rmse_cal = np.array(rmse_cal)
        rmse_val = np.array(rmse_val)
        best_i = int(np.argmin(rmse_cal))
        best_tref = float(t_ref_values[best_i])

        # Out-of-sample behaviour at the calibration-selected optimum
        rows.append({
            "posture": pname,
            "optimal_t_ref_train": round(best_tref, 1),
            "rmse_train_at_optimum": round(float(rmse_cal[best_i]), 4),
            "rmse_validation_at_optimum": round(float(rmse_val[best_i]), 4),
            "rmse_validation_uncorrected": round(
                compute_error_metrics(uncorrected[val_idx], station_pmv[val_idx]).rmse, 4
            ),
            "rmse_validation_nominal22": round(
                float(rmse_val[int(np.argmin(np.abs(t_ref_values - T_REF_NOMINAL)))]), 4
            ),
            "validation_tref_minimum": round(float(t_ref_values[np.argmin(rmse_val)]), 1),
        })
        logger.info(
            "T_ref split [%s]: train optimum %.1f°C (train RMSE %.4f) → "
            "validation RMSE %.4f vs uncorrected %.4f",
            pname, best_tref, rmse_cal[best_i], rmse_val[best_i],
            rows[-1]["rmse_validation_uncorrected"],
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data …")
    ir_frames, combined_df = load_all()
    ref_col = "PMV_computed" if "PMV_computed" in combined_df.columns else "PMV_station"
    station_pmv = combined_df[ref_col].to_numpy(dtype=np.float64)
    logger.info("Validation reference: %s | N=%d frames", ref_col, len(station_pmv))

    npz_path = DATA_PROC / "results.npz"
    if args.load_npz and npz_path.exists():
        logger.info("Loading cached pipeline results from %s", npz_path)
        raw = np.load(npz_path, allow_pickle=True)
        results = {k: raw[k] for k in raw.files}
        surface_temps_arr = results["surface_temps"]
    else:
        logger.info("Running fresh MRT/PMV pipeline …")
        compute_label_matrix(room, sensor)
        results = run_pipeline(ir_frames, combined_df)
        surface_temps_arr = extract_surface_temps_array(results)
        if args.save_npz:
            np.savez(npz_path, **results)
            logger.info("Saved pipeline cache → %s", npz_path)

    summary = {}

    logger.info("=" * 60)
    logger.info("1. Direct MRT validation")
    mrt_df = validate_mrt(surface_temps_arr, combined_df)
    mrt_df.to_csv(OUT_DIR / "mrt_validation.csv", index=False)
    print("\n" + mrt_df.to_string(index=False) + "\n")
    summary["mrt_validation"] = mrt_df.to_dict(orient="records")

    logger.info("=" * 60)
    logger.info("2. TOST equivalence testing")
    tost_df = run_tost(results, station_pmv)
    tost_df.to_csv(OUT_DIR / "tost_equivalence.csv", index=False)
    print("\n" + tost_df.to_string(index=False) + "\n")
    summary["tost"] = tost_df.to_dict(orient="records")

    logger.info("=" * 60)
    logger.info("3. T_ref train/validation split")
    tref_df = run_tref_split(surface_temps_arr, combined_df, station_pmv)
    tref_df.to_csv(OUT_DIR / "tref_split.csv", index=False)
    print("\n" + tref_df.to_string(index=False) + "\n")
    summary["tref_split"] = tref_df.to_dict(orient="records")

    def _jsonable(obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        raise TypeError

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_jsonable)

    logger.info("All outputs in: %s", OUT_DIR)


if __name__ == "__main__":
    main()
