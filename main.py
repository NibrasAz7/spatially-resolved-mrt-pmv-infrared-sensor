"""
main.py
=======
End-to-end pipeline entry point for the MRT/PMV paper replication.

Usage:
    python main.py                  # full run (both postures)
    python main.py --posture seated # single posture
    python main.py --no-figures     # skip figure generation
    python main.py --save-npz       # save results to .npz cache

Maps to: the complete pipeline described in Sections 2.3-2.8 of the paper.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Project modules
from src.config import (
    POSTURES, grid, room, sensor, KELVIN,
    DATA_PROC, OUTPUTS, FIGURES_DIR, TABLES_DIR,
)
from src.data_loader import load_all
from src.raycasting import compute_label_matrix
from src.mrt_engine import run_pipeline
from src.calibration import calibrate_standing
from src.validation import validate_posture, print_validation_table
from src.visualization import generate_all_figures, plot_room_masks

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="MRT/PMV paper replication pipeline")
    p.add_argument("--posture",     choices=["seated", "standing", "both"],
                   default="both",  help="Which posture model to run")
    p.add_argument("--vf-method",   choices=["hottel", "fanger"],
                   default="hottel", help="View-factor method (default: hottel)")
    p.add_argument("--no-figures",  action="store_true",
                   help="Skip figure generation")
    p.add_argument("--save-npz",    action="store_true",
                   help="Save results to data/processed/results.npz")
    p.add_argument("--load-npz",    action="store_true",
                   help="Load pre-computed results from data/processed/results.npz")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    t0 = time.time()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load and align data
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1 — Loading and aligning data")
    ir_frames, combined_df = load_all()

    N = len(ir_frames)
    # PMV_computed uses thermocouple-based Tr (5-wall method) — the independent
    # reference used in the paper for validation.
    # PMV_station uses the globe thermometer and is kept for cross-check.
    ref_pmv_col = "PMV_computed" if "PMV_computed" in combined_df.columns else "PMV_station"
    station_pmv  = combined_df[ref_pmv_col].to_numpy(dtype=np.float64)
    ta_series    = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_series    = combined_df["RH"].to_numpy(dtype=np.float64)
    timestamps   = combined_df["timestamp"]

    logger.info("Dataset: %d aligned observations", N)
    logger.info("Validation reference: %s", ref_pmv_col)

    # ------------------------------------------------------------------
    # 2. Raycasting label matrix (static)
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2 — Raycasting surface segmentation")
    labels = compute_label_matrix(room, sensor)

    # ------------------------------------------------------------------
    # 3. MRT / PMV pipeline (or load from cache)
    # ------------------------------------------------------------------
    npz_path = DATA_PROC / "results.npz"
    results: dict

    if args.load_npz and npz_path.exists():
        logger.info("Loading pre-computed results from %s", npz_path)
        raw = np.load(npz_path, allow_pickle=True)
        results = {k: raw[k] for k in raw.files}
        results["x_pts"] = grid.x_pts
        results["y_pts"] = grid.y_pts
    else:
        logger.info("=" * 60)
        logger.info("STEP 3 — Computing MRT and PMV fields")

        postures_to_run = (
            POSTURES if args.posture == "both"
            else {args.posture: POSTURES[args.posture]}
        )

        results = run_pipeline(
            ir_frames,
            combined_df,
            rm=room,
            sen=sensor,
            grd=grid,
            postures=postures_to_run,
            vf_method=args.vf_method,
        )

    # ------------------------------------------------------------------
    # 4. Calibration (standing model)
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4 — Standing model calibration")

    if "standing_pmv" in results:
        pmv_cal, mbe, cal_idx, val_idx = calibrate_standing(
            results["standing_pmv"],
            station_pmv,
            grd=grid,
        )
        results["standing_pmv_cal"] = pmv_cal
        results["cal_idx"] = cal_idx
        results["val_idx"] = val_idx
        logger.info("Standing MBE (cal) = %.4f PMV,  correction = +%.4f", mbe, abs(mbe))
    else:
        cal_idx = val_idx = np.array([], dtype=int)

    # ------------------------------------------------------------------
    # 5. Validation
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 5 — Statistical validation")

    seated_metrics   = None
    standing_metrics = None

    if "seated_pmv" in results:
        # Seated: no calibration — validate on all data
        seated_metrics = validate_posture(
            results["seated_pmv"], station_pmv, "seated"
        )

    if "standing_pmv_cal" in results:
        # Standing: validate on the 30 % validation set only (paper convention)
        val_mask = results.get("val_idx", np.arange(N))
        standing_metrics = validate_posture(
            results["standing_pmv_cal"][val_mask], station_pmv[val_mask],
            "standing (calibrated, val-set)"
        )
    elif "standing_pmv" in results:
        standing_metrics = validate_posture(
            results["standing_pmv"], station_pmv, "standing (raw)"
        )

    if seated_metrics and standing_metrics:
        print_validation_table(seated_metrics, standing_metrics)

    # ------------------------------------------------------------------
    # 6. Figures
    # ------------------------------------------------------------------
    if not args.no_figures:
        logger.info("=" * 60)
        logger.info("STEP 6 — Generating figures")
        generate_all_figures(
            results=results,
            combined_df=combined_df,
            station_pmv=station_pmv,
            cal_idx=cal_idx,
            val_idx=val_idx,
            labels=labels,
            grd=grid,
            rm=room,
        )

    # ------------------------------------------------------------------
    # 7. Save results cache
    # ------------------------------------------------------------------
    if args.save_npz:
        save_dict = {k: v for k, v in results.items()
                     if isinstance(v, np.ndarray)}
        np.savez_compressed(npz_path, **save_dict)
        logger.info("Results saved to %s", npz_path)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("Pipeline complete in %.1f s (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
