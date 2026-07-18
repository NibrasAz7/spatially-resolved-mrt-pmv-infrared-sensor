"""
run_uncertainty.py
==================
Command-line entry point for the GUM/Monte Carlo uncertainty analysis.

Workflow
--------
  1. Load and align data (same as main.py Step 1).
  2. Compute static raycasting label matrix.
  3. Run the base MRT/PMV pipeline (or load cached .npz) to get surface
     temperatures for all 670 frames.
  4. Pre-compute angle factors at the room centre (and optionally full grid).
  5. Run OAT sensitivity analysis → Pareto chart.
  6. Run full Monte Carlo at the room centre → PMV uncertainty time-series.
  7. Optionally run spatial OAT → expanded-uncertainty spatial map.
  8. Save all results and figures.

Usage
-----
  python run_uncertainty.py                          # full run, both postures
  python run_uncertainty.py --posture seated
  python run_uncertainty.py --n-mc 500              # fast test
  python run_uncertainty.py --load-npz              # skip base pipeline
  python run_uncertainty.py --no-spatial            # skip spatial OAT (slow)
  python run_uncertainty.py --no-emissivity         # disable ε correction
  python run_uncertainty.py --spatial-frame 335     # frame index for spatial map

Outputs (in outputs/uncertainty/)
----------------------------------
  pareto_{posture}.csv          – Pareto table.
  pareto_{posture}.png          – Pareto bar chart.
  unc_budget_{posture}.csv      – Full uncertainty budget table.
  mc_results_{posture}.npz      – Full MC time-series arrays.
  unc_timeseries_{posture}.png  – PMV ± U time-series vs. station.
  spatial_unc_{posture}.png     – Spatial U_expanded map (if --spatial).
  spatial_contributions_{posture}.png  – Per-source spatial maps.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.config import (
    POSTURES, grid, room, sensor,
    DATA_PROC, OUTPUTS,
)
from src.data_loader import load_all
from src.raycasting import compute_label_matrix
from src.mrt_engine import run_pipeline
from src.view_factor import compute_enclosure_factors
from src.uncertainty.unc_config import SURFACE_ORDER, T_REF_NOMINAL
from src.uncertainty.monte_carlo import (
    run_mc_centre,
    run_oat_sensitivity,
    run_oat_sensitivity_spatial,
    extract_surface_temps_array,
)
from src.uncertainty.pareto import (
    compute_pareto,
    compute_uncertainty_budget,
    plot_pareto,
    plot_spatial_uncertainty,
    plot_spatial_contributions,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_uncertainty")

UNC_DIR = OUTPUTS / "uncertainty"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="GUM/Monte Carlo uncertainty analysis for MRT/PMV pipeline")
    p.add_argument("--posture",       choices=["seated", "standing", "both"],
                   default="both",    help="Posture(s) to analyse")
    p.add_argument("--n-mc",          type=int, default=1000,
                   help="Monte Carlo realisations per frame (default 1000)")
    p.add_argument("--rng-seed",      type=int, default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--load-npz",      action="store_true",
                   help="Load pre-computed pipeline results from data/processed/results.npz")
    p.add_argument("--no-spatial",    action="store_true",
                   help="Skip spatial OAT analysis (faster)")
    p.add_argument("--spatial-frame", type=int, default=None,
                   help="Frame index for spatial OAT (default: median-PMV frame)")
    p.add_argument("--no-emissivity", action="store_true",
                   help="Disable emissivity correction in MC (baseline comparison)")
    p.add_argument("--vf-method",     choices=["hottel", "fanger"],
                   default="hottel",  help="View-factor method")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_timeseries(
    timestamps,
    pmv_nominal,
    pmv_lo,
    pmv_hi,
    station_pmv,
    u_expanded,
    posture_name: str,
    out_path: Path,
) -> None:
    """PMV time-series with ±U uncertainty band vs. station reference."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    ts = pd.to_datetime(timestamps)

    ax.fill_between(ts, pmv_lo, pmv_hi, alpha=0.25, color="#2C7BB6",
                    label=f"Expanded uncertainty U (k=2)")
    ax.plot(ts, pmv_nominal, color="#2C7BB6", linewidth=1.4,
            label="Camera PMV (nominal)")
    ax.plot(ts, station_pmv, color="#D7191C", linewidth=1.0,
            linestyle="--", label="Station PMV (reference)")
    ax.axhline(0, color="grey", linewidth=0.6, linestyle=":")
    ax.axhline(0.5, color="green", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.axhline(-0.5, color="green", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_ylabel("PMV", fontsize=11)
    ax.set_title(
        f"PMV Uncertainty Time-Series — {posture_name.capitalize()} Posture "
        f"(room centre, k=2 ≈ 95 % CI)",
        fontsize=11,
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(-1.5, 2.5)
    ax.grid(linestyle="--", alpha=0.3)

    ax2 = axes[1]
    ax2.plot(ts, u_expanded, color="#756BB1", linewidth=1.2)
    ax2.fill_between(ts, 0, u_expanded, alpha=0.3, color="#756BB1")
    ax2.set_ylabel("U(PMV) [k=2]", fontsize=10)
    ax2.set_xlabel("Timestamp", fontsize=10)
    ax2.grid(linestyle="--", alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b\n%H:%M"))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=1))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Time-series figure saved → %s", out_path)


def _save_mc_npz(
    mc_results: dict,
    oat_results: dict,
    posture_name: str,
    out_dir: Path,
) -> None:
    """Save MC and OAT results to compressed .npz for later analysis."""
    save_dict = {}
    for key, val in mc_results.items():
        if isinstance(val, np.ndarray):
            save_dict[f"mc_{key}"] = val
        elif isinstance(val, (int, float)):
            save_dict[f"mc_{key}"] = np.array(val)

    save_dict["oat_pmv_nominal"] = oat_results["pmv_nominal"]
    save_dict["oat_u_combined"]  = oat_results["u_combined"]
    save_dict["oat_u_expanded"]  = oat_results["u_expanded"]

    from src.uncertainty.unc_config import UNCERTAINTY_SOURCES
    for src_name in UNCERTAINTY_SOURCES:
        if src_name in oat_results:
            for subkey in ("delta_pmv", "sensitivity", "contribution"):
                arr = oat_results[src_name].get(subkey)
                if arr is not None:
                    save_dict[f"oat_{src_name}_{subkey}"] = arr

    path = out_dir / f"mc_results_{posture_name}.npz"
    np.savez_compressed(path, **save_dict)
    logger.info("MC results saved → %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    t0 = time.time()

    UNC_DIR.mkdir(parents=True, exist_ok=True)

    apply_emissivity = not args.no_emissivity
    logger.info("Emissivity correction: %s", "ON" if apply_emissivity else "OFF")
    logger.info("MC realisations per frame: %d", args.n_mc)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1 — Loading and aligning data")
    ir_frames, combined_df = load_all()
    N = len(ir_frames)
    ref_pmv_col = "PMV_computed" if "PMV_computed" in combined_df.columns else "PMV_station"
    station_pmv = combined_df[ref_pmv_col].to_numpy(dtype=np.float64)
    logger.info("Dataset: %d frames | reference: %s", N, ref_pmv_col)

    # ------------------------------------------------------------------
    # 2. Raycasting label matrix
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2 — Raycasting label matrix")
    labels = compute_label_matrix(room, sensor)

    # ------------------------------------------------------------------
    # 3. Base pipeline (surface temps for all frames)
    # ------------------------------------------------------------------
    npz_path = DATA_PROC / "results.npz"
    if args.load_npz and npz_path.exists():
        logger.info("Loading pre-computed pipeline results from %s", npz_path)
        raw = np.load(npz_path, allow_pickle=True)
        pipeline_results = {k: raw[k] for k in raw.files}
        pipeline_results["x_pts"] = grid.x_pts
        pipeline_results["y_pts"] = grid.y_pts
    else:
        logger.info("=" * 60)
        logger.info("STEP 3 — Running base MRT/PMV pipeline")
        postures_to_run = (
            POSTURES if args.posture == "both"
            else {args.posture: POSTURES[args.posture]}
        )
        pipeline_results = run_pipeline(
            ir_frames, combined_df,
            rm=room, sen=sensor, grd=grid,
            postures=postures_to_run,
            vf_method=args.vf_method,
        )

    # ------------------------------------------------------------------
    # 4. Extract surface temperatures (N, 6)
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4 — Extracting surface temperature array")
    surface_temps_arr = extract_surface_temps_array(pipeline_results)
    logger.info("Surface temps array shape: %s", surface_temps_arr.shape)

    # ------------------------------------------------------------------
    # 5. Angle factors at room centre
    # ------------------------------------------------------------------
    logger.info("STEP 5 — Pre-computing angle factors at room centre")
    cx = float(grid.x_pts[grid.centre_xi])
    cy = float(grid.y_pts[grid.centre_yi])
    logger.info("Room centre grid point: (x=%.2f m, y=%.2f m)", cx, cy)

    # ------------------------------------------------------------------
    # 6. Run OAT + MC for each posture
    # ------------------------------------------------------------------
    postures_list = (
        list(POSTURES.values()) if args.posture == "both"
        else [POSTURES[args.posture]]
    )

    for posture in postures_list:
        p = posture.name
        logger.info("=" * 60)
        logger.info("POSTURE: %s", p.upper())

        # Angle factors at centre for this posture's bcog
        factors_centre = compute_enclosure_factors(
            cx, cy, posture.bcog,
            room.L, room.W, room.H,
            method=args.vf_method,
            posture=p,
        )

        # ---- OAT sensitivity ----
        logger.info("Running OAT sensitivity analysis …")
        oat_results = run_oat_sensitivity(
            surface_temps_arr=surface_temps_arr,
            combined_df=combined_df,
            factors_centre=factors_centre,
            posture=posture,
            apply_emissivity=apply_emissivity,
            t_ref_nominal=T_REF_NOMINAL,
        )

        pareto_df = compute_pareto(oat_results, aggregate="rms")
        budget_df = compute_uncertainty_budget(oat_results)

        pareto_csv = UNC_DIR / f"pareto_{p}.csv"
        budget_csv = UNC_DIR / f"unc_budget_{p}.csv"
        pareto_df.to_csv(pareto_csv, index=False)
        budget_df.to_csv(budget_csv, index=False)
        logger.info("Pareto table → %s", pareto_csv)
        logger.info("Budget table → %s", budget_csv)

        fig_p, ax_p = plot_pareto(
            pareto_df,
            title=f"PMV Uncertainty Pareto — {p.capitalize()} Posture",
        )
        pareto_png = UNC_DIR / f"pareto_{p}.png"
        fig_p.savefig(pareto_png, dpi=150, bbox_inches="tight")
        plt.close(fig_p)
        logger.info("Pareto chart → %s", pareto_png)

        # ---- Full MC at centre ----
        logger.info("Running full Monte Carlo at room centre (n_mc=%d) …", args.n_mc)
        mc_results = run_mc_centre(
            surface_temps_arr=surface_temps_arr,
            combined_df=combined_df,
            factors_centre=factors_centre,
            posture=posture,
            n_mc=args.n_mc,
            rng_seed=args.rng_seed,
            apply_emissivity=apply_emissivity,
            t_ref_nominal=T_REF_NOMINAL,
        )

        _save_mc_npz(mc_results, oat_results, p, UNC_DIR)

        _plot_timeseries(
            timestamps=combined_df["timestamp"],
            pmv_nominal=mc_results["pmv_nominal"],
            pmv_lo=mc_results["pmv_lo"],
            pmv_hi=mc_results["pmv_hi"],
            station_pmv=station_pmv,
            u_expanded=mc_results["u_expanded"],
            posture_name=p,
            out_path=UNC_DIR / f"unc_timeseries_{p}.png",
        )

        # Summary statistics
        u_mean  = float(np.nanmean(mc_results["u_expanded"]))
        u_max   = float(np.nanmax(mc_results["u_expanded"]))
        u_median = float(np.nanmedian(mc_results["u_expanded"]))
        logger.info(
            "MC expanded uncertainty U(PMV) | mean=%.3f | median=%.3f | max=%.3f",
            u_mean, u_median, u_max,
        )

        # ---- Spatial OAT ----
        if not args.no_spatial:
            logger.info("Running spatial OAT analysis …")

            if args.spatial_frame is not None:
                frame_idx = args.spatial_frame
            else:
                # Use the frame whose station PMV is closest to the median
                median_pmv = float(np.nanmedian(station_pmv))
                frame_idx = int(np.argmin(np.abs(station_pmv - median_pmv)))
            logger.info("Spatial OAT frame index: %d", frame_idx)

            from src.view_factor import precompute_grid_factors
            grid_factors = precompute_grid_factors(
                grid.x_pts, grid.y_pts,
                bcog=posture.bcog,
                L=room.L, W=room.W, H=room.H,
                method=args.vf_method,
                posture=p,
            )

            ta_frame  = float(combined_df["T_air"].iloc[frame_idx])
            rh_frame  = float(combined_df["RH"].iloc[frame_idx])

            spatial_results = run_oat_sensitivity_spatial(
                surface_temps_single=surface_temps_arr[frame_idx],
                grid_factors=grid_factors,
                ta=ta_frame,
                rh=rh_frame,
                posture=posture,
                nx=grid.nx,
                ny=grid.ny,
                apply_emissivity=apply_emissivity,
                t_ref_nominal=T_REF_NOMINAL,
            )

            fig_su, ax_su = plot_spatial_uncertainty(
                u_expanded=spatial_results["u_expanded"],
                x_pts=grid.x_pts,
                y_pts=grid.y_pts,
                title=(
                    f"Expanded PMV Uncertainty U (k=2) — {p.capitalize()} "
                    f"(frame {frame_idx})"
                ),
            )
            fig_su.savefig(UNC_DIR / f"spatial_unc_{p}.png", dpi=150, bbox_inches="tight")
            plt.close(fig_su)

            fig_sc = plot_spatial_contributions(
                spatial_results, grid.x_pts, grid.y_pts,
            )
            fig_sc.savefig(UNC_DIR / f"spatial_contributions_{p}.png",
                           dpi=150, bbox_inches="tight")
            plt.close(fig_sc)

            logger.info("Spatial figures saved to %s", UNC_DIR)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("Uncertainty analysis complete in %.1f s (%.1f min)", elapsed, elapsed / 60)
    logger.info("All outputs in: %s", UNC_DIR)


if __name__ == "__main__":
    main()
