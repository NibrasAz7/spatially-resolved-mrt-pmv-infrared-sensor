"""
run_emissivity_analysis.py
==========================
Command-line entry point for the emissivity sensitivity and correction
analysis (journal manuscript Section 2.4 / 3.4).

Workflow
--------
  1. Load and align data (shared with run_uncertainty.py Step 1).
  2. Compute raycasting label matrix.
  3. Run base pipeline to get surface temperatures (or load cached .npz).
  4. Compute station PMV for comparison reference.
  5. For each posture:
     a. Correction-scenario comparison      → bias-reduction table + figure.
     b. Per-surface emissivity sweep        → sensitivity curves.
     c. T_ref sweep                         → reflected-temperature sensitivity.
     d. 2-D optimisation (glass × wall)     → RMSE surface heatmap.

Usage
-----
  python run_emissivity_analysis.py                   # both postures
  python run_emissivity_analysis.py --posture seated
  python run_emissivity_analysis.py --no-optim        # skip 2-D grid (fast)
  python run_emissivity_analysis.py --load-npz

Outputs (in outputs/sensitivity/)
----------------------------------
  correction_scenarios_{posture}.csv   – bias-reduction table.
  correction_comparison_{posture}.png  – time-series: 5 scenarios + station.
  bias_reduction_{posture}.png         – bar chart: MBE/RMSE per scenario.
  surface_sweep_{posture}.png          – sensitivity curves per surface.
  t_ref_sweep_{posture}.png            – T_ref sensitivity.
  optim_heatmap_{posture}.png          – (eps_glass x eps_wall) RMSE heatmap.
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
import matplotlib.ticker as mticker

from src.config import (
    POSTURES, grid, room, sensor,
    DATA_PROC, OUTPUTS,
)
from src.data_loader import load_all
from src.raycasting import compute_label_matrix
from src.mrt_engine import run_pipeline
from src.view_factor import compute_enclosure_factors
from src.pmv_model import compute_pmv as _compute_pmv_scalar
from src.validation import compute_error_metrics, lins_ccc
from src.uncertainty.unc_config import SURFACE_ORDER, T_REF_NOMINAL
from src.uncertainty.monte_carlo import extract_surface_temps_array
from src.sensitivity.emissivity_sweep import (
    run_correction_scenarios,
    run_per_surface_sweep,
    run_t_ref_sweep,
    run_optimised_emissivity,
    tabulate_correction_metrics,
    CORRECTION_SCENARIOS,
    NOMINAL_EPS,
    EPS_RANGES,
    _pmv_with_correction,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_emissivity")

SENS_DIR = OUTPUTS / "sensitivity"

# Colours for the 5 correction scenarios
SCENARIO_COLORS = ["#888888", "#E6AB02", "#1B9E77", "#2C7BB6", "#D7191C"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Emissivity sensitivity and correction analysis")
    p.add_argument("--posture",   choices=["seated", "standing", "both"],
                   default="both")
    p.add_argument("--load-npz",  action="store_true",
                   help="Load pre-computed pipeline results from data/processed/results.npz")
    p.add_argument("--no-optim",  action="store_true",
                   help="Skip the 2-D emissivity optimisation (faster)")
    p.add_argument("--vf-method", choices=["hottel", "fanger"], default="hottel")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _plot_correction_comparison(
    timestamps,
    scenario_results: dict,
    station_pmv: np.ndarray,
    posture_name: str,
    out_path: Path,
) -> None:
    """Time-series of all 5 correction scenarios + station reference."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ts = pd.to_datetime(timestamps)

    ax.plot(ts, station_pmv, color="black", linewidth=1.8,
            linestyle="--", label="Station PMV (reference)", zorder=5)

    for color, (label, _, _, _) in zip(SCENARIO_COLORS, CORRECTION_SCENARIOS):
        pmv_s = scenario_results["pmv_arrays"][label]
        ax.plot(ts, pmv_s, color=color, linewidth=1.0, alpha=0.85,
                label=label)

    ax.axhline(0,    color="grey", linewidth=0.5, linestyle=":")
    ax.axhline(0.5,  color="green", linewidth=0.5, linestyle="--", alpha=0.4)
    ax.axhline(-0.5, color="green", linewidth=0.5, linestyle="--", alpha=0.4)
    ax.set_ylabel("PMV", fontsize=11)
    ax.set_title(
        f"Effect of Emissivity Correction on Camera PMV — {posture_name.capitalize()}",
        fontsize=11,
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_ylim(-1.5, 2.5)
    ax.grid(linestyle="--", alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b\n%H:%M"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Correction comparison figure -> %s", out_path)


def _plot_bias_reduction(
    scenario_results: dict,
    posture_name: str,
    out_path: Path,
) -> None:
    """Grouped bar chart: MBE and RMSE for each correction scenario."""
    labels   = [s[0] for s in CORRECTION_SCENARIOS]
    mbe_vals = [scenario_results["metrics"][l].mbe  for l in labels]
    rmse_vals = [scenario_results["metrics"][l].rmse for l in labels]
    br_vals  = [scenario_results["bias_reduction"][l] for l in labels]

    x  = np.arange(len(labels))
    w  = 0.3

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: MBE bar chart
    ax = axes[0]
    bars = ax.bar(x, mbe_vals, width=w * 2.2, color=SCENARIO_COLORS,
                  edgecolor="white", linewidth=0.7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=8)
    ax.set_ylabel("MBE (camera - station) [PMV]", fontsize=10)
    ax.set_title(f"Mean Bias Error — {posture_name.capitalize()}", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for rect, val in zip(bars, mbe_vals):
        ypos = rect.get_height() + 0.005 if val >= 0 else rect.get_height() - 0.02
        ax.text(rect.get_x() + rect.get_width() / 2, ypos,
                f"{val:+.3f}", ha="center", va="bottom", fontsize=8)

    # Right: RMSE + bias-reduction %
    ax2 = axes[1]
    bars2 = ax2.bar(x, rmse_vals, width=w * 2.2, color=SCENARIO_COLORS,
                    edgecolor="white", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([l.replace(" ", "\n") for l in labels], fontsize=8)
    ax2.set_ylabel("RMSE [PMV]", fontsize=10)
    ax2.set_title(f"RMSE — {posture_name.capitalize()}", fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for rect, val, br in zip(bars2, rmse_vals, br_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2,
                 rect.get_height() + 0.003,
                 f"{val:.3f}\n(bias: {br:+.0f}%)",
                 ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Bias reduction figure -> %s", out_path)


def _plot_surface_sweep(
    sweep_results: dict,
    posture_name: str,
    out_path_mrt: Path,
    out_path_rmse: Path,
) -> None:
    """Sensitivity curves: ΔMRT and RMSE vs. emissivity per surface."""
    surface_colors = {
        "front":   "#E41A1C",
        "rear":    "#377EB8",
        "left":    "#4DAF4A",
        "right":   "#984EA3",
        "floor":   "#FF7F00",
        "ceiling": "#A65628",
    }
    surface_labels_nice = {
        "front":   "Front (glazed)",
        "rear":    "Rear wall",
        "left":    "Left wall",
        "right":   "Right wall",
        "floor":   "Floor",
        "ceiling": "Ceiling",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: ΔMRT vs. emissivity
    ax = axes[0]
    for surf, res in sweep_results.items():
        eps_lo, eps_hi = EPS_RANGES.get(surf, (0.70, 1.00))
        ax.plot(res["eps_values"], res["delta_mrt"],
                color=surface_colors[surf], linewidth=1.8,
                label=surface_labels_nice[surf])
        ax.axvspan(eps_lo, eps_hi, alpha=0.06, color=surface_colors[surf])
        # Mark nominal
        nom = NOMINAL_EPS[surf]
        ax.axvline(nom, color=surface_colors[surf], linewidth=0.6,
                   linestyle=":", alpha=0.6)

    ax.axhline(0, color="grey", linewidth=0.7, linestyle="--")
    ax.set_xlabel("Surface emissivity epsilon", fontsize=10)
    ax.set_ylabel("Mean ΔMRT [K]  (vs. eps=1 baseline)", fontsize=10)
    ax.set_title(f"MRT Sensitivity to Emissivity — {posture_name.capitalize()}", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(linestyle="--", alpha=0.3)

    # Right: RMSE vs. emissivity
    ax2 = axes[1]
    has_rmse = any(
        not np.all(np.isnan(r["rmse_vs_sta"])) for r in sweep_results.values()
    )
    if has_rmse:
        for surf, res in sweep_results.items():
            if not np.all(np.isnan(res["rmse_vs_sta"])):
                ax2.plot(res["eps_values"], res["rmse_vs_sta"],
                         color=surface_colors[surf], linewidth=1.8,
                         label=surface_labels_nice[surf])
                if res["optimal_eps"] is not None:
                    opt_i = np.argmin(np.abs(res["eps_values"] - res["optimal_eps"]))
                    ax2.scatter([res["optimal_eps"]], [res["rmse_vs_sta"][opt_i]],
                                color=surface_colors[surf], marker="*", s=120, zorder=5)
        ax2.set_xlabel("Surface emissivity epsilon", fontsize=10)
        ax2.set_ylabel("RMSE vs. station [PMV]", fontsize=10)
        ax2.set_title(f"RMSE Sensitivity to Emissivity — {posture_name.capitalize()}", fontsize=11)
        ax2.legend(fontsize=8)
        ax2.grid(linestyle="--", alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No station data provided",
                 ha="center", va="center", transform=ax2.transAxes, fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path_mrt, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Surface sweep figure -> %s", out_path_mrt)


def _plot_t_ref_sweep(
    t_ref_results: dict,
    posture_name: str,
    out_path: Path,
) -> None:
    """T_ref sensitivity figure (ΔPMV and RMSE vs. T_ref)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(t_ref_results["t_ref_values"], t_ref_results["delta_pmv"],
            color="#2C7BB6", linewidth=2.0)
    ax.axhline(0, color="grey", linewidth=0.7, linestyle="--")
    ax.axvline(T_REF_NOMINAL, color="#D7191C", linewidth=1.0,
               linestyle="--", label=f"Nominal T_ref = {T_REF_NOMINAL} degC")
    if t_ref_results["optimal_t_ref"] is not None:
        ax.axvline(t_ref_results["optimal_t_ref"], color="green",
                   linewidth=1.0, linestyle="--",
                   label=f"Optimal T_ref = {t_ref_results['optimal_t_ref']:.1f} degC")
    ax.set_xlabel("Reflected temperature T_ref [degC]", fontsize=10)
    ax.set_ylabel("Mean delta PMV (vs. nominal T_ref)", fontsize=10)
    ax.set_title(f"T_ref Sensitivity — {posture_name.capitalize()}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.3)

    ax2 = axes[1]
    has_rmse = not np.all(np.isnan(t_ref_results["rmse_vs_sta"]))
    if has_rmse:
        ax2.plot(t_ref_results["t_ref_values"], t_ref_results["rmse_vs_sta"],
                 color="#2C7BB6", linewidth=2.0)
        if t_ref_results["optimal_t_ref"] is not None:
            opt_i = np.argmin(
                np.abs(t_ref_results["t_ref_values"] - t_ref_results["optimal_t_ref"])
            )
            ax2.scatter(
                [t_ref_results["optimal_t_ref"]],
                [t_ref_results["rmse_vs_sta"][opt_i]],
                color="green", marker="*", s=140, zorder=5,
                label=f"Optimal: {t_ref_results['optimal_t_ref']:.1f} degC",
            )
        ax2.set_xlabel("Reflected temperature T_ref [degC]", fontsize=10)
        ax2.set_ylabel("RMSE vs. station [PMV]", fontsize=10)
        ax2.set_title(f"RMSE vs. T_ref — {posture_name.capitalize()}", fontsize=11)
        ax2.legend(fontsize=9)
        ax2.grid(linestyle="--", alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No station data provided",
                 ha="center", va="center", transform=ax2.transAxes, fontsize=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("T_ref sweep figure -> %s", out_path)


def _plot_optim_heatmap(
    optim_results: dict,
    posture_name: str,
    out_path: Path,
) -> None:
    """RMSE heatmap over (eps_glass × eps_wall) with optimal point marked."""
    rmse  = optim_results["rmse_grid"]
    eg    = optim_results["eps_glass_grid"]
    ew    = optim_results["eps_wall_grid"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.pcolormesh(ew, eg, rmse, cmap="RdYlGn_r", shading="auto")
    cbar = fig.colorbar(im, ax=ax, label="RMSE vs. station [PMV]", pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    # Mark optimal
    ax.scatter(
        [optim_results["optimal_wall"]],
        [optim_results["optimal_glass"]],
        marker="*", s=250, color="white", edgecolors="black", linewidth=1.2,
        zorder=5,
        label=(
            f"Optimal: eps_gl={optim_results['optimal_glass']:.3f}, "
            f"eps_w={optim_results['optimal_wall']:.3f} "
            f"(RMSE={optim_results['min_rmse']:.4f})"
        ),
    )
    # Mark nominal
    nom_gl = NOMINAL_EPS["front"]
    nom_w  = NOMINAL_EPS["rear"]
    ax.scatter(
        [nom_w], [nom_gl], marker="D", s=100,
        color="#2C7BB6", edgecolors="white", linewidth=1.0,
        zorder=5,
        label=f"Nominal: eps_gl={nom_gl:.2f}, eps_w={nom_w:.2f} (RMSE={optim_results['nominal_rmse']:.4f})",
    )

    ax.set_xlabel("Wall / floor / ceiling emissivity", fontsize=10)
    ax.set_ylabel("Glass (front wall) emissivity", fontsize=10)
    ax.set_title(
        f"RMSE vs. Station PMV — Emissivity Parameter Space ({posture_name.capitalize()})",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Optimisation heatmap -> %s", out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _compute_station_pmv(combined_df, posture) -> np.ndarray:
    """Return the station PMV reference array.

    Priority:
      1. PMV_computed  -- recomputed from station globe MRT with paper params
      2. PMV_station   -- raw HD32.1 instrument output
      3. Fallback: recompute from T_air/T_globe with posture params
    """
    if "PMV_computed" in combined_df.columns:
        return combined_df["PMV_computed"].to_numpy(dtype=np.float64)
    if "PMV_station" in combined_df.columns:
        return combined_df["PMV_station"].to_numpy(dtype=np.float64)

    # Fallback: compute from T_globe (globe thermometer MRT)
    ta_arr  = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr  = combined_df["RH"].to_numpy(dtype=np.float64)
    mrt_sta = combined_df.get("T_globe", combined_df["T_air"]).to_numpy(dtype=np.float64)

    return np.array([
        _compute_pmv_scalar(
            ta=ta_arr[k], mrt=float(mrt_sta[k]),
            va=posture.va, rh=rh_arr[k],
            icl=posture.icl, met=posture.met,
        )
        for k in range(len(ta_arr))
    ])


def main():
    args = parse_args()
    t0   = time.time()
    SENS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1 — Loading data")
    ir_frames, combined_df = load_all()
    N = len(ir_frames)
    logger.info("Dataset: %d frames", N)

    # ------------------------------------------------------------------
    # 2. Raycasting label matrix
    # ------------------------------------------------------------------
    logger.info("STEP 2 — Raycasting label matrix")
    labels = compute_label_matrix(room, sensor)

    # ------------------------------------------------------------------
    # 3. Base pipeline (surface temps)
    # ------------------------------------------------------------------
    npz_path = DATA_PROC / "results.npz"
    if args.load_npz and npz_path.exists():
        logger.info("Loading cached pipeline results from %s", npz_path)
        raw = np.load(npz_path, allow_pickle=True)
        pipeline_results = {k: raw[k] for k in raw.files}
    else:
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
    # 4. Surface temperatures
    # ------------------------------------------------------------------
    logger.info("STEP 4 — Extracting surface temperatures")
    surface_temps_arr = extract_surface_temps_array(pipeline_results)
    logger.info("Surface temps shape: %s", surface_temps_arr.shape)

    # ------------------------------------------------------------------
    # 5. Run per-posture analyses
    # ------------------------------------------------------------------
    postures_list = (
        list(POSTURES.values()) if args.posture == "both"
        else [POSTURES[args.posture]]
    )

    for posture in postures_list:
        p = posture.name
        logger.info("=" * 60)
        logger.info("POSTURE: %s", p.upper())

        # Angle factors at room centre
        cx = float(grid.x_pts[grid.centre_xi])
        cy = float(grid.y_pts[grid.centre_yi])
        factors_centre = compute_enclosure_factors(
            cx, cy, posture.bcog,
            room.L, room.W, room.H,
            method=args.vf_method,
            posture=p,
        )

        # Station PMV reference
        station_pmv = _compute_station_pmv(combined_df, posture)

        # ---- a. Correction scenarios ----------------------------------------
        logger.info("Running correction-scenario comparison …")
        scenario_results = run_correction_scenarios(
            surface_temps_arr, combined_df,
            factors_centre, posture, station_pmv,
        )
        metrics_df = tabulate_correction_metrics(scenario_results)
        csv_path   = SENS_DIR / f"correction_scenarios_{p}.csv"
        metrics_df.to_csv(csv_path, index=False)
        logger.info("Correction metrics table -> %s", csv_path)
        logger.info("\n%s", metrics_df.to_string(index=False))

        _plot_correction_comparison(
            combined_df["timestamp"],
            scenario_results, station_pmv, p,
            SENS_DIR / f"correction_comparison_{p}.png",
        )
        _plot_bias_reduction(
            scenario_results, p,
            SENS_DIR / f"bias_reduction_{p}.png",
        )

        # Key metric for manuscript
        br_nominal = scenario_results["bias_reduction"]["Nominal correction"]
        logger.info(
            "*** Nominal correction reduces |MBE| by %.1f %% for %s posture ***",
            br_nominal, p,
        )

        # ---- b. Per-surface sweep --------------------------------------------
        logger.info("Running per-surface emissivity sweep …")
        sweep_results = run_per_surface_sweep(
            surface_temps_arr, combined_df,
            factors_centre, posture,
            station_pmv=station_pmv,
        )
        _plot_surface_sweep(
            sweep_results, p,
            SENS_DIR / f"surface_sweep_{p}.png",
            SENS_DIR / f"surface_sweep_rmse_{p}.png",
        )

        # Save sweep data as CSV
        rows = []
        for surf, res in sweep_results.items():
            for i, ev in enumerate(res["eps_values"]):
                rows.append({
                    "surface":   surf,
                    "eps":       round(float(ev), 4),
                    "delta_mrt": round(float(res["delta_mrt"][i]), 5),
                    "delta_pmv": round(float(res["delta_pmv"][i]), 5),
                    "rmse":      round(float(res["rmse_vs_sta"][i]), 5)
                    if not np.isnan(res["rmse_vs_sta"][i]) else None,
                })
        pd.DataFrame(rows).to_csv(SENS_DIR / f"surface_sweep_{p}.csv", index=False)

        # ---- c. T_ref sweep -------------------------------------------------
        logger.info("Running T_ref sensitivity sweep …")
        t_ref_results = run_t_ref_sweep(
            surface_temps_arr, combined_df,
            factors_centre, posture,
            station_pmv=station_pmv,
        )
        _plot_t_ref_sweep(t_ref_results, p, SENS_DIR / f"t_ref_sweep_{p}.png")

        # Save T_ref sweep data as CSV (keeps tabular artifacts in sync with figures)
        tref_rows = pd.DataFrame({
            "t_ref":     np.round(t_ref_results["t_ref_values"], 2),
            "mean_pmv":  np.round(t_ref_results["mean_pmv"], 5),
            "delta_pmv": np.round(t_ref_results["delta_pmv"], 5),
            "rmse":      np.round(t_ref_results["rmse_vs_sta"], 5),
        })
        tref_csv = SENS_DIR / f"t_ref_sweep_{p}.csv"
        tref_rows.to_csv(tref_csv, index=False)
        logger.info(
            "T_ref sweep table -> %s (optimal T_ref=%.1f degC)",
            tref_csv,
            t_ref_results["optimal_t_ref"]
            if t_ref_results["optimal_t_ref"] is not None else float("nan"),
        )

        # ---- d. 2-D optimisation -------------------------------------------
        if not args.no_optim:
            logger.info("Running 2-D emissivity optimisation (grid search) …")
            optim_results = run_optimised_emissivity(
                surface_temps_arr, combined_df,
                factors_centre, posture, station_pmv,
            )
            _plot_optim_heatmap(optim_results, p, SENS_DIR / f"optim_heatmap_{p}.png")

            # Save summary
            optim_summary = {k: v for k, v in optim_results.items()
                             if not isinstance(v, np.ndarray)}
            pd.DataFrame([optim_summary]).to_csv(
                SENS_DIR / f"optim_summary_{p}.csv", index=False
            )

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("Emissivity analysis complete in %.1f s (%.1f min)", elapsed, elapsed / 60)
    logger.info("All outputs in: %s", SENS_DIR)


if __name__ == "__main__":
    main()
