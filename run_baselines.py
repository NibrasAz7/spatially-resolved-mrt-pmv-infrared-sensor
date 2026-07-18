"""Command-line entry point for baseline-method comparison.

Usage:
    python run_baselines.py --posture seated --load-npz
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import POSTURES, OUTPUTS
from src.data_loader import load_all
from src.mrt_engine import run_pipeline
from src.raycasting import compute_label_matrix
from src.uncertainty.monte_carlo import extract_surface_temps_array
from src.baselines.methods import compute_baselines, build_leaderboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-25s %(message)s",
)
logger = logging.getLogger("run_baselines")


def main():
    p = argparse.ArgumentParser(description="Baseline-method leaderboard")
    p.add_argument("--posture", default="seated", choices=list(POSTURES.keys()))
    p.add_argument("--load-npz", action="store_true", help="Use cached base pipeline")
    p.add_argument("--save-npz", action="store_true", help="Save base pipeline results")
    args = p.parse_args()

    out_dir = Path(OUTPUTS) / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    posture = POSTURES[args.posture]
    logger.info("Loading data …")
    ir_frames, combined_df = load_all()
    station_pmv = combined_df["PMV_computed"].to_numpy(dtype=np.float64)

    # Base pipeline ----------------------------------------------------------
    npz_path = Path("data/processed/results.npz")
    if args.load_npz and npz_path.exists():
        logger.info("Loading cached base pipeline from %s", npz_path)
        raw = np.load(npz_path, allow_pickle=True)
        pipeline_results = {k: raw[k] for k in raw.files}
        # Cached npz may already contain surface_temps (N, 6)
        if "surface_temps" in pipeline_results:
            surface_temps_arr = pipeline_results["surface_temps"]
        else:
            surface_temps_arr = extract_surface_temps_array(pipeline_results)
    else:
        logger.info("Running base pipeline …")
        labels = compute_label_matrix()
        pipeline_results = run_pipeline(
            ir_frames, combined_df,
            postures={args.posture: posture},
        )
        surface_temps_arr = extract_surface_temps_array(pipeline_results)
        if args.save_npz:
            np.savez(npz_path, **pipeline_results)
            logger.info("Saved base pipeline cache → %s", npz_path)

    logger.info("Surface temps shape: %s", surface_temps_arr.shape)

    # Baselines --------------------------------------------------------------
    logger.info("Computing baseline methods …")
    baseline_pmvs = compute_baselines(surface_temps_arr, combined_df, posture)

    logger.info("Building leaderboard …")
    leaderboard = build_leaderboard(baseline_pmvs, station_pmv)
    csv_path = out_dir / f"leaderboard_{args.posture}.csv"
    leaderboard.to_csv(csv_path, index=False)
    logger.info("Leaderboard → %s", csv_path)
    print("\n" + leaderboard.to_string(index=False) + "\n")

    # Figures ----------------------------------------------------------------
    logger.info("Generating comparison figure …")
    ts = pd.to_datetime(combined_df["timestamp"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Panel 1: all PMV time series
    colors = {
        "Camera (full)":        "#1B9E77",
        "Globe approx":          "#D95F02",
        "Plane radiant (F&R)":   "#7570B3",
        "Equal VF (1/6 each)": "#E7298A",
        "Single wall (front)":   "#66A61E",
    }
    ax = axes[0]
    for label, pmv in baseline_pmvs.items():
        ax.plot(ts, pmv, color=colors.get(label, "grey"), lw=1.2,
                label=label, alpha=0.9)
    ax.plot(ts, station_pmv, color="black", lw=1.5, ls="--",
            label="Station reference")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("PMV")
    ax.set_title(f"Baseline Method Comparison — {args.posture.title()} Posture")
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    # Panel 2: leaderboard bar chart (RMSE + MAE)
    ax = axes[1]
    x = np.arange(len(leaderboard))
    width = 0.35
    ax.bar(x - width/2, leaderboard["RMSE"], width, label="RMSE", color="#E41A1C")
    ax.bar(x + width/2, leaderboard["MAE"],  width, label="MAE",  color="#377EB8")
    ax.set_xticks(x)
    ax.set_xticklabels(leaderboard["Method"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("PMV error")
    ax.set_title("Leaderboard: RMSE vs. MAE (lower is better)")
    ax.legend()

    fig.tight_layout()
    fig_path = out_dir / f"baseline_comparison_{args.posture}.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Comparison figure → %s", fig_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
