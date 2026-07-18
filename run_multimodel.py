"""CLI for multi-model thermal comfort comparison.

Usage:
    python run_multimodel.py --posture seated --t-rm 19.0 --load-npz
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import POSTURES, OUTPUTS
from src.data_loader import load_all
from src.multimodel.adaptive import (
    compute_adaptive_comfort_temp, adaptive_comfort_zone, evaluate_adaptive_on_grid,
)
from src.multimodel.local_discomfort import radiant_asymmetry, check_local_discomfort

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-25s %(message)s",
)
logger = logging.getLogger("run_multimodel")

SURFACES = ["front", "rear", "left", "right", "floor", "ceiling"]


def main():
    p = argparse.ArgumentParser(description="Multi-model comfort comparison")
    p.add_argument("--posture", default="seated", choices=list(POSTURES.keys()))
    p.add_argument("--t-rm", type=float, default=19.0,
                   help="Running-mean outdoor temperature [°C] (default: 19)")
    p.add_argument("--load-npz", action="store_true")
    args = p.parse_args()

    out_dir = Path(OUTPUTS) / "multimodel"
    out_dir.mkdir(parents=True, exist_ok=True)

    posture = POSTURES[args.posture]
    logger.info("Loading data …")
    ir_frames, combined_df = load_all()

    # Load cached base pipeline results
    npz_path = Path("data/processed/results.npz")
    if args.load_npz and npz_path.exists():
        raw = np.load(npz_path, allow_pickle=True)
        pipeline_results = {k: raw[k] for k in raw.files}
    else:
        logger.error("Base pipeline cache required. Run main.py --save-npz first.")
        return

    # Extract spatial grids
    pmv_grid = pipeline_results[f"{args.posture}_pmv"]  # (N, Ny, Nx)
    mrt_grid = pipeline_results[f"{args.posture}_mrt"]
    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)

    # For adaptive model, use mean Ta as spatially-uniform approximation
    # (the station measures a single Ta, but we apply it uniformly)
    mean_ta = np.nanmean(ta_arr)

    # Evaluate adaptive comfort on the mean frame (or time-average)
    avg_mrt = np.nanmean(mrt_grid, axis=0)  # (Ny, Nx)
    adaptive_results = evaluate_adaptive_on_grid(
        ta_grid=np.full_like(avg_mrt, mean_ta),
        mrt_grid=avg_mrt,
        t_rm=args.t_rm,
        category="II",
    )

    # Local discomfort on mean surface temps
    surface_temps_arr = pipeline_results["surface_temps"]  # (N, 6)
    avg_surf = np.nanmean(surface_temps_arr, axis=0)
    surf_dict = {s: float(avg_surf[i]) for i, s in enumerate(SURFACES)}
    asym = radiant_asymmetry(surf_dict)
    local_ok = check_local_discomfort(surf_dict)

    # Summary table
    logger.info("Adaptive comfort (T_rm=%.1f °C):", args.t_rm)
    t_comf = compute_adaptive_comfort_temp(args.t_rm)
    t_lo, t_hi = adaptive_comfort_zone(args.t_rm, "II")
    logger.info("  Comfort zone: %.1f – %.1f °C (operative temp)", t_lo, t_hi)
    logger.info("  Mean operative temp on grid: %.2f °C", np.nanmean(adaptive_results["t_op"]))
    logger.info("  %% in comfort zone: %.1f", 100 * np.nanmean(adaptive_results["in_zone"]))

    logger.info("Local discomfort (mean frame):")
    for pair, delta in asym.items():
        logger.info("  %s asymmetry: %.2f K", pair, delta)
    for limit, ok in local_ok.items():
        logger.info("  %s: %s", limit, "PASS" if ok else "FAIL")

    # Figures ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Panel 1: Mean PMV grid
    ax = axes[0]
    im = ax.imshow(np.nanmean(pmv_grid, axis=0), origin="lower", cmap="RdYlBu_r",
                   vmin=-2, vmax=2, aspect="auto")
    ax.set_title("Mean PMV (Fanger)")
    ax.set_xlabel("x grid index")
    ax.set_ylabel("y grid index")
    fig.colorbar(im, ax=ax, label="PMV")

    # Panel 2: Adaptive deviation
    ax = axes[1]
    im = ax.imshow(adaptive_results["deviation"], origin="lower", cmap="RdYlBu_r",
                   vmin=-4, vmax=4, aspect="auto")
    ax.set_title(f"Adaptive Deviation (T_rm={args.t_rm:.0f}°C)")
    ax.set_xlabel("x grid index")
    ax.set_ylabel("y grid index")
    fig.colorbar(im, ax=ax, label="T_op - T_comf [°C]")

    # Panel 3: Comfort zone mask
    ax = axes[2]
    im = ax.imshow(adaptive_results["in_zone"].astype(float), origin="lower",
                   cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_title("In Adaptive Comfort Zone?")
    ax.set_xlabel("x grid index")
    ax.set_ylabel("y grid index")
    fig.colorbar(im, ax=ax, label="1 = comfortable")

    fig.tight_layout()
    fig_path = out_dir / f"multimodel_comparison_{args.posture}.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure → %s", fig_path)

    # Save CSV summary
    summary = pd.DataFrame({
        "metric": [
            "T_rm [°C]", "Adaptive T_comf [°C]", "Adaptive zone lower [°C]",
            "Adaptive zone upper [°C]", "Mean T_op [°C]", "% in zone",
            "Front-rear asym [K]", "Left-right asym [K]", "Floor-ceiling asym [K]",
        ],
        "value": [
            args.t_rm, t_comf, t_lo, t_hi,
            round(float(np.nanmean(adaptive_results["t_op"])), 2),
            round(100 * float(np.nanmean(adaptive_results["in_zone"])), 1),
            round(asym.get("front_rear", np.nan), 2),
            round(asym.get("left_right", np.nan), 2),
            round(asym.get("floor_ceiling", np.nan), 2),
        ],
    })
    csv_path = out_dir / f"multimodel_summary_{args.posture}.csv"
    summary.to_csv(csv_path, index=False)
    logger.info("Summary CSV → %s", csv_path)
    print("\n" + summary.to_string(index=False) + "\n")

    logger.info("Done.")


if __name__ == "__main__":
    main()
