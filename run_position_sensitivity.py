"""CLI for sensor position sensitivity analysis.

Usage:
    python run_position_sensitivity.py --posture seated --subsample 50
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import POSTURES, OUTPUTS
from src.data_loader import load_all
from src.sensitivity.position_sweep import run_position_sweep, compute_position_differences

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-25s %(message)s",
)
logger = logging.getLogger("run_position_sensitivity")


def main():
    p = argparse.ArgumentParser(description="Sensor position sensitivity")
    p.add_argument("--posture", default="seated", choices=list(POSTURES.keys()))
    p.add_argument("--subsample", type=int, default=None,
                   help="Analyse first N frames only (for quick tests)")
    args = p.parse_args()

    out_dir = Path(OUTPUTS) / "position_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    posture = POSTURES[args.posture]
    logger.info("Loading data …")
    ir_frames, combined_df = load_all()

    logger.info("Running position sweep (subsample=%s) …", args.subsample)
    sweep = run_position_sweep(
        ir_frames, combined_df, posture, subsample=args.subsample,
    )

    logger.info("Computing differences vs. nominal …")
    diff_df = compute_position_differences(sweep, reference_label="nominal")
    csv_path = out_dir / f"position_differences_{args.posture}.csv"
    diff_df.to_csv(csv_path, index=False)
    logger.info("Differences → %s", csv_path)
    print("\n" + diff_df.to_string(index=False) + "\n")

    # Figure: PMV time series for all positions
    ts = pd.to_datetime(combined_df["timestamp"])
    if args.subsample:
        ts = ts.iloc[:args.subsample]

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(sweep)))
    for (label, data), c in zip(sweep.items(), colors):
        lw = 2.0 if label == "nominal" else 1.0
        ax.plot(ts, data["pmv"], color=c, lw=lw, label=label, alpha=0.9)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("PMV")
    ax.set_xlabel("Time")
    ax.set_title(f"PMV at Room Centre — Sensor Position Sensitivity ({args.posture})")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig_path = out_dir / f"position_sensitivity_{args.posture}.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure → %s", fig_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
