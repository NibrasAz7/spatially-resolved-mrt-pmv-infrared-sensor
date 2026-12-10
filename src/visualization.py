"""
visualization.py
================
Generates all paper figures and tables.

Figure mapping:
  Fig. 3/4  – Spatial PMV maps daytime / night-time  → plot_pmv_map()
  Fig. 5/6  – Depth profiles (mean ± IQR)            → plot_depth_profile()
  Fig. 7    – Time-series PMV comparison              → plot_timeseries()
  Fig. 8/9  – Bland–Altman plots                     → plot_bland_altman()
  Fig. 10   – Error histograms                        → plot_error_histogram()
  Extra     – Scatter with regression line            → plot_scatter()
  Extra     – Standing calibration diagnostics        → plot_calibration()

All figures are saved to outputs/figures/ at 150 dpi.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for headless execution
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from pathlib import Path
import logging

from .config import RoomGeometry, GridConfig, room, grid, FIGURES_DIR

logger = logging.getLogger(__name__)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PMV_CMAP   = "RdYlBu_r"
PMV_VMIN   = -3.0
PMV_VMAX   =  3.0
DPI        = 150


def _save(fig: plt.Figure, name: str) -> Path:
    """Save figure and close it."""
    p = FIGURES_DIR / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", p)
    return p


# ---------------------------------------------------------------------------
# Fig. 3/4 – Spatial PMV maps
# ---------------------------------------------------------------------------

def plot_pmv_map(
    pmv_field: np.ndarray,
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    timestamp,
    posture: str,
    period: str,
    rm: RoomGeometry = room,
) -> Path:
    """Spatial PMV heatmap (paper Fig. 3 / 4).

    Args:
        pmv_field: (nx, ny) PMV values.
        x_pts, y_pts: Grid coordinate arrays [m].
        timestamp: Pandas Timestamp for the frame.
        posture:  "seated" or "standing".
        period:   "day" or "night" (used in filename).
        rm:       Room geometry.

    Returns:
        Path of saved PNG.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    # Transpose for (y, x) image convention
    XX, YY = np.meshgrid(x_pts, y_pts, indexing="ij")
    cf = ax.contourf(
        XX, YY, pmv_field,
        levels=np.linspace(PMV_VMIN, PMV_VMAX, 31),
        cmap=PMV_CMAP, extend="both",
    )
    cbar = fig.colorbar(cf, ax=ax, label="PMV", shrink=0.9)
    cbar.set_ticks(np.arange(-3, 3.5, 0.5))

    # Room boundary
    ax.plot([0, rm.L, rm.L, 0, 0],
            [0, 0, rm.W, rm.W, 0],
            "k-", lw=1.5, label="Room boundary")
    ax.axvline(0, color="b", lw=2, label="Glazed wall")

    # Sensor position (white triangle)
    from .config import sensor as _sensor
    ax.plot(_sensor.x, _sensor.y, marker="^", color="white",
            markersize=10, markeredgecolor="k", label="IR sensor", zorder=5)

    ts_str = pd.Timestamp(timestamp).strftime("%d %b %Y %H:%M") if timestamp is not None else ""
    ax.set_title(f"PMV field – {posture.capitalize()} – {ts_str}")
    ax.set_xlabel("Depth x [m]  (glazed wall at x = 0)")
    ax.set_ylabel("Width y [m]")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="lower right")

    return _save(fig, f"PMV_map_{posture}_{period}.png")


# ---------------------------------------------------------------------------
# Fig. 5/6 – Depth profiles
# ---------------------------------------------------------------------------

def plot_depth_profile(
    pmv_field: np.ndarray,
    x_pts: np.ndarray,
    timestamp,
    posture: str,
    period: str,
) -> Path:
    """PMV vs. depth profile with 25th–75th percentile band (Fig. 5/6).

    Args:
        pmv_field: (nx, ny) PMV values.
        x_pts:     Depth coordinates [m].
        timestamp: Pandas Timestamp.
        posture:   "seated" or "standing".
        period:    "day" or "night".

    Returns:
        Path of saved PNG.
    """
    mean_pmv = np.nanmean(pmv_field, axis=1)       # (nx,)
    q25      = np.nanpercentile(pmv_field, 25, axis=1)
    q75      = np.nanpercentile(pmv_field, 75, axis=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_pts, mean_pmv, "b-", lw=2, label="Mean PMV")
    ax.fill_between(x_pts, q25, q75, alpha=0.3, color="b", label="25th–75th pct.")

    ts_str = pd.Timestamp(timestamp).strftime("%d %b %Y %H:%M") if timestamp is not None else ""
    ax.set_title(f"PMV depth profile – {posture.capitalize()} – {ts_str}")
    ax.set_xlabel("Depth x [m]  (glazed wall at x = 0)")
    ax.set_ylabel("PMV")
    ax.set_ylim(-3, 3)
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.legend()
    ax.grid(True, ls=":", alpha=0.4)

    return _save(fig, f"depth_{posture}_{period}.png")


# ---------------------------------------------------------------------------
# Fig. 7 – Time-series comparison
# ---------------------------------------------------------------------------

def plot_timeseries(
    camera_centre: np.ndarray,
    station_pmv: np.ndarray,
    timestamps: pd.DatetimeIndex,
    posture: str,
) -> Path:
    """Time-series PMV comparison (Fig. 7).

    Args:
        camera_centre: Camera PMV at room centre, shape (N,).
        station_pmv:   Station PMV, shape (N,).
        timestamps:    DatetimeIndex.
        posture:       "seated" or "standing".

    Returns:
        Path of saved PNG.
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(timestamps, station_pmv,   "k-",  lw=1.5, label="Station (reference)")
    ax.plot(timestamps, camera_centre, "r--", lw=1.5, label="Camera (room centre)")
    ax.set_title(f"PMV time-series – {posture.capitalize()}")
    ax.set_xlabel("Date / Time")
    ax.set_ylabel("PMV")
    ax.set_ylim(-3, 3)
    ax.axhline(0, color="grey", ls="--", lw=0.8)
    ax.legend()
    ax.grid(True, ls=":", alpha=0.4)
    fig.autofmt_xdate()
    return _save(fig, f"timeseries_{posture}.png")


# ---------------------------------------------------------------------------
# Scatter with regression
# ---------------------------------------------------------------------------

def plot_scatter(
    camera_centre: np.ndarray,
    station_pmv: np.ndarray,
    posture: str,
    label: str = "",
) -> Path:
    """Scatter plot and regression line.

    Args:
        camera_centre: Camera PMV at room centre, (N,).
        station_pmv:   Station PMV, (N,).
        posture:       "seated" or "standing".
        label:         Optional suffix for title (e.g. "calibrated").

    Returns:
        Path of saved PNG.
    """
    from scipy.stats import linregress
    from .validation import lins_ccc, compute_error_metrics

    em = compute_error_metrics(camera_centre, station_pmv)
    ccc = lins_ccc(camera_centre, station_pmv)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(station_pmv, camera_centre, s=8, alpha=0.5, label="Observations")

    lims = (-2.5, 2.5)
    ax.plot(lims, lims, "k--", lw=1, label="1:1 line")

    x_line = np.array(lims)
    y_line = em.slope * x_line + em.intercept
    ax.plot(x_line, y_line, "r-", lw=1.5,
            label=f"Fit (slope={em.slope:.2f}, int={em.intercept:+.2f})")

    title_label = f"{posture.capitalize()}"
    if label:
        title_label += f" ({label})"
    ax.set_title(f"{title_label}\nR²={em.r2:.3f}  CCC={ccc:.3f}  MAE={em.mae:.3f}")
    ax.set_xlabel("Station PMV")
    ax.set_ylabel("Camera PMV")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

    suffix = label.replace(" ", "_") if label else ""
    return _save(fig, f"scatter_{posture}{'_' + suffix if suffix else ''}.png")


# ---------------------------------------------------------------------------
# Fig. 8/9 – Bland–Altman
# ---------------------------------------------------------------------------

def plot_bland_altman(
    camera_centre: np.ndarray,
    station_pmv: np.ndarray,
    posture: str,
) -> Path:
    """Bland–Altman agreement plot (Fig. 8/9).

    Args:
        camera_centre: Camera PMV at room centre, (N,).
        station_pmv:   Station PMV, (N,).
        posture:       "seated" or "standing".

    Returns:
        Path of saved PNG.
    """
    from .validation import bland_altman as ba_stats

    mean_xy  = (camera_centre + station_pmv) / 2.0
    diff_xy  = camera_centre - station_pmv
    mean_d, lo, hi = ba_stats(camera_centre, station_pmv)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(mean_xy, diff_xy, s=6, alpha=0.5)
    ax.axhline(mean_d, color="red",   lw=1.5, ls="-",  label=f"Mean diff = {mean_d:+.3f}")
    ax.axhline(hi,     color="grey",  lw=1.2, ls="--", label=f"95% LoA = [{lo:.2f}, {hi:.2f}]")
    ax.axhline(lo,     color="grey",  lw=1.2, ls="--")
    ax.axhline(0,      color="black", lw=0.8, ls=":")

    ax.set_title(f"Bland–Altman – {posture.capitalize()}")
    ax.set_xlabel("Mean of camera and station PMV")
    ax.set_ylabel("Camera − Station PMV")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)
    return _save(fig, f"bland_altman_{posture}.png")


# ---------------------------------------------------------------------------
# Fig. 10 – Error histograms
# ---------------------------------------------------------------------------

def plot_error_histogram(
    camera_centre: np.ndarray,
    station_pmv: np.ndarray,
    posture: str,
) -> Path:
    """Histogram of prediction errors (Fig. 10).

    Args:
        camera_centre: Camera PMV at room centre, (N,).
        station_pmv:   Station PMV, (N,).
        posture:       "seated" or "standing".

    Returns:
        Path of saved PNG.
    """
    errors = camera_centre - station_pmv
    errors = errors[~np.isnan(errors)]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(errors, bins=30, density=True, color="steelblue", edgecolor="white",
            alpha=0.8, label="Errors")

    from scipy.stats import norm
    mu, sigma = norm.fit(errors)
    x = np.linspace(errors.min(), errors.max(), 200)
    ax.plot(x, norm.pdf(x, mu, sigma), "r-", lw=2,
            label=f"N(μ={mu:+.3f}, σ={sigma:.3f})")

    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_title(f"PMV error distribution – {posture.capitalize()}")
    ax.set_xlabel("Camera − Station PMV")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)
    return _save(fig, f"error_histogram_{posture}.png")


# ---------------------------------------------------------------------------
# Calibration diagnostics (standing model)
# ---------------------------------------------------------------------------

def plot_calibration(
    camera_raw: np.ndarray,
    camera_cal: np.ndarray,
    station_pmv: np.ndarray,
    timestamps: pd.DatetimeIndex,
    cal_idx: np.ndarray,
    val_idx: np.ndarray,
) -> Path:
    """Standing model calibration vs. validation time-series.

    Args:
        camera_raw: Raw camera PMV at room centre (N,).
        camera_cal: Calibrated camera PMV at room centre (N,).
        station_pmv: Station PMV (N,).
        timestamps: DatetimeIndex.
        cal_idx, val_idx: Split indices.

    Returns:
        Path of saved PNG.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for ax, (label, cam) in zip(axes, [("Raw", camera_raw), ("Calibrated", camera_cal)]):
        ax.plot(timestamps, station_pmv, "k-", lw=1.5, label="Station")
        ax.plot(timestamps, cam,         "r--", lw=1.5, label=f"Camera ({label})")
        if len(val_idx) > 0:
            ax.axvspan(timestamps[val_idx[0]], timestamps[val_idx[-1]],
                       alpha=0.12, color="green", label="Validation set")
        ax.set_ylabel("PMV")
        ax.set_title(f"Standing model – {label}")
        ax.legend(fontsize=8)
        ax.set_ylim(-3, 3)
        ax.grid(True, ls=":", alpha=0.4)

    axes[-1].set_xlabel("Date / Time")
    fig.autofmt_xdate()
    return _save(fig, "cal_timeseries_standing.png")


# ---------------------------------------------------------------------------
# Room mask visualisation
# ---------------------------------------------------------------------------

def plot_room_masks(labels: np.ndarray) -> Path:
    """Visualise the raycasting surface segmentation (paper Fig. 1b).

    Args:
        labels: (24, 32) integer label matrix.

    Returns:
        Path of saved PNG.
    """
    from .config import SURFACE_LABELS

    n_surf = 8
    cmap   = matplotlib.colormaps["tab10"].resampled(n_surf)
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(labels, cmap=cmap, vmin=-0.5, vmax=n_surf - 0.5,
                   origin="upper", aspect="auto")
    legend_elements = [
        Patch(facecolor=cmap(lbl), label=f"{lbl}: {name}")
        for lbl, name in SURFACE_LABELS.items()
    ]
    ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1),
              loc="upper left", fontsize=8)
    ax.set_title("Raycasting surface segmentation (32×24 IR frame)")
    ax.set_xlabel("Column (pixel)")
    ax.set_ylabel("Row (pixel)")
    fig.tight_layout()
    return _save(fig, "room_masks_visualization.png")


# ---------------------------------------------------------------------------
# Generate all paper figures at once
# ---------------------------------------------------------------------------

def generate_all_figures(
    results: dict,
    combined_df,
    station_pmv: np.ndarray,
    cal_idx: np.ndarray,
    val_idx: np.ndarray,
    labels: np.ndarray,
    grd: GridConfig = grid,
    rm: RoomGeometry = room,
) -> None:
    """Generate and save every paper figure.

    Args:
        results:     Output dict from mrt_engine.run_pipeline().
        combined_df: Aligned combined DataFrame.
        station_pmv: Station PMV array (N,).
        cal_idx, val_idx: Calibration/validation split indices.
        labels:      Raycasting label matrix (24, 32).
        grd:         GridConfig.
        rm:          RoomGeometry.
    """
    x_pts = results["x_pts"]
    y_pts = results["y_pts"]

    ts_raw = combined_df["timestamp"].values
    timestamps = pd.to_datetime(ts_raw)

    xi = grd.centre_xi
    yi = grd.centre_yi

    # Room masks
    plot_room_masks(labels)

    for posture in ["seated", "standing"]:
        pmv_frames = results[f"{posture}_pmv"]
        camera_centre = pmv_frames[:, xi, yi].astype(np.float64)

        # Pick representative daytime/nighttime frame indices
        # Daytime: 25-Sep-2024 11:00 → frame index ≈ 2*24 + 22 = 70
        # Nighttime: 25-Sep-2024 23:00 → frame index ≈ 2*24 + (23-13)*4 = 88
        day_idx   = min(70, len(pmv_frames) - 1)
        night_idx = min(88, len(pmv_frames) - 1)
        day_ts    = timestamps[day_idx]   if len(timestamps) > day_idx   else None
        night_ts  = timestamps[night_idx] if len(timestamps) > night_idx else None

        plot_pmv_map(pmv_frames[day_idx],   x_pts, y_pts, day_ts,   posture, "day",   rm)
        plot_pmv_map(pmv_frames[night_idx], x_pts, y_pts, night_ts, posture, "night", rm)
        plot_depth_profile(pmv_frames[day_idx],   x_pts, day_ts,   posture, "day")
        plot_depth_profile(pmv_frames[night_idx], x_pts, night_ts, posture, "night")
        plot_timeseries(camera_centre, station_pmv, timestamps, posture)
        plot_scatter(camera_centre, station_pmv, posture)
        plot_bland_altman(camera_centre, station_pmv, posture)
        plot_error_histogram(camera_centre, station_pmv, posture)

    # Standing calibration diagnostics
    standing_raw = results["standing_pmv"][:, xi, yi].astype(np.float64)
    standing_cal = results.get("standing_pmv_cal", results["standing_pmv"])[:, xi, yi].astype(np.float64)
    plot_calibration(standing_raw, standing_cal, station_pmv, timestamps, cal_idx, val_idx)
    logger.info("All figures saved to %s", FIGURES_DIR)
