"""
pareto.py
=========
Pareto uncertainty analysis — ranks uncertainty sources by their
contribution to the total PMV uncertainty at the room centre.

Inputs come from run_oat_sensitivity() in monte_carlo.py.

The Pareto chart follows GUM convention: each bar shows the
variance contribution as a percentage of the total combined variance,
sorted descending.  A cumulative line (Pareto curve) is overlaid.

Maps to: Section 3.5 of the journal manuscript.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from .unc_config import UNCERTAINTY_SOURCES

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Compute Pareto table from OAT results
# ---------------------------------------------------------------------------

def compute_pareto(
    oat_results: Dict,
    aggregate: str = "rms",
) -> pd.DataFrame:
    """Build a ranked Pareto table from OAT sensitivity results.

    Parameters
    ----------
    oat_results : Dict returned by run_oat_sensitivity().
    aggregate   : How to collapse the N-frame contributions to a scalar.
                  "rms"    → root-mean-square of |ΔPMV| over all frames (default).
                  "mean"   → mean of |ΔPMV|.
                  "max"    → maximum |ΔPMV|.
                  "median" → median of |ΔPMV|.

    Returns
    -------
    df : DataFrame with columns:
        source       – source name.
        label        – short human label.
        u_std        – standard uncertainty u(xi).
        contribution – aggregated |ΔPMV| = ci × u(xi).
        variance_frac– fraction of total combined variance  ci²u²/Σ(cj²uj²).
        cumulative   – cumulative variance fraction.
    Sorted by contribution descending.
    """
    agg_fn = {
        "rms":    lambda x: float(np.sqrt(np.nanmean(x ** 2))),
        "mean":   lambda x: float(np.nanmean(np.abs(x))),
        "max":    lambda x: float(np.nanmax(np.abs(x))),
        "median": lambda x: float(np.nanmedian(np.abs(x))),
    }.get(aggregate)

    if agg_fn is None:
        raise ValueError(f"Unknown aggregate method: {aggregate!r}")

    rows = []
    src_names = [k for k in UNCERTAINTY_SOURCES if k in oat_results]

    for src_name in src_names:
        entry = oat_results[src_name]
        contrib_arr = entry["contribution"]   # (N,)
        contrib_scalar = agg_fn(contrib_arr)
        rows.append({
            "source":       src_name,
            "label":        UNCERTAINTY_SOURCES[src_name].label,
            "u_std":        entry["u_std"],
            "contribution": contrib_scalar,
            "variance":     contrib_scalar ** 2,
        })

    df = pd.DataFrame(rows)
    total_var = df["variance"].sum()
    if total_var > 0:
        df["variance_frac"] = df["variance"] / total_var
    else:
        df["variance_frac"] = 0.0

    df = df.sort_values("contribution", ascending=False).reset_index(drop=True)
    df["cumulative"] = df["variance_frac"].cumsum()

    logger.info(
        "Pareto table (%s aggregate):\n%s",
        aggregate,
        df[["label", "contribution", "variance_frac"]].to_string(index=False),
    )
    return df


# ---------------------------------------------------------------------------
# Compute per-frame uncertainty budget summary
# ---------------------------------------------------------------------------

def compute_uncertainty_budget(
    oat_results: Dict,
) -> pd.DataFrame:
    """Frame-by-frame uncertainty budget: mean contribution per source.

    Returns a summary table suitable for inclusion in the manuscript.

    Parameters
    ----------
    oat_results : Dict returned by run_oat_sensitivity().

    Returns
    -------
    df : DataFrame indexed by source with columns:
        label, u_std, mean_contribution, rms_contribution,
        max_contribution, variance_fraction
    """
    src_names = [k for k in UNCERTAINTY_SOURCES if k in oat_results]
    rows = []

    sum_var = 0.0
    for src_name in src_names:
        entry  = oat_results[src_name]
        c      = entry["contribution"]
        rms_c  = float(np.sqrt(np.nanmean(c ** 2)))
        sum_var += rms_c ** 2

    for src_name in src_names:
        entry  = oat_results[src_name]
        c      = entry["contribution"]
        rms_c  = float(np.sqrt(np.nanmean(c ** 2)))
        rows.append({
            "source":           src_name,
            "label":            UNCERTAINTY_SOURCES[src_name].label,
            "unit":             UNCERTAINTY_SOURCES[src_name].unit,
            "u_std":            entry["u_std"],
            "mean_contribution": float(np.nanmean(c)),
            "rms_contribution": rms_c,
            "max_contribution": float(np.nanmax(c)),
            "variance_fraction": rms_c ** 2 / sum_var if sum_var > 0 else 0.0,
        })

    df = pd.DataFrame(rows).sort_values("rms_contribution", ascending=False)
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Pareto bar chart
# ---------------------------------------------------------------------------

def plot_pareto(
    pareto_df: pd.DataFrame,
    fig: Optional[plt.Figure] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "PMV Uncertainty Pareto Chart",
    figsize: Tuple[float, float] = (9, 5),
    color_bar: str = "#2C7BB6",
    color_cum: str = "#D7191C",
    threshold_80: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """Generate a Pareto bar chart of PMV uncertainty contributions.

    Left axis: individual variance fraction [%].
    Right axis (twin): cumulative variance fraction [%].
    A dashed horizontal line marks the 80 % cumulative threshold.

    Parameters
    ----------
    pareto_df    : DataFrame from compute_pareto().
    fig, ax      : Optional existing Figure/Axes.
    title        : Chart title.
    figsize      : Figure size (width, height) in inches.
    color_bar    : Bar fill colour.
    color_cum    : Cumulative line colour.
    threshold_80 : If True, draw the 80 % horizontal reference line.

    Returns
    -------
    (fig, ax) : Matplotlib Figure and primary Axes.
    """
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    n = len(pareto_df)
    x = np.arange(n)
    labels = pareto_df["label"].tolist()
    pct    = (pareto_df["variance_frac"] * 100.0).tolist()
    cum    = (pareto_df["cumulative"]    * 100.0).tolist()

    # Bars
    bars = ax.bar(x, pct, color=color_bar, edgecolor="white", linewidth=0.6,
                  zorder=3, label="Individual contribution")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Variance contribution [%]", fontsize=10)
    ax.set_ylim(0, max(pct) * 1.25)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.set_title(title, fontsize=11, pad=8)

    # Cumulative line on right axis
    ax2 = ax.twinx()
    cum_x = np.concatenate([[x[0] - 0.5], x + 0.5])
    cum_y = np.concatenate([[0.0], cum])
    ax2.step(cum_x, cum_y, where="post", color=color_cum, linewidth=2,
             linestyle="-", marker="o", markersize=5, label="Cumulative")
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Cumulative variance fraction [%]", fontsize=10)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))

    if threshold_80:
        ax2.axhline(80, color="grey", linestyle="--", linewidth=1, alpha=0.7,
                    label="80 % threshold")

    # Legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=color_bar, ec="white"),
        plt.Line2D([0], [0], color=color_cum, marker="o", markersize=5),
    ]
    labels_leg = ["Individual contribution [%]", "Cumulative [%]"]
    if threshold_80:
        handles.append(plt.Line2D([0], [0], color="grey", linestyle="--"))
        labels_leg.append("80 % threshold")
    ax2.legend(handles, labels_leg, loc="lower right", fontsize=8,
               framealpha=0.9)

    # Annotate bars with percentage value
    for rect, val in zip(bars, pct):
        height = rect.get_height()
        ax.annotate(
            f"{val:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=8, color="#333333",
        )

    fig.tight_layout()
    return fig, ax


# ---------------------------------------------------------------------------
# Spatial uncertainty map visualisation
# ---------------------------------------------------------------------------

def plot_spatial_uncertainty(
    u_expanded: np.ndarray,
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    fig: Optional[plt.Figure] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Expanded PMV Uncertainty U (k=2)",
    figsize: Tuple[float, float] = (10, 5),
    cmap: str = "YlOrRd",
    vmax: Optional[float] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot the spatial map of expanded PMV uncertainty.

    Parameters
    ----------
    u_expanded : (nx, ny) expanded uncertainty field.
    x_pts, y_pts : Grid coordinate arrays [m].
    title, figsize, cmap, vmax : Display settings.

    Returns
    -------
    (fig, ax) : Matplotlib Figure and Axes.
    """
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if vmax is None:
        vmax = float(np.nanpercentile(u_expanded, 95))

    im = ax.pcolormesh(
        y_pts, x_pts, u_expanded,
        cmap=cmap, vmin=0.0, vmax=vmax, shading="auto",
    )
    cbar = fig.colorbar(im, ax=ax, label="U(PMV) [k=2]", pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlabel("y [m]", fontsize=10)
    ax.set_ylabel("x [m]", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig, ax


# ---------------------------------------------------------------------------
# Per-source spatial contribution maps (small-multiple figure)
# ---------------------------------------------------------------------------

def plot_spatial_contributions(
    spatial_results: Dict,
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    figsize: Tuple[float, float] = (14, 10),
    cmap: str = "Blues",
) -> plt.Figure:
    """Small-multiple figure showing each source's spatial contribution.

    Parameters
    ----------
    spatial_results : Dict returned by run_oat_sensitivity_spatial().
    x_pts, y_pts    : Grid coordinate arrays [m].

    Returns
    -------
    fig : Matplotlib Figure with one panel per source.
    """
    src_names = [k for k in UNCERTAINTY_SOURCES if k in spatial_results]
    n_src = len(src_names)
    ncols = 4
    nrows = int(np.ceil(n_src / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                              constrained_layout=True)
    axes = axes.flatten()

    for i, src_name in enumerate(src_names):
        ax   = axes[i]
        data = spatial_results[src_name]
        vmax = float(np.nanpercentile(data, 95))
        im   = ax.pcolormesh(y_pts, x_pts, data, cmap=cmap,
                              vmin=0.0, vmax=max(vmax, 1e-4), shading="auto")
        fig.colorbar(im, ax=ax, label="U [PMV]", pad=0.02, shrink=0.8)
        ax.set_title(UNCERTAINTY_SOURCES[src_name].label, fontsize=9)
        ax.set_xlabel("y [m]", fontsize=7)
        ax.set_ylabel("x [m]", fontsize=7)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)

    for j in range(len(src_names), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Spatial PMV Uncertainty Contributions per Source", fontsize=12, y=1.01)
    return fig
