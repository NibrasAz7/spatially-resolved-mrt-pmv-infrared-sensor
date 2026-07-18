"""
validation.py
=============
Statistical validation toolkit comparing camera-derived PMV against the
independent HD32.1 microclimate station measurements.

Implements all metrics reported in Table 1 of the paper:
  - MAE, MBE, RMSE, R², Pearson r, slope, intercept
  - Lin's Concordance Correlation Coefficient (CCC)
  - Bland–Altman analysis (mean difference + 95 % LoA)
  - Paired t-test and Wilcoxon signed-rank test on 1-h subsampled data

Maps to: Section 2.8 of the paper.
"""

import numpy as np
import pandas as pd
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------

@dataclass
class ErrorMetrics:
    """Container for all Table-1 validation metrics."""
    n: int           = 0
    mae: float       = np.nan
    mbe: float       = np.nan
    rmse: float      = np.nan
    r2: float        = np.nan
    pearson_r: float = np.nan
    slope: float     = np.nan
    intercept: float = np.nan
    ccc: float       = np.nan
    ba_mean: float   = np.nan   # Bland–Altman mean difference
    ba_loa_lo: float = np.nan   # lower limit of agreement
    ba_loa_hi: float = np.nan   # upper limit of agreement
    t_stat: float    = np.nan
    p_t: float       = np.nan
    p_wilcoxon: float= np.nan
    n_sub: int       = 0        # subsampled size for hypothesis tests


def compute_error_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
) -> ErrorMetrics:
    """Compute MAE, MBE, RMSE, R², Pearson r, slope, intercept.

    Args:
        pred: Camera-derived PMV, shape (N,).
        ref:  Station PMV, shape (N,).

    Returns:
        ErrorMetrics with core scalar metrics filled.
    """
    mask = ~(np.isnan(pred) | np.isnan(ref))
    p = pred[mask].astype(np.float64)
    r = ref[mask].astype(np.float64)
    n = len(p)

    if n < 2:
        return ErrorMetrics(n=n)

    diff  = p - r
    mae   = float(np.mean(np.abs(diff)))
    mbe   = float(np.mean(diff))
    rmse  = float(np.sqrt(np.mean(diff ** 2)))

    # R² and regression
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((r - r.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    slope, intercept, pearson_r, _, _ = sp_stats.linregress(r, p)

    return ErrorMetrics(
        n=n, mae=mae, mbe=mbe, rmse=rmse,
        r2=r2, pearson_r=float(pearson_r),
        slope=float(slope), intercept=float(intercept),
    )


# ---------------------------------------------------------------------------
# Lin's Concordance Correlation Coefficient
# ---------------------------------------------------------------------------

def lins_ccc(pred: np.ndarray, ref: np.ndarray) -> float:
    """Lin's concordance correlation coefficient (Lin 1989).

    ρ_c = 2 r s_x s_y / (s_x² + s_y² + (x̄ - ȳ)²)

    Args:
        pred: Camera PMV, shape (N,).
        ref:  Station PMV, shape (N,).

    Returns:
        CCC ∈ [−1, 1].
    """
    mask = ~(np.isnan(pred) | np.isnan(ref))
    p = pred[mask].astype(np.float64)
    r = ref[mask].astype(np.float64)

    if len(p) < 2:
        return np.nan

    mean_p, mean_r = p.mean(), r.mean()
    std_p,  std_r  = p.std(ddof=1), r.std(ddof=1)
    pearson_r = float(np.corrcoef(p, r)[0, 1])

    numerator   = 2.0 * pearson_r * std_p * std_r
    denominator = std_p ** 2 + std_r ** 2 + (mean_p - mean_r) ** 2

    return float(numerator / denominator) if denominator > 0 else np.nan


# ---------------------------------------------------------------------------
# Bland–Altman
# ---------------------------------------------------------------------------

def bland_altman(
    pred: np.ndarray,
    ref: np.ndarray,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Bland–Altman analysis.

    Args:
        pred:       Camera PMV, shape (N,).
        ref:        Station PMV, shape (N,).
        confidence: Confidence level for LoA (default 0.95).

    Returns:
        (mean_diff, loa_lo, loa_hi) all in PMV units.
    """
    mask = ~(np.isnan(pred) | np.isnan(ref))
    d = (pred[mask] - ref[mask]).astype(np.float64)

    mean_d = float(d.mean())
    std_d  = float(d.std(ddof=1))
    z      = sp_stats.norm.ppf((1 + confidence) / 2)

    loa_lo = mean_d - z * std_d
    loa_hi = mean_d + z * std_d
    return mean_d, loa_lo, loa_hi


# ---------------------------------------------------------------------------
# Hypothesis tests on 1-h subsampled data (Section 2.8)
# ---------------------------------------------------------------------------

def subsample_hourly(series: np.ndarray, step: int = 4) -> np.ndarray:
    """Subsample to reduce autocorrelation.

    Every `step` observation corresponds to ~1 h at 15-min sampling.

    Args:
        series: Array of shape (N,).
        step:   Subsampling stride (4 → every 4th = 1 h).

    Returns:
        Subsampled array.
    """
    return series[::step]


def hypothesis_tests(
    pred: np.ndarray,
    ref: np.ndarray,
    step: int = 4,
) -> Tuple[float, float, float, int]:
    """Paired t-test and Wilcoxon on 1-h subsampled differences.

    Args:
        pred: Camera PMV (N,).
        ref:  Station PMV (N,).
        step: Subsampling stride (paper uses step=4 → n_sub ≈ 164).

    Returns:
        (t_stat, p_t, p_wilcoxon, n_sub).
    """
    mask = ~(np.isnan(pred) | np.isnan(ref))
    p = subsample_hourly(pred[mask], step)
    r = subsample_hourly(ref[mask],  step)

    n_sub = len(p)
    t_stat, p_t       = sp_stats.ttest_rel(p, r)
    _, p_wilcoxon     = sp_stats.wilcoxon(p, r, zero_method="wilcox",
                                           alternative="two-sided")
    return float(t_stat), float(p_t), float(p_wilcoxon), n_sub


# ---------------------------------------------------------------------------
# Full validation for one posture
# ---------------------------------------------------------------------------

def validate_posture(
    pmv_frames: np.ndarray,
    station_pmv: np.ndarray,
    posture_name: str,
    grd=None,
) -> ErrorMetrics:
    """Run the full validation suite for one posture model.

    Extracts the camera PMV at the room centre, then computes all metrics.

    Args:
        pmv_frames:   (N, nx, ny) PMV fields.
        station_pmv:  (N,) station PMV.
        posture_name: Label for logging.
        grd:          GridConfig (to locate room centre).

    Returns:
        ErrorMetrics with all fields populated.
    """
    from .config import grid as default_grid
    if grd is None:
        grd = default_grid

    xi = grd.centre_xi
    yi = grd.centre_yi

    camera_centre = pmv_frames[:, xi, yi].astype(np.float64)
    ref = station_pmv.astype(np.float64)

    em = compute_error_metrics(camera_centre, ref)
    em.ccc = lins_ccc(camera_centre, ref)
    em.ba_mean, em.ba_loa_lo, em.ba_loa_hi = bland_altman(camera_centre, ref)
    em.t_stat, em.p_t, em.p_wilcoxon, em.n_sub = hypothesis_tests(camera_centre, ref)

    logger.info(
        "[%s] MAE=%.3f  MBE=%.3f  RMSE=%.3f  R²=%.3f  r=%.3f  CCC=%.3f",
        posture_name, em.mae, em.mbe, em.rmse, em.r2, em.pearson_r, em.ccc,
    )
    return em


# ---------------------------------------------------------------------------
# Pretty-print Table 1
# ---------------------------------------------------------------------------

def print_validation_table(
    seated: ErrorMetrics,
    standing: ErrorMetrics,
) -> str:
    """Format Table 1 of the paper for console output.

    Args:
        seated:   Validation metrics for the seated model.
        standing: Validation metrics for the standing (calibrated) model.

    Returns:
        Formatted string.
    """
    rows = [
        ("MAE",              f"{seated.mae:.3f}",       f"{standing.mae:.3f}"),
        ("MBE",              f"{seated.mbe:+.3f}",      f"{standing.mbe:+.3f}"),
        ("RMSE",             f"{seated.rmse:.3f}",      f"{standing.rmse:.3f}"),
        ("R²",               f"{seated.r2:.3f}",        f"{standing.r2:.3f}"),
        ("Pearson r",        f"{seated.pearson_r:.3f}", f"{standing.pearson_r:.3f}"),
        ("Lin's CCC",        f"{seated.ccc:.3f}",       f"{standing.ccc:.3f}"),
        ("Slope",            f"{seated.slope:.3f}",     f"{standing.slope:.3f}"),
        ("Intercept",        f"{seated.intercept:+.3f}",f"{standing.intercept:+.3f}"),
        ("---",              "---",                      "---"),
        ("Paired t",         f"{seated.t_stat:.3f}",    f"{standing.t_stat:.3f}"),
        ("p_t",              f"{seated.p_t:.3f}",       f"{standing.p_t:.3f}"),
        ("p_Wilcoxon",       f"{seated.p_wilcoxon:.3e}",f"{standing.p_wilcoxon:.3f}"),
        ("n_sub",            f"{seated.n_sub}",         f"{standing.n_sub}"),
    ]

    hdr = f"{'Metric':<18} {'Seated (0.65 clo)':>20} {'Standing (cal)':>18}"
    sep = "-" * len(hdr)
    lines = [sep, hdr, sep]
    for name, s, st in rows:
        lines.append(f"{name:<18} {s:>20} {st:>18}")
    lines.append(sep)

    table_str = "\n".join(lines)
    print(table_str)

    # Compare to paper target values
    print("\nPaper target values:")
    print("  Seated:   MAE=0.176  MBE=+0.010  RMSE=0.239  R²=0.797  CCC=0.891")
    print("  Standing: MAE=0.183  MBE=-0.016  RMSE=0.252  R²=0.773  CCC=0.894")

    return table_str
