"""Baseline MRT estimation methods and leaderboard computation.
"""

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..config import KELVIN, PostureConfig
from ..pmv_model import compute_pmv
from ..validation import compute_error_metrics, lins_ccc

logger = logging.getLogger(__name__)

SURFACES = ["front", "rear", "left", "right", "floor", "ceiling"]


# ---------------------------------------------------------------------------
# Baseline MRT estimators
# ---------------------------------------------------------------------------

def mrt_globe_approximation(t_globe_arr: np.ndarray) -> np.ndarray:
    """Globe-thermometer approximation: MRT = T_globe everywhere.

    Args:
        t_globe_arr: Station globe temperature [°C], shape (N,).

    Returns:
        MRT array [°C], shape (N,).
    """
    return np.asarray(t_globe_arr, dtype=np.float64)


def mrt_plane_radiant(
    surface_temps_arr: np.ndarray,
) -> np.ndarray:
    """Plane-radiant average: only front + rear walls, equal weight.

    Uses Stefan-Boltzmann weighting (Eq. 8 of paper) with F=0.5 each.

    Args:
        surface_temps_arr: Array of shape (N, 6) in surface order
                           [front, rear, left, right, floor, ceiling].

    Returns:
        MRT array [°C], shape (N,).
    """
    T_front = surface_temps_arr[:, 0] + KELVIN
    T_rear  = surface_temps_arr[:, 1] + KELVIN
    mrt_k   = ((0.5 * T_front ** 4 + 0.5 * T_rear ** 4) ** 0.25)
    return mrt_k - KELVIN


def mrt_equal_viewfactor(
    surface_temps_arr: np.ndarray,
) -> np.ndarray:
    """Equal view-factor: six surfaces with F = 1/6 each.

    Args:
        surface_temps_arr: Array of shape (N, 6).

    Returns:
        MRT array [°C], shape (N,).
    """
    T_k = surface_temps_arr + KELVIN
    mrt_k = (np.mean(T_k ** 4, axis=1) ** 0.25)
    return mrt_k - KELVIN


def mrt_single_wall(
    surface_temps_arr: np.ndarray,
    wall_index: int = 0,
) -> np.ndarray:
    """Single-surface approximation (worst-case): MRT = T_surface.

    Default uses the front (glazed) wall.

    Args:
        surface_temps_arr: Array of shape (N, 6).
        wall_index: Column index of the surface to use (0=front, 1=rear, ...).

    Returns:
        MRT array [°C], shape (N,).
    """
    return surface_temps_arr[:, wall_index].copy()


# ---------------------------------------------------------------------------
# Vectorised PMV from MRT
# ---------------------------------------------------------------------------

def _pmv_from_mrt(
    mrt_arr: np.ndarray,
    ta_arr: np.ndarray,
    rh_arr: np.ndarray,
    va_arr: np.ndarray,
    posture: PostureConfig,
) -> np.ndarray:
    """Compute PMV for every frame given an MRT array.

    Args:
        mrt_arr: MRT [°C], shape (N,).
        ta_arr:  Air temperature [°C], shape (N,).
        rh_arr:  Relative humidity [%], shape (N,).
        va_arr:  Air velocity [m/s], shape (N,).
        posture: Posture configuration (icl, met, va).

    Returns:
        PMV array, shape (N,).
    """
    N = len(mrt_arr)
    pmv = np.empty(N, dtype=np.float64)
    for i in range(N):
        pmv[i] = compute_pmv(
            ta=ta_arr[i],
            mrt=mrt_arr[i],
            va=va_arr[i],
            rh=rh_arr[i],
            icl=posture.icl,
            met=posture.met,
        )
    return pmv


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------

def compute_baselines(
    surface_temps_arr: np.ndarray,
    combined_df: pd.DataFrame,
    posture: PostureConfig,
) -> Dict[str, np.ndarray]:
    """Run all four baseline methods and the full camera method.

    Args:
        surface_temps_arr: (N, 6) surface temperatures from camera pipeline.
        combined_df:       Aligned station/camera DataFrame.
        posture:           Posture configuration.

    Returns:
        Dict[method_label → PMV array].
    """
    ta_arr  = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr  = combined_df["RH"].to_numpy(dtype=np.float64)
    va_arr  = combined_df.get("Va_used", combined_df.get("Va_measured", pd.Series([posture.va] * len(combined_df)))).to_numpy(dtype=np.float64)
    t_globe = combined_df["T_globe"].to_numpy(dtype=np.float64)

    # Full camera method (already computed, but recompute for consistency)
    from ..mrt_engine import compute_mrt_point
    from ..view_factor import compute_enclosure_factors
    from ..config import room, grid

    # Centre factors
    cx = float(grid.x_pts[grid.centre_xi])
    cy = float(grid.y_pts[grid.centre_yi])
    factors = compute_enclosure_factors(
        cx, cy, posture.bcog, room.L, room.W, room.H,
        method="hottel", posture=posture.name,
    )

    mrt_camera = np.empty(len(surface_temps_arr), dtype=np.float64)
    for i in range(len(surface_temps_arr)):
        surf = {s: float(surface_temps_arr[i, j]) for j, s in enumerate(SURFACES)}
        mrt_camera[i] = compute_mrt_point(surf, factors)

    pmv_camera = _pmv_from_mrt(mrt_camera, ta_arr, rh_arr, va_arr, posture)

    # Baseline methods
    mrt_globe  = mrt_globe_approximation(t_globe)
    mrt_plane  = mrt_plane_radiant(surface_temps_arr)
    mrt_equal  = mrt_equal_viewfactor(surface_temps_arr)
    mrt_single = mrt_single_wall(surface_temps_arr, wall_index=0)

    results = {
        "Camera (full)":        pmv_camera,
        "Globe approx":         _pmv_from_mrt(mrt_globe,  ta_arr, rh_arr, va_arr, posture),
        "Plane radiant (F&R)":  _pmv_from_mrt(mrt_plane,  ta_arr, rh_arr, va_arr, posture),
        "Equal VF (1/6 each)":  _pmv_from_mrt(mrt_equal,  ta_arr, rh_arr, va_arr, posture),
        "Single wall (front)":  _pmv_from_mrt(mrt_single, ta_arr, rh_arr, va_arr, posture),
    }

    return results


def build_leaderboard(
    baseline_pmvs: Dict[str, np.ndarray],
    station_pmv: np.ndarray,
) -> pd.DataFrame:
    """Build a publication-ready leaderboard DataFrame.

    Args:
        baseline_pmvs: Dict from compute_baselines().
        station_pmv:   Station reference PMV, shape (N,).

    Returns:
        DataFrame with columns: Method, MAE, MBE, RMSE, R2, Pearson_r, CCC.
    """
    rows = []
    for label, pmv in baseline_pmvs.items():
        em = compute_error_metrics(pmv, station_pmv)
        ccc = lins_ccc(pmv, station_pmv)
        rows.append({
            "Method":    label,
            "MAE":       round(em.mae, 4),
            "MBE":       round(em.mbe, 4),
            "RMSE":      round(em.rmse, 4),
            "R2":        round(em.r2, 4),
            "Pearson_r": round(em.pearson_r, 4),
            "CCC":       round(ccc, 4) if not np.isnan(ccc) else None,
        })

    df = pd.DataFrame(rows)
    # Sort by RMSE ascending (best first)
    df = df.sort_values("RMSE", ascending=True).reset_index(drop=True)
    return df
