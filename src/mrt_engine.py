"""
mrt_engine.py
=============
Computes Mean Radiant Temperature (MRT) and Predicted Mean Vote (PMV)
fields over the 35×62 spatial grid for every time step.

Pipeline:
  1. Pre-compute the raycasting label matrix (static geometry).
  2. Pre-compute enclosure angle factors for each grid point (static geometry).
  3. For every IR frame:
     a. Extract six enclosure surface temperatures via raycasting labels.
     b. Evaluate MRT at every grid point using Stefan-Boltzmann weighted sum.
     c. Evaluate PMV at every grid point using the Fanger model.

Maps to: Sections 2.3-2.5 of the paper.
"""

import numpy as np
import logging
from typing import Dict, Tuple, Optional

from .config import (
    RoomGeometry, SensorConfig, GridConfig, PostureConfig,
    room, sensor, grid, POSTURES, KELVIN, SIGMA,
)
from .raycasting import compute_label_matrix, build_enclosure_temps
from .view_factor import precompute_grid_factors
from .pmv_model import compute_pmv

logger = logging.getLogger(__name__)

SURFACES = ["front", "rear", "left", "right", "floor", "ceiling"]


# ---------------------------------------------------------------------------
# MRT from angle factors (Stefan-Boltzmann, Eq. 8 of paper)
# ---------------------------------------------------------------------------

def compute_mrt_point(
    surface_temps: Dict[str, float],
    factors: Dict[str, float],
) -> float:
    """MRT at a single grid point via Stefan-Boltzmann weighted sum.

    T_r = (Σ F_s * T_s^4)^(1/4) - 273.15    (Eq. 8)

    Factors are normalised by their sum to ensure Σ F_s = 1.

    Args:
        surface_temps: Dict[surface_name → temperature °C].
        factors:       Dict[surface_name → angle factor].

    Returns:
        MRT in degrees Celsius.
    """
    sum_FT4 = 0.0
    sum_F   = 0.0
    for surf in SURFACES:
        F = factors.get(surf, 0.0)
        T = surface_temps.get(surf, np.nan)
        if F > 0 and not np.isnan(T):
            T_K = T + KELVIN
            sum_FT4 += F * T_K ** 4
            sum_F   += F

    if sum_F < 1e-6:
        return np.nan

    return (sum_FT4 / sum_F) ** 0.25 - KELVIN


def compute_mrt_field(
    surface_temps: Dict[str, float],
    grid_factors: Dict[Tuple[int, int], Dict[str, float]],
    nx: int,
    ny: int,
) -> np.ndarray:
    """Compute MRT for the full 35×62 grid in one time step.

    Args:
        surface_temps: Six enclosure surface temperatures [°C].
        grid_factors:  Pre-computed angle factors, indexed by (ix, iy).
        nx, ny:        Grid dimensions.

    Returns:
        mrt_field: ndarray of shape (nx, ny) in °C.
    """
    mrt = np.full((nx, ny), np.nan)
    for ix in range(nx):
        for iy in range(ny):
            mrt[ix, iy] = compute_mrt_point(
                surface_temps, grid_factors[(ix, iy)]
            )
    return mrt


# ---------------------------------------------------------------------------
# PMV field for one time step
# ---------------------------------------------------------------------------

def compute_pmv_field(
    mrt_field: np.ndarray,
    ta: float,
    rh: float,
    posture: PostureConfig,
) -> np.ndarray:
    """Evaluate Fanger PMV at every grid point.

    Args:
        mrt_field: (nx, ny) MRT array [°C].
        ta:        Air temperature [°C] (spatially uniform from station).
        rh:        Relative humidity [%].
        posture:   PostureConfig with va, icl, met.

    Returns:
        pmv_field: (nx, ny) PMV values.
    """
    nx, ny = mrt_field.shape
    pmv = np.full((nx, ny), np.nan)
    for ix in range(nx):
        for iy in range(ny):
            mrt_val = mrt_field[ix, iy]
            if not np.isnan(mrt_val):
                pmv[ix, iy] = compute_pmv(
                    ta=ta,
                    mrt=mrt_val,
                    va=posture.va,
                    rh=rh,
                    icl=posture.icl,
                    met=posture.met,
                )
    return pmv


# ---------------------------------------------------------------------------
# Full pipeline over all frames
# ---------------------------------------------------------------------------

def run_pipeline(
    ir_frames: np.ndarray,
    combined_df,
    rm: RoomGeometry = room,
    sen: SensorConfig = sensor,
    grd: GridConfig = grid,
    postures: Optional[Dict[str, PostureConfig]] = None,
    vf_method: str = "hottel",
) -> Dict[str, np.ndarray]:
    """Run the complete MRT/PMV pipeline for all frames and both postures.

    Steps:
      1. Compute static label matrix (raycasting).
      2. Pre-compute angle factors for each posture.
      3. Loop over frames: extract surface temps → MRT field → PMV field.

    Args:
        ir_frames:    ndarray (N, 24, 32) IR temperatures [°C].
        combined_df:  DataFrame with columns T_rear, T_air, RH (per frame).
        rm:           Room geometry.
        sen:          Sensor configuration.
        grd:          Grid configuration.
        postures:     Dict of posture name → PostureConfig.
        vf_method:    "hottel" or "fanger" for angle factor method.

    Returns:
        Dict with keys:
          "{posture}_mrt"  → ndarray (N, nx, ny)   MRT fields [°C]
          "{posture}_pmv"  → ndarray (N, nx, ny)   PMV fields
          "timestamps"     → list of timestamps
          "surface_temps"  → ndarray (N, 6)         enclosure surface temps
    """
    if postures is None:
        postures = POSTURES

    N   = len(ir_frames)
    nx  = grd.nx
    ny  = grd.ny
    x_pts = grd.x_pts
    y_pts = grd.y_pts

    # ------------------------------------------------------------------
    # 1. Static label matrix
    # ------------------------------------------------------------------
    logger.info("Computing raycasting label matrix …")
    labels = compute_label_matrix(rm, sen)
    logger.info("Label matrix shape: %s", labels.shape)

    # ------------------------------------------------------------------
    # 2. Pre-compute angle factors (once per posture)
    # ------------------------------------------------------------------
    logger.info("Pre-computing angle factors for %d grid points × %d postures …",
                nx * ny, len(postures))
    cached_factors: Dict[str, Dict] = {}
    for p_name, p_cfg in postures.items():
        logger.info("  Posture: %s (bcog=%.2f m)", p_name, p_cfg.bcog)
        cached_factors[p_name] = precompute_grid_factors(
            x_pts, y_pts,
            bcog=p_cfg.bcog,
            L=rm.L, W=rm.W, H=rm.H,
            method=vf_method,
            posture=p_name,
        )

    # ------------------------------------------------------------------
    # 3. Allocate output arrays
    # ------------------------------------------------------------------
    results: Dict[str, np.ndarray] = {}
    for p_name in postures:
        results[f"{p_name}_mrt"] = np.full((N, nx, ny), np.nan, dtype=np.float32)
        results[f"{p_name}_pmv"] = np.full((N, nx, ny), np.nan, dtype=np.float32)

    surf_temp_cols = SURFACES
    surface_temp_arr = np.full((N, len(surf_temp_cols)), np.nan)

    # ------------------------------------------------------------------
    # 4. Frame loop
    # ------------------------------------------------------------------
    logger.info("Processing %d frames …", N)
    for k in range(N):
        frame   = ir_frames[k].astype(np.float64)
        row     = combined_df.iloc[k]
        T_rear  = float(row.get("T_rear", np.nan))
        ta      = float(row.get("T_air",  22.0))
        rh      = float(row.get("RH",     50.0))

        # Fall back if rear-wall TC is NaN
        if np.isnan(T_rear):
            T_rear = float(np.nanmean(frame))

        # Enclosure surface temperatures
        surf_temps = build_enclosure_temps(frame, labels, T_rear)
        for j, s in enumerate(surf_temp_cols):
            surface_temp_arr[k, j] = surf_temps.get(s, np.nan)

        # MRT and PMV for each posture
        for p_name, p_cfg in postures.items():
            mrt_field = compute_mrt_field(surf_temps, cached_factors[p_name], nx, ny)
            pmv_field = compute_pmv_field(mrt_field, ta, rh, p_cfg)
            results[f"{p_name}_mrt"][k] = mrt_field.astype(np.float32)
            results[f"{p_name}_pmv"][k] = pmv_field.astype(np.float32)

        if (k + 1) % 100 == 0 or k == N - 1:
            logger.info("  Frame %d / %d done", k + 1, N)

    results["surface_temps"]  = surface_temp_arr
    results["surface_labels"] = surf_temp_cols
    results["x_pts"]          = x_pts
    results["y_pts"]          = y_pts

    return results
