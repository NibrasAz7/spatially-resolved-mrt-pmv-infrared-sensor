"""
emissivity_sweep.py
===================
Emissivity sensitivity and correction analysis for the journal manuscript.

Four analyses are provided
--------------------------
1. run_correction_scenarios()
   Evaluates five emissivity-correction scenarios (including no correction)
   at the room centre for all N frames.  Returns bias-reduction statistics
   vs. the station PMV.  Key result: quantifies the % MBE reduction.

2. run_per_surface_sweep()
   For each of the 6 enclosure surfaces, sweeps emissivity from 0.70 to 1.00
   while holding all other surfaces at their nominal values.  Reports ΔMRT
   and ΔPMV sensitivity at the room centre, averaged across all frames.

3. run_t_ref_sweep()
   With nominal emissivity values fixed, sweeps the reflected temperature
   T_ref from 15 °C to 30 °C.  Shows the interaction with emissivity on
   the MRT/PMV correction.

4. run_optimised_emissivity()
   2-D grid search over (eps_glass × eps_wall) minimising RMSE against
   station PMV.  Reports the best-estimate emissivity pair and the
   achievable RMSE floor.

All functions work on the (N, 6) surface-temperature array already extracted
from the base pipeline run — no re-running of raycasting is needed.

Maps to: Section 2.4 / Section 3.4 of the journal manuscript.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..config import KELVIN, PostureConfig
from ..validation import compute_error_metrics, lins_ccc
from ..uncertainty.unc_config import (
    EMISSIVITY_NOMINAL, SURFACE_ORDER, T_REF_NOMINAL,
)
from ..uncertainty.emissivity import correct_surface_temperature
from ..uncertainty.monte_carlo import _mrt_vectorised, _pmv_vectorised

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Nominal emissivity map (dict surface → value)
# ---------------------------------------------------------------------------
NOMINAL_EPS: Dict[str, float] = {s: v for s, (v, _) in EMISSIVITY_NOMINAL.items()}

# Literature ranges per surface type
EPS_RANGES: Dict[str, Tuple[float, float]] = {
    "front":   (0.86, 0.94),   # glazed wall (float glass)
    "rear":    (0.88, 0.96),   # painted plaster
    "left":    (0.88, 0.96),
    "right":   (0.88, 0.96),
    "floor":   (0.88, 0.96),   # vinyl / concrete screed
    "ceiling": (0.88, 0.96),   # suspended ceiling tile / plaster
}


# ---------------------------------------------------------------------------
# Core vectorised helper: apply ε correction + compute PMV at centre
# ---------------------------------------------------------------------------

def _pmv_with_correction(
    surface_temps_arr: np.ndarray,
    ta_arr: np.ndarray,
    rh_arr: np.ndarray,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    epsilon_map: Dict[str, float],
    t_ref: float,
) -> np.ndarray:
    """Compute PMV at room centre for all N frames with a given ε map.

    Parameters
    ----------
    surface_temps_arr : (N, 6)  apparent surface temperatures [°C].
    ta_arr, rh_arr    : (N,)   air temperature [°C] and RH [%].
    factors_centre    : Angle factors dict at room centre.
    posture           : PostureConfig (icl, met, va).
    epsilon_map       : Dict surface → emissivity (ε=1 means no correction).
    t_ref             : Effective reflected temperature [°C].

    Returns
    -------
    pmv : (N,) PMV array at room centre.
    """
    eps = np.array([epsilon_map.get(s, 1.0) for s in SURFACE_ORDER])  # (6,)
    T_ref_K = (t_ref + KELVIN) ** 4

    T_meas_K4 = (surface_temps_arr + KELVIN) ** 4       # (N, 6)
    radiance  = (T_meas_K4 - (1.0 - eps[None, :]) * T_ref_K) / eps[None, :]
    radiance  = np.maximum(radiance, 0.0)
    surf_corr = radiance ** 0.25 - KELVIN                # (N, 6)

    # MRT at centre (vectorised over N)
    F = np.array([factors_centre.get(s, 0.0) for s in SURFACE_ORDER])
    sum_F = F.sum()
    T_corr_K = surf_corr + KELVIN
    mrt_arr = (np.dot(T_corr_K ** 4, F) / sum_F) ** 0.25 - KELVIN  # (N,)

    # PMV
    pmv = _pmv_vectorised(
        ta=ta_arr, mrt=mrt_arr, va=posture.va,
        rh=rh_arr, icl=np.full_like(ta_arr, posture.icl), met=posture.met,
    )
    return pmv


# ---------------------------------------------------------------------------
# 1. Correction-scenario comparison
# ---------------------------------------------------------------------------

# Scenarios: (label, epsilon_map, t_ref, description)
CORRECTION_SCENARIOS: List[Tuple[str, Dict[str, float], float, str]] = [
    (
        "No correction (eps=1)",
        {s: 1.0 for s in SURFACE_ORDER},
        T_REF_NOMINAL,
        "All surfaces treated as blackbodies (baseline, no correction applied).",
    ),
    (
        "Glass only (eps_gl=0.90)",
        {**{s: 1.0 for s in SURFACE_ORDER}, "front": 0.90},
        T_REF_NOMINAL,
        "Emissivity correction applied to glazed wall only.",
    ),
    (
        "Walls/floor/ceiling (eps_w=0.93)",
        {**{"front": 1.0}, **{s: 0.93 for s in SURFACE_ORDER if s != "front"}},
        T_REF_NOMINAL,
        "Emissivity correction applied to opaque surfaces only.",
    ),
    (
        "Nominal correction",
        NOMINAL_EPS,
        T_REF_NOMINAL,
        "Full correction with literature-nominal emissivity values.",
    ),
    (
        "Nominal + T_ref=19 degC",
        NOMINAL_EPS,
        19.0,
        "Nominal correction with lower reflected temperature (winter scenario).",
    ),
]


def run_correction_scenarios(
    surface_temps_arr: np.ndarray,
    combined_df,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    station_pmv: np.ndarray,
) -> Dict:
    """Compare five emissivity-correction scenarios against the station PMV.

    Parameters
    ----------
    surface_temps_arr : (N, 6) apparent surface temperatures [°C].
    combined_df       : DataFrame with "T_air" and "RH".
    factors_centre    : Angle factors at room centre.
    posture           : PostureConfig.
    station_pmv       : (N,) station reference PMV.

    Returns
    -------
    results : dict with keys:
        "scenarios"     : list of scenario labels.
        "pmv_arrays"    : {label: (N,) PMV array}.
        "metrics"       : {label: ErrorMetrics}.
        "bias_reduction": {label: float}  % reduction in |MBE| vs. Scenario 0.
        "rmse_reduction": {label: float}  % reduction in RMSE vs. Scenario 0.
    """
    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)

    pmv_arrays: Dict[str, np.ndarray] = {}
    metrics:    Dict[str, object]     = {}
    baseline_mbe  = None
    baseline_rmse = None

    for label, eps_map, t_ref, _ in CORRECTION_SCENARIOS:
        pmv = _pmv_with_correction(
            surface_temps_arr, ta_arr, rh_arr,
            factors_centre, posture, eps_map, t_ref,
        )
        em = compute_error_metrics(pmv, station_pmv)
        em.ccc = lins_ccc(pmv, station_pmv)
        pmv_arrays[label] = pmv
        metrics[label]    = em

        if baseline_mbe is None:
            baseline_mbe  = abs(em.mbe)
            baseline_rmse = em.rmse

        logger.info(
            "Scenario %-35s | MBE=%+.3f | RMSE=%.3f | MAE=%.3f | R2=%.3f | CCC=%.3f",
            f"'{label}'", em.mbe, em.rmse, em.mae, em.r2, em.ccc,
        )

    bias_reduction = {}
    rmse_reduction = {}
    for label, em in metrics.items():
        if baseline_mbe and baseline_mbe > 1e-9:
            bias_reduction[label] = 100.0 * (baseline_mbe - abs(em.mbe)) / baseline_mbe
        else:
            bias_reduction[label] = 0.0
        if baseline_rmse and baseline_rmse > 1e-9:
            rmse_reduction[label] = 100.0 * (baseline_rmse - em.rmse) / baseline_rmse
        else:
            rmse_reduction[label] = 0.0

    return {
        "scenarios":     [s[0] for s in CORRECTION_SCENARIOS],
        "pmv_arrays":    pmv_arrays,
        "metrics":       metrics,
        "bias_reduction": bias_reduction,
        "rmse_reduction": rmse_reduction,
    }


# ---------------------------------------------------------------------------
# 2. Per-surface emissivity sweep
# ---------------------------------------------------------------------------

def run_per_surface_sweep(
    surface_temps_arr: np.ndarray,
    combined_df,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    eps_values: Optional[np.ndarray] = None,
    t_ref: float = T_REF_NOMINAL,
    station_pmv: Optional[np.ndarray] = None,
) -> Dict:
    """Sweep emissivity for each surface independently.

    For each surface, all other surfaces use their nominal emissivity.
    The swept surface's emissivity varies across eps_values.

    Parameters
    ----------
    surface_temps_arr : (N, 6) apparent surface temperatures [°C].
    combined_df       : DataFrame with "T_air" and "RH".
    factors_centre    : Angle factors at room centre.
    posture           : PostureConfig.
    eps_values        : Array of emissivity values to sweep (default: 0.70..1.00).
    t_ref             : Fixed reflected temperature [°C].
    station_pmv       : Optional (N,) reference for RMSE computation per ε.

    Returns
    -------
    results : dict keyed by surface name, each containing:
        "eps_values"  : swept emissivity values.
        "delta_mrt"   : (n_eps,) mean ΔMRT vs. eps=1 baseline.
        "delta_pmv"   : (n_eps,) mean ΔPMV vs. eps=1 baseline.
        "rmse_vs_sta" : (n_eps,) RMSE vs. station (if station_pmv provided).
        "optimal_eps" : float  emissivity minimising RMSE (if station_pmv given).
    """
    if eps_values is None:
        eps_values = np.linspace(0.70, 1.00, 31)

    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)

    # Baseline: eps=1 everywhere (no correction)
    pmv_baseline = _pmv_with_correction(
        surface_temps_arr, ta_arr, rh_arr, factors_centre, posture,
        {s: 1.0 for s in SURFACE_ORDER}, t_ref,
    )
    # MRT baseline (recompute directly for the MRT delta)
    F = np.array([factors_centre.get(s, 0.0) for s in SURFACE_ORDER])
    sum_F = F.sum()
    mrt_baseline = (np.dot((surface_temps_arr + KELVIN) ** 4, F) / sum_F) ** 0.25 - KELVIN

    sweep_results: Dict = {}

    for surf_idx, surf in enumerate(SURFACE_ORDER):
        delta_mrt  = np.zeros(len(eps_values))
        delta_pmv  = np.zeros(len(eps_values))
        rmse_arr   = np.full(len(eps_values), np.nan)

        for i, eps_val in enumerate(eps_values):
            eps_map = dict(NOMINAL_EPS)   # start from nominal
            eps_map[surf] = float(eps_val)

            pmv_s = _pmv_with_correction(
                surface_temps_arr, ta_arr, rh_arr, factors_centre, posture,
                eps_map, t_ref,
            )

            # MRT with this eps for the swept surface
            eps_arr = np.array([eps_map.get(s, 1.0) for s in SURFACE_ORDER])
            T_ref_K4 = (t_ref + KELVIN) ** 4
            T_meas_K4 = (surface_temps_arr + KELVIN) ** 4
            radiance  = np.maximum(
                (T_meas_K4 - (1.0 - eps_arr[None, :]) * T_ref_K4) / eps_arr[None, :], 0.0
            )
            surf_corr = radiance ** 0.25 - KELVIN
            mrt_s = (np.dot((surf_corr + KELVIN) ** 4, F) / sum_F) ** 0.25 - KELVIN

            delta_mrt[i] = float(np.nanmean(mrt_s - mrt_baseline))
            delta_pmv[i] = float(np.nanmean(pmv_s - pmv_baseline))

            if station_pmv is not None:
                em = compute_error_metrics(pmv_s, station_pmv)
                rmse_arr[i] = em.rmse

        optimal_eps = None
        if station_pmv is not None and not np.all(np.isnan(rmse_arr)):
            optimal_eps = float(eps_values[np.nanargmin(rmse_arr)])

        sweep_results[surf] = {
            "eps_values":  eps_values.copy(),
            "delta_mrt":   delta_mrt,
            "delta_pmv":   delta_pmv,
            "rmse_vs_sta": rmse_arr,
            "optimal_eps": optimal_eps,
        }
        logger.info(
            "Surface '%s': ΔPMV range [%.4f, %.4f] | optimal ε=%.3f",
            surf, delta_pmv.min(), delta_pmv.max(),
            optimal_eps if optimal_eps is not None else float("nan"),
        )

    return sweep_results


# ---------------------------------------------------------------------------
# 3. Reflected-temperature sensitivity sweep
# ---------------------------------------------------------------------------

def run_t_ref_sweep(
    surface_temps_arr: np.ndarray,
    combined_df,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    t_ref_values: Optional[np.ndarray] = None,
    epsilon_map: Optional[Dict[str, float]] = None,
    station_pmv: Optional[np.ndarray] = None,
) -> Dict:
    """Sweep reflected temperature T_ref with nominal emissivity.

    Parameters
    ----------
    surface_temps_arr : (N, 6) apparent surface temperatures [°C].
    combined_df       : DataFrame with "T_air" and "RH".
    factors_centre    : Angle factors at room centre.
    posture           : PostureConfig.
    t_ref_values      : Array of T_ref values [°C] to sweep (default: 12..32°C).
    epsilon_map       : Emissivity map to use (default: NOMINAL_EPS).
    station_pmv       : Optional reference for RMSE per T_ref.

    Returns
    -------
    results : dict with:
        "t_ref_values" : swept T_ref values [°C].
        "mean_pmv"     : (n_tref,) mean PMV across all frames.
        "delta_pmv"    : (n_tref,) mean ΔPMV vs. T_ref=T_REF_NOMINAL.
        "rmse_vs_sta"  : (n_tref,) RMSE vs. station (if provided).
        "optimal_t_ref": float minimising RMSE (if provided).
    """
    if t_ref_values is None:
        t_ref_values = np.linspace(12.0, 45.0, 67)
    if epsilon_map is None:
        epsilon_map = NOMINAL_EPS

    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)

    # Nominal baseline
    pmv_nom = _pmv_with_correction(
        surface_temps_arr, ta_arr, rh_arr, factors_centre, posture,
        epsilon_map, T_REF_NOMINAL,
    )

    mean_pmv  = np.zeros(len(t_ref_values))
    delta_pmv = np.zeros(len(t_ref_values))
    rmse_arr  = np.full(len(t_ref_values), np.nan)

    for i, tref in enumerate(t_ref_values):
        pmv_t = _pmv_with_correction(
            surface_temps_arr, ta_arr, rh_arr, factors_centre, posture,
            epsilon_map, float(tref),
        )
        mean_pmv[i]  = float(np.nanmean(pmv_t))
        delta_pmv[i] = float(np.nanmean(pmv_t - pmv_nom))
        if station_pmv is not None:
            em = compute_error_metrics(pmv_t, station_pmv)
            rmse_arr[i] = em.rmse

    optimal_t_ref = None
    if station_pmv is not None and not np.all(np.isnan(rmse_arr)):
        optimal_t_ref = float(t_ref_values[np.nanargmin(rmse_arr)])
    logger.info(
        "T_ref sweep: ΔPMV range [%.4f, %.4f] | optimal T_ref=%.1f°C",
        delta_pmv.min(), delta_pmv.max(),
        optimal_t_ref if optimal_t_ref is not None else float("nan"),
    )

    return {
        "t_ref_values":  t_ref_values.copy(),
        "mean_pmv":      mean_pmv,
        "delta_pmv":     delta_pmv,
        "rmse_vs_sta":   rmse_arr,
        "optimal_t_ref": optimal_t_ref,
    }


# ---------------------------------------------------------------------------
# 4. Joint (eps_glass × eps_wall) optimisation — 2-D grid search
# ---------------------------------------------------------------------------

def run_optimised_emissivity(
    surface_temps_arr: np.ndarray,
    combined_df,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    station_pmv: np.ndarray,
    n_glass: int = 25,
    n_wall: int = 25,
    t_ref: float = T_REF_NOMINAL,
) -> Dict:
    """2-D grid search over (eps_glass, eps_wall) minimising RMSE vs. station.

    eps_glass is swept over the glazed-wall literature range [0.86, 0.94].
    eps_wall  is swept over the plaster/vinyl range       [0.88, 0.96].

    Parameters
    ----------
    surface_temps_arr : (N, 6) apparent surface temperatures [°C].
    combined_df       : DataFrame with "T_air" and "RH".
    factors_centre    : Angle factors at room centre.
    posture           : PostureConfig.
    station_pmv       : (N,) reference PMV.
    n_glass, n_wall   : Grid resolution in each dimension.
    t_ref             : Fixed reflected temperature [°C].

    Returns
    -------
    results : dict with:
        "eps_glass_grid" : 1-D array of glass emissivity values.
        "eps_wall_grid"  : 1-D array of wall emissivity values.
        "rmse_grid"      : (n_glass, n_wall) RMSE surface.
        "optimal_glass"  : float best eps_glass.
        "optimal_wall"   : float best eps_wall.
        "min_rmse"       : float minimum RMSE at optimum.
        "nominal_rmse"   : float RMSE at nominal emissivity values.
        "rmse_improvement": float % RMSE improvement from nominal to optimal.
    """
    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)

    g_range = EPS_RANGES["front"]
    w_range = EPS_RANGES["rear"]
    eps_glass_grid = np.linspace(g_range[0], g_range[1], n_glass)
    eps_wall_grid  = np.linspace(w_range[0], w_range[1], n_wall)

    rmse_grid = np.zeros((n_glass, n_wall))

    for i, eg in enumerate(eps_glass_grid):
        for j, ew in enumerate(eps_wall_grid):
            eps_map = {
                "front":   float(eg),
                "rear":    float(ew),
                "left":    float(ew),
                "right":   float(ew),
                "floor":   float(ew),
                "ceiling": float(ew),
            }
            pmv_ij = _pmv_with_correction(
                surface_temps_arr, ta_arr, rh_arr, factors_centre, posture,
                eps_map, t_ref,
            )
            rmse_grid[i, j] = compute_error_metrics(pmv_ij, station_pmv).rmse

    # Optimum
    flat_idx = np.argmin(rmse_grid)
    gi, wi   = np.unravel_index(flat_idx, rmse_grid.shape)
    opt_glass = float(eps_glass_grid[gi])
    opt_wall  = float(eps_wall_grid[wi])
    min_rmse  = float(rmse_grid[gi, wi])

    # Nominal RMSE
    pmv_nom = _pmv_with_correction(
        surface_temps_arr, ta_arr, rh_arr, factors_centre, posture,
        NOMINAL_EPS, t_ref,
    )
    nominal_rmse = float(compute_error_metrics(pmv_nom, station_pmv).rmse)
    rmse_improv  = 100.0 * (nominal_rmse - min_rmse) / nominal_rmse if nominal_rmse > 1e-9 else 0.0

    logger.info(
        "Emissivity optimisation: best eps_glass=%.3f, eps_wall=%.3f | "
        "min RMSE=%.4f | nominal RMSE=%.4f | improvement=%.1f%%",
        opt_glass, opt_wall, min_rmse, nominal_rmse, rmse_improv,
    )

    return {
        "eps_glass_grid":   eps_glass_grid,
        "eps_wall_grid":    eps_wall_grid,
        "rmse_grid":        rmse_grid,
        "optimal_glass":    opt_glass,
        "optimal_wall":     opt_wall,
        "min_rmse":         min_rmse,
        "nominal_rmse":     nominal_rmse,
        "rmse_improvement": rmse_improv,
    }


# ---------------------------------------------------------------------------
# Tabulate correction metrics into a clean DataFrame
# ---------------------------------------------------------------------------

def tabulate_correction_metrics(scenario_results: Dict) -> pd.DataFrame:
    """Convert run_correction_scenarios() output to a publication-ready table.

    Parameters
    ----------
    scenario_results : dict returned by run_correction_scenarios().

    Returns
    -------
    df : DataFrame with one row per scenario and columns:
         Scenario, MBE, RMSE, MAE, R2, CCC, Bias_reduction_pct, RMSE_reduction_pct.
    """
    rows = []
    for label in scenario_results["scenarios"]:
        em  = scenario_results["metrics"][label]
        br  = scenario_results["bias_reduction"][label]
        rr  = scenario_results["rmse_reduction"][label]
        rows.append({
            "Scenario":            label,
            "MBE":                 round(em.mbe,  4),
            "RMSE":                round(em.rmse, 4),
            "MAE":                 round(em.mae,  4),
            "R2":                  round(em.r2,   4),
            "CCC":                 round(em.ccc,  4),
            "Bias_reduction_pct":  round(br, 1),
            "RMSE_reduction_pct":  round(rr, 1),
        })
    return pd.DataFrame(rows)
