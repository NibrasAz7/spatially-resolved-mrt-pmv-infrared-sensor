"""
monte_carlo.py
==============
Monte Carlo (GUM Supplement 1) uncertainty propagation for the MRT/PMV
pipeline.

Three analysis modes
--------------------
1. run_mc_centre()
   Full MC at the room centre for all N frames.
   Returns PMV distribution per frame → expanded uncertainty time-series.

2. run_oat_sensitivity()
   One-at-a-time (OAT) local sensitivity at the room centre.
   Each source is perturbed by ±1 standard uncertainty while all others
   are held at their nominal values.  Returns sensitivity coefficients
   and variance contributions for the Pareto chart.

3. run_oat_sensitivity_spatial()
   OAT for the full 35×62 spatial grid on a representative subset of frames.
   Returns spatial maps of each source's contribution → spatial u_expanded map.

Conventions
-----------
  - All temperatures in °C unless noted as _K (Kelvin).
  - PMV clamped to [-3.5, +3.5] (Fanger model validity range).
  - Expanded uncertainty uses coverage factor k = 2 (≈ 95 % CI, normal output).

References
----------
  JCGM 101:2008 — Propagation of distributions using a Monte Carlo method.

Maps to: Section 2.9 of the journal manuscript.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import (
    KELVIN, SIGMA, GridConfig, PostureConfig, grid as default_grid,
    POSTURES,
)
from .unc_config import (
    UNCERTAINTY_SOURCES, EMISSIVITY_NOMINAL, T_REF_NOMINAL,
    SURFACE_ORDER, UncertaintySource,
)
from .emissivity import correct_surface_temps_mc

logger = logging.getLogger(__name__)

# Coverage factor for expanded uncertainty (k=2 ≈ 95 % CI)
COVERAGE_FACTOR = 2.0


# ---------------------------------------------------------------------------
# Helper: sample one uncertainty source → shape (n_mc,)
# ---------------------------------------------------------------------------

def _sample(source: UncertaintySource, n_mc: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n_mc random samples from a GUM uncertainty source.

    Parameters
    ----------
    source : UncertaintySource definition.
    n_mc   : Number of Monte Carlo trials.
    rng    : NumPy random Generator (seeded externally for reproducibility).

    Returns
    -------
    samples : ndarray (n_mc,) centred on 0 (perturbations, not absolute values).
    """
    if source.distribution == "uniform":
        return rng.uniform(-source.half_width, source.half_width, size=n_mc)
    # normal
    return rng.normal(0.0, source.half_width, size=n_mc)


# ---------------------------------------------------------------------------
# Vectorised MRT at a single point
# ---------------------------------------------------------------------------

def _mrt_vectorised(
    surface_temps_mc: np.ndarray,
    factors: Dict[str, float],
) -> np.ndarray:
    """Compute MRT for n_mc Monte Carlo samples at one grid point.

    Parameters
    ----------
    surface_temps_mc : ndarray (n_mc, 6)  surface temperatures [°C],
                       columns ordered as SURFACE_ORDER.
    factors          : Dict {surface: angle_factor} (pre-computed, normalised
                       inside this function).

    Returns
    -------
    mrt : ndarray (n_mc,)  MRT [°C].
    """
    F = np.array([factors.get(s, 0.0) for s in SURFACE_ORDER])  # (6,)
    sum_F = F.sum()
    if sum_F < 1e-9:
        return np.full(surface_temps_mc.shape[0], np.nan)

    T_K = surface_temps_mc + KELVIN                        # (n_mc, 6)
    sum_FT4 = (F[None, :] * T_K ** 4).sum(axis=1)         # (n_mc,)
    return (sum_FT4 / sum_F) ** 0.25 - KELVIN


# ---------------------------------------------------------------------------
# Vectorised PMV  (Newton-Raphson, all operations on 1-D arrays)
# ---------------------------------------------------------------------------

def _pmv_vectorised(
    ta: np.ndarray,
    mrt: np.ndarray,
    va: float,
    rh: np.ndarray,
    icl: np.ndarray,
    met: float,
    w: float = 0.0,
    max_iter: int = 150,
    tol: float = 1e-4,
) -> np.ndarray:
    """Vectorised Fanger PMV for arrays of inputs (ISO 7730).

    All array inputs must broadcast to the same shape (n_mc,).
    Scalar va and met are shared across all samples.

    Parameters
    ----------
    ta      : Air temperature [°C].
    mrt     : Mean radiant temperature [°C].
    va      : Air velocity [m/s] — scalar.
    rh      : Relative humidity [%].
    icl     : Clothing insulation [clo].
    met     : Metabolic rate [met] — scalar.
    w       : External work [met] — scalar, default 0.
    max_iter: Newton-Raphson max iterations.
    tol     : Convergence tolerance [°C].

    Returns
    -------
    pmv : ndarray (n_mc,) clamped to [-3.5, +3.5].
    """
    MET_TO_W = 58.15
    CLO_TO_SI = 0.155

    ta  = np.asarray(ta,  dtype=np.float64)
    mrt = np.asarray(mrt, dtype=np.float64)
    rh  = np.asarray(rh,  dtype=np.float64)
    icl = np.asarray(icl, dtype=np.float64)

    met_w  = met * MET_TO_W
    w_w    = w   * MET_TO_W
    icl_si = icl * CLO_TO_SI

    # Clothing area factor (ISO 7730 Eq. 2)
    fcl = np.where(icl_si < 0.078, 1.0 + 1.29 * icl_si, 1.05 + 0.645 * icl_si)

    # Partial vapour pressure [Pa]
    pa = rh / 100.0 * 610.78 * np.exp(17.27 * ta / (ta + 237.3))

    mrt_K = mrt + KELVIN
    base  = 35.7 - 0.028 * (met_w - w_w)   # scalar

    # Initial guess for Tcl (linear approximation)
    tcl = ta + (base - ta) / (1.0 + icl_si * fcl * 2.5)

    # Newton-Raphson iteration (vectorised)
    for _ in range(max_iter):
        tcl_K = tcl + KELVIN
        hc_f  = 12.1 * np.sqrt(max(va, 0.0))
        delta = np.abs(tcl - ta)
        hc_n  = np.where(delta > 0.0, 2.38 * delta ** 0.25, 0.0)
        hc    = np.maximum(hc_f, hc_n)

        rad_term  = 3.96e-8 * fcl * (tcl_K ** 4 - mrt_K ** 4)
        conv_term = fcl * hc * (tcl - ta)
        rhs       = base - icl_si * (rad_term + conv_term)

        f_val  = tcl - rhs
        d_rad  = 3.96e-8 * fcl * 4.0 * tcl_K ** 3
        df_val = 1.0 + icl_si * (d_rad + fcl * hc)

        step = f_val / df_val
        tcl  = tcl - step

        if float(np.max(np.abs(step))) < tol:
            break

    tcl_K = tcl + KELVIN
    delta = np.abs(tcl - ta)
    hc_n  = np.where(delta > 0.0, 2.38 * delta ** 0.25, 0.0)
    hc    = np.maximum(12.1 * np.sqrt(max(va, 0.0)), hc_n)

    Q_ediff = 3.05e-3 * (5733.0 - 6.99 * (met_w - w_w) - pa)
    Q_esw   = np.maximum(0.0, 0.42 * (met_w - w_w - 58.15))
    Q_lat   = 1.7e-5 * met_w * (5867.0 - pa)
    Q_sens  = 1.4e-3 * met_w * (34.0 - ta)
    Q_rad   = 3.96e-8 * fcl * (tcl_K ** 4 - mrt_K ** 4)
    Q_conv  = fcl * hc * (tcl - ta)

    S   = (met_w - w_w) - Q_ediff - Q_esw - Q_lat - Q_sens - Q_rad - Q_conv
    pmv = (0.303 * np.exp(-0.036 * met_w) + 0.028) * S
    return np.clip(pmv, -3.5, 3.5)


# ---------------------------------------------------------------------------
# Build epsilon matrix (n_mc × 6) for one set of MC samples
# ---------------------------------------------------------------------------

def _build_epsilon_mc(
    delta_glass: np.ndarray,
    delta_wall: np.ndarray,
) -> np.ndarray:
    """Assemble per-surface emissivity matrix from MC perturbations.

    SURFACE_ORDER = ["front", "rear", "left", "right", "floor", "ceiling"]
    front (index 0) uses glass emissivity; all others use wall emissivity.

    Parameters
    ----------
    delta_glass : (n_mc,) additive perturbations to glass emissivity.
    delta_wall  : (n_mc,) additive perturbations to wall emissivity.

    Returns
    -------
    epsilon_mc : (n_mc, 6) emissivity values clamped to [0.01, 1.0].
    """
    n_mc = len(delta_glass)
    eps_nominal = np.array(
        [EMISSIVITY_NOMINAL[s][0] for s in SURFACE_ORDER]
    )   # (6,)

    # front → glass; rest → wall
    delta_per_surface = np.column_stack([
        delta_glass,          # front
        delta_wall,           # rear
        delta_wall,           # left
        delta_wall,           # right
        delta_wall,           # floor
        delta_wall,           # ceiling
    ])   # (n_mc, 6)

    epsilon_mc = eps_nominal[None, :] + delta_per_surface
    return np.clip(epsilon_mc, 0.01, 1.0)


# ---------------------------------------------------------------------------
# Nominal PMV at one grid point (single frame, no perturbation)
# ---------------------------------------------------------------------------

def _nominal_pmv(
    surface_temps: np.ndarray,
    factors: Dict[str, float],
    ta: float,
    rh: float,
    posture: PostureConfig,
    apply_emissivity: bool = False,
    t_ref: float = T_REF_NOMINAL,
) -> float:
    """Compute nominal (baseline) PMV at a single grid point.

    Parameters
    ----------
    surface_temps   : (6,) array, ordered as SURFACE_ORDER [°C].
    factors         : Angle factors dict for this grid point.
    ta, rh          : Air temperature [°C] and relative humidity [%].
    posture         : PostureConfig.
    apply_emissivity: If True, apply emissivity correction before MRT.
    t_ref           : Reflected temperature [°C].

    Returns
    -------
    pmv : float.
    """
    if apply_emissivity:
        eps_nom = np.array([EMISSIVITY_NOMINAL[s][0] for s in SURFACE_ORDER])
        T_K     = (surface_temps + KELVIN) ** 4
        T_ref_K = (t_ref + KELVIN) ** 4
        radiance = (T_K - (1.0 - eps_nom) * T_ref_K) / eps_nom
        radiance = np.maximum(radiance, 0.0)
        surface_temps = radiance ** 0.25 - KELVIN

    F = np.array([factors.get(s, 0.0) for s in SURFACE_ORDER])
    sum_F = F.sum()
    if sum_F < 1e-9:
        return np.nan

    T_K   = surface_temps + KELVIN
    mrt_C = (np.dot(F, T_K ** 4) / sum_F) ** 0.25 - KELVIN

    pmv_arr = _pmv_vectorised(
        ta=np.array([ta]),
        mrt=np.array([mrt_C]),
        va=posture.va,
        rh=np.array([rh]),
        icl=np.array([posture.icl]),
        met=posture.met,
    )
    return float(pmv_arr[0])


# ---------------------------------------------------------------------------
# 1. Full Monte Carlo at room centre  (all N frames)
# ---------------------------------------------------------------------------

def run_mc_centre(
    surface_temps_arr: np.ndarray,
    combined_df,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    n_mc: int = 1000,
    rng_seed: int = 42,
    apply_emissivity: bool = True,
    t_ref_nominal: float = T_REF_NOMINAL,
) -> Dict:
    """Full Monte Carlo uncertainty propagation at the room centre.

    For each of the N frames, n_mc realisations are drawn by perturbing
    all uncertainty sources simultaneously.  This follows GUM Supplement 1
    (JCGM 101:2008) for the complete propagation of distributions.

    Parameters
    ----------
    surface_temps_arr : (N, 6) array of nominal surface temperatures [°C],
                        columns ordered as SURFACE_ORDER.
    combined_df       : DataFrame with columns "T_air" and "RH" (N rows).
    factors_centre    : Angle factors dict at the room centre grid point.
    posture           : PostureConfig (icl, met, va).
    n_mc              : Number of Monte Carlo realisations per frame.
    rng_seed          : Random seed for reproducibility.
    apply_emissivity  : If True, apply emissivity correction in every realisation.
    t_ref_nominal     : Nominal reflected temperature [°C].

    Returns
    -------
    results : dict with keys:
        "pmv_nominal"     : (N,)      baseline PMV (no perturbation).
        "pmv_mean_mc"     : (N,)      MC mean PMV.
        "pmv_std_mc"      : (N,)      MC standard deviation.
        "pmv_lo"          : (N,)      lower bound (mean - k*std, k=2).
        "pmv_hi"          : (N,)      upper bound (mean + k*std, k=2).
        "u_expanded"      : (N,)      expanded uncertainty U = k * std.
        "pmv_samples"     : (N, n_mc) full sample array (may be large).
        "n_mc"            : int.
        "coverage_factor" : float (= 2.0).
    """
    logger.info(
        "MC at centre | posture=%s | N=%d frames | n_mc=%d realisations",
        posture.name, len(surface_temps_arr), n_mc,
    )

    rng = np.random.default_rng(rng_seed)
    N   = len(surface_temps_arr)
    src = UNCERTAINTY_SOURCES

    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)

    pmv_nominal = np.full(N, np.nan)
    pmv_mean_mc = np.full(N, np.nan)
    pmv_std_mc  = np.full(N, np.nan)
    pmv_samples = np.full((N, n_mc), np.nan, dtype=np.float32)

    # Pre-draw all random samples for the full run (memory: N × n_mc × 8 floats)
    # For large N*n_mc this can be split into chunks, but 670×5000×8 = 27 M floats ≈ 200 MB
    # We draw per-frame to keep memory bounded.
    for k in range(N):
        surf_k = surface_temps_arr[k]   # (6,)
        ta_k   = ta_arr[k]
        rh_k   = rh_arr[k]

        # -- Nominal PMV ---------------------------------------------------
        pmv_nominal[k] = _nominal_pmv(
            surf_k, factors_centre, ta_k, rh_k, posture,
            apply_emissivity=apply_emissivity, t_ref=t_ref_nominal,
        )

        # -- Sample perturbations (all sources) ----------------------------
        delta_bias  = _sample(src["sensor_bias"],       n_mc, rng)  # (n_mc,)
        delta_noise = _sample(src["sensor_noise"],       n_mc, rng)  # (n_mc,) per-surface avg
        delta_glass = _sample(src["emissivity_glass"],   n_mc, rng)
        delta_wall  = _sample(src["emissivity_wall"],    n_mc, rng)
        delta_tref  = _sample(src["reflected_temp"],     n_mc, rng)
        delta_icl   = _sample(src["clothing"],           n_mc, rng)
        delta_ta    = _sample(src["air_temp_spatial"],   n_mc, rng)
        delta_rh    = _sample(src["rh_spatial"],         n_mc, rng)

        # -- Perturb surface temperatures ----------------------------------
        # Sensor bias: uniform shift across all 6 surfaces
        # Sensor noise: independent per surface (reduced by √n_pix averaging;
        #   assume ~128 pixels per surface on average for a 6-surface enclosure)
        noise_reduction = 1.0 / np.sqrt(128.0)
        surf_mc = (
            surf_k[None, :]                          # (1, 6) nominal
            + delta_bias[:, None]                    # (n_mc, 1) systematic bias
            + delta_noise[:, None] * noise_reduction # (n_mc, 1) pixel noise (avg)
        )   # (n_mc, 6)

        # -- Emissivity correction -----------------------------------------
        if apply_emissivity:
            epsilon_mc = _build_epsilon_mc(delta_glass, delta_wall)   # (n_mc, 6)
            T_ref_mc   = t_ref_nominal + delta_tref                   # (n_mc,)
            surf_mc    = correct_surface_temps_mc(surf_mc, epsilon_mc, T_ref_mc)

        # -- MRT at centre -------------------------------------------------
        mrt_mc = _mrt_vectorised(surf_mc, factors_centre)   # (n_mc,)

        # -- PMV with perturbed ta, rh, icl --------------------------------
        pmv_mc = _pmv_vectorised(
            ta   = ta_k  + delta_ta,
            mrt  = mrt_mc,
            va   = posture.va,
            rh   = rh_k  + delta_rh,
            icl  = posture.icl + delta_icl,
            met  = posture.met,
        )   # (n_mc,)

        pmv_samples[k]  = pmv_mc.astype(np.float32)
        pmv_mean_mc[k]  = float(np.nanmean(pmv_mc))
        pmv_std_mc[k]   = float(np.nanstd(pmv_mc, ddof=1))

        if (k + 1) % 100 == 0 or k == N - 1:
            logger.info("  MC centre: frame %d / %d", k + 1, N)

    u_expanded = COVERAGE_FACTOR * pmv_std_mc

    return {
        "pmv_nominal":     pmv_nominal,
        "pmv_mean_mc":     pmv_mean_mc,
        "pmv_std_mc":      pmv_std_mc,
        "pmv_lo":          pmv_mean_mc - u_expanded,
        "pmv_hi":          pmv_mean_mc + u_expanded,
        "u_expanded":      u_expanded,
        "pmv_samples":     pmv_samples,
        "n_mc":            n_mc,
        "coverage_factor": COVERAGE_FACTOR,
    }


# ---------------------------------------------------------------------------
# 2. One-at-a-time (OAT) sensitivity  →  Pareto contributions
# ---------------------------------------------------------------------------

def run_oat_sensitivity(
    surface_temps_arr: np.ndarray,
    combined_df,
    factors_centre: Dict[str, float],
    posture: PostureConfig,
    apply_emissivity: bool = True,
    t_ref_nominal: float = T_REF_NOMINAL,
) -> Dict:
    """One-at-a-time sensitivity analysis for the Pareto uncertainty chart.

    Each source is perturbed by +u (its standard uncertainty) while all
    others remain at nominal.  The resulting |ΔPMV| gives the sensitivity
    coefficient ci = ΔPMV / u(xi), and the variance contribution is ci²·u²(xi).

    Parameters
    ----------
    surface_temps_arr : (N, 6) nominal surface temperatures [°C].
    combined_df       : DataFrame with "T_air" and "RH".
    factors_centre    : Angle factors at the room centre.
    posture           : PostureConfig.
    apply_emissivity  : Apply emissivity correction to nominal run.
    t_ref_nominal     : Nominal reflected temperature [°C].

    Returns
    -------
    results : dict with keys per source name:
        "delta_pmv"     : (N,) array — PMV shift when source is at +u.
        "sensitivity"   : (N,) array — |ΔPMV / u(xi)|.
        "contribution"  : (N,) array — |ΔPMV| (= ci × u, the uncertainty component).
        "u_std"         : float — standard uncertainty u(xi).
    Also includes:
        "pmv_nominal"   : (N,) nominal PMV array.
        "u_combined"    : (N,) combined standard uncertainty (quadrature sum).
        "u_expanded"    : (N,) expanded uncertainty (k=2).
    """
    logger.info("OAT sensitivity | posture=%s | N=%d frames", posture.name, len(surface_temps_arr))

    src = UNCERTAINTY_SOURCES
    N   = len(surface_temps_arr)

    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)

    # -- Nominal PMV for all frames ----------------------------------------
    pmv_nom = np.array([
        _nominal_pmv(
            surface_temps_arr[k], factors_centre, ta_arr[k], rh_arr[k],
            posture, apply_emissivity=apply_emissivity, t_ref=t_ref_nominal,
        )
        for k in range(N)
    ])

    # -- OAT perturbation helper -------------------------------------------
    def _pmv_perturbed_all(
        surf_delta: Optional[np.ndarray] = None,
        ta_delta: float = 0.0,
        rh_delta: float = 0.0,
        icl_delta: float = 0.0,
        eps_glass_delta: float = 0.0,
        eps_wall_delta: float = 0.0,
        t_ref_delta: float = 0.0,
    ) -> np.ndarray:
        """Compute PMV for all frames with one source perturbed."""
        result = np.full(N, np.nan)
        eps_nom = np.array([EMISSIVITY_NOMINAL[s][0] for s in SURFACE_ORDER])
        for k in range(N):
            surf_k = surface_temps_arr[k].copy()

            if surf_delta is not None:
                surf_k = surf_k + surf_delta

            if apply_emissivity:
                eps = eps_nom.copy()
                eps[0] += eps_glass_delta   # front = glass
                eps[1:] += eps_wall_delta    # rear, left, right, floor, ceiling
                eps = np.clip(eps, 0.01, 1.0)
                T_ref_k = t_ref_nominal + t_ref_delta
                T_K = (surf_k + KELVIN) ** 4
                T_ref_K = (T_ref_k + KELVIN) ** 4
                radiance = np.maximum((T_K - (1.0 - eps) * T_ref_K) / eps, 0.0)
                surf_k = radiance ** 0.25 - KELVIN

            F = np.array([factors_centre.get(s, 0.0) for s in SURFACE_ORDER])
            sum_F = F.sum()
            if sum_F < 1e-9:
                continue

            T_K_surf = surf_k + KELVIN
            mrt_k = (np.dot(F, T_K_surf ** 4) / sum_F) ** 0.25 - KELVIN

            pmv_arr = _pmv_vectorised(
                ta=np.array([ta_arr[k] + ta_delta]),
                mrt=np.array([mrt_k]),
                va=posture.va,
                rh=np.array([rh_arr[k] + rh_delta]),
                icl=np.array([posture.icl + icl_delta]),
                met=posture.met,
            )
            result[k] = float(pmv_arr[0])
        return result

    # -- Run OAT for each source -------------------------------------------
    oat_results: Dict = {"pmv_nominal": pmv_nom}
    perturbation_kwargs = {
        "sensor_bias": dict(surf_delta=np.ones(6) * src["sensor_bias"].std_uncertainty),
        "sensor_noise": dict(surf_delta=np.ones(6) * src["sensor_noise"].std_uncertainty / np.sqrt(128.0)),
        "emissivity_glass": dict(eps_glass_delta=src["emissivity_glass"].std_uncertainty),
        "emissivity_wall": dict(eps_wall_delta=src["emissivity_wall"].std_uncertainty),
        "reflected_temp": dict(t_ref_delta=src["reflected_temp"].std_uncertainty),
        "clothing": dict(icl_delta=src["clothing"].std_uncertainty),
        "air_temp_spatial": dict(ta_delta=src["air_temp_spatial"].std_uncertainty),
        "rh_spatial": dict(rh_delta=src["rh_spatial"].std_uncertainty),
    }

    sum_var = np.zeros(N)

    for src_name, kwargs in perturbation_kwargs.items():
        u_std = src[src_name].std_uncertainty
        pmv_perturbed = _pmv_perturbed_all(**kwargs)
        delta_pmv  = pmv_perturbed - pmv_nom
        sensitivity = np.where(np.abs(u_std) > 1e-12, np.abs(delta_pmv) / u_std, 0.0)
        contribution = np.abs(delta_pmv)   # = ci * u(xi)

        oat_results[src_name] = {
            "delta_pmv":   delta_pmv,
            "sensitivity": sensitivity,
            "contribution": contribution,
            "u_std":       u_std,
        }
        sum_var += contribution ** 2
        logger.info("  OAT %s: mean |ΔPMV| = %.4f", src_name, float(np.nanmean(contribution)))

    u_combined = np.sqrt(sum_var)
    oat_results["u_combined"] = u_combined
    oat_results["u_expanded"] = COVERAGE_FACTOR * u_combined

    return oat_results


# ---------------------------------------------------------------------------
# 3. Spatial OAT  (single representative frame → 35×62 uncertainty map)
# ---------------------------------------------------------------------------

def run_oat_sensitivity_spatial(
    surface_temps_single: np.ndarray,
    grid_factors: Dict[Tuple[int, int], Dict[str, float]],
    ta: float,
    rh: float,
    posture: PostureConfig,
    nx: int,
    ny: int,
    apply_emissivity: bool = True,
    t_ref_nominal: float = T_REF_NOMINAL,
) -> Dict:
    """Compute spatial OAT uncertainty maps for a single representative frame.

    For each grid point (ix, iy), each uncertainty source is perturbed by
    +u, and the resulting ΔPMV field is stored.  The combined uncertainty
    field is computed as the quadrature sum of all contributions.

    Parameters
    ----------
    surface_temps_single : (6,) surface temperatures for this frame [°C].
    grid_factors         : Dict (ix, iy) → {surface: factor}.
    ta, rh               : Air temperature [°C] and relative humidity [%].
    posture              : PostureConfig.
    nx, ny               : Grid dimensions.
    apply_emissivity     : Apply emissivity correction.
    t_ref_nominal        : Nominal reflected temperature [°C].

    Returns
    -------
    spatial : dict with keys:
        "pmv_nominal"  : (nx, ny)  baseline PMV field.
        per source     : (nx, ny)  uncertainty contribution field.
        "u_combined"   : (nx, ny)  combined standard uncertainty.
        "u_expanded"   : (nx, ny)  expanded uncertainty (k=2).
    """
    logger.info(
        "Spatial OAT | posture=%s | grid %d×%d", posture.name, nx, ny
    )

    src = UNCERTAINTY_SOURCES
    eps_nom = np.array([EMISSIVITY_NOMINAL[s][0] for s in SURFACE_ORDER])

    def _apply_eps_correction(surf: np.ndarray, eps: np.ndarray, t_ref: float) -> np.ndarray:
        T_K = (surf + KELVIN) ** 4
        T_ref_K = (t_ref + KELVIN) ** 4
        radiance = np.maximum((T_K - (1.0 - eps) * T_ref_K) / eps, 0.0)
        return radiance ** 0.25 - KELVIN

    def _compute_pmv_field(surf: np.ndarray, ta_: float, rh_: float, icl_: float) -> np.ndarray:
        field = np.full((nx, ny), np.nan)
        for ix in range(nx):
            for iy in range(ny):
                factors = grid_factors.get((ix, iy), {})
                F = np.array([factors.get(s, 0.0) for s in SURFACE_ORDER])
                sum_F = F.sum()
                if sum_F < 1e-9:
                    continue
                T_K = surf + KELVIN
                mrt = (np.dot(F, T_K ** 4) / sum_F) ** 0.25 - KELVIN
                pmv_arr = _pmv_vectorised(
                    ta=np.array([ta_]),
                    mrt=np.array([mrt]),
                    va=posture.va,
                    rh=np.array([rh_]),
                    icl=np.array([icl_]),
                    met=posture.met,
                )
                field[ix, iy] = float(pmv_arr[0])
        return field

    # Nominal surface temps (with or without emissivity correction)
    surf_nom = surface_temps_single.copy()
    if apply_emissivity:
        surf_nom = _apply_eps_correction(surf_nom, eps_nom, t_ref_nominal)

    pmv_nom = _compute_pmv_field(surf_nom, ta, rh, posture.icl)
    spatial: Dict = {"pmv_nominal": pmv_nom}
    sum_var = np.zeros((nx, ny))

    # OAT perturbations
    perturbations = {
        "sensor_bias": {
            "surf": surface_temps_single + src["sensor_bias"].std_uncertainty,
        },
        "sensor_noise": {
            "surf": surface_temps_single + src["sensor_noise"].std_uncertainty / np.sqrt(128.0),
        },
        "emissivity_glass": {
            "eps_override": eps_nom.copy(),
            "eps_idx": [0],
            "eps_delta": src["emissivity_glass"].std_uncertainty,
        },
        "emissivity_wall": {
            "eps_override": eps_nom.copy(),
            "eps_idx": [1, 2, 3, 4, 5],
            "eps_delta": src["emissivity_wall"].std_uncertainty,
        },
        "reflected_temp": {
            "t_ref_delta": src["reflected_temp"].std_uncertainty,
        },
        "clothing": {
            "icl_delta": src["clothing"].std_uncertainty,
        },
        "air_temp_spatial": {
            "ta_delta": src["air_temp_spatial"].std_uncertainty,
        },
        "rh_spatial": {
            "rh_delta": src["rh_spatial"].std_uncertainty,
        },
    }

    for src_name, kwargs in perturbations.items():
        surf_p   = surface_temps_single.copy()
        eps_p    = eps_nom.copy()
        t_ref_p  = t_ref_nominal
        ta_p     = ta
        rh_p     = rh
        icl_p    = posture.icl

        if "surf" in kwargs:
            surf_p = kwargs["surf"]
        if "eps_idx" in kwargs:
            for idx in kwargs["eps_idx"]:
                eps_p[idx] += kwargs["eps_delta"]
            eps_p = np.clip(eps_p, 0.01, 1.0)
        if "t_ref_delta" in kwargs:
            t_ref_p += kwargs["t_ref_delta"]
        if "ta_delta" in kwargs:
            ta_p += kwargs["ta_delta"]
        if "rh_delta" in kwargs:
            rh_p += kwargs["rh_delta"]
        if "icl_delta" in kwargs:
            icl_p += kwargs["icl_delta"]

        if apply_emissivity:
            surf_p = _apply_eps_correction(surf_p, eps_p, t_ref_p)

        pmv_p  = _compute_pmv_field(surf_p, ta_p, rh_p, icl_p)
        contrib = np.abs(pmv_p - pmv_nom)
        spatial[src_name] = contrib
        sum_var += contrib ** 2

        logger.info(
            "  Spatial OAT %s: mean contribution = %.4f PMV",
            src_name, float(np.nanmean(contrib)),
        )

    spatial["u_combined"] = np.sqrt(sum_var)
    spatial["u_expanded"] = COVERAGE_FACTOR * np.sqrt(sum_var)
    return spatial


# ---------------------------------------------------------------------------
# Utility: extract surface temperatures from precomputed pipeline results
# ---------------------------------------------------------------------------

def extract_surface_temps_array(pipeline_results: Dict) -> np.ndarray:
    """Convert pipeline results dict to a (N, 6) surface temperature array.

    The pipeline stores surface temps in "surface_temps" (N, 6) with
    columns matching "surface_labels".  This function ensures the column
    order matches SURFACE_ORDER = ["front","rear","left","right","floor","ceiling"].

    Parameters
    ----------
    pipeline_results : Dict returned by mrt_engine.run_pipeline().

    Returns
    -------
    surf_arr : ndarray (N, 6) ordered as SURFACE_ORDER [°C].
    """
    stored_labels = list(pipeline_results["surface_labels"])
    surf_raw = pipeline_results["surface_temps"]   # (N, 6) but arbitrary column order

    out = np.full((surf_raw.shape[0], 6), np.nan)
    for j, s in enumerate(SURFACE_ORDER):
        if s in stored_labels:
            col = stored_labels.index(s)
            out[:, j] = surf_raw[:, col]
        else:
            logger.warning("Surface '%s' not found in pipeline results; filling NaN.", s)
    return out
