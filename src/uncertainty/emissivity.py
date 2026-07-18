"""
emissivity.py
=============
Stefan-Boltzmann emissivity and reflected-temperature correction for
surface temperatures measured by the MLX90640 IR array sensor.

The MLX90640 outputs the apparent "radiant temperature" T_meas assuming
a perfect blackbody (ε = 1).  For real surfaces, the measured radiance
includes both emitted and reflected components:

    L_measured = ε · σ · T_true⁴ + (1 - ε) · σ · T_ref⁴

Solving for the true surface temperature:

    T_true = [ (T_meas⁴ - (1 - ε) · T_ref⁴) / ε ]^(1/4)     (Eq. A1)

where temperatures are in Kelvin.

References
----------
  - ISO 18434-1:2008 (Thermography — Procedural standards)
  - Maldague, X. (2001). Theory and Practice of Infrared Technology for
    Nondestructive Testing.  Wiley.
  - JCGM 100:2008 (GUM) for uncertainty propagation.

Maps to: Section 2.4 of the journal manuscript.
"""

import numpy as np
from typing import Dict, Union


KELVIN = 273.15


# ---------------------------------------------------------------------------
# Single-value correction
# ---------------------------------------------------------------------------

def correct_surface_temperature(
    T_meas: Union[float, np.ndarray],
    epsilon: float,
    T_ref: float,
) -> Union[float, np.ndarray]:
    """Apply Stefan-Boltzmann emissivity correction to a surface temperature.

    Implements Eq. A1.  Both scalar and array inputs are supported.

    Parameters
    ----------
    T_meas   : Apparent (measured) surface temperature [°C].
    epsilon  : Surface emissivity ∈ (0, 1].
    T_ref    : Effective reflected temperature [°C].

    Returns
    -------
    T_true   : True surface temperature [°C].

    Raises
    ------
    ValueError : If epsilon ≤ 0 or the corrected radiance is negative
                 (physically impossible — indicates an out-of-range input).
    """
    if epsilon <= 0.0:
        raise ValueError(f"Emissivity must be > 0, got {epsilon}")

    T_meas_K = np.asarray(T_meas, dtype=np.float64) + KELVIN
    T_ref_K  = float(T_ref) + KELVIN

    radiance = (T_meas_K ** 4 - (1.0 - epsilon) * T_ref_K ** 4) / epsilon
    radiance = np.maximum(radiance, 0.0)   # guard against tiny negatives

    T_true_K = radiance ** 0.25
    return T_true_K - KELVIN


# ---------------------------------------------------------------------------
# Correction for the full 6-surface enclosure
# ---------------------------------------------------------------------------

def correct_enclosure_temps(
    surface_temps: Dict[str, float],
    epsilon_map: Dict[str, float],
    T_ref: float,
) -> Dict[str, float]:
    """Apply emissivity correction to all six enclosure surfaces.

    Parameters
    ----------
    surface_temps : Dict mapping surface name → apparent temperature [°C].
    epsilon_map   : Dict mapping surface name → emissivity value.
    T_ref         : Effective reflected temperature [°C] (shared for all surfaces).

    Returns
    -------
    corrected     : Dict mapping surface name → true temperature [°C].
    """
    corrected: Dict[str, float] = {}
    for surf, T_meas in surface_temps.items():
        if np.isnan(T_meas):
            corrected[surf] = T_meas
            continue
        eps = epsilon_map.get(surf, 0.93)
        corrected[surf] = float(correct_surface_temperature(T_meas, eps, T_ref))
    return corrected


# ---------------------------------------------------------------------------
# Vectorised correction for Monte Carlo  (n_mc × n_surfaces arrays)
# ---------------------------------------------------------------------------

def correct_surface_temps_mc(
    surface_temps_mc: np.ndarray,
    epsilon_mc: np.ndarray,
    T_ref_mc: np.ndarray,
) -> np.ndarray:
    """Vectorised emissivity correction for Monte Carlo samples.

    Parameters
    ----------
    surface_temps_mc : ndarray (n_mc, n_surfaces)  apparent temperatures [°C].
    epsilon_mc       : ndarray (n_mc, n_surfaces)  emissivity per surface.
    T_ref_mc         : ndarray (n_mc,)             reflected temperature [°C].

    Returns
    -------
    corrected : ndarray (n_mc, n_surfaces)  true temperatures [°C].
    """
    T_meas_K = surface_temps_mc + KELVIN                   # (n_mc, n_surfaces)
    T_ref_K  = T_ref_mc[:, None] + KELVIN                  # (n_mc, 1) → broadcast

    radiance = (T_meas_K ** 4 - (1.0 - epsilon_mc) * T_ref_K ** 4) / epsilon_mc
    radiance = np.maximum(radiance, 0.0)

    return radiance ** 0.25 - KELVIN


# ---------------------------------------------------------------------------
# Sensitivity of MRT to emissivity (analytical, for GUM Type B budget)
# ---------------------------------------------------------------------------

def dmrt_depsilon(
    T_surf_C: float,
    T_ref_C: float,
    F: float,
    mrt_C: float,
) -> float:
    """Partial derivative ∂MRT/∂ε for one surface.

    Derived by differentiating the Stefan-Boltzmann MRT formula with respect
    to the emissivity of one surface, accounting for the correction chain.

    This is used for the analytical GUM uncertainty budget (Type B).

    Parameters
    ----------
    T_surf_C : Apparent surface temperature [°C].
    T_ref_C  : Reflected temperature [°C].
    F        : Angle factor for this surface (normalised).
    mrt_C    : Nominal MRT [°C].

    Returns
    -------
    dMRT/dε  : Sensitivity coefficient [°C per unit ε].
    """
    T_surf_K = T_surf_C + KELVIN
    T_ref_K  = T_ref_C  + KELVIN
    mrt_K    = mrt_C    + KELVIN

    # dT_true/dε from differentiating Eq. A1
    # T_true = [(T_meas^4 - (1-ε)·T_ref^4)/ε]^(1/4)
    # Let R = (T_meas^4 - (1-ε)·T_ref^4)/ε
    # dT_true/dε = (1/4) R^(-3/4) · dR/dε
    # dR/dε = [T_ref^4·ε + T_meas^4 - (1-ε)·T_ref^4] / ε^2
    #        = [T_meas^4 - T_ref^4(1-2ε)] is approximately (T_meas^4)/ε^2 for ε≈1

    # Numerical derivative is more robust here:
    eps = 0.93
    delta = 1e-5
    T_true_hi = correct_surface_temperature(T_surf_C, eps + delta, T_ref_C)
    T_true_lo = correct_surface_temperature(T_surf_C, eps - delta, T_ref_C)
    dT_dε = (T_true_hi - T_true_lo) / (2.0 * delta)

    # Chain rule: dMRT/dε = dMRT/dT_surf × dT_surf/dε
    # dMRT/dT_surf = F * T_surf_K^4 / (mrt_K^3 * sum_F)  (from Stefan-Boltzmann)
    # Approximation: sum_F ≈ 1 (normalised)
    if mrt_K < 1e-3:
        return 0.0
    dMRT_dT = F * (T_surf_K ** 4) / (4.0 * mrt_K ** 3 * T_surf_K ** 3)

    return dMRT_dT * dT_dε
