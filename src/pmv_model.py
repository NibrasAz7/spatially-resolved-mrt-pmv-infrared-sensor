"""
pmv_model.py
============
Fanger Predicted Mean Vote (PMV) and Predicted Percentage Dissatisfied (PPD)
models from ISO 7730:2005 and Fanger (1970).

The PMV is computed via a six-term steady-state heat-balance equation.
Clothing surface temperature (Tcl) is found via Newton-Raphson iteration,
which converges unconditionally because f(Tcl) is strictly monotone.

Maps to: Section 2.5 of the paper (Eq. 9-12).
"""

import math
import numpy as np

# 1 met = 58.15 W m-2,  1 clo = 0.155 m2 K W-1
MET_TO_W = 58.15
CLO_TO_SI = 0.155

KELVIN = 273.15


# ---------------------------------------------------------------------------
# Saturation vapour pressure
# ---------------------------------------------------------------------------

def sat_vapor_pressure(ta: float) -> float:
    """Saturated water vapour pressure via Magnus formula.

    Args:
        ta: Air temperature [°C].

    Returns:
        Saturated vapour pressure [Pa].
    """
    return 610.78 * math.exp(17.27 * ta / (ta + 237.3))


def partial_vapor_pressure(ta: float, rh: float) -> float:
    """Partial water vapour pressure.

    Args:
        ta: Air temperature [°C].
        rh: Relative humidity [%].

    Returns:
        Partial vapour pressure Pa [Pa].
    """
    return rh / 100.0 * sat_vapor_pressure(ta)


# ---------------------------------------------------------------------------
# Clothing area factor  (ISO 7730:2005 Eq. 2)
# ---------------------------------------------------------------------------

def compute_fcl(icl_si: float) -> float:
    """Clothing area factor fcl.

    Args:
        icl_si: Clothing insulation [m² K W⁻¹].

    Returns:
        fcl: Dimensionless clothing area factor.
    """
    if icl_si < 0.078:
        return 1.0 + 1.29 * icl_si
    return 1.05 + 0.645 * icl_si


# ---------------------------------------------------------------------------
# Convective heat-transfer coefficient
# ---------------------------------------------------------------------------

def convective_hc(va: float, tcl: float, ta: float) -> float:
    """Convective heat-transfer coefficient (ISO 7730 Eq. 4).

    hc = max(12.1 * sqrt(Va), 2.38 * |Tcl - Ta|^0.25)

    Args:
        va:  Air velocity [m/s].
        tcl: Clothing surface temperature [°C].
        ta:  Air temperature [°C].

    Returns:
        hc [W m⁻² K⁻¹].
    """
    hc_f = 12.1 * math.sqrt(max(va, 0.0))
    delta = abs(tcl - ta)
    hc_n = 2.38 * (delta ** 0.25) if delta > 0 else 0.0
    return max(hc_f, hc_n)


# ---------------------------------------------------------------------------
# Iterative clothing surface temperature — Newton-Raphson (ISO 7730 Eq. 3)
# ---------------------------------------------------------------------------

def iterative_tcl(
    ta: float,
    mrt: float,
    va: float,
    icl_si: float,
    met_w: float,
    w: float = 0.0,
    max_iter: int = 150,
    tol: float = 1e-4,
) -> float:
    """Solve for clothing surface temperature Tcl [°C] via Newton-Raphson.

    Implicit energy balance (ISO 7730:2005 Eq. 3):
        Tcl = 35.7 - 0.028*(M-W)
              - Icl*(3.96e-8*fcl*((Tcl+273)^4 - (MRT+273)^4)
                    + fcl*hc*(Tcl-Ta))

    Re-written as root problem  f(Tcl) = 0,  where f is strictly increasing,
    so Newton-Raphson converges from any starting point.

    Args:
        ta:     Air temperature [°C].
        mrt:    Mean radiant temperature [°C].
        va:     Air velocity [m/s].
        icl_si: Clothing insulation [m² K W⁻¹].
        met_w:  Metabolic rate [W m⁻²].
        w:      External mechanical work [W m⁻²] (default 0).
        max_iter: Max iterations.
        tol:    Convergence tolerance [°C].

    Returns:
        Tcl [°C].
    """
    fcl   = compute_fcl(icl_si)
    mrt_K = mrt + KELVIN
    base  = 35.7 - 0.028 * (met_w - w)

    # Initial guess: neutral thermal state
    # Linear approximation ignoring radiation term
    tcl = ta + (base - ta) / (1.0 + icl_si * fcl * 2.5)

    for _ in range(max_iter):
        tcl_K = tcl + KELVIN
        hc    = convective_hc(va, tcl, ta)

        rad_term  = 3.96e-8 * fcl * (tcl_K ** 4 - mrt_K ** 4)
        conv_term = fcl * hc * (tcl - ta)
        rhs       = base - icl_si * (rad_term + conv_term)

        # Residual  f = tcl - rhs
        f_val = tcl - rhs

        # Jacobian  df/dtcl
        d_rad = 3.96e-8 * fcl * 4.0 * tcl_K ** 3
        # Ignore derivative of hc wrt Tcl for simplicity (quasi-Newton)
        df_val = 1.0 + icl_si * (d_rad + fcl * hc)

        step = f_val / df_val
        tcl -= step
        if abs(step) < tol:
            break

    return tcl


# ---------------------------------------------------------------------------
# PMV — Fanger steady-state heat balance  (ISO 7730:2005 Eq. 1)
# ---------------------------------------------------------------------------

def compute_pmv(
    ta: float,
    mrt: float,
    va: float,
    rh: float,
    icl: float,
    met: float,
    w: float = 0.0,
) -> float:
    """Compute Predicted Mean Vote via Fanger ISO 7730 model.

    Six heat-exchange terms:
      Q_ediff  – skin diffusion evaporation
      Q_esw    – regulatory sweating
      Q_lat    – latent respiration loss
      Q_sens   – sensible respiration loss
      Q_rad    – radiation from clothing surface
      Q_conv   – convection from clothing surface

    PMV = (0.303*exp(-0.036*M) + 0.028) * (M - W - ΣQi)   (Eq. 9)

    Args:
        ta:  Air temperature [°C].
        mrt: Mean radiant temperature [°C].
        va:  Air velocity [m/s].
        rh:  Relative humidity [%].
        icl: Clothing insulation [clo].
        met: Metabolic rate [met].
        w:   External mechanical work [met] (default 0).

    Returns:
        PMV in the ASHRAE 7-point scale (−3 to +3), or np.nan on error.
    """
    met_w  = met * MET_TO_W
    w_w    = w   * MET_TO_W
    icl_si = icl * CLO_TO_SI

    pa    = partial_vapor_pressure(ta, rh)
    fcl   = compute_fcl(icl_si)

    try:
        tcl = iterative_tcl(ta, mrt, va, icl_si, met_w, w_w)
    except (OverflowError, ZeroDivisionError, ValueError):
        return float("nan")

    hc    = convective_hc(va, tcl, ta)
    tcl_K = tcl + KELVIN
    mrt_K = mrt + KELVIN

    # Heat-loss components [W m-2]
    Q_ediff = 3.05e-3 * (5733.0 - 6.99 * (met_w - w_w) - pa)
    Q_esw   = max(0.0, 0.42 * (met_w - w_w - 58.15))
    Q_lat   = 1.7e-5 * met_w * (5867.0 - pa)
    Q_sens  = 1.4e-3 * met_w * (34.0 - ta)
    Q_rad   = 3.96e-8 * fcl * (tcl_K ** 4 - mrt_K ** 4)
    Q_conv  = fcl * hc * (tcl - ta)

    S = (met_w - w_w) - Q_ediff - Q_esw - Q_lat - Q_sens - Q_rad - Q_conv

    pmv = (0.303 * math.exp(-0.036 * met_w) + 0.028) * S
    return float(max(-3.5, min(3.5, pmv)))


# ---------------------------------------------------------------------------
# PPD
# ---------------------------------------------------------------------------

def compute_ppd(pmv: float) -> float:
    """Predicted Percentage Dissatisfied (ISO 7730 Eq. 5).

    Args:
        pmv: Predicted Mean Vote.

    Returns:
        PPD in percent [5, 100].
    """
    return 100.0 - 95.0 * math.exp(-0.03353 * pmv ** 4 - 0.2179 * pmv ** 2)
