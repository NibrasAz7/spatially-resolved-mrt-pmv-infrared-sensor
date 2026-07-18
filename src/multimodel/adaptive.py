"""Adaptive comfort model (EN 16798-1 / ASHRAE 55).

The adaptive model predicts the indoor comfort temperature from the
running-mean outdoor temperature (T_rm):

    T_comf = 0.33 * T_rm + 18.8    (Category II, free-running buildings)

Comfort zone:
    Category I  (90 %):  T_comf ± 2 °C
    Category II (80 %):  T_comf ± 3 °C
    Category III (65 %): T_comf ± 4 °C

For buildings with mechanical cooling, the upper limit is capped at 26 °C.
"""

import logging
from typing import Dict, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# EN 16798-1 Category II coefficients (free-running / mixed-mode)
ADAPTIVE_COEF_A = 0.33
ADAPTIVE_COEF_B = 18.8

# Comfort-zone half-widths [°C]
CAT_I_HW   = 2.0   # 90 % acceptability
CAT_II_HW  = 3.0   # 80 % acceptability
CAT_III_HW = 4.0   # 65 % acceptability


def compute_adaptive_comfort_temp(
    t_rm: float,
    a: float = ADAPTIVE_COEF_A,
    b: float = ADAPTIVE_COEF_B,
) -> float:
    """Adaptive comfort temperature [°C] from running-mean outdoor temp.

    Args:
        t_rm: Running-mean outdoor temperature [°C].
        a, b: Regression coefficients (default: EN 16798-1 Cat. II).

    Returns:
        Comfort temperature [°C].
    """
    return a * t_rm + b


def adaptive_comfort_zone(
    t_rm: float,
    category: str = "II",
    with_cooling: bool = False,
) -> Tuple[float, float]:
    """Adaptive comfort zone bounds [°C].

    Args:
        t_rm: Running-mean outdoor temperature [°C].
        category: 'I', 'II', or 'III'.
        with_cooling: If True, upper bound capped at 26 °C.

    Returns:
        (t_lower, t_upper) comfort bounds [°C].
    """
    hw = {"I": CAT_I_HW, "II": CAT_II_HW, "III": CAT_III_HW}.get(category, CAT_II_HW)
    t_comf = compute_adaptive_comfort_temp(t_rm)
    t_lower = t_comf - hw
    t_upper = t_comf + hw
    if with_cooling:
        t_upper = min(t_upper, 26.0)
    return t_lower, t_upper


def classify_adaptive(
    t_op: float,
    t_rm: float,
    category: str = "II",
    with_cooling: bool = False,
) -> str:
    """Classify operative temperature into adaptive comfort category.

    Args:
        t_op: Operative temperature [°C] (approx. (Ta + MRT)/2).
        t_rm: Running-mean outdoor temperature [°C].
        category: Acceptability category to test against.
        with_cooling: Mechanical cooling present?

    Returns:
        'comfortable', 'warm_discomfort', or 'cool_discomfort'.
    """
    t_lo, t_hi = adaptive_comfort_zone(t_rm, category, with_cooling)
    if t_lo <= t_op <= t_hi:
        return "comfortable"
    elif t_op > t_hi:
        return "warm_discomfort"
    else:
        return "cool_discomfort"


def compute_running_mean(
    outdoor_temps: np.ndarray,
    alpha: float = 0.8,
) -> np.ndarray:
    """Exponentially-weighted running-mean outdoor temperature.

    T_rm(i) = alpha * T_rm(i-1) + (1-alpha) * T_out(i-1)

    Args:
        outdoor_temps: Daily outdoor mean temperatures [°C], shape (N,).
        alpha: Weighting factor (default 0.8 per ASHRAE 55).

    Returns:
        Running-mean temperatures [°C], shape (N,).
    """
    n = len(outdoor_temps)
    t_rm = np.empty(n, dtype=np.float64)
    t_rm[0] = outdoor_temps[0]  # initialise with first value
    for i in range(1, n):
        t_rm[i] = alpha * t_rm[i - 1] + (1.0 - alpha) * outdoor_temps[i - 1]
    return t_rm


def evaluate_adaptive_on_grid(
    ta_grid: np.ndarray,
    mrt_grid: np.ndarray,
    t_rm: float,
    category: str = "II",
) -> Dict[str, np.ndarray]:
    """Evaluate adaptive comfort on a spatial grid.

    Args:
        ta_grid:  Air temperature field [°C], shape (Ny, Nx).
        mrt_grid: MRT field [°C], shape (Ny, Nx).
        t_rm:    Running-mean outdoor temperature [°C] (scalar).
        category: Acceptability category.

    Returns:
        Dict with keys:
          't_op'     — operative temperature [°C], (Ny, Nx)
          't_comf'   — adaptive comfort temperature [°C], scalar
          'deviation'— T_op - T_comf [°C], (Ny, Nx)
          'in_zone'  — boolean mask, (Ny, Nx)
    """
    t_op = 0.5 * (ta_grid + mrt_grid)
    t_comf = compute_adaptive_comfort_temp(t_rm)
    t_lo, t_hi = adaptive_comfort_zone(t_rm, category)
    deviation = t_op - t_comf
    in_zone = (t_lo <= t_op) & (t_op <= t_hi)

    return {
        "t_op": t_op,
        "t_comf": np.full_like(t_op, t_comf),
        "deviation": deviation,
        "in_zone": in_zone,
    }
