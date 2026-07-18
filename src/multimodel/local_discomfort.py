"""Local discomfort indices (ISO 7730 Annex A).

Radiant temperature asymmetry limits:
- Warm ceiling:      Δt_pr ≤ 5 K (head)
- Cool wall:         Δt_pr ≤ 10 K (head)
- Cool ceiling:      Δt_pr ≤ 14 K (head)
- Warm wall:         Δt_pr ≤ 23 K (head)

Where Δt_pr is the plane-radiant temperature asymmetry between the
two opposite directions (e.g. front vs. rear, left vs. right,
floor vs. ceiling).

For the camera-derived grid, we compute the plane-radiant temperature
difference between each pair of opposing surfaces at every grid point.
"""

import logging
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)

# ISO 7730 Annex A limits [K]
LIMITS = {
    "warm_ceiling": 5.0,
    "cool_wall":   10.0,
    "cool_ceiling": 14.0,
    "warm_wall":   23.0,
}


def plane_radiant_temp(
    t1: float,
    t2: float,
) -> float:
    """Plane-radiant temperature between two opposing surfaces.

    T_pr = ( (T1^4 + T2^4) / 2 )^0.25 - 273.15

    Args:
        t1, t2: Surface temperatures [°C].

    Returns:
        Plane-radiant temperature [°C].
    """
    K = 273.15
    return (( (t1 + K)**4 + (t2 + K)**4 ) / 2.0) ** 0.25 - K


def radiant_asymmetry(
    surface_temps: Dict[str, float],
) -> Dict[str, float]:
    """Compute radiant temperature asymmetry for all opposing pairs.

    Args:
        surface_temps: Dict {surface → temperature [°C]}.

    Returns:
        Dict {pair_name → Δt_pr [°C]}.
    """
    pairs = {
        "front_rear":   ("front", "rear"),
        "left_right":   ("left", "right"),
        "floor_ceiling": ("floor", "ceiling"),
    }
    asym = {}
    for name, (s1, s2) in pairs.items():
        t1 = surface_temps.get(s1, np.nan)
        t2 = surface_temps.get(s2, np.nan)
        if np.isnan(t1) or np.isnan(t2):
            asym[name] = np.nan
        else:
            asym[name] = abs(t1 - t2)
    return asym


def check_local_discomfort(
    surface_temps: Dict[str, float],
) -> Dict[str, bool]:
    """Check ISO 7730 local discomfort limits for a single point.

    Returns:
        Dict {limit_name → bool (within limit?)}.
    """
    asym = radiant_asymmetry(surface_temps)
    t_front = surface_temps.get("front", np.nan)
    t_rear  = surface_temps.get("rear", np.nan)
    t_floor = surface_temps.get("floor", np.nan)
    t_ceiling = surface_temps.get("ceiling", np.nan)

    results = {}
    # Warm ceiling: ceiling > floor by > 5 K
    if not np.isnan(t_ceiling) and not np.isnan(t_floor):
        results["warm_ceiling"] = (t_ceiling - t_floor) <= LIMITS["warm_ceiling"]
    else:
        results["warm_ceiling"] = False

    # Cool wall: front/rear wall cooler than mean by > 10 K
    # Simplified: check front-rear difference
    if not np.isnan(t_front) and not np.isnan(t_rear):
        results["cool_wall"] = abs(t_front - t_rear) <= LIMITS["cool_wall"]
    else:
        results["cool_wall"] = False

    return results
