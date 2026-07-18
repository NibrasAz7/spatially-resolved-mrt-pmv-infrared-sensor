"""
view_factor.py
==============
View-factor computation for the six-surface room enclosure.

Two methods are implemented:

  1. hottel_rect()  – Analytical point-to-rectangle view factor (Hottel 1954).
     Used for the 6-surface MRT enclosure via 4-quadrant superposition.

  2. fanger_angle_factor()  – Empirical projected solid-angle factor
     from Fanger (1970) / ISO 7726:2001 Annex C.
     Accounts for the asymmetric shape of the human body.

The MRT engine (mrt_engine.py) uses hottel_rect() by default, which is
exact for a differential-area radiator and always numerically stable.

Maps to: Section 2.4 of the paper (angle-factor method, ISO 7726).
"""

import numpy as np
from typing import Tuple, Dict

# ---------------------------------------------------------------------------
# Hottel analytical formula (point to rectangle)
# ---------------------------------------------------------------------------

def _aux(X: float, Y: float) -> float:
    """Auxiliary function for the Hottel point-to-rectangle formula.

    Args:
        X: Normalised rectangle half-dimension a/c.
        Y: Normalised rectangle half-dimension b/c.

    Returns:
        Scalar contribution to view factor.
    """
    if abs(X) < 1e-10 and abs(Y) < 1e-10:
        return 0.0
    d1 = np.sqrt(1.0 + X * X)
    d2 = np.sqrt(1.0 + Y * Y)
    return X / d1 * np.arctan(Y / d1) + Y / d2 * np.arctan(X / d2)


def hottel_rect(a: float, b: float, c: float) -> float:
    """Hottel view factor from a differential area element to a rectangle.

    The element lies in the plane of one corner of the rectangle.
    The rectangle has dimensions a (horizontal) × b (vertical) and is at
    perpendicular distance c from the element.

    F = (1 / 2π) * [aux(a/c, b/c)]

    Args:
        a: Horizontal dimension of the rectangle [m].
        b: Vertical dimension of the rectangle   [m].
        c: Perpendicular distance to the surface [m].

    Returns:
        View factor F ∈ [0, 1/(2π)] for this quarter-plane contribution.
    """
    if c <= 1e-6 or a <= 0 or b <= 0:
        return 0.0
    X = a / c
    Y = b / c
    return _aux(X, Y) / (2.0 * np.pi)


def hottel_quadrant(
    a1: float, a2: float,
    b1: float, b2: float,
    c: float,
) -> float:
    """View factor to a general rectangle using 4-quadrant superposition.

    The differential element is at the origin; the rectangle spans
    a ∈ [a1, a2] and b ∈ [b1, b2] in a parallel plane at distance c.
    Negative a1/b1 supported (element can be interior to the rectangle).

    F = F(0→a2, 0→b2) - F(0→a1, 0→b2) - F(0→a2, 0→b1) + F(0→a1, 0→b1)

    Args:
        a1, a2: Horizontal bounds of the rectangle (a1 < a2).
        b1, b2: Vertical bounds of the rectangle   (b1 < b2).
        c:      Perpendicular distance [m].

    Returns:
        View factor F ∈ [0, 0.5].
    """
    if c <= 1e-6:
        return 0.0

    def _F(a, b):
        if abs(a) < 1e-12 and abs(b) < 1e-12:
            return 0.0
        sign = np.sign(a) * np.sign(b) if (a != 0 and b != 0) else 0.0
        return sign * _aux(abs(a) / c, abs(b) / c) / (2.0 * np.pi)

    return _F(a2, b2) - _F(a1, b2) - _F(a2, b1) + _F(a1, b1)


# ---------------------------------------------------------------------------
# Fanger projected solid-angle factor (ISO 7726 / Fanger 1970)
# ---------------------------------------------------------------------------

# Empirical coefficients from Fanger (1970) Table E.2 / ISO 7726:2001 Annex C
# Format: (F0, A, B, C, D, E)
# τ = A + B*(a/c),  γ = C + D*(b/c) + E*(a/c)
_FANGER_COEFF = {
    # (posture, surface_type): (F0, A, B, C, D, E)
    ("seated",   "vertical"):   (0.118,  1.568, -0.059,  0.386, -0.118, -0.167),
    ("seated",   "horizontal"): (0.088,  1.440, -0.040,  0.285, -0.060, -0.131),
    ("standing", "vertical"):   (0.132,  1.474, -0.053,  0.317, -0.091, -0.153),
    ("standing", "horizontal"): (0.063,  1.234, -0.023,  0.214, -0.048, -0.079),
}


def fanger_angle_factor(
    a: float,
    b: float,
    c: float,
    posture: str = "seated",
    surface_type: str = "vertical",
) -> float:
    """Fanger projected solid-angle factor for a quadrant (Fanger 1970 Eq. E.1).

    F_p = F0 * (1 - exp(-a / (c * τ))) * (1 - exp(-b / (c * γ)))

    Args:
        a:            Horizontal dimension of the surface quadrant [m].
        b:            Vertical dimension of the surface quadrant   [m].
        c:            Perpendicular distance from person to surface [m].
        posture:      "seated" or "standing".
        surface_type: "vertical" or "horizontal".

    Returns:
        Projected angle factor F_p ≥ 0.
    """
    if c <= 1e-6 or a <= 0 or b <= 0:
        return 0.0

    F0, A, B, C, D, E = _FANGER_COEFF[(posture, surface_type)]
    ratio_a = a / c
    ratio_b = b / c

    tau   = A + B * ratio_a
    gamma = C + D * ratio_b + E * ratio_a

    # Clamp to avoid division-by-zero or negative denominators
    tau   = max(tau,   0.01)
    gamma = max(gamma, 0.01)

    Fp = F0 * (1.0 - np.exp(-ratio_a / tau)) * (1.0 - np.exp(-ratio_b / gamma))
    return max(0.0, Fp)


# ---------------------------------------------------------------------------
# Six-surface enclosure angle factors
# ---------------------------------------------------------------------------

def compute_enclosure_factors(
    xp: float,
    yp: float,
    bcog: float,
    L: float,
    W: float,
    H: float,
    method: str = "hottel",
    posture: str = "seated",
) -> Dict[str, float]:
    """Compute projected angle factors from a point to all 6 enclosure surfaces.

    The room is a rectangular box (L × W × H).  The occupant is at
    position (xp, yp) at centre-of-gravity height bcog.

    Surfaces: front(x=0), rear(x=L), left(y=0), right(y=W), floor(z=0),
    ceiling(z=H).

    Each surface is subdivided into 4 quadrants about the perpendicular
    projection of the occupant.  Factors are summed over quadrants.

    Args:
        xp, yp: Horizontal occupant position [m].
        bcog:   Centre-of-gravity height [m].
        L, W, H: Room dimensions [m].
        method: "hottel" (default) or "fanger".
        posture: "seated" or "standing" (only used for method="fanger").

    Returns:
        Dict with keys front, rear, left, right, floor, ceiling → factor value.
        Values are NOT normalised; the caller should divide by their sum.
    """
    factors: Dict[str, float] = {}

    if method == "hottel":
        _quad = hottel_quadrant

        def _vert_wall(c, ya, yb, za, zb) -> float:
            return _quad(ya, yb, za, zb, c)

        def _horiz_wall(c, xa, xb, ya, yb) -> float:
            return _quad(xa, xb, ya, yb, c)

        # Front wall (x=0): perpendicular distance = xp
        c = xp
        factors["front"] = (
            _vert_wall(c, -yp,    0,    -bcog,    0)     # LL
          + _vert_wall(c,  0,  W-yp,    -bcog,    0)     # LR
          + _vert_wall(c, -yp,    0,        0, H-bcog)   # UL
          + _vert_wall(c,  0,  W-yp,        0, H-bcog)   # UR
        )

        # Rear wall (x=L): perpendicular distance = L - xp
        c = L - xp
        factors["rear"] = (
            _vert_wall(c, -yp,    0,    -bcog,    0)
          + _vert_wall(c,  0,  W-yp,    -bcog,    0)
          + _vert_wall(c, -yp,    0,        0, H-bcog)
          + _vert_wall(c,  0,  W-yp,        0, H-bcog)
        )

        # Left wall (y=0): perpendicular distance = yp
        c = yp
        factors["left"] = (
            _vert_wall(c, -xp,    0,    -bcog,    0)
          + _vert_wall(c,  0,  L-xp,    -bcog,    0)
          + _vert_wall(c, -xp,    0,        0, H-bcog)
          + _vert_wall(c,  0,  L-xp,        0, H-bcog)
        )

        # Right wall (y=W): perpendicular distance = W - yp
        c = W - yp
        factors["right"] = (
            _vert_wall(c, -xp,    0,    -bcog,    0)
          + _vert_wall(c,  0,  L-xp,    -bcog,    0)
          + _vert_wall(c, -xp,    0,        0, H-bcog)
          + _vert_wall(c,  0,  L-xp,        0, H-bcog)
        )

        # Floor (z=0): perpendicular distance = bcog
        c = bcog
        factors["floor"] = (
            _horiz_wall(c, -xp,    0,   -yp,    0)
          + _horiz_wall(c,  0,  L-xp,   -yp,    0)
          + _horiz_wall(c, -xp,    0,    0,   W-yp)
          + _horiz_wall(c,  0,  L-xp,    0,   W-yp)
        )

        # Ceiling (z=H): perpendicular distance = H - bcog
        c = H - bcog
        factors["ceiling"] = (
            _horiz_wall(c, -xp,    0,   -yp,    0)
          + _horiz_wall(c,  0,  L-xp,   -yp,    0)
          + _horiz_wall(c, -xp,    0,    0,   W-yp)
          + _horiz_wall(c,  0,  L-xp,    0,   W-yp)
        )

    elif method == "fanger":
        def _fv(a, b, c):
            return fanger_angle_factor(a, b, c, posture=posture, surface_type="vertical")

        def _fh(a, b, c):
            return fanger_angle_factor(a, b, c, posture=posture, surface_type="horizontal")

        c = xp
        factors["front"] = (
            _fv(yp, bcog, c) + _fv(W-yp, bcog, c)
          + _fv(yp, H-bcog, c) + _fv(W-yp, H-bcog, c)
        )
        c = L - xp
        factors["rear"] = (
            _fv(yp, bcog, c) + _fv(W-yp, bcog, c)
          + _fv(yp, H-bcog, c) + _fv(W-yp, H-bcog, c)
        )
        c = yp
        factors["left"] = (
            _fv(xp, bcog, c) + _fv(L-xp, bcog, c)
          + _fv(xp, H-bcog, c) + _fv(L-xp, H-bcog, c)
        )
        c = W - yp
        factors["right"] = (
            _fv(xp, bcog, c) + _fv(L-xp, bcog, c)
          + _fv(xp, H-bcog, c) + _fv(L-xp, H-bcog, c)
        )
        c = bcog
        factors["floor"] = (
            _fh(xp, yp, c) + _fh(L-xp, yp, c)
          + _fh(xp, W-yp, c) + _fh(L-xp, W-yp, c)
        )
        c = H - bcog
        factors["ceiling"] = (
            _fh(xp, yp, c) + _fh(L-xp, yp, c)
          + _fh(xp, W-yp, c) + _fh(L-xp, W-yp, c)
        )

    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'hottel' or 'fanger'.")

    return factors


def precompute_grid_factors(
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    bcog: float,
    L: float,
    W: float,
    H: float,
    method: str = "hottel",
    posture: str = "seated",
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """Pre-compute enclosure angle factors for every grid point.

    Geometry is fixed, so factors only need to be computed once.

    Args:
        x_pts, y_pts: 1-D grid coordinate arrays [m].
        bcog:  Centre-of-gravity height [m].
        L, W, H: Room dimensions [m].
        method, posture: Passed to compute_enclosure_factors.

    Returns:
        Dict mapping (ix, iy) → {surface: factor}.
    """
    cache: Dict[Tuple[int, int], Dict[str, float]] = {}
    for ix, xp in enumerate(x_pts):
        for iy, yp in enumerate(y_pts):
            cache[(ix, iy)] = compute_enclosure_factors(
                xp, yp, bcog, L, W, H, method=method, posture=posture
            )
    return cache
