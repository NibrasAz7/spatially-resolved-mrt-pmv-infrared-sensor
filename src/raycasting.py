"""
raycasting.py
=============
Pinhole camera model for the MLX90640 sensor and ray-surface intersection
against the 7 bounding surfaces of the room.

Implements the surface segmentation described in Section 2.3 of the paper:
  - Focal lengths (Eq. 3)
  - Per-pixel ray direction
  - Depth-buffer occlusion resolution
  - Integer label matrix S ∈ Z^{24×32}

Surface labels  (see config.SURFACE_LABELS):
  0 background | 1 glazed_wall | 2 pillar_front | 3 pillar_side
  4 left_wall  | 5 right_wall  | 6 floor        | 7 ceiling
"""

import numpy as np
import logging
from typing import Dict, Tuple

from .config import RoomGeometry, SensorConfig, SURFACE_LABELS, room, sensor

logger = logging.getLogger(__name__)

_INF = 1e9   # sentinel for "no intersection"


# ---------------------------------------------------------------------------
# Ray generation (Eq. 1-3 of paper)
# ---------------------------------------------------------------------------

def compute_pixel_rays(sen: SensorConfig = sensor) -> np.ndarray:
    """Compute unit ray directions for each pixel in the sensor frame.

    Uses a pinhole camera model with focal lengths derived from the FOV
    (Eq. 3).  Row 0 = top of frame, Col 0 = left of frame.

    Args:
        sen: SensorConfig instance.

    Returns:
        rays: ndarray of shape (24, 32, 3) in sensor-local coordinates
              where +x points toward the glazed wall, +y is right, +z is up.
    """
    # Pixel centre coordinates in sensor frame (u: column, v: row)
    # u=0 → leftmost column, v=0 → top row
    u = np.arange(sen.n_cols, dtype=np.float64)  # 0..31
    v = np.arange(sen.n_rows, dtype=np.float64)  # 0..23

    # Horizontal angle: left (negative) to right (positive)
    # Vertical angle: top (positive) to bottom (negative), row 0 = top
    alpha_h = np.arctan((u - (sen.n_cols - 1) / 2.0) / sen.f_h)
    alpha_v = np.arctan(((sen.n_rows - 1) / 2.0 - v) / sen.f_v)

    AH, AV = np.meshgrid(alpha_h, alpha_v)   # (24, 32)

    # Ray direction: sensor looks in the -x direction (toward glazed wall)
    # x component: negative (toward glazed wall at lower x)
    # y component: from horizontal angle
    # z component: from vertical angle
    rx = -np.ones((sen.n_rows, sen.n_cols), dtype=np.float64)
    ry =  np.tan(AH)
    rz =  np.tan(AV)

    rays = np.stack([rx, ry, rz], axis=-1)  # (24, 32, 3)
    # Normalise
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    rays /= norms
    return rays


# ---------------------------------------------------------------------------
# Ray-plane intersection helpers
# ---------------------------------------------------------------------------

def _ray_plane_t(origin: np.ndarray, ray: np.ndarray,
                 axis: int, value: float) -> float:
    """Parametric t where ray crosses an axis-aligned plane.

    Args:
        origin: (3,) ray origin.
        ray:    (3,) normalised ray direction.
        axis:   0=x, 1=y, 2=z.
        value:  Plane coordinate on that axis.

    Returns:
        t > 0 if intersection is in front of origin, else _INF.
    """
    d = ray[axis]
    if abs(d) < 1e-12:
        return _INF
    t = (value - origin[axis]) / d
    return t if t > 1e-6 else _INF


def _hit_point(origin: np.ndarray, ray: np.ndarray, t: float) -> np.ndarray:
    return origin + t * ray


# ---------------------------------------------------------------------------
# Surface intersection (vectorised)
# ---------------------------------------------------------------------------

def _intersect_all(
    origins: np.ndarray,   # (N, 3)
    rays: np.ndarray,      # (N, 3)
    rm: RoomGeometry,
) -> Tuple[np.ndarray, np.ndarray]:
    """Intersect N rays against all 7 room surfaces.

    Returns:
        labels: (N,) integer surface labels (0 = background).
        depths: (N,) parametric distances to the hit surface.
    """
    N = origins.shape[0]
    best_t = np.full(N, _INF)
    best_label = np.zeros(N, dtype=np.int32)

    def update(t_arr: np.ndarray, label: int, mask: np.ndarray):
        """Update depth buffer where new hit is closer."""
        improve = mask & (t_arr < best_t)
        best_t[improve] = t_arr[improve]
        best_label[improve] = label

    # ---- Surface 1: glazed wall  x=0, y∈[0, W_glass], z∈[0, H] ----
    t1 = np.where(np.abs(rays[:, 0]) > 1e-12,
                  (0.0 - origins[:, 0]) / rays[:, 0], _INF)
    t1 = np.where(t1 > 1e-6, t1, _INF)
    p1 = origins + t1[:, None] * rays
    m1 = (t1 < _INF) & (p1[:, 1] >= 0) & (p1[:, 1] <= rm.W_glass) \
                      & (p1[:, 2] >= 0) & (p1[:, 2] <= rm.H)
    update(t1, 1, m1)

    # ---- Surface 2: pillar front face  x=0, y∈[W_glass, W], z∈[0, H] ----
    m2 = (t1 < _INF) & (p1[:, 1] > rm.W_glass) & (p1[:, 1] <= rm.W) \
                      & (p1[:, 2] >= 0) & (p1[:, 2] <= rm.H)
    update(t1, 2, m2)

    # ---- Surface 3: pillar side face  y=W_glass, x∈[0, D_pillar], z∈[0, H] ----
    t3 = np.where(np.abs(rays[:, 1]) > 1e-12,
                  (rm.W_glass - origins[:, 1]) / rays[:, 1], _INF)
    t3 = np.where(t3 > 1e-6, t3, _INF)
    p3 = origins + t3[:, None] * rays
    m3 = (t3 < _INF) & (p3[:, 0] >= 0) & (p3[:, 0] <= rm.D_pillar) \
                      & (p3[:, 2] >= 0) & (p3[:, 2] <= rm.H)
    update(t3, 3, m3)

    # ---- Surface 4: left wall  y=0, x∈[0, L], z∈[0, H] ----
    t4 = np.where(np.abs(rays[:, 1]) > 1e-12,
                  (0.0 - origins[:, 1]) / rays[:, 1], _INF)
    t4 = np.where(t4 > 1e-6, t4, _INF)
    p4 = origins + t4[:, None] * rays
    m4 = (t4 < _INF) & (p4[:, 0] >= 0) & (p4[:, 0] <= rm.L) \
                      & (p4[:, 2] >= 0) & (p4[:, 2] <= rm.H)
    update(t4, 4, m4)

    # ---- Surface 5: right wall  y=W, x∈[0, L], z∈[0, H] ----
    t5 = np.where(np.abs(rays[:, 1]) > 1e-12,
                  (rm.W - origins[:, 1]) / rays[:, 1], _INF)
    t5 = np.where(t5 > 1e-6, t5, _INF)
    p5 = origins + t5[:, None] * rays
    m5 = (t5 < _INF) & (p5[:, 0] >= 0) & (p5[:, 0] <= rm.L) \
                      & (p5[:, 2] >= 0) & (p5[:, 2] <= rm.H)
    update(t5, 5, m5)

    # ---- Surface 6: floor  z=0 ----
    t6 = np.where(np.abs(rays[:, 2]) > 1e-12,
                  (0.0 - origins[:, 2]) / rays[:, 2], _INF)
    t6 = np.where(t6 > 1e-6, t6, _INF)
    p6 = origins + t6[:, None] * rays
    m6 = (t6 < _INF) & (p6[:, 0] >= 0) & (p6[:, 0] <= rm.L) \
                      & (p6[:, 1] >= 0) & (p6[:, 1] <= rm.W)
    update(t6, 6, m6)

    # ---- Surface 7: ceiling  z=H ----
    t7 = np.where(np.abs(rays[:, 2]) > 1e-12,
                  (rm.H - origins[:, 2]) / rays[:, 2], _INF)
    t7 = np.where(t7 > 1e-6, t7, _INF)
    p7 = origins + t7[:, None] * rays
    m7 = (t7 < _INF) & (p7[:, 0] >= 0) & (p7[:, 0] <= rm.L) \
                      & (p7[:, 1] >= 0) & (p7[:, 1] <= rm.W)
    update(t7, 7, m7)

    return best_label, best_t


def compute_label_matrix(
    rm: RoomGeometry = room,
    sen: SensorConfig = sensor,
) -> np.ndarray:
    """Compute the pixel→surface label matrix S ∈ Z^{24×32}.

    Each pixel (i, j) gets the label of the closest room surface
    intersected by its ray.  Label 0 = background (no hit).

    Args:
        rm: RoomGeometry instance.
        sen: SensorConfig instance.

    Returns:
        labels: ndarray of shape (24, 32), dtype int32.
    """
    rays = compute_pixel_rays(sen)          # (24, 32, 3)
    origin = np.array([sen.x, sen.y, sen.z])

    rays_flat = rays.reshape(-1, 3)         # (768, 3)
    origins_flat = np.broadcast_to(origin, rays_flat.shape).copy()

    labels_flat, _ = _intersect_all(origins_flat, rays_flat, rm)
    labels = labels_flat.reshape(sen.n_rows, sen.n_cols)

    unique, counts = np.unique(labels, return_counts=True)
    for lbl, cnt in zip(unique, counts):
        name = SURFACE_LABELS.get(lbl, "?")
        logger.debug("Surface %-15s: %3d pixels", name, cnt)

    return labels.astype(np.int32)


# ---------------------------------------------------------------------------
# Surface temperature extraction
# ---------------------------------------------------------------------------

def extract_surface_temps(
    frame: np.ndarray,
    labels: np.ndarray,
) -> Dict[int, float]:
    """Compute mean temperature for each surface label in one IR frame.

    Args:
        frame:  (24, 32) pixel temperatures in °C.
        labels: (24, 32) integer surface labels from compute_label_matrix.

    Returns:
        Dict mapping surface label → mean temperature [°C].
        Only includes labels with at least one pixel.
    """
    temps: Dict[int, float] = {}
    for lbl in range(1, 8):
        mask = labels == lbl
        if mask.any():
            temps[lbl] = float(frame[mask].mean())
    return temps


def build_enclosure_temps(
    frame: np.ndarray,
    labels: np.ndarray,
    T_rear: float,
) -> Dict[str, float]:
    """Build the six enclosure surface temperatures from one IR frame.

    Composite surfaces (paper Section 2.3):
      front   = mean(glazed_wall [1], pillar_side [3])
      left    = mean(left_wall [4])
      right   = mean(pillar_front [2], right_wall [5])
      floor   = mean(floor [6])
      ceiling = mean(ceiling [7])
      rear    = from thermocouple

    Args:
        frame:   (24, 32) IR pixel temperatures [°C].
        labels:  (24, 32) surface label matrix.
        T_rear:  Rear-wall temperature from thermocouple [°C].

    Returns:
        Dict with keys: front, rear, left, right, floor, ceiling → °C.
    """
    raw = extract_surface_temps(frame, labels)

    def composite(*lbls: int) -> float:
        vals = [raw[l] for l in lbls if l in raw]
        return float(np.mean(vals)) if vals else float(np.nanmean(frame))

    return {
        "front":   composite(1, 3),   # glazed_wall + pillar_side
        "rear":    T_rear,
        "left":    composite(4),      # left wall
        "right":   composite(2, 5),   # pillar_front + right wall
        "floor":   composite(6),
        "ceiling": composite(7),
    }
