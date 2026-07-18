"""Sensor position sensitivity analysis.

Computational "what-if" experiment: evaluate how MRT/PMV at the room
centre changes when the sensor is mounted at alternative positions.

Alternative positions tested:
- Height:  z = 1.10 m (eye level), 1.70 m (near ceiling)
- Lateral: y = 2.00 m, 4.30 m (vs. centre 3.15 m)
- Depth:   x = 3.30 m, 3.90 m (vs. 3.60 m)

For each position, raycasting is re-run on the same IR frames to extract
surface temperatures from the new viewing frustum, then MRT/PMV is
recomputed at the room centre.

Note: This is computationally expensive (6 positions × 670 frames).
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..config import RoomGeometry, SensorConfig, GridConfig, PostureConfig, room, sensor, grid, KELVIN
from ..raycasting import compute_label_matrix, build_enclosure_temps
from ..view_factor import compute_enclosure_factors
from ..mrt_engine import compute_mrt_point
from ..pmv_model import compute_pmv

logger = logging.getLogger(__name__)

SURFACES = ["front", "rear", "left", "right", "floor", "ceiling"]

# Default alternative positions (relative to nominal sensor.x=3.60, y=3.15, z=1.40)
ALT_POSITIONS: List[Tuple[str, float, float, float]] = [
    ("nominal",           3.60, 3.15, 1.40),
    ("height_low",        3.60, 3.15, 1.10),   # eye level
    ("height_high",       3.60, 3.15, 1.70),   # near ceiling
    ("lateral_left",      3.60, 2.00, 1.40),   # 1.15 m left of centre
    ("lateral_right",     3.60, 4.30, 1.40),   # 1.15 m right of centre
    ("depth_forward",     3.30, 3.15, 1.40),   # 0.30 m closer to glazed wall
    ("depth_rear",        3.90, 3.15, 1.40),   # 0.30 m further from glazed wall
]


def run_position_sweep(
    ir_frames: np.ndarray,
    combined_df: pd.DataFrame,
    posture: PostureConfig,
    positions: List[Tuple[str, float, float, float]] = None,
    subsample: int = None,
) -> Dict[str, Dict]:
    """Run sensor-position sensitivity sweep.

    Args:
        ir_frames:   IR frames array (N, 24, 32).
        combined_df: Aligned station DataFrame.
        posture:     Posture configuration.
        positions:   List of (label, x, y, z) tuples.
        subsample:   If set, only analyse first N frames (for quick tests).

    Returns:
        Dict {position_label → {'pmv': array, 'mrt': array, 'surface_temps': array}}.
    """
    if positions is None:
        positions = ALT_POSITIONS

    N = len(ir_frames) if subsample is None else min(subsample, len(ir_frames))
    ta_arr = combined_df["T_air"].to_numpy(dtype=np.float64)[:N]
    rh_arr = combined_df["RH"].to_numpy(dtype=np.float64)[:N]
    va_arr = combined_df.get("Va_used", combined_df.get("Va_measured", pd.Series([posture.va] * len(combined_df)))).to_numpy(dtype=np.float64)[:N]
    t_rear_arr = combined_df["T_rear"].to_numpy(dtype=np.float64)[:N]

    # Centre angle factors (static — depend on occupant, not sensor)
    cx = float(grid.x_pts[grid.centre_xi])
    cy = float(grid.y_pts[grid.centre_yi])
    factors = compute_enclosure_factors(
        cx, cy, posture.bcog, room.L, room.W, room.H,
        method="hottel", posture=posture.name,
    )

    results = {}
    for label, sx, sy, sz in positions:
        logger.info("Position '%s' — sensor at (%.2f, %.2f, %.2f)", label, sx, sy, sz)

        # Re-configure sensor for this position
        alt_sensor = SensorConfig(
            x=sx, y=sy, z=sz,
            n_rows=sensor.n_rows, n_cols=sensor.n_cols,
            fov_h_deg=sensor.fov_h_deg, fov_v_deg=sensor.fov_v_deg,
        )

        # Re-run raycasting with new sensor config
        labels = compute_label_matrix(room, alt_sensor)

        mrt_arr = np.empty(N, dtype=np.float64)
        pmv_arr = np.empty(N, dtype=np.float64)
        surf_arr = np.empty((N, 6), dtype=np.float64)

        for i in range(N):
            frame = ir_frames[i]
            surf_temps = build_enclosure_temps(frame, labels, float(t_rear_arr[i]))
            for j, s in enumerate(SURFACES):
                surf_arr[i, j] = surf_temps.get(s, np.nan)

            mrt_arr[i] = compute_mrt_point(surf_temps, factors)
            pmv_arr[i] = compute_pmv(
                ta=ta_arr[i], mrt=mrt_arr[i],
                va=va_arr[i], rh=rh_arr[i],
                icl=posture.icl, met=posture.met,
            )

        results[label] = {
            "pmv": pmv_arr,
            "mrt": mrt_arr,
            "surface_temps": surf_arr,
        }

    return results


def compute_position_differences(
    sweep_results: Dict[str, Dict],
    reference_label: str = "nominal",
) -> pd.DataFrame:
    """Compute mean absolute PMV difference vs. reference position.

    Args:
        sweep_results: Output from run_position_sweep().
        reference_label: Label of the reference position.

    Returns:
        DataFrame with columns: Position, mean_dPMV, max_dPMV, mean_dMRT.
    """
    ref = sweep_results[reference_label]
    ref_pmv = ref["pmv"]
    ref_mrt = ref["mrt"]

    rows = []
    for label, data in sweep_results.items():
        if label == reference_label:
            continue
        d_pmv = data["pmv"] - ref_pmv
        d_mrt = data["mrt"] - ref_mrt
        rows.append({
            "Position":      label,
            "mean_dPMV":     round(float(np.nanmean(np.abs(d_pmv))), 4),
            "max_dPMV":      round(float(np.nanmax(np.abs(d_pmv))), 4),
            "mean_dMRT":     round(float(np.nanmean(np.abs(d_mrt))), 4),
            "max_dMRT":      round(float(np.nanmax(np.abs(d_mrt))), 4),
        })

    return pd.DataFrame(rows)
