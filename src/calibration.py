"""
calibration.py
==============
Empirical additive bias correction for the standing occupant PMV model.

The calibration is derived exclusively on the first 70 % of the chronologically
ordered dataset (n_cal = 455) and applied to all subsequent data.

  MBE_cal = mean(PMV_camera_centre - PMV_station)   [Eq. 10]
  PMV_cal = PMV_camera + |MBE_cal|                  [Eq. 11]

Maps to: Section 2.7 of the paper.
Reference values: MBE_cal ≈ -0.469, correction ≈ +0.469.
"""

import numpy as np
import pandas as pd
import logging
from typing import Tuple, Optional

from .config import CALIBRATION_SPLIT, grid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset split
# ---------------------------------------------------------------------------

def chronological_split(
    n: int,
    frac: float = CALIBRATION_SPLIT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split indices chronologically into calibration and validation sets.

    Args:
        n:    Total number of observations.
        frac: Fraction assigned to the calibration set.

    Returns:
        cal_idx: Array of calibration indices.
        val_idx: Array of validation indices.
    """
    n_cal = int(np.round(n * frac))
    cal_idx = np.arange(0, n_cal)
    val_idx = np.arange(n_cal, n)
    logger.info(
        "Chronological split: n_cal=%d (%.0f%%), n_val=%d (%.0f%%)",
        n_cal, frac * 100, len(val_idx), (1 - frac) * 100,
    )
    return cal_idx, val_idx


# ---------------------------------------------------------------------------
# MBE on calibration set (Eq. 10)
# ---------------------------------------------------------------------------

def compute_mbe(
    camera_pmv: np.ndarray,
    station_pmv: np.ndarray,
    cal_idx: np.ndarray,
) -> float:
    """Mean Bias Error on the calibration set.

    MBE_cal = (1/n_cal) * Σ (PMV_camera - PMV_station)

    Args:
        camera_pmv:  Camera-derived PMV at the room centre, shape (N,).
        station_pmv: Reference station PMV, shape (N,).
        cal_idx:     Indices of the calibration subset.

    Returns:
        MBE [PMV units].
    """
    diff = camera_pmv[cal_idx] - station_pmv[cal_idx]
    mbe = float(np.nanmean(diff))
    logger.info("Calibration MBE = %.4f PMV (expected ≈ -0.469)", mbe)
    return mbe


# ---------------------------------------------------------------------------
# Apply additive correction (Eq. 11)
# ---------------------------------------------------------------------------

def apply_correction(
    pmv_field: np.ndarray,
    mbe: float,
) -> np.ndarray:
    """Apply additive correction to a PMV field.

    PMV_cal = PMV_raw + |MBE_cal|

    Note: the correction adds |MBE| regardless of sign, because the standing
    model has a systematic cold bias (negative MBE).

    Args:
        pmv_field: Raw PMV array, any shape.
        mbe:       Mean Bias Error from compute_mbe().

    Returns:
        Corrected PMV array, same shape.
    """
    correction = abs(mbe)
    logger.info("Applying additive correction: +%.4f PMV", correction)
    return pmv_field + correction


# ---------------------------------------------------------------------------
# Full calibration workflow for the standing model
# ---------------------------------------------------------------------------

def calibrate_standing(
    pmv_frames: np.ndarray,
    station_pmv: np.ndarray,
    grd=grid,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """End-to-end calibration for the standing PMV model.

    Steps:
      1. Extract camera PMV at the room centre (xi, yi from grid).
      2. Split into calibration / validation sets.
      3. Compute MBE on calibration set.
      4. Apply additive correction (+|MBE|) to all PMV frames.

    Args:
        pmv_frames:  Raw standing PMV fields, shape (N, nx, ny).
        station_pmv: Station PMV series, shape (N,).
        grd:         GridConfig (to locate room-centre grid point).

    Returns:
        pmv_cal:    Corrected PMV fields, shape (N, nx, ny).
        mbe:        Calibration MBE.
        cal_idx:    Calibration index array.
        val_idx:    Validation index array.
    """
    N = len(pmv_frames)
    xi = grd.centre_xi
    yi = grd.centre_yi

    # Camera PMV at room centre (before correction)
    camera_centre = pmv_frames[:, xi, yi].copy().astype(np.float64)

    cal_idx, val_idx = chronological_split(N)
    mbe = compute_mbe(camera_centre, station_pmv, cal_idx)
    pmv_cal = apply_correction(pmv_frames.copy(), mbe)

    return pmv_cal, mbe, cal_idx, val_idx
