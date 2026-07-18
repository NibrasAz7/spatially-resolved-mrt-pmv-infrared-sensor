"""
data_loader.py
==============
Loads and aligns the three raw data sources:

  1. IR frames CSV  – 670 frames x 768 pixel temperatures (np.float64 format).
  2. Station Excel  – 669 rows: Ta, Tg, RH, Va, on-board PMV/PPD, thermocouples.
  3. Thermocouple CSV – 670 rows, two rear-wall channels.

All device clocks were wrong during acquisition; timestamps are reconstructed
starting from 2024-09-23T13:00 at 15-min intervals (Section 2.4).

Maps to: Section 2.4 of the paper.
"""

import re
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

from .config import (
    IR_CSV, STATION_XLSX, TC_CSV,
    CAMPAIGN_START, SAMPLE_INTERVAL_MIN, N_FRAMES,
    KELVIN,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Timestamp reconstruction
# ---------------------------------------------------------------------------

def build_timestamps(n: int = N_FRAMES,
                     start: pd.Timestamp = CAMPAIGN_START,
                     freq_min: int = SAMPLE_INTERVAL_MIN) -> pd.DatetimeIndex:
    """Reconstruct campaign timestamps from known start and interval.

    Args:
        n: Number of frames / rows.
        start: Campaign start timestamp (2024-09-23T13:00).
        freq_min: Acquisition interval in minutes.

    Returns:
        DatetimeIndex of length n.
    """
    return pd.date_range(start=start, periods=n, freq=f"{freq_min}min")


# ---------------------------------------------------------------------------
# IR sensor frames
# ---------------------------------------------------------------------------

def load_ir_frames(path: Path = IR_CSV) -> np.ndarray:
    """Load raw IR thermal frames from CSV.

    Each row encodes 768 temperature values in ``np.float64(value)`` format.
    Parses with a regex and reshapes to (24, 32) per frame.

    Args:
        path: Path to ir_frames.csv.

    Returns:
        Array of shape (N_frames, 24, 32) in degrees Celsius.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If no valid 768-token rows are found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"IR frames CSV not found: {path}")

    pattern = re.compile(r"np\.float64\(([-+]?\d*\.?\d+(?:[eE][+-]?\d+)?)\)")
    frames = []

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            tokens = pattern.findall(line)
            if len(tokens) == 768:
                frame = np.array([float(t) for t in tokens], dtype=np.float32)
                frames.append(frame.reshape(24, 32))
            elif tokens:
                logger.debug("Line %d: found %d tokens (skipped)", lineno, len(tokens))

    if not frames:
        raise ValueError(f"No valid 768-token rows found in {path}")

    arr = np.array(frames, dtype=np.float32)  # (N, 24, 32)
    logger.info("Loaded %d IR frames from %s", len(arr), path)
    return arr


# ---------------------------------------------------------------------------
# Station data (HD32.1 microclimate station + thermocouples in Excel)
# ---------------------------------------------------------------------------

_STATION_COL_MAP = {
    "Data e ora":          "timestamp_raw",
    "Tw (°C)":             "T_wb",
    "Tg (°C)":             "T_globe",
    "Ta (°C)":             "T_air",
    "Pr (hPa)":            "pressure",
    "RH (%)":              "RH",
    "Va misurata (m/s)":   "Va_measured",
    "Tr (°C)":             "T_rad_station",
    "PMV (,)":             "PMV_station",
    "PPD (%)":             "PPD_station",
    "Tmw1 (°C)":           "T_wall1",
    "Tmw2 (°C)":           "T_wall2",
    "Tmw3 (°C)":           "T_wall3",
    "Tmw4 (°C)":           "T_wall4",
    "Tmw5 (°C)":           "T_wall5",
    "Tmc (°C)":            "T_wall_mean",
    "PMV":                 "PMV_computed",
    "Tr(°C)":              "T_rad_computed",
    "Va utilizzata (m/s)": "Va_used",
    "MET":                 "MET",
    "clo":                 "clo",
}


def load_station_data(path: Path = STATION_XLSX) -> pd.DataFrame:
    """Load the HD32.1 microclimate station data from Excel.

    The Excel workbook (Foglio1) has a merged header in row 0 (section labels)
    and column names in row 1.  Data starts at row 2.

    Args:
        path: Path to station_data.xlsx.

    Returns:
        DataFrame with named columns and reconstructed timestamps as index.
        Shape: (<=670, n_cols).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Station Excel not found: {path}")

    df = pd.read_excel(path, header=1, dtype=str)
    df = df.rename(columns=_STATION_COL_MAP)

    # Keep only mapped columns that exist
    keep = [c for c in _STATION_COL_MAP.values() if c in df.columns]
    df = df[keep].copy()

    # Convert numeric columns (coerce bad values → NaN)
    numeric = [c for c in keep if c != "timestamp_raw"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")

    # Drop rows where station PMV is completely missing
    df = df.dropna(subset=["PMV_station"]).reset_index(drop=True)

    # Reconstruct index-aligned timestamps (device clock was wrong)
    ts = build_timestamps(len(df))
    df.index = ts

    # Derived: rear-wall temperature from thermocouples Tmw1 + Tmw2 average
    tc_cols = [c for c in ["T_wall1", "T_wall2"] if c in df.columns]
    if tc_cols:
        df["T_rear_wall"] = df[tc_cols].mean(axis=1)
    else:
        logger.warning("Rear-wall thermocouple columns not found; T_rear_wall set to NaN")
        df["T_rear_wall"] = np.nan

    logger.info("Loaded station data: %d rows from %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Raw thermocouple CSV
# ---------------------------------------------------------------------------

def load_thermocouple(path: Path = TC_CSV) -> pd.DataFrame:
    """Load the raw two-channel thermocouple CSV (rear wall).

    Columns: Sweep #, Time, Chan 101 (C), Chan 102 (C).
    Device clock was wrong; timestamps are reconstructed.

    Args:
        path: Path to thermocouple.csv.

    Returns:
        DataFrame with columns [T_chan101, T_chan102, T_rear_mean] and
        DatetimeIndex aligned to campaign start.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Thermocouple CSV not found: {path}")

    df = pd.read_csv(path, skiprows=0)
    df.columns = [c.strip() for c in df.columns]

    col_map = {}
    for col in df.columns:
        if "101" in col:
            col_map[col] = "T_chan101"
        elif "102" in col:
            col_map[col] = "T_chan102"
    df = df.rename(columns=col_map)

    num_cols = [c for c in ["T_chan101", "T_chan102"] if c in df.columns]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

    if len(num_cols) == 2:
        df["T_rear_mean"] = df[num_cols].mean(axis=1)
    elif num_cols:
        df["T_rear_mean"] = df[num_cols[0]]
    else:
        df["T_rear_mean"] = np.nan

    df = df[["T_rear_mean"] + num_cols].dropna(subset=["T_rear_mean"]).reset_index(drop=True)
    ts = build_timestamps(len(df))
    df.index = ts

    logger.info("Loaded thermocouple data: %d rows from %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Dataset alignment
# ---------------------------------------------------------------------------

def align_datasets(
    ir_frames: np.ndarray,
    station_df: pd.DataFrame,
    tc_df: pd.DataFrame,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Index-align IR frames with station and thermocouple data.

    Both sources share the same reconstructed DatetimeIndex. Rows where
    station PMV is NaN or where thermocouple temperature is missing are dropped.

    Args:
        ir_frames: Shape (N_ir, 24, 32) – raw IR pixel temps in °C.
        station_df: Station DataFrame with DatetimeIndex.
        tc_df: Thermocouple DataFrame with DatetimeIndex.

    Returns:
        Tuple of:
            - aligned IR frames ndarray, shape (N_aligned, 24, 32)
            - aligned combined DataFrame with station + thermocouple columns

    Note:
        The paper reports n=652 aligned pairs (out of 670 raw frames).
    """
    n_ir = len(ir_frames)
    ts_ir = build_timestamps(n_ir)

    # Build a combined frame (station + thermocouple) on common timestamps
    combined = station_df.copy()

    # Merge thermocouple rear-wall temperature: prefer tc_df over station
    if "T_rear_mean" in tc_df.columns:
        tc_aligned = tc_df["T_rear_mean"].reindex(station_df.index, method="nearest",
                                                    tolerance=pd.Timedelta("8min"))
        combined["T_rear_tc"] = tc_aligned

    # Drop rows with missing critical values
    required = ["PMV_station", "T_air", "RH"]
    combined = combined.dropna(subset=required)

    # Use thermocouple for rear wall; fall back to Tmw1/2 from station
    if "T_rear_tc" in combined.columns:
        combined["T_rear"] = combined["T_rear_tc"].fillna(
            combined.get("T_rear_wall", np.nan)
        )
    else:
        combined["T_rear"] = combined.get("T_rear_wall", np.nan)

    # Align IR frames to combined index
    # IR timestamps are reconstructed identically, so index = integer position
    valid_positions = [
        i for i, t in enumerate(ts_ir[:len(combined)]) if t in combined.index
    ]
    # Fallback: if timestamps don't align perfectly, use positional match
    if len(valid_positions) < len(combined) * 0.5:
        n_align = min(len(ir_frames), len(combined))
        aligned_ir = ir_frames[:n_align]
        combined = combined.iloc[:n_align].copy()
        logger.info(
            "Positional alignment used: %d paired observations", n_align
        )
    else:
        aligned_ir = ir_frames[valid_positions]
        combined = combined.loc[ts_ir[valid_positions]]
        logger.info(
            "Timestamp alignment: %d paired observations", len(aligned_ir)
        )

    combined = combined.reset_index()
    combined.rename(columns={"index": "timestamp"}, inplace=True)

    logger.info(
        "Aligned dataset: %d observations (paper target: 652)", len(aligned_ir)
    )
    return aligned_ir, combined


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_all() -> Tuple[np.ndarray, pd.DataFrame]:
    """Load and align all data sources in one call.

    Returns:
        Tuple of (ir_frames, combined_df) ready for the pipeline.
    """
    ir = load_ir_frames()
    station = load_station_data()
    tc = load_thermocouple()
    return align_datasets(ir, station, tc)
