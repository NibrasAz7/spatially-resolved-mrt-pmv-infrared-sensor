"""
config.py
=========
All physical constants, room geometry, sensor parameters, grid definitions,
and occupant assumptions for the MRT/PMV replication pipeline.

Maps to: Section 2 (Materials and Methods) of the paper.
"""

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
OUTPUTS      = PROJECT_ROOT / "outputs"
FIGURES_DIR  = OUTPUTS / "figures"
TABLES_DIR   = OUTPUTS / "tables"

IR_CSV       = DATA_RAW / "ir_frames.csv"
STATION_XLSX = DATA_RAW / "station_data.xlsx"
TC_CSV       = DATA_RAW / "thermocouple.csv"

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Room geometry  (Section 2.1 / Fig. 1)
# ---------------------------------------------------------------------------
@dataclass
class RoomGeometry:
    """Interior dimensions of the experimental room."""
    L: float = 3.60    # depth: glazed wall (x=0) to sensor wall (x=L)  [m]
    W: float = 6.30    # total width (y direction)                        [m]
    W_glass: float = 5.50   # glazed-wall span (y in [0, W_glass])       [m]
    W_pillar: float = 0.80  # pillar width  (y in [W_glass, W])          [m]
    D_pillar: float = 0.30  # pillar depth (x in [0, D_pillar])          [m]
    H: float = 2.90    # room height (z in [0, H])                       [m]

    # Convenience
    @property
    def W_right(self) -> float:
        """y-coordinate of right side wall."""
        return self.W

    @property
    def y_pillar_junction(self) -> float:
        """y-coordinate of the glazed/pillar junction."""
        return self.W_glass


# ---------------------------------------------------------------------------
# Sensor parameters  (Section 2.2)
# ---------------------------------------------------------------------------
@dataclass
class SensorConfig:
    """MLX90640 sensor placement and intrinsic parameters."""
    # Sensor position in room coordinates: (x, y, z)
    x: float = 3.60   # sensor wall (opposite to glazed wall)  [m]
    y: float = 3.15   # centred on the 6.30 m wall             [m]
    z: float = 1.40   # height above floor                     [m]

    # Array size
    n_rows: int = 24
    n_cols: int = 32
    n_pixels: int = 768  # 24 * 32

    # Field of view  (Eq. 3 in paper)
    fov_h_deg: float = 110.0   # horizontal FOV [°]
    fov_v_deg: float = 75.0    # vertical FOV   [°]

    @property
    def fov_h(self) -> float:
        return np.radians(self.fov_h_deg)

    @property
    def fov_v(self) -> float:
        return np.radians(self.fov_v_deg)

    @property
    def f_h(self) -> float:
        """Horizontal focal length in pixels (Eq. 3)."""
        return self.n_cols / (2.0 * np.tan(self.fov_h / 2.0))

    @property
    def f_v(self) -> float:
        """Vertical focal length in pixels (Eq. 3)."""
        return self.n_rows / (2.0 * np.tan(self.fov_v / 2.0))


# ---------------------------------------------------------------------------
# Surface labels (raycasting output)
# ---------------------------------------------------------------------------
SURFACE_LABELS = {
    0: "background",
    1: "glazed_wall",      # x=0, y in [0, W_glass]
    2: "pillar_front",     # x=0, y in [W_glass, W]
    3: "pillar_side",      # y=W_glass, x in [0, D_pillar]
    4: "left_wall",        # y=0
    5: "right_wall",       # y=W
    6: "floor",            # z=0
    7: "ceiling",          # z=H
}

# Composite enclosure surfaces (paper Section 2.3)
COMPOSITE_MAP = {
    "front":   [1, 3],   # glazed_wall + pillar_side
    "left":    [4],      # left wall (y=0)
    "right":   [2, 5],   # pillar_front + right wall
    "floor":   [6],
    "ceiling": [7],
    # "rear" comes from thermocouples, not IR pixels
}


# ---------------------------------------------------------------------------
# Spatial evaluation grid  (Section 2.6)
# ---------------------------------------------------------------------------
@dataclass
class GridConfig:
    """35 x 62 evaluation grid at 0.1 m spacing."""
    dx: float = 0.10   # grid spacing in x (depth)  [m]
    dy: float = 0.10   # grid spacing in y (width)  [m]
    x_min: float = 0.10
    x_max: float = 3.50   # 35 points
    y_min: float = 0.10
    y_max: float = 6.20   # 62 points

    @property
    def x_pts(self) -> np.ndarray:
        return np.arange(self.x_min, self.x_max + 1e-9, self.dx)

    @property
    def y_pts(self) -> np.ndarray:
        return np.arange(self.y_min, self.y_max + 1e-9, self.dy)

    @property
    def nx(self) -> int:
        return len(self.x_pts)

    @property
    def ny(self) -> int:
        return len(self.y_pts)

    @property
    def meshgrid(self):
        return np.meshgrid(self.x_pts, self.y_pts, indexing="ij")

    # Room-centre index (for validation against station at room centre)
    @property
    def centre_xi(self) -> int:
        return int(np.argmin(np.abs(self.x_pts - 1.80)))

    @property
    def centre_yi(self) -> int:
        return int(np.argmin(np.abs(self.y_pts - 3.15)))


# ---------------------------------------------------------------------------
# Occupant posture configurations  (Section 2.6)
# ---------------------------------------------------------------------------
@dataclass
class PostureConfig:
    """Thermal comfort parameters for one occupant posture."""
    name: str
    bcog: float    # centre-of-gravity height [m]
    icl: float     # clothing insulation [clo]
    met: float     # metabolic rate [met]
    va: float      # air velocity [m/s]

POSTURES = {
    "seated": PostureConfig(
        name="seated",
        bcog=0.60,
        icl=0.70,    # Aligned with ground-truth station references (0.70 clo)
        met=1.2,
        va=0.01,    # Aligned with ground-truth station references (0.01 m/s)
    ),
    "standing": PostureConfig(
        name="standing",
        bcog=1.10,
        icl=0.70,    # Aligned with ground-truth station references (0.70 clo)
        met=1.2,
        va=0.01,    # Aligned with ground-truth station references (0.01 m/s)
    ),
}


# ---------------------------------------------------------------------------
# Calibration parameters  (Section 2.7)
# ---------------------------------------------------------------------------
CALIBRATION_SPLIT = 0.70    # fraction used for calibration (standing model)
# MBE derived from calibration set: PMV_cal = PMV_raw + |MBE_cal|
# (computed at runtime; expected value ≈ +0.469 for standing)


# ---------------------------------------------------------------------------
# Measurement campaign timestamps  (Section 2.4)
# ---------------------------------------------------------------------------
import pandas as pd

CAMPAIGN_START = pd.Timestamp("2024-09-23 13:00:00")
SAMPLE_INTERVAL_MIN = 15      # minutes between acquisitions
N_FRAMES = 670                # total IR frames acquired


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
SIGMA = 5.670374419e-8   # Stefan-Boltzmann constant [W m⁻² K⁻⁴]
KELVIN = 273.15          # 0 °C in Kelvin


# ---------------------------------------------------------------------------
# Default singletons (used throughout pipeline)
# ---------------------------------------------------------------------------
room    = RoomGeometry()
sensor  = SensorConfig()
grid    = GridConfig()
