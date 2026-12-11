"""
unc_config.py
=============
Uncertainty source definitions for the MRT/PMV pipeline.

Each UncertaintySource specifies the probability distribution and magnitude
of one input uncertainty.  These follow GUM (JCGM 100:2008) conventions:

  - Type B, rectangular (uniform):  u = half_width / sqrt(3)
  - Type B, normal:                 u = half_width  (already 1-sigma)

All values are based on:
  - MLX90640 datasheet (sensor accuracy, NETD)
  - Published emissivity tables (Incropera, ASHRAE Fundamentals)
  - ISO 7730 assumptions (clothing insulation range)
  - Experimental room characterisation

Maps to: Section 2.9 of the journal manuscript.
"""

from dataclasses import dataclass
from typing import Literal, Dict, Tuple


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UncertaintySource:
    """One uncertainty input for GUM/Monte-Carlo propagation.

    Attributes
    ----------
    name         : Machine-readable identifier.
    label        : Short human label for Pareto charts and tables.
    distribution : "uniform" (rectangular) or "normal" (Gaussian).
    half_width   : Half-width a for uniform; 1-sigma for normal [SI unit].
    unit         : Physical unit string (display only).
    description  : Free-text description.
    """
    name: str
    label: str
    distribution: Literal["uniform", "normal"]
    half_width: float
    unit: str
    description: str

    @property
    def std_uncertainty(self) -> float:
        """Standard uncertainty u(x) per GUM Table B.1.

        Returns
        -------
        u : Standard uncertainty in the same unit as half_width.
        """
        import math
        if self.distribution == "uniform":
            return self.half_width / math.sqrt(3.0)
        return self.half_width   # already 1-sigma for normal


# ---------------------------------------------------------------------------
# All uncertainty sources (8 inputs)
# ---------------------------------------------------------------------------

UNCERTAINTY_SOURCES: Dict[str, UncertaintySource] = {

    # -- IR sensor ----------------------------------------------------------
    "sensor_bias": UncertaintySource(
        name="sensor_bias",
        label="Sensor bias",
        distribution="uniform",
        half_width=1.5,
        unit="°C",
        description=(
            "MLX90640 frame-level systematic calibration bias.  "
            "Datasheet typical accuracy ±1 °C, maximum deviation ±1.5 °C "
            "(non-uniform zones 0–100 °C).  Conservative worst-case "
            "half-width adopted.  Modelled as rectangular: same offset "
            "added to every pixel."
        ),
    ),

    "sensor_noise": UncertaintySource(
        name="sensor_noise",
        label="Pixel noise",
        distribution="normal",
        half_width=0.05,
        unit="°C",
        description=(
            "MLX90640 pixel-to-pixel noise.  NETD ≈ 0.1 K (datasheet) → "
            "σ = 0.05 K per pixel.  When averaged over N_pix pixels of one "
            "surface the effective noise reduces by 1/√N_pix."
        ),
    ),

    # -- Emissivity / reflected temperature --------------------------------
    "emissivity_glass": UncertaintySource(
        name="emissivity_glass",
        label="ε glass",
        distribution="uniform",
        half_width=0.02,
        unit="–",
        description=(
            "Glazed-wall longwave emissivity.  Literature range 0.88–0.92 "
            "(clear float glass, Incropera Table 12.1).  "
            "Nominal ε = 0.90, half-width 0.02."
        ),
    ),

    "emissivity_wall": UncertaintySource(
        name="emissivity_wall",
        label="ε walls/floor/ceiling",
        distribution="uniform",
        half_width=0.025,
        unit="–",
        description=(
            "Plaster, floor and ceiling emissivity.  Literature range "
            "0.905–0.955 (painted plaster / vinyl / suspended tile, "
            "Incropera Table 12.1).  Nominal ε = 0.93, half-width 0.025."
        ),
    ),

    "reflected_temp": UncertaintySource(
        name="reflected_temp",
        label="T_ref",
        distribution="uniform",
        half_width=5.0,
        unit="°C",
        description=(
            "Effective reflected ambient temperature used in the "
            "Stefan-Boltzmann emissivity correction.  Assumed 22 ± 5 °C "
            "based on typical indoor conditions.  Rectangular distribution."
        ),
    ),

    # -- Occupant parameters -----------------------------------------------
    "clothing": UncertaintySource(
        name="clothing",
        label="I_cl",
        distribution="uniform",
        half_width=0.10,
        unit="clo",
        description=(
            "Clothing insulation uncertainty.  ASHRAE 55:2023 reports "
            "a ±0.1 clo typical estimation error for ensemble insulation.  "
            "Affects both seated (0.65 clo) and standing (0.50 clo) models."
        ),
    ),

    # -- Air measurements (spatial uniformity) -----------------------------
    "air_temp_spatial": UncertaintySource(
        name="air_temp_spatial",
        label="T_air spatial",
        distribution="normal",
        half_width=0.25,
        unit="°C",
        description=(
            "Spatial non-uniformity of air temperature.  The station "
            "measures at one point; vertical/horizontal gradients in a "
            "3.6 × 6.3 m room are typically < 0.5 °C (ISO 7730 A.3).  "
            "Modelled as Normal with σ = 0.25 °C (→ 95 % CI ≈ ±0.5 °C)."
        ),
    ),

    "rh_spatial": UncertaintySource(
        name="rh_spatial",
        label="RH spatial",
        distribution="normal",
        half_width=2.5,
        unit="%",
        description=(
            "Spatial non-uniformity of relative humidity.  Typical "
            "indoor RH gradients < 5 % (ASHRAE 55 commentary).  "
            "Modelled as Normal with σ = 2.5 % (→ 95 % CI ≈ ±5 %)."
        ),
    ),
}


# ---------------------------------------------------------------------------
# Nominal emissivity values and T_ref
# ---------------------------------------------------------------------------

EMISSIVITY_NOMINAL: Dict[str, Tuple[float, UncertaintySource]] = {
    "front":   (0.90, UNCERTAINTY_SOURCES["emissivity_glass"]),
    "rear":    (0.93, UNCERTAINTY_SOURCES["emissivity_wall"]),
    "left":    (0.93, UNCERTAINTY_SOURCES["emissivity_wall"]),
    "right":   (0.93, UNCERTAINTY_SOURCES["emissivity_wall"]),
    "floor":   (0.93, UNCERTAINTY_SOURCES["emissivity_wall"]),
    "ceiling": (0.93, UNCERTAINTY_SOURCES["emissivity_wall"]),
}

T_REF_NOMINAL: float = 22.0   # °C — nominal reflected temperature

SURFACE_ORDER = ["front", "rear", "left", "right", "floor", "ceiling"]
