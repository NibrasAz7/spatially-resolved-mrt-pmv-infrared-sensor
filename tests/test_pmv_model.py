"""Tests for pmv_model.py against ISO 7730 reference values."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pytest
from src.pmv_model import compute_pmv, compute_ppd, sat_vapor_pressure


class TestPMV:
    """Validate PMV against known ISO 7730 Annex D reference cases."""

    def test_neutral_conditions(self):
        """At neutral conditions (ISO 7730 comfort), PMV should be near 0."""
        pmv = compute_pmv(ta=22, mrt=22, va=0.1, rh=50, icl=1.0, met=1.2)
        assert abs(pmv) < 0.5, f"Expected PMV near 0, got {pmv:.3f}"

    def test_warm_conditions(self):
        """Warm summer conditions (Ta=28, MRT=26, RH=60) → positive PMV."""
        pmv = compute_pmv(ta=28, mrt=26, va=0.1, rh=60, icl=0.5, met=1.2)
        assert pmv > 0, f"Expected positive PMV in warm conditions, got {pmv:.3f}"

    def test_paper_first_frame(self):
        """Reproduce approximate station PMV from row 0 of Dati acquisiti.xlsx.

        Station values: Ta=26.0, Tg=26.1, RH=59.5, Va=0.0 (→ 0.1), Icl=0.7, Met=1.2
        Station on-board PMV = 0.9.  Camera-computed PMV ≈ 0.908.
        """
        pmv = compute_pmv(ta=26.0, mrt=26.1, va=0.1, rh=59.5, icl=0.7, met=1.2)
        assert 0.7 < pmv < 1.1, f"Expected ~0.9, got {pmv:.3f}"

    def test_ppd_monotone(self):
        """PPD is minimal near PMV=0 and increases for |PMV|>0."""
        pmv0 = compute_ppd(0.0)
        pmv1 = compute_ppd(1.0)
        pmv2 = compute_ppd(2.0)
        assert pmv0 < pmv1 < pmv2
        assert abs(pmv0 - 5.0) < 1.0, f"PPD at PMV=0 should be ~5%, got {pmv0:.2f}%"

    def test_sat_vapor_pressure(self):
        """Saturated vapor pressure at 20°C ≈ 2338 Pa."""
        pws = sat_vapor_pressure(20.0)
        assert abs(pws - 2338) < 50, f"pws(20°C) expected ~2338 Pa, got {pws:.0f}"

    def test_pmv_clipped(self):
        """PMV should be clipped to [-3.5, +3.5]."""
        pmv_hot  = compute_pmv(ta=50, mrt=50, va=0.0, rh=0, icl=1.5, met=4.0)
        pmv_cold = compute_pmv(ta=0,  mrt=0,  va=2.0, rh=0, icl=0.0, met=0.7)
        assert pmv_hot  <= 3.5
        assert pmv_cold >= -3.5
