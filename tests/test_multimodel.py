"""Tests for the multimodel module (adaptive comfort, local discomfort)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pytest

from src.uncertainty.unc_config import SURFACE_ORDER
from src.multimodel.adaptive import (
    compute_adaptive_comfort_temp, adaptive_comfort_zone,
    classify_adaptive, compute_running_mean,
    ADAPTIVE_COEF_A, ADAPTIVE_COEF_B,
)
from src.multimodel.local_discomfort import (
    plane_radiant_temp, radiant_asymmetry, check_local_discomfort, LIMITS,
)


# ---------------------------------------------------------------------------
# Tests: adaptive comfort
# ---------------------------------------------------------------------------

class TestAdaptiveComfortTemp:
    def test_returns_float(self):
        result = compute_adaptive_comfort_temp(t_rm=20.0)
        assert isinstance(result, float)

    def test_uses_linear_model(self):
        """T_comf = a * T_rm + b."""
        t_rm = 20.0
        expected = ADAPTIVE_COEF_A * t_rm + ADAPTIVE_COEF_B
        result = compute_adaptive_comfort_temp(t_rm)
        assert abs(result - expected) < 1e-10

    def test_increases_with_outdoor_temp(self):
        """Higher running mean → higher comfort temperature."""
        t1 = compute_adaptive_comfort_temp(10.0)
        t2 = compute_adaptive_comfort_temp(30.0)
        assert t2 > t1


class TestAdaptiveComfortZone:
    def test_returns_tuple(self):
        result = adaptive_comfort_zone(t_rm=20.0)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_lower_lt_upper(self):
        lo, hi = adaptive_comfort_zone(t_rm=20.0)
        assert lo < hi

    def test_category_i_narrower_than_ii(self):
        lo_i, hi_i = adaptive_comfort_zone(20.0, category="I")
        lo_ii, hi_ii = adaptive_comfort_zone(20.0, category="II")
        assert (hi_i - lo_i) < (hi_ii - lo_ii)

    def test_category_ii_narrower_than_iii(self):
        lo_ii, hi_ii = adaptive_comfort_zone(20.0, category="II")
        lo_iii, hi_iii = adaptive_comfort_zone(20.0, category="III")
        assert (hi_ii - lo_ii) < (hi_iii - lo_iii)

    def test_centre_is_comfort_temp(self):
        """Midpoint of zone should equal comfort temperature."""
        t_rm = 20.0
        lo, hi = adaptive_comfort_zone(t_rm, category="II")
        centre = (lo + hi) / 2
        expected = compute_adaptive_comfort_temp(t_rm)
        assert abs(centre - expected) < 1e-6


class TestClassifyAdaptive:
    def test_comfortable(self):
        t_comf = compute_adaptive_comfort_temp(20.0)
        result = classify_adaptive(t_op=t_comf, t_rm=20.0, category="II")
        assert result == "comfortable"

    def test_warm_discomfort(self):
        """Operative temp well above comfort zone → warm discomfort."""
        t_comf = compute_adaptive_comfort_temp(20.0)
        result = classify_adaptive(t_op=t_comf + 10.0, t_rm=20.0, category="II")
        assert result == "warm_discomfort"

    def test_cool_discomfort(self):
        """Operative temp well below comfort zone → cool discomfort."""
        t_comf = compute_adaptive_comfort_temp(20.0)
        result = classify_adaptive(t_op=t_comf - 10.0, t_rm=20.0, category="II")
        assert result == "cool_discomfort"


class TestRunningMean:
    def test_shape(self):
        outdoor = np.array([15.0, 16.0, 17.0, 18.0, 19.0, 20.0])
        result = compute_running_mean(outdoor)
        assert result.shape == (6,)

    def test_first_value_equals_first_input(self):
        """First running mean value should equal first outdoor temp (no history)."""
        outdoor = np.array([15.0, 20.0, 25.0])
        result = compute_running_mean(outdoor)
        assert abs(result[0] - 15.0) < 1e-6

    def test_smoothed(self):
        """Running mean should be smoother than raw input."""
        rng = np.random.default_rng(42)
        outdoor = 20.0 + rng.normal(0, 5.0, 100)
        rm = compute_running_mean(outdoor, alpha=0.8)
        assert np.std(rm) < np.std(outdoor)

    def test_alpha_controls_smoothing(self):
        """Higher alpha → more smoothing (more weight on previous running mean)."""
        outdoor = np.array([10.0, 30.0, 10.0, 30.0])
        rm_low = compute_running_mean(outdoor, alpha=0.5)
        rm_high = compute_running_mean(outdoor, alpha=0.95)
        # High alpha → more smoothing → lower variance
        assert np.std(rm_high) <= np.std(rm_low)


# ---------------------------------------------------------------------------
# Tests: local discomfort
# ---------------------------------------------------------------------------

class TestPlaneRadiantTemp:
    def test_returns_stefan_boltzmann_average(self):
        """Plane radiant temp = Stefan-Boltzmann average of two opposing surfaces."""
        result = plane_radiant_temp(20.0, 30.0)
        K = 273.15
        expected = (0.5 * (20.0 + K) ** 4 + 0.5 * (30.0 + K) ** 4) ** 0.25 - K
        assert abs(result - expected) < 1e-4

    def test_symmetric(self):
        assert plane_radiant_temp(20.0, 30.0) == plane_radiant_temp(30.0, 20.0)


class TestRadiantAsymmetry:
    def test_returns_dict(self):
        temps = {s: 25.0 for s in SURFACE_ORDER}
        result = radiant_asymmetry(temps)
        assert isinstance(result, dict)
        assert len(result) > 0

    def test_uniform_temps_zero_asymmetry(self):
        temps = {s: 25.0 for s in SURFACE_ORDER}
        result = radiant_asymmetry(temps)
        for pair, asym in result.items():
            assert abs(asym) < 1e-6, f"{pair} has non-zero asymmetry: {asym}"

    def test_asymmetry_with_different_temps(self):
        temps = {s: 25.0 for s in SURFACE_ORDER}
        temps["front"] = 20.0
        temps["rear"] = 30.0
        result = radiant_asymmetry(temps)
        # At least one pair should show non-zero asymmetry
        assert any(abs(v) > 1.0 for v in result.values())


class TestCheckLocalDiscomfort:
    def test_returns_dict(self):
        temps = {s: 25.0 for s in SURFACE_ORDER}
        result = check_local_discomfort(temps)
        assert isinstance(result, dict)
        assert len(result) > 0

    def test_uniform_temps_all_within_limits(self):
        temps = {s: 25.0 for s in SURFACE_ORDER}
        result = check_local_discomfort(temps)
        assert all(result.values()), "Uniform temps should be within all limits"

    def test_extreme_temps_trigger_limits(self):
        """Very hot ceiling should trigger warm_ceiling limit."""
        temps = {s: 25.0 for s in SURFACE_ORDER}
        temps["ceiling"] = 40.0  # 15°C above others → exceeds 5K limit
        result = check_local_discomfort(temps)
        assert not result.get("warm_ceiling", True), \
            "Hot ceiling should exceed warm_ceiling limit"

    def test_limits_defined(self):
        assert "warm_ceiling" in LIMITS
        assert "cool_wall" in LIMITS
        assert "cool_ceiling" in LIMITS
        assert "warm_wall" in LIMITS
        for key, val in LIMITS.items():
            assert val > 0
