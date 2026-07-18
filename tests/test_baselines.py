"""Tests for the baselines module."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.config import POSTURES
from src.uncertainty.unc_config import SURFACE_ORDER
from src.baselines.methods import (
    mrt_globe_approximation, mrt_plane_radiant, mrt_equal_viewfactor,
    mrt_single_wall, compute_baselines, build_leaderboard,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_surface_temps():
    rng = np.random.default_rng(42)
    N = 50
    base = 25.0 + rng.normal(0, 0.5, (N, 6))
    base[:, 0] -= 2.0  # front (glazed) cooler
    return base.astype(np.float64)


@pytest.fixture
def synth_combined_df():
    rng = np.random.default_rng(42)
    N = 50
    return pd.DataFrame({
        "T_air": 24.0 + rng.normal(0, 0.5, N),
        "RH": 50.0 + rng.normal(0, 3.0, N),
        "T_globe": 25.0 + rng.normal(0, 0.3, N),
    })


@pytest.fixture
def seated_posture():
    return POSTURES["seated"]


# ---------------------------------------------------------------------------
# Tests: individual baseline methods
# ---------------------------------------------------------------------------

class TestGlobeApproximation:
    def test_returns_t_globe(self, synth_combined_df):
        t_globe = synth_combined_df["T_globe"].to_numpy()
        result = mrt_globe_approximation(t_globe)
        np.testing.assert_allclose(result, t_globe)

    def test_shape(self):
        t_globe = np.array([20.0, 25.0, 30.0])
        result = mrt_globe_approximation(t_globe)
        assert result.shape == (3,)


class TestPlaneRadiant:
    def test_shape(self, synth_surface_temps):
        result = mrt_plane_radiant(synth_surface_temps)
        assert result.shape == (synth_surface_temps.shape[0],)

    def test_uses_front_and_rear_only(self):
        """Plane radiant = Stefan-Boltzmann average of front (col 0) and rear (col 1)."""
        temps = np.array([[20.0, 30.0, 10.0, 10.0, 10.0, 10.0]])
        result = mrt_plane_radiant(temps)
        # Should only depend on front and rear, not other surfaces
        K = 273.15
        expected = (0.5 * (20.0 + K) ** 4 + 0.5 * (30.0 + K) ** 4) ** 0.25 - K
        assert abs(result[0] - expected) < 1e-4

    def test_uniform_temps(self):
        """All surfaces equal → MRT equals that temperature."""
        temps = np.full((10, 6), 23.5)
        result = mrt_plane_radiant(temps)
        np.testing.assert_allclose(result, 23.5, atol=1e-6)


class TestEqualViewFactor:
    def test_shape(self, synth_surface_temps):
        result = mrt_equal_viewfactor(synth_surface_temps)
        assert result.shape == (synth_surface_temps.shape[0],)

    def test_uniform_temps(self):
        temps = np.full((10, 6), 23.5)
        result = mrt_equal_viewfactor(temps)
        np.testing.assert_allclose(result, 23.5, atol=1e-6)

    def test_equal_to_mean(self):
        """Equal view factor → MRT = mean of all 6 surfaces (in Kelvin^4 space)."""
        temps = np.array([[20.0, 22.0, 24.0, 26.0, 28.0, 30.0]])
        result = mrt_equal_viewfactor(temps)
        K = 273.15
        expected = (np.mean((temps[0] + K) ** 4)) ** 0.25 - K
        assert abs(result[0] - expected) < 1e-6


class TestSingleWall:
    def test_shape(self, synth_surface_temps):
        result = mrt_single_wall(synth_surface_temps, wall_index=0)
        assert result.shape == (synth_surface_temps.shape[0],)

    def test_returns_front_wall(self):
        temps = np.array([[20.0, 30.0, 25.0, 25.0, 25.0, 25.0]])
        result = mrt_single_wall(temps, wall_index=0)
        assert abs(result[0] - 20.0) < 1e-6

    def test_returns_rear_wall(self):
        temps = np.array([[20.0, 30.0, 25.0, 25.0, 25.0, 25.0]])
        result = mrt_single_wall(temps, wall_index=1)
        assert abs(result[0] - 30.0) < 1e-6


# ---------------------------------------------------------------------------
# Tests: compute_baselines and leaderboard
# ---------------------------------------------------------------------------

class TestComputeBaselines:
    def test_returns_dict(self, synth_surface_temps, synth_combined_df, seated_posture):
        result = compute_baselines(synth_surface_temps, synth_combined_df, seated_posture)
        assert isinstance(result, dict)
        assert len(result) >= 4  # at least 4 baseline methods

    def test_all_pmvs_finite(self, synth_surface_temps, synth_combined_df, seated_posture):
        result = compute_baselines(synth_surface_temps, synth_combined_df, seated_posture)
        for label, pmv in result.items():
            assert np.all(np.isfinite(pmv)), f"{label} has non-finite PMV values"
            assert pmv.shape == (synth_surface_temps.shape[0],)

    def test_uniform_temp_all_baselines_agree(self, seated_posture):
        """At uniform temperature, all baselines should give similar PMV."""
        N = 20
        T = 25.0
        temps = np.full((N, 6), T)
        df = pd.DataFrame({
            "T_air": np.full(N, T),
            "RH": np.full(N, 50.0),
            "T_globe": np.full(N, T),
        })
        result = compute_baselines(temps, df, seated_posture)
        pmv_values = [np.mean(v) for v in result.values()]
        # All should be close (same MRT = same T, same air temp)
        assert np.std(pmv_values) < 0.1, \
            f"Baselines disagree at uniform temp: {pmv_values}"


class TestLeaderboard:
    def test_build_leaderboard(self, synth_surface_temps, synth_combined_df,
                                seated_posture):
        baselines = compute_baselines(
            synth_surface_temps, synth_combined_df, seated_posture,
        )
        # Use one baseline as "station" reference for testing
        station = baselines[list(baselines.keys())[0]]
        df = build_leaderboard(baselines, station)
        assert isinstance(df, pd.DataFrame)
        for col in ["Method", "MAE", "MBE", "RMSE", "R2", "Pearson_r", "CCC"]:
            assert col in df.columns

    def test_leaderboard_self_comparison_zero_error(self, synth_surface_temps,
                                                      synth_combined_df,
                                                      seated_posture):
        """Comparing a method against itself → zero error."""
        baselines = compute_baselines(
            synth_surface_temps, synth_combined_df, seated_posture,
        )
        first_label = list(baselines.keys())[0]
        station = baselines[first_label]
        df = build_leaderboard({first_label: baselines[first_label]}, station)
        assert abs(df["MBE"].iloc[0]) < 1e-6
        assert abs(df["RMSE"].iloc[0]) < 1e-6
        assert abs(df["MAE"].iloc[0]) < 1e-6
