"""Tests for the sensitivity module (emissivity sweep, position sweep)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.config import POSTURES
from src.uncertainty.unc_config import SURFACE_ORDER, T_REF_NOMINAL
from src.sensitivity.emissivity_sweep import (
    run_correction_scenarios, run_per_surface_sweep, run_t_ref_sweep,
    run_optimised_emissivity, tabulate_correction_metrics,
    CORRECTION_SCENARIOS, NOMINAL_EPS, _pmv_with_correction,
)
from src.sensitivity.position_sweep import (
    ALT_POSITIONS, compute_position_differences,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_surface_temps():
    rng = np.random.default_rng(42)
    N = 50
    base = 25.0 + rng.normal(0, 0.5, (N, 6))
    # Make front (glazed) slightly cooler
    base[:, 0] -= 2.0
    return base.astype(np.float64)


@pytest.fixture
def synth_combined_df():
    rng = np.random.default_rng(42)
    N = 50
    return pd.DataFrame({
        "T_air": 24.0 + rng.normal(0, 0.5, N),
        "RH": 50.0 + rng.normal(0, 3.0, N),
    })


@pytest.fixture
def synth_factors_centre():
    F = np.array([0.20, 0.20, 0.15, 0.15, 0.15, 0.15])
    return {s: float(F[i]) for i, s in enumerate(SURFACE_ORDER)}


@pytest.fixture
def seated_posture():
    return POSTURES["seated"]


@pytest.fixture
def synth_station_pmv(synth_surface_temps, synth_combined_df,
                       synth_factors_centre, seated_posture):
    """Generate a plausible station PMV reference."""
    pmv = _pmv_with_correction(
        synth_surface_temps,
        synth_combined_df["T_air"].to_numpy(),
        synth_combined_df["RH"].to_numpy(),
        synth_factors_centre, seated_posture,
        {s: 1.0 for s in SURFACE_ORDER}, T_REF_NOMINAL,
    )
    return pmv


# ---------------------------------------------------------------------------
# Tests: correction scenarios
# ---------------------------------------------------------------------------

class TestCorrectionScenarios:
    def test_five_scenarios_defined(self):
        assert len(CORRECTION_SCENARIOS) == 5

    def test_run_correction_scenarios(self, synth_surface_temps, synth_combined_df,
                                       synth_factors_centre, seated_posture,
                                       synth_station_pmv):
        result = run_correction_scenarios(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture, synth_station_pmv,
        )
        assert "scenarios" in result
        assert "pmv_arrays" in result
        assert "metrics" in result
        assert "bias_reduction" in result
        assert len(result["scenarios"]) == 5
        for label in result["scenarios"]:
            assert result["pmv_arrays"][label].shape == (50,)

    def test_no_correction_is_baseline(self, synth_surface_temps, synth_combined_df,
                                        synth_factors_centre, seated_posture,
                                        synth_station_pmv):
        result = run_correction_scenarios(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture, synth_station_pmv,
        )
        # First scenario is "No correction (eps=1)" with 0% bias reduction
        first = result["scenarios"][0]
        assert "No correction" in first
        assert abs(result["bias_reduction"][first]) < 1e-6

    def test_tabulate_correction_metrics(self, synth_surface_temps, synth_combined_df,
                                          synth_factors_centre, seated_posture,
                                          synth_station_pmv):
        result = run_correction_scenarios(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture, synth_station_pmv,
        )
        df = tabulate_correction_metrics(result)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        for col in ["Scenario", "MBE", "RMSE", "MAE", "R2",
                     "Bias_reduction_pct", "RMSE_reduction_pct"]:
            assert col in df.columns


# ---------------------------------------------------------------------------
# Tests: per-surface sweep
# ---------------------------------------------------------------------------

class TestPerSurfaceSweep:
    def test_sweep_returns_all_surfaces(self, synth_surface_temps, synth_combined_df,
                                         synth_factors_centre, seated_posture,
                                         synth_station_pmv):
        eps_values = np.linspace(0.80, 1.00, 11)
        result = run_per_surface_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            eps_values=eps_values, station_pmv=synth_station_pmv,
        )
        assert set(result.keys()) == set(SURFACE_ORDER)

    def test_sweep_delta_pmv_shape(self, synth_surface_temps, synth_combined_df,
                                    synth_factors_centre, seated_posture):
        eps_values = np.linspace(0.80, 1.00, 11)
        result = run_per_surface_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            eps_values=eps_values,
        )
        for surf in SURFACE_ORDER:
            assert len(result[surf]["delta_pmv"]) == 11
            assert len(result[surf]["delta_mrt"]) == 11

    def test_sweep_delta_smaller_at_eps1_than_eps07(self, synth_surface_temps,
                                                      synth_combined_df,
                                                      synth_factors_centre,
                                                      seated_posture):
        """Delta at eps=1.0 should be smaller than at eps=0.7 (closer to baseline)."""
        eps_values = np.array([0.7, 1.0])
        result = run_per_surface_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            eps_values=eps_values,
        )
        for surf in SURFACE_ORDER:
            delta_07 = abs(result[surf]["delta_pmv"][0])
            delta_10 = abs(result[surf]["delta_pmv"][1])
            assert delta_10 <= delta_07 + 1e-6, \
                f"{surf}: delta at eps=1 ({delta_10}) should be <= delta at eps=0.7 ({delta_07})"

    def test_sweep_rmse_minimised_at_eps1(self, synth_surface_temps, synth_combined_df,
                                           synth_factors_centre, seated_posture,
                                           synth_station_pmv):
        """With synthetic data where eps=1 is truth, optimal eps should be 1.0."""
        eps_values = np.linspace(0.80, 1.00, 11)
        result = run_per_surface_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            eps_values=eps_values, station_pmv=synth_station_pmv,
        )
        for surf in SURFACE_ORDER:
            assert result[surf]["optimal_eps"] is not None
            # Should be at or near 1.0 since station_pmv was generated with eps=1
            assert result[surf]["optimal_eps"] >= 0.95


# ---------------------------------------------------------------------------
# Tests: T_ref sweep
# ---------------------------------------------------------------------------

class TestTRefSweep:
    def test_sweep_returns_dict(self, synth_surface_temps, synth_combined_df,
                                 synth_factors_centre, seated_posture,
                                 synth_station_pmv):
        t_ref_values = np.linspace(15.0, 35.0, 21)
        result = run_t_ref_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            t_ref_values=t_ref_values, station_pmv=synth_station_pmv,
        )
        for key in ["t_ref_values", "mean_pmv", "delta_pmv",
                     "rmse_vs_sta", "optimal_t_ref"]:
            assert key in result

    def test_sweep_delta_at_nominal_is_zero(self, synth_surface_temps, synth_combined_df,
                                             synth_factors_centre, seated_posture):
        """Delta PMV at T_ref=T_REF_NOMINAL should be 0."""
        t_ref_values = np.array([T_REF_NOMINAL])
        result = run_t_ref_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            t_ref_values=t_ref_values,
        )
        assert abs(result["delta_pmv"][0]) < 1e-6

    def test_sweep_mean_pmv_decreases_with_tref(self, synth_surface_temps,
                                                  synth_combined_df,
                                                  synth_factors_centre,
                                                  seated_posture):
        """Higher T_ref → lower corrected surface temps → lower PMV."""
        t_ref_values = np.array([15.0, 25.0, 35.0])
        result = run_t_ref_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            t_ref_values=t_ref_values,
        )
        assert result["mean_pmv"][0] > result["mean_pmv"][1] > result["mean_pmv"][2]

    def test_optimal_t_ref_within_range(self, synth_surface_temps, synth_combined_df,
                                         synth_factors_centre, seated_posture,
                                         synth_station_pmv):
        t_ref_values = np.linspace(15.0, 45.0, 31)
        result = run_t_ref_sweep(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            t_ref_values=t_ref_values, station_pmv=synth_station_pmv,
        )
        assert result["optimal_t_ref"] is not None
        assert 15.0 <= result["optimal_t_ref"] <= 45.0


# ---------------------------------------------------------------------------
# Tests: 2-D optimisation
# ---------------------------------------------------------------------------

class TestOptimisedEmissivity:
    def test_optim_returns_dict(self, synth_surface_temps, synth_combined_df,
                                 synth_factors_centre, seated_posture,
                                 synth_station_pmv):
        result = run_optimised_emissivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture, synth_station_pmv,
            n_glass=5, n_wall=5,
        )
        for key in ["eps_glass_grid", "eps_wall_grid", "rmse_grid",
                     "optimal_glass", "optimal_wall", "min_rmse"]:
            assert key in result

    def test_optim_min_rmse_le_nominal(self, synth_surface_temps, synth_combined_df,
                                        synth_factors_centre, seated_posture,
                                        synth_station_pmv):
        result = run_optimised_emissivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture, synth_station_pmv,
            n_glass=5, n_wall=5,
        )
        assert result["min_rmse"] <= result["nominal_rmse"] + 1e-6


# ---------------------------------------------------------------------------
# Tests: position sweep
# ---------------------------------------------------------------------------

class TestPositionSweep:
    def test_alt_positions_defined(self):
        assert len(ALT_POSITIONS) >= 6

    def test_compute_position_differences(self):
        """Test with synthetic sweep results."""
        N = 10
        nominal_pmv = np.full(N, 0.5)
        alt_pmv = np.full(N, 0.505)
        sweep_results = {
            "nominal": {"pmv": nominal_pmv, "mrt": np.full(N, 25.0)},
            "alt1": {"pmv": alt_pmv, "mrt": np.full(N, 25.1)},
        }
        df = compute_position_differences(sweep_results, reference_label="nominal")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1  # only alt1 (nominal is reference)
        assert "mean_dPMV" in df.columns
        assert df["mean_dPMV"].iloc[0] > 0
