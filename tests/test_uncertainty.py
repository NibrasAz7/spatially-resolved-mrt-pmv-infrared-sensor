"""Tests for the uncertainty module (Monte Carlo, emissivity, Pareto)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.config import POSTURES, KELVIN
from src.uncertainty.unc_config import (
    UNCERTAINTY_SOURCES, EMISSIVITY_NOMINAL, T_REF_NOMINAL,
    SURFACE_ORDER, UncertaintySource,
)
from src.uncertainty.emissivity import (
    correct_surface_temperature, correct_enclosure_temps,
    correct_surface_temps_mc, dmrt_depsilon,
)
from src.uncertainty.monte_carlo import (
    run_mc_centre, run_oat_sensitivity, COVERAGE_FACTOR,
)
from src.uncertainty.pareto import compute_pareto, compute_uncertainty_budget


# ---------------------------------------------------------------------------
# Fixtures: synthetic data matching real pipeline shapes
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_surface_temps():
    """Synthetic (N=50, 6) surface temperature array at ~25°C with small spread."""
    rng = np.random.default_rng(42)
    N = 50
    base = 25.0 + rng.normal(0, 0.5, (N, 6))
    return base.astype(np.float64)


@pytest.fixture
def synth_combined_df():
    """Synthetic combined DataFrame with T_air, RH columns."""
    rng = np.random.default_rng(42)
    N = 50
    return pd.DataFrame({
        "T_air": 24.0 + rng.normal(0, 0.5, N),
        "RH": 50.0 + rng.normal(0, 3.0, N),
    })


@pytest.fixture
def synth_factors_centre():
    """Synthetic angle factors at room centre (must sum to 1)."""
    F = np.array([0.20, 0.20, 0.15, 0.15, 0.15, 0.15])
    return {s: float(F[i]) for i, s in enumerate(SURFACE_ORDER)}


@pytest.fixture
def seated_posture():
    return POSTURES["seated"]


# ---------------------------------------------------------------------------
# Tests: unc_config
# ---------------------------------------------------------------------------

class TestUncertaintyConfig:
    def test_eight_sources_defined(self):
        assert len(UNCERTAINTY_SOURCES) == 8

    def test_source_has_required_fields(self):
        for name, src in UNCERTAINTY_SOURCES.items():
            assert isinstance(src, UncertaintySource)
            assert src.distribution in ("uniform", "normal")
            assert src.half_width > 0

    def test_std_uncertainty_uniform(self):
        """Uniform: u = half_width / sqrt(3)."""
        src = UncertaintySource(
            name="test", label="Test", distribution="uniform",
            half_width=1.0, unit="°C", description="test",
        )
        assert abs(src.std_uncertainty - 1.0 / np.sqrt(3)) < 1e-10

    def test_std_uncertainty_normal(self):
        """Normal: u = half_width (treated as sigma)."""
        src = UncertaintySource(
            name="test", label="Test", distribution="normal",
            half_width=0.5, unit="clo", description="test",
        )
        assert abs(src.std_uncertainty - 0.5) < 1e-10

    def test_surface_order_six_surfaces(self):
        assert len(SURFACE_ORDER) == 6
        assert SURFACE_ORDER == ["front", "rear", "left", "right", "floor", "ceiling"]

    def test_t_ref_nominal(self):
        assert T_REF_NOMINAL == 22.0

    def test_emissivity_nominal_has_all_surfaces(self):
        for s in SURFACE_ORDER:
            assert s in EMISSIVITY_NOMINAL
            eps_val, unc_src = EMISSIVITY_NOMINAL[s]
            assert 0 < eps_val <= 1.0


# ---------------------------------------------------------------------------
# Tests: emissivity correction
# ---------------------------------------------------------------------------

class TestEmissivityCorrection:
    def test_blackbody_no_correction(self):
        """epsilon=1 → T_true = T_meas."""
        T_corr = correct_surface_temperature(25.0, epsilon=1.0, T_ref=22.0)
        assert abs(T_corr - 25.0) < 1e-6

    def test_tref_equals_tmeas_no_correction(self):
        """T_ref = T_meas → T_true = T_meas regardless of epsilon."""
        T_corr = correct_surface_temperature(25.0, epsilon=0.9, T_ref=25.0)
        assert abs(T_corr - 25.0) < 1e-6

    def test_low_tref_increases_temperature(self):
        """epsilon<1, T_ref<T_meas → T_true > T_meas."""
        T_corr = correct_surface_temperature(25.0, epsilon=0.9, T_ref=20.0)
        assert T_corr > 25.0

    def test_high_tref_decreases_temperature(self):
        """epsilon<1, T_ref>T_meas → T_true < T_meas."""
        T_corr = correct_surface_temperature(25.0, epsilon=0.9, T_ref=30.0)
        assert T_corr < 25.0

    def test_array_input(self):
        T_meas = np.array([20.0, 25.0, 30.0])
        T_corr = correct_surface_temperature(T_meas, epsilon=0.93, T_ref=22.0)
        assert T_corr.shape == (3,)
        assert np.all(np.isfinite(T_corr))

    def test_correct_enclosure_temps(self):
        temps = {s: 25.0 for s in SURFACE_ORDER}
        eps_map = {s: 0.93 for s in SURFACE_ORDER}
        corrected = correct_enclosure_temps(temps, eps_map, T_ref=22.0)
        assert set(corrected.keys()) == set(SURFACE_ORDER)
        for s in SURFACE_ORDER:
            assert corrected[s] > 25.0  # T_ref < T_meas → increase

    def test_mc_correction_shape(self):
        n_mc, n_surf = 100, 6
        temps_mc = np.full((n_mc, n_surf), 25.0)
        eps_mc = np.full((n_mc, n_surf), 0.93)
        tref_mc = np.full(n_mc, 22.0)
        result = correct_surface_temps_mc(temps_mc, eps_mc, tref_mc)
        assert result.shape == (n_mc, n_surf)
        assert np.all(result > 25.0)

    def test_dmrt_depsilon_finite(self):
        """Partial derivative should be finite for reasonable inputs."""
        val = dmrt_depsilon(T_surf_C=25.0, T_ref_C=22.0, F=0.2, mrt_C=25.0)
        assert np.isfinite(val)


# ---------------------------------------------------------------------------
# Tests: Monte Carlo propagation
# ---------------------------------------------------------------------------

class TestMonteCarlo:
    def test_mc_centre_returns_dict(self, synth_surface_temps, synth_combined_df,
                                     synth_factors_centre, seated_posture):
        result = run_mc_centre(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            n_mc=200, rng_seed=42,
        )
        assert isinstance(result, dict)
        for key in ["pmv_nominal", "pmv_mean_mc", "pmv_std_mc",
                     "u_expanded", "pmv_samples", "n_mc"]:
            assert key in result, f"Missing key: {key}"

    def test_mc_sample_shape(self, synth_surface_temps, synth_combined_df,
                              synth_factors_centre, seated_posture):
        result = run_mc_centre(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            n_mc=200, rng_seed=42,
        )
        N = len(synth_surface_temps)
        # Samples stored as (N, n_mc)
        assert result["pmv_samples"].shape == (N, 200)

    def test_mc_mean_near_nominal(self, synth_surface_temps, synth_combined_df,
                                    synth_factors_centre, seated_posture):
        """MC mean should be close to nominal PMV (small perturbations)."""
        result = run_mc_centre(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            n_mc=500, rng_seed=42,
        )
        nominal = np.mean(result["pmv_nominal"])
        mc_mean = np.mean(result["pmv_mean_mc"])
        assert abs(nominal - mc_mean) < 0.3, \
            f"MC mean {mc_mean} too far from nominal {nominal}"

    def test_mc_std_positive(self, synth_surface_temps, synth_combined_df,
                              synth_factors_centre, seated_posture):
        result = run_mc_centre(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            n_mc=200, rng_seed=42,
        )
        assert np.all(result["pmv_std_mc"] > 0)

    def test_expanded_uncertainty_positive(self, synth_surface_temps, synth_combined_df,
                                            synth_factors_centre, seated_posture):
        result = run_mc_centre(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
            n_mc=200, rng_seed=42,
        )
        assert np.all(result["u_expanded"] > 0)
        # U = k * u, with k=2
        assert COVERAGE_FACTOR == 2.0

    def test_oat_returns_dict(self, synth_surface_temps, synth_combined_df,
                               synth_factors_centre, seated_posture):
        result = run_oat_sensitivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
        )
        assert isinstance(result, dict)
        assert "pmv_nominal" in result
        assert "u_combined" in result
        # Each uncertainty source should have a contribution
        for src_name in UNCERTAINTY_SOURCES:
            assert src_name in result, f"Missing OAT source: {src_name}"


# ---------------------------------------------------------------------------
# Tests: Pareto analysis
# ---------------------------------------------------------------------------

class TestPareto:
    def test_compute_pareto_returns_df(self, synth_surface_temps, synth_combined_df,
                                        synth_factors_centre, seated_posture):
        oat = run_oat_sensitivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
        )
        pareto = compute_pareto(oat)
        assert isinstance(pareto, pd.DataFrame)
        for col in ["source", "label", "u_std", "contribution",
                     "variance_frac", "cumulative"]:
            assert col in pareto.columns

    def test_pareto_variance_sums_to_one(self, synth_surface_temps, synth_combined_df,
                                          synth_factors_centre, seated_posture):
        oat = run_oat_sensitivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
        )
        pareto = compute_pareto(oat)
        total = pareto["variance_frac"].sum()
        assert abs(total - 1.0) < 0.05, f"Variance fractions sum to {total}, expected ~1.0"

    def test_pareto_sorted_descending(self, synth_surface_temps, synth_combined_df,
                                       synth_factors_centre, seated_posture):
        oat = run_oat_sensitivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
        )
        pareto = compute_pareto(oat)
        # Pareto is sorted by variance_frac (contribution), not u_std
        var_frac = pareto["variance_frac"].values
        assert np.all(np.diff(var_frac) <= 1e-10), "Pareto not sorted by variance descending"

    def test_uncertainty_budget_returns_df(self, synth_surface_temps, synth_combined_df,
                                            synth_factors_centre, seated_posture):
        oat = run_oat_sensitivity(
            synth_surface_temps, synth_combined_df,
            synth_factors_centre, seated_posture,
        )
        budget = compute_uncertainty_budget(oat)
        assert isinstance(budget, pd.DataFrame)
        assert "variance_fraction" in budget.columns
