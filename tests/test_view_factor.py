"""Tests for view_factor.py."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pytest
from src.view_factor import (
    hottel_rect, hottel_quadrant, fanger_angle_factor,
    compute_enclosure_factors,
)

ROOM = dict(L=3.60, W=6.30, H=2.90)


class TestHottelRect:
    def test_zero_dimension(self):
        assert hottel_rect(0.0, 1.0, 1.0) == 0.0
        assert hottel_rect(1.0, 0.0, 1.0) == 0.0

    def test_zero_distance(self):
        assert hottel_rect(1.0, 1.0, 0.0) == 0.0

    def test_positive_result(self):
        F = hottel_rect(1.0, 1.0, 1.0)
        assert 0.0 < F < 0.5

    def test_symmetry(self):
        """hottel_rect(a, b, c) == hottel_rect(b, a, c)."""
        assert abs(hottel_rect(2.0, 3.0, 1.5) - hottel_rect(3.0, 2.0, 1.5)) < 1e-10

    def test_large_surface_corner_approaches_quarter(self):
        """From a corner, an infinite surface subtends 1/4 of the hemisphere.

        hottel_rect(a, b, c) computes the factor from a differential element
        at ONE CORNER of the rectangle; the maximum is 0.25 (not 0.5).
        """
        F = hottel_rect(1e4, 1e4, 1.0)
        assert abs(F - 0.25) < 0.01, f"Expected ~0.25 (corner), got {F:.4f}"


class TestEnclosureFactors:
    def test_factors_all_positive(self):
        factors = compute_enclosure_factors(
            xp=1.80, yp=3.15, bcog=0.60,
            **ROOM, method="hottel"
        )
        for name, f in factors.items():
            assert f >= 0, f"Factor for {name} is negative: {f}"

    def test_factors_sum_consistent(self):
        """Sum of factors is positive and reproducible (normalization done in MRT engine)."""
        f1 = compute_enclosure_factors(xp=1.80, yp=3.15, bcog=0.60, **ROOM)
        f2 = compute_enclosure_factors(xp=1.80, yp=3.15, bcog=0.60, **ROOM)
        assert abs(sum(f1.values()) - sum(f2.values())) < 1e-10
        assert sum(f1.values()) > 0.5, "Total factor sum should be positive"

    def test_symmetry_y(self):
        """Room centre in y: front_factor == rear_factor, left == right."""
        f = compute_enclosure_factors(xp=1.80, yp=3.15, bcog=0.60, **ROOM)
        assert abs(f["front"] - f["rear"])  < 0.01
        assert abs(f["left"]  - f["right"]) < 0.01

    def test_fanger_method(self):
        """Fanger method should give non-negative factors."""
        factors = compute_enclosure_factors(
            xp=1.80, yp=3.15, bcog=0.60,
            **ROOM, method="fanger", posture="seated"
        )
        total = sum(factors.values())
        assert total > 0, f"Fanger total = {total}"
        for name, f in factors.items():
            assert f >= 0, f"Fanger factor for {name} < 0: {f}"

    def test_near_wall_dominant_factor(self):
        """Near the front wall, front factor should dominate."""
        factors = compute_enclosure_factors(
            xp=0.20, yp=3.15, bcog=0.60, **ROOM
        )
        assert factors["front"] == max(factors.values()), \
            "Front factor should dominate when xp is close to front wall"
