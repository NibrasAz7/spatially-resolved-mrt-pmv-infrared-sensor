"""Tests for raycasting.py."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

import numpy as np
import pytest
from src.raycasting import compute_pixel_rays, compute_label_matrix, extract_surface_temps
from src.config import room, sensor


class TestPixelRays:
    def setup_method(self):
        self.rays = compute_pixel_rays(sensor)

    def test_shape(self):
        assert self.rays.shape == (24, 32, 3)

    def test_unit_vectors(self):
        norms = np.linalg.norm(self.rays, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_x_component_negative(self):
        """All rays should point toward lower x (toward glazed wall)."""
        assert np.all(self.rays[:, :, 0] < 0)

    def test_centre_ray_horizontal(self):
        """Centre pixel ray should be horizontal (z-component ≈ 0)."""
        centre_r = 12
        centre_c = 16
        z_comp = abs(self.rays[centre_r, centre_c, 2])
        assert z_comp < 0.05, f"Centre pixel z-component too large: {z_comp:.4f}"


class TestLabelMatrix:
    def setup_method(self):
        self.labels = compute_label_matrix(room, sensor)

    def test_shape(self):
        assert self.labels.shape == (24, 32)

    def test_no_background_in_centre(self):
        """Centre pixels should hit a real surface (label != 0)."""
        centre = self.labels[12, 16]
        assert centre != 0, f"Centre pixel label is background"

    def test_glazed_wall_present(self):
        """Label 1 (glazed wall) should appear in the frame."""
        assert np.any(self.labels == 1), "No glazed-wall pixels found"

    def test_floor_ceiling_present(self):
        """Floor (6) and ceiling (7) should appear in the frame."""
        assert np.any(self.labels == 6), "No floor pixels found"
        assert np.any(self.labels == 7), "No ceiling pixels found"

    def test_all_labels_valid(self):
        """All labels must be in [0, 7]."""
        assert self.labels.min() >= 0
        assert self.labels.max() <= 7


class TestSurfaceTemps:
    def test_returns_dict(self):
        labels = compute_label_matrix(room, sensor)
        frame  = np.full((24, 32), 25.0, dtype=np.float32)
        temps  = extract_surface_temps(frame, labels)
        assert isinstance(temps, dict)
        assert all(isinstance(v, float) for v in temps.values())

    def test_uniform_frame(self):
        """Uniform temperature frame → all surface temps equal."""
        labels = compute_label_matrix(room, sensor)
        frame  = np.full((24, 32), 23.5, dtype=np.float32)
        temps  = extract_surface_temps(frame, labels)
        for lbl, t in temps.items():
            assert abs(t - 23.5) < 0.01, f"Surface {lbl}: expected 23.5, got {t}"
