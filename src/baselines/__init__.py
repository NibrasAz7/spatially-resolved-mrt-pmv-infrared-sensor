"""Baseline comparison methods for the journal extension.

Four simplified MRT/PMV estimation methods are implemented to benchmark
the full raycasting + view-factor approach:

1. Globe-thermometer approximation  — MRT = T_globe (uniform)
2. Plane-radiant average            — MRT from front+rear walls only
3. Equal view-factor                — Six surfaces with F = 1/6 each
4. Single-wall (worst case)         — MRT = T_front only

All methods return PMV time series comparable to the station reference.
"""
