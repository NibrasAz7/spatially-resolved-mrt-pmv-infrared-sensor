"""Multi-model thermal comfort comparison.

Implements alternative comfort paradigms beyond Fanger PMV:

1. **Adaptive comfort** (EN 16798-1 / ASHRAE 55) — running-mean outdoor temperature.
2. **Local discomfort indices** (ISO 7730 Annex A) — radiant temperature asymmetry.

These models are evaluated on the same spatial grid as the camera-derived PMV
field, demonstrating the versatility of the spatial MRT approach.

Note: PET and SET* are noted as future extensions due to their computational
complexity (requires full heat-balance / manikin models).
"""
