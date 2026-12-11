# Spatially Resolved Mean Radiant Temperature and PMV Comfort Mapping from a Single Low-Cost Infrared Sensor

**Replication code and dataset** — everything needed to reproduce the measurements,
validation results, uncertainty budget, and figures of the companion paper.

## What this is

A low-cost Melexis MLX90640 thermopile array (32 × 24 pixels, ~50 € class) mounted
in a real office watches every wall, the floor, the ceiling, and the glazed facade.
This repository contains the full pipeline that turns those raw infrared frames into
**spatially resolved mean radiant temperature (MRT) and Predicted Mean Vote (PMV)
comfort maps over a 35 × 62 point room grid** — plus the complete experimental
dataset (669 aligned hourly frames) and the reference measurements needed to
validate the method:

- **geometric raycasting** of every pixel onto the room's seven planar surfaces,
- **angle-factor MRT reconstruction** at each grid point (ISO 7726 practice),
- **Fanger PMV** solved per grid node,
- **validation** against globe-thermometer and thermocouple references
  (MAE/RMSE/Lin's CCC, TOST equivalence testing with autocorrelation-robust errors),
- **GUM Supplement 1 Monte Carlo uncertainty propagation** with a Pareto budget,
- **emissivity/reflected-temperature sensitivity** analysis.

Everything reproduces from the raw data with the commands below; the test suite
(108 tests) covers the core physics modules.

## Companion publication

> Abo Alzahab, N., Sulpizii, E., Cipollone, V., Serroni, S., Revel, G.M.
> *Spatially resolved mean radiant temperature from a single low-cost infrared sensor:
> Metrological validation, uncertainty quantification, and emissivity sensitivity.*
> Measurement: Sensors (Elsevier), special issue "Extended Papers from IEEE
> MetroInd4.0 & IoT 2026". Under review.
>
> Extends: *"Single-node low-cost IoT sensor to measure indoor environmental quality
> with high spatial resolution"*, IEEE MetroInd4.0 & IoT 2026.

---

## Project Structure

```
mrt_replication/
├── data/raw/           ir_frames.csv  station_data.xlsx  thermocouple.csv
├── data/processed/     (auto-generated .npz cache)
├── src/
│   ├── config.py          Room geometry, sensor params, grid, occupant configs
│   ├── data_loader.py     Load & align all three raw data sources
│   ├── raycasting.py      Pinhole camera model + 7-surface depth-buffer segmentation
│   ├── view_factor.py     Hottel analytical + Fanger projected angle factors
│   ├── mrt_engine.py      35×62 MRT/PMV grid for all 670 frames
│   ├── pmv_model.py       Fanger ISO 7730 PMV/PPD
│   ├── calibration.py     70/30 chronological split + additive bias correction
│   ├── validation.py      MAE, RMSE, R², Lin's CCC, Bland-Altman, t/Wilcoxon
│   ├── visualization.py   All paper figures
│   ├── plot_style.py      Publication-quality matplotlib defaults
│   ├── uncertainty/       ← NEW: Monte Carlo uncertainty quantification
│   │   ├── unc_config.py
│   │   ├── emissivity.py
│   │   ├── monte_carlo.py
│   │   └── pareto.py
│   ├── sensitivity/       ← NEW: Emissivity correction & sensitivity analysis
│   │   ├── __init__.py
│   │   ├── emissivity_sweep.py
│   │   └── position_sweep.py
│   ├── baselines/         ← NEW: Simplified MRT estimators + leaderboard
│   │   ├── __init__.py
│   │   └── methods.py
│   └── multimodel/        ← NEW: Alternative comfort paradigms
│       ├── __init__.py
│       ├── adaptive.py
│       └── local_discomfort.py
├── notebooks/             Reproducible Jupyter notebook
├── tests/                 Unit tests for core physics modules
├── outputs/
│   ├── figures/             Conference paper figures
│   ├── tables/              Conference paper tables
│   ├── uncertainty/         MC uncertainty outputs
│   ├── sensitivity/         Emissivity analysis outputs
│   ├── baselines/           Leaderboard figure + CSV
│   ├── multimodel/          Adaptive comfort + local discomfort figures
│   └── position_sensitivity/  Position sweep figure + CSV
├── manuscript/
│   └── main.tex             LaTeX journal article template
├── docs/
│   ├── Evren_Comparison.md
│   └── Equation_Derivations.md
├── main.py                End-to-end pipeline entry point
├── run_uncertainty.py     CLI for Monte Carlo analysis
├── run_emissivity_analysis.py  CLI for emissivity sensitivity
├── run_baselines.py       CLI for baseline-method leaderboard
├── run_multimodel.py      CLI for multi-model comfort comparison
├── run_position_sensitivity.py  CLI for sensor position sweep
├── README.md
├── Journal_Extension_Results.md
├── ZENODO_GITHUB_CHECKLIST.md
└── requirements.txt
```

---

## Setup

```bash
# 1. Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Run the Full Replication

```bash
# Full pipeline (both postures, all figures)
python main.py

# Speed run: skip figures
python main.py --no-figures

# Single posture
python main.py --posture seated

# Save result cache (skips re-computation on next run)
python main.py --save-npz

# Load cache (very fast — skips MRT/PMV computation)
python main.py --load-npz
```

**Expected runtime** on a laptop (Intel i7):
- First run: ~15–30 min (view-factor pre-computation for 35×62×2 grid)
- With `--load-npz`: < 30 s

---

## Run Tests

```bash
# All tests (core physics + journal extension modules)
pytest tests/ -v

# Only the journal extension module tests
pytest tests/test_uncertainty.py tests/test_sensitivity.py tests/test_baselines.py tests/test_multimodel.py -v
```

The test suite covers 108 tests across 7 files:
- `test_raycasting.py`, `test_view_factor.py`, `test_pmv_model.py` — core physics
- `test_uncertainty.py` — Monte Carlo propagation, emissivity correction, Pareto analysis
- `test_sensitivity.py` — correction scenarios, per-surface sweep, T_ref sweep, position sweep
- `test_baselines.py` — globe, plane radiant, equal view factor, single wall methods + leaderboard
- `test_multimodel.py` — adaptive comfort, local discomfort, running mean

---

## Reproducing Paper Results (Table 1)

| Metric      | Seated (0.65 clo) | Standing (cal) |
|-------------|-------------------|----------------|
| MAE         | 0.176             | 0.183          |
| MBE         | +0.010            | −0.016         |
| RMSE        | 0.239             | 0.252          |
| R²          | 0.797             | 0.773          |
| Pearson r   | 0.894             | 0.897          |
| Lin's CCC   | 0.891             | 0.894          |

Generated figures correspond to paper Figs. 3–10.

---

## Data Sources (already copied to `data/raw/`)

| File                 | Description                                   |
|----------------------|-----------------------------------------------|
| `ir_frames.csv`      | 670 IR thermal frames (32×24 px), `np.float64` format |
| `station_data.xlsx`  | HD32.1 station: Ta, Tg, RH, Va, PMV, thermocouples    |
| `thermocouple.csv`   | Raw 2-channel rear-wall thermocouple (15-min)  |

---

## Key Physical Assumptions

- Sensor at (x=3.60 m, y=3.15 m, z=1.40 m), FOV 110°×75°
- Glazed wall at x=0, pillar at y=[5.50, 6.30 m]
- Spatial grid: 35×62 points at 0.1 m spacing
- Seated: bcog=0.60 m, Icl=0.65 clo, M=1.2 met, Va=0.10 m/s
- Standing: bcog=1.10 m, Icl=0.50 clo, M=1.2 met, Va=0.10 m/s
- Calibration: first 70 % (n=455); validation: last 30 % (n≈196)

---

## Journal Extension — *Measurement: Sensors*

New analytical modules for the Q1 journal submission (no new data required).

### Modules

| Module | Entry Point | Description |
|--------|------------|-------------|
| **Monte Carlo Uncertainty** | `run_uncertainty.py` | GUM Supplement 1 MC propagation, Pareto ranking, spatial uncertainty maps |
| **Emissivity Sensitivity** | `run_emissivity_analysis.py` | Correction scenarios, per-surface ε sweep, T_ref sweep, 2-D optimisation |
| **Reproducible Notebook** | `notebooks/uncertainty_and_sensitivity_analysis.ipynb` | Step-by-step notebook covering both modules |

### Quick commands

```bash
# A. Monte Carlo uncertainty (seated, 1 000 realisations)
python run_uncertainty.py --posture seated --n-mc 1000

# B. Emissivity sensitivity (both postures, skip 2-D grid for speed)
python run_emissivity_analysis.py --posture both --no-optim

# C. Baseline-method leaderboard
python run_baselines.py --posture both --load-npz

# D. Multi-model comfort comparison (adaptive + local discomfort)
python run_multimodel.py --posture both --load-npz --t-rm 19

# E. Sensor position sensitivity (subsample for quick test)
python run_position_sensitivity.py --posture both --subsample 50

# Use cached base pipeline for speed
python run_uncertainty.py --load-npz --posture seated --n-mc 1000
python run_emissivity_analysis.py --load-npz --posture seated
python run_baselines.py --load-npz --posture seated
python run_multimodel.py --load-npz --posture seated --t-rm 19
```

### Key results

See [`Journal_Extension_Results.md`](Journal_Extension_Results.md) for a full registry of generated figures, tables, and their interpretation.

**Headlines (final aligned pipeline, 669 frames):**
- Standing calibrated model statistically **equivalent to the reference within ±0.10 PMV** (TOST; robust under Newey–West HAC standard errors).
- Expanded uncertainty **U(PMV) ≈ ±0.29** mean / ±0.34 max (k = 2, worst-case datasheet sensor-bias bound ±1.5 °C).
- **Sensor bias (61 %) + clothing insulation (27 %)** dominate the variance budget (87.6 % combined).
- Direct MRT validation: camera tracks radiative dynamics (CCC = 0.81) with a disclosed systematic warm bias of **≈ +1.5 K**.
- Nominal emissivity correction (T_ref = 22 °C) **degrades** agreement (+18 % RMSE) — the enclosure behaves quasi-blackbody.
- Effective reflected temperature **T_ref = 43 °C** (a virtual calibration parameter, not a physical temperature) generalises to held-out data (validation RMSE 0.162 vs 0.241 uncorrected).
- Only the full raycasting pipeline reconstructs **spatially continuous comfort maps** over the 35 × 62 grid; the globe thermometer remains the best point-wise estimator (RMSE 0.162 vs 0.234).

---

## Data

| File | Content | Rows |
|---|---|---|
| `data/raw/ir_frames.csv` | MLX90640 raw frames, 32 × 24 pixel temperatures per frame | 670 |
| `data/raw/station_data.xlsx` | Microclimate reference station (globe-derived PMV, air temperature, RH, air velocity) | 669 aligned |
| `data/raw/thermocouple.csv` | Thermocouple surface temperatures on 5 room surfaces | 670 |

Timestamp alignment yields **669 paired hourly observations** used throughout the analysis. Raw files are immutable; all derived products are written to `outputs/` and `data/processed/`.

## Citing this work

If you use this code or dataset, please cite the companion paper:

> Abo Alzahab, N., Sulpizii, E., Cipollone, V., Serroni, S., Revel, G.M.
> *Spatially resolved mean radiant temperature from a single low-cost infrared sensor:
> Metrological validation, uncertainty quantification, and emissivity sensitivity.*
> Measurement: Sensors (Elsevier), special issue "Extended Papers from IEEE MetroInd4.0 & IoT 2026". Under review.

A Zenodo DOI for this repository will be added here once archiving is complete.

## License

Code is released under the **MIT License** (see `LICENSE`). The experimental dataset
in `data/raw/` is released under **CC-BY-4.0**: you may share and adapt it with attribution.
