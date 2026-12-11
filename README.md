# Spatially Resolved Mean Radiant Temperature and PMV Comfort Mapping from a Single Low-Cost Infrared Sensor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25088297.svg)](https://doi.org/10.5281/zenodo.25088297)

**Replication code and dataset**: everything needed to reproduce the measurements,
validation results, uncertainty budget, and figures of the companion paper.

## What this is

A low-cost Melexis MLX90640 thermopile array (32 × 24 pixels, ~50 € class) mounted
in a real office watches every wall, the floor, the ceiling, and the glazed facade.
This repository contains the full pipeline that turns those raw infrared frames into
**spatially resolved mean radiant temperature (MRT) and Predicted Mean Vote (PMV)
comfort maps over a 35 × 62 point room grid**, plus the complete experimental
dataset (669 aligned hourly frames) and the reference measurements needed to
validate the method:

- **geometric raycasting** of every pixel onto the room's seven planar surfaces,
- **angle-factor MRT reconstruction** at each grid point (ISO 7726 practice),
- **Fanger PMV** solved per grid node,
- **validation** against globe-thermometer and thermocouple references
  (MAE/RMSE/Lin's CCC, TOST equivalence testing with autocorrelation-robust inference),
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

## Project structure

```text
├── data/raw/           ir_frames.csv  station_data.xlsx  thermocouple.csv
├── data/processed/     (auto-generated .npz cache)
├── src/
│   ├── config.py          Room geometry, sensor params, grid, occupant configs
│   ├── data_loader.py     Load & align all three raw data sources
│   ├── raycasting.py      Pinhole camera model + 7-surface depth-buffer segmentation
│   ├── view_factor.py     Hottel analytical + Fanger projected angle factors
│   ├── mrt_engine.py      35×62 MRT/PMV grid computation per frame
│   ├── pmv_model.py       Fanger ISO 7730 PMV/PPD
│   ├── calibration.py     70/30 chronological split + additive bias correction
│   ├── validation.py      MAE, RMSE, R², Lin's CCC, Bland-Altman, t/Wilcoxon
│   ├── visualization.py   All paper figures
│   ├── uncertainty/       Monte Carlo uncertainty quantification
│   ├── sensitivity/       Emissivity correction & sensitivity analysis
│   ├── baselines/         Simplified MRT estimators + leaderboard
│   └── multimodel/        Alternative comfort paradigms
├── notebooks/             Step-by-step Jupyter notebook (uncertainty + sensitivity)
├── tests/                 108 unit tests for the physics and analysis modules
├── outputs/               All generated figures, tables, and analysis CSVs
├── docs/                  Equation derivations and comparison notes
├── main.py                        End-to-end pipeline entry point
├── run_metrological_validation.py MRT validation, TOST equivalence, T_ref split
├── run_acf_diagnostic.py          Residual autocorrelation + Newey-West TOST
├── run_uncertainty.py             Monte Carlo uncertainty analysis
├── run_emissivity_analysis.py     Emissivity sensitivity
├── run_baselines.py               Baseline-method leaderboard
├── run_multimodel.py              Multi-model comfort comparison
├── run_position_sensitivity.py    Sensor position sweep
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

## Reproduce the paper results

```bash
# Full pipeline (both postures, all figures)
python main.py

# Metrological validation: direct MRT validation vs thermocouple/globe
# references, TOST equivalence testing, T_ref train/validation split
python run_metrological_validation.py

# Residual autocorrelation diagnostic + Newey-West HAC TOST re-test
python run_acf_diagnostic.py

# Monte Carlo uncertainty budget (seated, 1000 realisations)
python run_uncertainty.py --posture seated --n-mc 1000

# Emissivity sensitivity analysis
python run_emissivity_analysis.py --posture both --no-optim

# Baseline-method leaderboard / multi-model comparison / position sweep
python run_baselines.py --posture both --load-npz
python run_multimodel.py --posture both --load-npz --t-rm 19
python run_position_sensitivity.py --posture both --subsample 50
```

Useful options for `main.py`:

```bash
python main.py --no-figures     # skip figure generation
python main.py --posture seated # single posture
python main.py --save-npz       # write result cache
python main.py --load-npz       # reuse cache (skips MRT/PMV recomputation)
```

**Expected runtime** on a laptop (Intel i7):

- First run: ~15-30 min (view-factor pre-computation for 35×62×2 grid)
- With `--load-npz`: under 30 s

### Validation metrics you should obtain

Results are written to `outputs/metrological/` and `outputs/tables/`.
The key values reported in the paper (669 aligned frames):

| Metric    | Seated (uncalibrated) | Standing (calibrated, held-out) |
|-----------|-----------------------|---------------------------------|
| MAE       | 0.208                 | 0.104                           |
| RMSE      | 0.234                 | 0.157                           |
| R²        | 0.820                 | 0.917                           |
| Lin's CCC | 0.918                 | 0.962                           |

Headline analyses:

- Standing calibrated model statistically **equivalent to the reference within
  ±0.10 PMV** (TOST; confirmed with Newey-West HAC standard errors after the
  residual autocorrelation diagnostic).
- Expanded uncertainty **U(PMV) ≈ ±0.29** mean / ±0.34 max (k = 2, worst-case
  datasheet sensor-bias bound ±1.5 °C).
- **Sensor bias (61 %) + clothing insulation (27 %)** dominate the variance
  budget (87.6 % combined).
- Direct MRT validation: camera tracks radiative dynamics (CCC = 0.81) with a
  disclosed systematic warm bias of **≈ +1.5 K**.
- Nominal emissivity correction (T_ref = 22 °C) **degrades** agreement (+18 %
  RMSE): the enclosure behaves quasi-blackbody.
- Effective reflected temperature **T_ref = 43 °C** (a virtual calibration
  parameter, not a physical temperature) generalises to held-out data
  (validation RMSE 0.162 vs 0.241 uncorrected).
- Only the full raycasting pipeline reconstructs **spatially continuous comfort
  maps**; the globe thermometer remains the best point-wise estimator
  (RMSE 0.162 vs 0.234).

---

## Run the tests

```bash
pytest tests/ -v
```

108 tests across 7 files: core physics (`test_raycasting.py`, `test_view_factor.py`,
`test_pmv_model.py`), uncertainty propagation (`test_uncertainty.py`), emissivity
and position sensitivity (`test_sensitivity.py`), baseline estimators
(`test_baselines.py`), adaptive comfort and local discomfort (`test_multimodel.py`).

---

## Dataset

Three raw data files, timestamp-aligned to **669 paired hourly observations**:

| File | Content | Rows |
| --- | --- | --- |
| `data/raw/ir_frames.csv` | MLX90640 thermal frames: 32 × 24 pixel temperatures per frame, °C | 670 |
| `data/raw/station_data.xlsx` | HD32.1 microclimate reference station: air temperature, globe temperature, RH, air velocity, on-board PMV/PPD, plus five wall-surface thermocouple channels (Tmw1-Tmw5) and the computed radiant temperature | 669 aligned |
| `data/raw/thermocouple.csv` | Independent two-channel rear-wall thermocouple logger (15-min sampling) | 670 |

Raw files are immutable; all derived products are written to `outputs/` and
`data/processed/`.

### Measurement configuration

- Sensor position: (x = 3.60 m, y = 3.15 m, z = 1.40 m), FOV 110° × 75°
- Glazed wall at x = 0, pillar at y ∈ [5.50, 6.30 m]
- Spatial grid: 35 × 62 points at 0.1 m spacing
- Occupant parameters aligned with the reference station's own conventions:
  both postures I_cl = 0.70 clo, M = 1.2 met, v_a = 0.01 m/s;
  seated centre of gravity 0.60 m, standing 1.10 m
- Calibration: additive bias correction fit on the first 70 % of frames
  (chronological), evaluated only on the held-out final 30 %

---

## Citing this work

If you use this code or dataset, please cite the companion paper:

> Abo Alzahab, N., Sulpizii, E., Cipollone, V., Serroni, S., Revel, G.M.
> *Spatially resolved mean radiant temperature from a single low-cost infrared sensor:
> Metrological validation, uncertainty quantification, and emissivity sensitivity.*
> Measurement: Sensors (Elsevier), special issue "Extended Papers from IEEE MetroInd4.0 & IoT 2026". Under review.

This repository is archived on Zenodo: [doi.org/10.5281/zenodo.25088297](https://doi.org/10.5281/zenodo.25088297) (concept DOI, always resolves to the latest version).

```bibtex
@software{aboalzahab_mrt_replication,
  author    = {Abo Alzahab, Nibras and Sulpizii, Edoardo and Cipollone, Vittoria and Serroni, Serena and Revel, Gian Marco},
  title     = {Spatially Resolved Mean Radiant Temperature and PMV Comfort Mapping
               from a Single Low-Cost Infrared Sensor: Replication Code and Dataset},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25088297},
  url       = {https://doi.org/10.5281/zenodo.25088297}
}
```

## License

Code is released under the **MIT License** (see `LICENSE`). The experimental dataset
in `data/raw/` is released under **CC-BY-4.0**: you may share and adapt it with attribution.
