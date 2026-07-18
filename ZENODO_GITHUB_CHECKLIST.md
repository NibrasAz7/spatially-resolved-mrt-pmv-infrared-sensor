# Zenodo Dataset + GitHub Release Checklist

**Purpose:** Final packaging steps for open-source journal submission.

---

## GitHub Repository

### Pre-release tasks
- [x] Create public GitHub repository: `github.com/[username]/mrt_journal_extension`
- [x] Add all code, data, and documentation
- [x] Create `.gitignore` (exclude `__pycache__`, `*.pyc`, `.venv`, LaTeX build artifacts)
- [x] Add LICENSE (MIT for code; CC-BY-4.0 for data — see below)
- [ ] Add `CODE_OF_CONDUCT.md`
- [ ] Add `CONTRIBUTING.md`
- [x] Verify all scripts run from clean environment:
  ```bash
  python -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  python run_uncertainty.py --posture seated --n-mc 50 --no-spatial
  python run_emissivity_analysis.py --posture seated --no-optim
  python run_baselines.py --posture seated --load-npz
  python run_multimodel.py --posture seated --load-npz --t-rm 19
  python run_position_sensitivity.py --posture seated --subsample 50
  ```
- [x] Run full test suite: `pytest tests/ -v` (108 tests pass)

### Repository structure
```
mrt_journal_extension/
├── data/
│   ├── raw/
│   │   ├── ir_frames.csv
│   │   ├── station_data.xlsx
│   │   └── thermocouple.csv
│   └── processed/
│       └── results.npz
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── raycasting.py
│   ├── view_factor.py
│   ├── mrt_engine.py
│   ├── pmv_model.py
│   ├── calibration.py
│   ├── validation.py
│   ├── visualization.py
│   ├── plot_style.py
│   ├── uncertainty/
│   │   ├── __init__.py
│   │   ├── unc_config.py
│   │   ├── emissivity.py
│   │   ├── monte_carlo.py
│   │   └── pareto.py
│   ├── sensitivity/
│   │   ├── __init__.py
│   │   ├── emissivity_sweep.py
│   │   └── position_sweep.py
│   ├── baselines/
│   │   ├── __init__.py
│   │   └── methods.py
│   └── multimodel/
│       ├── __init__.py
│       ├── adaptive.py
│       └── local_discomfort.py
├── notebooks/
│   └── uncertainty_and_sensitivity_analysis.ipynb
├── tests/
├── outputs/
│   ├── uncertainty/
│   ├── sensitivity/
│   ├── baselines/
│   ├── multimodel/
│   └── position_sensitivity/
├── manuscript/
│   └── main.tex
├── docs/
│   ├── Evren_Comparison.md
│   └── Equation_Derivations.md
├── run_uncertainty.py
├── run_emissivity_analysis.py
├── run_baselines.py
├── run_multimodel.py
├── run_position_sensitivity.py
├── main.py
├── README.md
├── Journal_Extension_Results.md
├── ZENODO_GITHUB_CHECKLIST.md
├── requirements.txt
└── LICENSE
```

### GitHub release
- [ ] Tag version: `v1.0.0-journal`
- [ ] Write release notes summarising all analyses
- [ ] Attach generated figures as release assets (optional)

---

## Zenodo Dataset Archive

### Files to archive
- [x] `data/raw/ir_frames.csv` (670 IR frames)
- [x] `data/raw/station_data.xlsx` (station measurements)
- [x] `data/raw/thermocouple.csv` (rear-wall thermocouple)
- [x] `data/processed/results.npz` (base pipeline outputs)
- [x] `outputs/uncertainty/*.csv` (MC results)
- [x] `outputs/sensitivity/*.csv` (emissivity results, including t_ref_sweep_seated.csv)
- [x] `outputs/baselines/*.csv` (leaderboard)
- [x] `outputs/multimodel/*.csv` (adaptive comfort)
- [x] `outputs/position_sensitivity/*.csv` (position differences)

### Metadata (ready to paste into Zenodo upload form)
- [ ] Title: "Single-node low-cost IoT thermal comfort dataset: 670-frame IR/station alignment with spatial MRT/PMV fields"
- [ ] Authors: Nibras Abo Alzahab, Edoardo Sulpizii, Vittoria Cipollone, Serena Serroni, Gian Marco Revel
- [ ] Description: "Dataset and reproducible code for the journal extension of 'Single-node low-cost IoT sensor to measure indoor environmental quality with high spatial resolution' (IEEE MetroInd4.0 & IoT 2026). Contains 670 aligned IR thermal frames (MLX90640, 32x24 px), HD32.1 microclimate station measurements, rear-wall thermocouple traces, processed MRT/PMV spatial fields, Monte Carlo uncertainty budgets, emissivity sensitivity sweeps, baseline-method leaderboards, adaptive comfort evaluations, and sensor position sensitivity analysis. All 108 pytest tests pass."
- [ ] Keywords: thermal comfort, infrared thermography, PMV, mean radiant temperature, indoor environment, uncertainty quantification, Monte Carlo, emissivity, view factor, IoT sensor
- [ ] License: MIT (code) + CC-BY-4.0 (data)
- [ ] Related publication: [link to journal article once published]
- [ ] DOI reservation: [reserve before submission]
- [ ] Resource type: Dataset + Software
- [ ] Version: v1.0.0-journal

---

## README Updates Needed

- [ ] Add Zenodo DOI badge
- [ ] Add GitHub Actions CI badge (if CI is configured)
- [ ] Update citation section with BibTeX entry
- [x] Add "News" section mentioning journal extension
- [x] Verify all CLI examples are current

---

## Post-Submission

- [ ] Update manuscript with actual Zenodo DOI
- [ ] Update GitHub release with manuscript PDF (after acceptance)
- [ ] Archive preprint on arXiv or TechRxiv (if desired)

---

*Checklist created: 2025-06-17*
*Last updated: 2026-07-18 — git repo initialised, LICENSE/.gitignore added, 108 tests passing*
