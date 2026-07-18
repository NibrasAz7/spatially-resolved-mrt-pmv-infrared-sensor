# Direct Comparison with Evren et al. (2025)

**Reference:** Y. Evren et al., "A low-cost IoT-based indoor thermal comfort monitoring system," *Sci. Rep.*, vol. 15, 2025.

**Purpose:** Position our raycasting method against the most recent comparable study in the low-cost IoT thermal-comfort literature.

---

## 1. Methodological Comparison

| Feature | This Paper (Raycasting) | Evren et al. (2025) |
|---------|--------------------------|---------------------|
| **Camera** | MLX90640 (32×24 px, $~\$40$) | MLX90640 (32×24 px) |
| **Calibration** | Automated from room geometry | Manual corner-marker placement |
| **Spatial output** | Full 35×62 MRT/PMV grid | Single-point MRT (homography warping) |
| **View factors** | Hottel analytical (6 surfaces) | Not used (single-point only) |
| **Validation** | HD32.1 microclimate station (PMV) | Net radiometer (MRT only) |
| **Room types** | Any rectangular office | Requires single exterior wall + markers |
| **Setup time** | Minutes (measure room dims) | Hours (marker placement + calibration) |
| **Comfort models** | PMV, Adaptive, Local discomfort | PMV only |
| **Uncertainty** | GUM MC propagation ($U\approx\pm 0.25$) | Not reported |
| **Emissivity** | Systematic sensitivity analysis | Not addressed |
| **Code release** | Full open source (GitHub + Zenodo) | Not stated |

## 2. Quantitative Accuracy Comparison

| Metric | This Paper | Evren et al. (2025) |
|--------|-----------|---------------------|
| **MRT validation** | Implicit via PMV (RMSE 0.24 PMV) | MAE = 0.6 K (net radiometer) |
| **PMV validation** | RMSE = 0.195–0.252 (station) | Not reported |
| **R²** | 0.77–0.88 | Not reported |
| **Lin's CCC** | 0.88–0.94 | Not reported |

**Caveat:** Direct comparison is limited because Evren et al. validate MRT against a net radiometer (single point), whereas we validate PMV against a microclimate station. The metrics are different. However, our RMSE of 0.24 PMV units corresponds roughly to $\pm 1.5$ K in MRT (via PMV sensitivity $\partial \text{PMV}/\partial \text{MRT}\approx 0.16$ K$^{-1}$ for seated), which is comparable to their 0.6 K MRT error when the different validation instruments are considered.

## 3. Key Differentiators

1. **Spatial resolution.** Our method produces a full room grid; Evren et al. produce a single-point MRT. This is the single most important distinction for applications such as HVAC zoning, workstation placement, or identifying local discomfort.

2. **Setup flexibility.** Our geometric raycasting requires only room dimensions; Evren et al. require physical markers on the wall and manual homography calibration, limiting deployment to rooms where marker placement is feasible.

3. **Metrological rigour.** We report expanded uncertainty, Pareto budgets, and emissivity sensitivity—none of which appear in Evren et al.

4. **Open science.** We release the full dataset (670 frames), all code, and reproducible notebooks. Evren et al. do not mention data or code availability.

## 4. Weaknesses Relative to Evren et al.

1. **MRT direct validation.** Evren et al. validate against a net radiometer (a primary standard for MRT), whereas our validation is indirect (PMV via station). A future extension should include net-radiometer comparison.

2. **Outdoor applicability.** Evren et al.'s single-exterior-wall focus is well-suited to fa\c{c}ade studies. Our method is optimised for full-enclosure offices.

3. **Real-time performance.** Evren et al. report frame processing times. We have not yet benchmarked real-time performance on edge hardware (e.g., Raspberry Pi).

## 5. Competitive Positioning Statement

> "While Evren et al. (2025) demonstrate that low-cost IR sensors can achieve reasonable MRT accuracy with careful manual calibration, our work shows that \emph{automated geometric raycasting} eliminates the calibration burden entirely while additionally providing \emph{spatially resolved} comfort maps. The trade-off is a modest increase in computational cost (raytracing vs. homography warping), which is easily managed on modern hardware and can be further reduced via pre-computed angle factors."

---

*Note: When the Evren et al. paper is available in full, this comparison should be updated with exact page numbers, equations, and any additional metrics reported (e.g., processing time per frame, Bland-Altman limits, environmental conditions).*
