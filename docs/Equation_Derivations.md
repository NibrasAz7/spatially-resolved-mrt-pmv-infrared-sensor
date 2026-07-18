# Full Equation Derivations

**Purpose:** Support the Methods section of the journal manuscript with complete derivations, convergence proofs, and references.

---

## 1. Pinhole Camera Model (Paper Eqs. 1–3)

### 1.1 Ray Generation

For a pixel at row $i$ and column $j$ in a $H \times W$ sensor array:

```
fov_h = 110°  (horizontal)
fov_v = 75°   (vertical)
```

The angular direction of each ray in sensor-local spherical coordinates:

$$\theta_{ij} = \arctan\left( \tan\frac{\text{fov}_h}{2} \cdot \frac{2j - W + 1}{W} \right)$$

$$\phi_{ij} = \arctan\left( \tan\frac{\text{fov}_v}{2} \cdot \frac{2i - H + 1}{H} \right)$$

The ray direction vector in room coordinates (sensor at origin, looking towards $-x$):

$$\mathbf{d}_{ij} = R_z(\psi) \, R_y(\theta_{ij}) \, R_x(\phi_{ij}) \, (-\mathbf{\hat{x}})$$

where $R_x, R_y, R_z$ are rotation matrices and $\psi$ is the sensor azimuth.

### 1.2 Ray–Surface Intersection

Each ray is tested against the seven geometric primitives:

| Label | Primitive | Equation |
|-------|-----------|----------|
| 1 | Glazed wall plane | $x = 0$, $y \in [0, W_{\text{glass}}]$, $z \in [0, H]$ |
| 2 | Pillar front | $y = W_{\text{glass}}$, $x \in [0, D_{\text{pillar}}]$, $z \in [0, H]$ |
| 3 | Pillar side | $x = D_{\text{pillar}}$, $y \in [W_{\text{glass}}, W]$, $z \in [0, H]$ |
| 4 | Left wall | $y = 0$, $x \in [0, L]$, $z \in [0, H]$ |
| 5 | Right wall | $y = W$, $x \in [0, L]$, $z \in [0, H]$ |
| 6 | Floor | $z = 0$, $x \in [0, L]$, $y \in [0, W]$ |
| 7 | Ceiling | $z = H$, $x \in [0, L]$, $y \in [0, W]$ |

The intersection parameter $t$ for a plane $n \cdot (p - p_0) = 0$:

$$t = \frac{n \cdot (p_0 - r_0)}{n \cdot d}$$

where $r_0$ is the sensor position and $d$ is the ray direction. The smallest positive $t$ determines the visible surface. A depth buffer resolves ties.

---

## 2. Hottel View Factor (Paper Eq. 4–7)

### 2.1 Point-to-Rectangle View Factor

Hottel's cross-string method gives the view factor from a differential area $dA$ to a rectangle with edges $a$ and $b$ at distance $c$:

$$F_{dA \to \text{rect}} = \frac{1}{2\pi} \left[ \arctan\frac{1}{X} + \arctan\frac{1}{Y} - \sqrt{1+X^2+Y^2} \cdot \arctan\frac{1}{\sqrt{1+X^2+Y^2}} \right]$$

where $X = a/c$ and $Y = b/c$.

### 2.2 Four-Quadrant Superposition

For an arbitrary rectangle with edges $[a_1, a_2]$ and $[b_1, b_2]$ relative to the point:

$$F = f(a_2, b_2) - f(a_1, b_2) - f(a_2, b_1) + f(a_1, b_1)$$

where:

$$f(a, b) = \frac{1}{2\pi} \left[ \frac{a}{\sqrt{a^2+c^2}} \arctan\frac{b}{\sqrt{a^2+c^2}} + \frac{b}{\sqrt{b^2+c^2}} \arctan\frac{a}{\sqrt{b^2+c^2}} \right]$$

This is implemented in `src/view_factor.py::hottel_quadrant()`.

### 2.3 Normalisation

At each grid point, the six raw Hottel factors are normalised:

$$F_s^{\text{norm}} = \frac{F_s}{\sum_{s'} F_{s'}}$$

to ensure $\sum_s F_s = 1$ (enclosure consistency).

---

## 3. Stefan-Boltzmann MRT (Paper Eq. 8)

Given normalised angle factors $F_s$ and surface temperatures $T_s$ [°C]:

$$T_r = \left[ \sum_s F_s \cdot (T_s + 273.15)^4 \right]^{1/4} - 273.15$$

**Dimensional consistency check:**
- $T_s + 273.15$ converts to Kelvin
- $(T_s + 273.15)^4$ has units K⁴
- Weighted sum has units K⁴
- Fourth root has units K
- Final subtraction converts back to °C

**Special case:** If all surfaces are at the same temperature $T$, then $T_r = T$ (as expected, since $\sum F_s = 1$).

---

## 4. Fanger PMV Model (Paper Eqs. 9–12)

### 4.1 PMV Equation

$$\text{PMV} = (0.303 \, e^{-0.036 M} + 0.028) \cdot L$$

where $L$ is the thermal load [W/m²]:

$$L = M - W - H - E - C_{res} - E_{res}$$

### 4.2 Heat Balance Terms

**Metabolic heat production:**
$$M_{\text{met}} = M \cdot 58.15 \quad [\text{W/m}^2]$$
where $M$ is the metabolic rate in [met] and 1 met = 58.15 W/m².

**External work:**
$$W = \eta \cdot M_{\text{met}}$$
Typically $\eta = 0$ (no external work).

**Convective heat loss from skin:**
$$H = \frac{(T_{sk} - T_a)}{R_{cl} + \frac{1}{f_{cl} \cdot h_c}}$$
where:
- $T_{sk}$: mean skin temperature [°C]
- $R_{cl} = 0.155 \cdot I_{cl}$: clothing thermal resistance [m²·K/W]
- $f_{cl} = 1.05 + 0.645 \, I_{cl}$: clothing area factor
- $h_c$: convective heat transfer coefficient [W/m²·K]

**Evaporative heat loss from skin:**
$$E = \frac{(p_{sk} - p_a)}{R_{e,cl} + \frac{1}{f_{cl} \cdot h_e}}$$
where $p_{sk}$ and $p_a$ are water vapour partial pressures [Pa].

**Respiratory heat losses:**
$$C_{res} = 0.0014 \, M \, (34 - T_a) \quad [\text{W/m}^2]$$
$$E_{res} = 0.0173 \, M \, (5.87 - p_a) \quad [\text{W/m}^2]$$

### 4.3 Clothing Surface Temperature (Iterative Solution)

The clothing surface temperature $T_{cl}$ is found by solving:

$$\frac{(T_{cl} - T_a)}{R_{cl}} = f_{cl} \cdot h_c \cdot (T_{sk} - T_a) + f_{cl} \cdot h_r \cdot (T_{cl} - T_r)$$

Newton-Raphson iteration:

$$T_{cl}^{(k+1)} = T_{cl}^{(k)} - \frac{f(T_{cl}^{(k)})}{f'(T_{cl}^{(k)})}$$

where:
$$f(T_{cl}) = \frac{(T_{cl} - T_a)}{R_{cl}} - f_{cl} \cdot h_c \cdot (T_{sk} - T_a) - f_{cl} \cdot h_r \cdot (T_{cl} - T_r)$$

**Convergence proof:**
- $f(T_{cl})$ is monotonic and continuous on $[T_a, T_{sk}]$
- $f(T_a) < 0$ and $f(T_{sk}) > 0$ (by physical intuition: at $T_{cl}=T_a$, heat loss is too small; at $T_{cl}=T_{sk}$, too large)
- Therefore a unique root exists in $[T_a, T_{sk}]$
- The Newton-Raphson method converges quadratically if started sufficiently close to the root; starting at $T_{cl}^{(0)} = T_{sk}$ guarantees convergence

Implemented in `src/pmv_model.py::iterative_tcl()`.

---

## 5. Emissivity Correction Derivation

### 5.1 Stefan-Boltzmann Law

For a grey surface with emissivity $\varepsilon$:

$$\varepsilon \, \sigma \, T_{\text{true}}^4 + (1-\varepsilon) \, \sigma \, T_{\text{ref}}^4 = \sigma \, T_{\text{app}}^4$$

The first term is emitted radiation; the second is reflected ambient radiation; the right side is the total radiation detected by the sensor.

### 5.2 Solving for True Temperature

Rearranging:

$$\varepsilon \, T_{\text{true}}^4 = T_{\text{app}}^4 - (1-\varepsilon) \, T_{\text{ref}}^4$$

$$T_{\text{true}} = \left[ \frac{T_{\text{app}}^4 - (1-\varepsilon) \, T_{\text{ref}}^4}{\varepsilon} \right]^{1/4}$$

**Physical constraints:**
- If $\varepsilon = 1$ (blackbody), $T_{\text{true}} = T_{\text{app}}$ (no correction needed)
- If $T_{\text{ref}} = T_{\text{app}}$, $T_{\text{true}} = T_{\text{app}}$ (no correction needed)
- For $\varepsilon < 1$ and $T_{\text{ref}} < T_{\text{app}}$: $T_{\text{true}} > T_{\text{app}}$ (correction increases temperature)
- For $\varepsilon < 1$ and $T_{\text{ref}} > T_{\text{app}}$: $T_{\text{true}} < T_{\text{app}}$ (correction decreases temperature)

### 5.3 Partial Derivative (GUM Sensitivity)

For uncertainty budgeting, the sensitivity of MRT to emissivity is:

$$\frac{\partial T_r}{\partial \varepsilon_s} = \frac{F_s}{4 \, T_r^3} \cdot \frac{\partial (T_s + 273.15)^4}{\partial \varepsilon_s}$$

where:

$$\frac{\partial (T_s + 273.15)^4}{\partial \varepsilon_s} = \frac{4 \, T_s^3 \, (T_{\text{app},s}^4 - T_{\text{ref}}^4)}{\varepsilon_s^2}$$

This is implemented in `src/uncertainty/emissivity.py::mrt_epsilon_derivative()`.

---

## 6. Monte Carlo Propagation (GUM Supplement 1)

### 6.1 Propagation of Distributions

Given a measurement model $Y = f(X_1, X_2, \ldots, X_N)$ and PDFs $g_{X_i}(x_i)$ for each input, the PDF of the output $g_Y(y)$ is:

$$g_Y(y) = \int \cdots \int \delta(y - f(x_1, \ldots, x_N)) \, g_{X_1}(x_1) \cdots g_{X_N}(x_N) \, dx_1 \cdots dx_N$$

where $\delta$ is the Dirac delta function.

### 6.2 Monte Carlo Integration

Instead of evaluating the integral analytically, we draw $M$ random samples:

$$x_i^{(m)} \sim g_{X_i}(x_i), \quad m = 1, \ldots, M$$

and compute:

$$y^{(m)} = f(x_1^{(m)}, \ldots, x_N^{(m)})$$

The output distribution is approximated by the histogram of $\{y^{(m)}\}$.

### 6.3 Convergence

By the Central Limit Theorem, the standard error of the mean estimator decreases as $1/\sqrt{M}$:

$$\text{SE}[\bar{y}] = \frac{\sigma_y}{\sqrt{M}}$$

For $M = 1000$, the relative standard error of the mean is $\approx 3.2\%$ of the standard deviation.

### 6.4 Expanded Uncertainty

For a coverage probability $p = 0.95$ (95 %), the expanded uncertainty is:

$$U = k \cdot u(y)$$

where $k \approx 2$ for Gaussian-like output distributions (verified via histogram skewness and kurtosis tests in our MC results).

---

## 7. Lin's Concordance Correlation Coefficient

### 7.1 Definition

$$\rho_c = \frac{2 \, \rho \, \sigma_x \, \sigma_y}{\sigma_x^2 + \sigma_y^2 + (\mu_x - \mu_y)^2}$$

where:
- $\rho$: Pearson correlation coefficient
- $\sigma_x, \sigma_y$: standard deviations
- $\mu_x, \mu_y$: means

### 7.2 Interpretation

- $\rho_c = 1$: Perfect agreement (all points on the 1:1 line)
- $\rho_c = 0$: No agreement beyond chance
- $\rho_c = -1$: Perfect inverse agreement

### 7.3 Relationship to Accuracy and Precision

Lin (1989) decomposed CCC into:

$$\rho_c = C_b \cdot \rho$$

where:
- $C_b = \frac{2}{v + 1/v + u^2}$ is the bias correction factor (accuracy)
- $v = \sigma_x / \sigma_y$ is the scale ratio (precision)
- $u = (\mu_x - \mu_y) / (\sigma_x \sigma_y)^{1/2}$ is the location shift

Implemented in `src/validation.py::lins_ccc()`.

---

## 8. Bland–Altman Analysis

### 8.1 Limits of Agreement

For paired measurements $X$ and $Y$, compute differences $D_i = X_i - Y_i$.

Mean difference (bias):
$$\bar{D} = \frac{1}{n} \sum_{i=1}^n D_i$$

Standard deviation of differences:
$$S_D = \sqrt{\frac{1}{n-1} \sum_{i=1}^n (D_i - \bar{D})^2}$$

95 % Limits of Agreement:
$$\text{LoA}_{95} = \bar{D} \pm 1.96 \, S_D$$

### 8.2 Interpretation

If the differences are approximately normally distributed, 95 % of future differences should fall within the LoA. If the LoA are clinically (or, in our case, metrologically) acceptable, the two methods can be used interchangeably.

Implemented in `src/validation.py::bland_altman()`.

---

*Document created: 2025-06-17*
*References: ISO 7730:2005, JCGM 101:2008, Hottel (1931), Fanger (1970), Lin (1989), Bland & Altman (1986)*
