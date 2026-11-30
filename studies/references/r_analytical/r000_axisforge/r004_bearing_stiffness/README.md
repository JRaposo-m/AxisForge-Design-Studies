# r004 bearing stiffness and contact constant

## 1. Reference
The stiffness of a single-row angular-contact ball bearing with rigid rings (Hernot, Sartor and Guillot 2000) and
the dimensionless Hertz point contact behind the ball contact constant (Harris and Kotzalas 2007, vol. 1, ch. 6).
Hernot writes the ball loads `Q = k delta^n` of a ring displacement `(delta_a, delta_r)` as `[K]{delta} = {F}`
with a 2x2 secant matrix `K` built from three load-distribution integrals `J_aa`, `J_ra`, `J_rr` (Eq. 14, Table 2),
gives closed-form fits of them (Appendix 1) and shows the tangent matrix is `K_T = n K` (Eq. 16). Harris tabulates
`a*`, `b*`, `delta*` against the curvature difference `F(rho)` (Table 6.1). r004 writes these formulas itself and
judges them against the print. The judge, later, of AxisForge `ContactBearingStiffness` (secant `K_r`, `K_a`),
`iso16281._chi` (`kappa = a*/b*`) and `PointContactStiffness._inner_term/_outer_term` (the `delta*` form), at
AxisForge ce2cb91: that comparison is a v criterion (v004, proposed), not r004's (rule 13). An independent judge:
NumPy, SciPy and the standard library; it imports no other r and no library function.

## 2. Sources
| Key | What | Equation / table | Page |
|---|---|---|---|
| Hernot2000 | ball compression `delta_psi = max(0, delta_a sin a + delta_r cos a cos psi)`, `Q = k delta^n`, `Q_max`, `eps`, Sjovall `J_a`, `J_r`, force law | Eqs (1)-(9), Figs 1-2 | 84 (PDF 2) |
| Hernot2000 | secant matrix `K` (Eqs 10-13), integrals `J_aa`, `J_ra`, `J_rr` with power `n - 1` (Eq. 14), rectangle integration (no step printed), `K_T = n K` (Eq. 16) | Eqs (10)-(17) | 84-85 (PDF 2-3) |
| Hernot2000 | closed-form fits for `0 <= eps <= 1` and `eps >= 1`, stated gap above 1 % only for `J_ra < 5e-3` | Appendix 1 | 88-89 (PDF 6-7) |
| Hernot2000 | `J_aa`, `J_ra`, `J_rr` at 19 `eps` (and 0, infinity) | Table 2 | 89 (PDF 7) |
| Harris2007_vol1 | `F(rho)` against `kappa`, complete elliptic integrals `F`, `E` (parameter `1 - 1/kappa^2`) | Eqs 6.30-6.32 | PDF 127-128 |
| Harris2007_vol1 | `a`, `b`, `delta` from `a*`, `b*`, `delta*`; `a*`, `b*`, `delta*` from `kappa`, `F`, `E` | Eqs 6.38-6.46 | PDF 128-129 |
| Harris2007_vol1 | `a*`, `b*`, `delta*` at 21 `F(rho)` (and 0, 1) | Table 6.1 | PDF 129 |
Equations read from the page images (`Tese/06_Library/_evidence/reference_harvest/_evidence/pages/axisforge/`
Hernot2000_p2/p3/p6/p7, Harris2007_vol1_p129; PDF p. 127-128 rendered from the library PDF). Values copied from the
harvest (`06_Library/_evidence/reference_harvest/test_data/`), not retyped.

## 3. Scope and validity
- Rigid rings, rigid shaft and housing; static; the contact angle is the same for every ball and does not change
  under load (Hernot Sec. 2.1: the compression is the projection of the displacement on the initial contact line).
  A model whose contact angle follows the load (AxisForge ISO/TS 16281) differs by that effect.
- The integrals are the continuous limit (balls spread evenly round the circle).
- Hernot evaluates Eq. (14) "from a basic Riemann integration using rectangles" (p. 85) and does not print the
  step. r004 integrates Eq. (14) to about 1e-12 with QUADPACK Jacobi weights after the substitution
  `u = (1 - cos psi)/(2 eps)`: **the same technique as r002 `sjovall_integrals`, written again here, not imported**
  (an r imports no other r). Without the step his rule cannot be reproduced, so Table 2 is a RECORD (decision D11).
- **Naming (finding AF-F8).** Hernot's `K` is the *coupled* secant matrix (`F = K delta`, `K_T = n K`).
  AxisForge `ContactBearingStiffness` stores the *uncoupled* secants `K_r = F_r/delta_r` and `K_a = F_a/delta_a`;
  in Hernot's terms `K_r = K22 + K12 delta_a/delta_r` and `K_a = K11 + K12 delta_r/delta_a`. Neither is the
  tangent stiffness `n K`. A naming point, not a defect: a v comparing them states which one it compares.
- `delta_r >= 0` (the radial axis is chosen along the displacement); `A = delta_a sin a + delta_r cos a <= 0`
  compresses no ball and gives `K = 0`; `delta_r = 0` is the pure axial case (`eps` infinite).
- `hertz_dimensionless` takes `0 <= F(rho) < 1` (1 is the line contact); `F(rho)` below about 1e-6 loses relative
  accuracy (Eq. 6.30 is 0/0 at `kappa = 1`); Table 6.1 starts at 0.1075.
- Domain errors raise `ValueError`: `eps < 0` or nan, `n < 1`, `Z < 1`, `k <= 0`, `alpha` outside `[0, pi/2)`,
  `delta_r < 0`, `F(rho)` outside `[0, 1)`.

## 4. Public API
```python
from studies.references.r_analytical.r000_axisforge.r004_bearing_stiffness import (
    N_POINT, stiffness_integrals, hernot_fits, stiffness_matrix, hertz_dimensionless)
stiffness_integrals(eps, n=N_POINT) -> dict         # J_aa, J_ra, J_rr (Eq. 14, power n - 1)
hernot_fits(eps) -> dict                            # J_aa, J_ra, J_rr (Appendix 1, n = 1.5)
stiffness_matrix(Z, k, n, alpha, delta_a, delta_r) -> dict   # K (2x2, on (delta_a, delta_r)), eps
hertz_dimensionless(F_rho) -> dict                  # kappa, a_star, b_star, delta_star
```
**Conventions.** Any consistent units (docstrings quote SI: `k` in N/m^n, `K` in N/m); `alpha` in rad. `psi = 0` is
the most loaded ball, along `delta_r`; `delta_a > 0` compresses the contacts of angle `alpha`. Forces are those
applied to the inner ring that the balls balance. `stiffness_integrals(eps, n + 1)` gives Sjovall's `J_a`, `J_r` of
exponent `n` (keys `J_aa`, `J_ra`), the integrals of the force law Eq. (9).

## 5. Data
`published/hernot2000_table2.csv` (Table 2, 19 `eps` x 3 integrals = 57 rows) and
`published/harris2007_vol1_table6_1.csv` (Table 6.1, 21 `F(rho)` x 3 = 63 rows): the harvest rows copied unchanged
(long schema `case, quantity, unit, value, printed_page, kind, resolution, note`). The printed end rows (`eps` 0 and
infinity; `F(rho)` 0 and 1) are not in the harvest; the `eps -> inf` limits are criterion C5.
Notes on the data (harvest catalogue AF-010, AF-014; findings AF-F9, AF-F13):
- Table 2 labels 1.11, 1.43, 1.67, 3.33 are rounded 10/9, 10/7, 5/3, 10/3; C1 computes at the printed label and
  records the fraction too.
- Table 2 `J_ra(0.7)`: the text layer drops a zero (0.284); the image prints 0.2840.
- Table 6.1 `F(rho)` 0.4795: `delta*` printed 0.9429, exact Hertz 0.94320 (3 units; AF-F9 "probable misprint",
  not proven): RECORD.

## 6. Criteria (`tests/test_r004.py`; fixed 2026-11-30 before the first run)
"Unit" = one unit of the last printed digit of the printed value.
| ID | Quantity | Rows | Verdict rule |
|---|---|---|---|
| C1 | Table 2: `J_aa`, `J_ra`, `J_rr` (Eq. 14, `n = 1.5`) at the printed `eps` | AF-010, 57 | RECORD (D11: Hernot's rectangle step not printed). Records computed, printed, gap in units; at 1.11/1.43/1.67/3.33 also the value at 10/9, 10/7, 5/3, 10/3. Asserts only what is certain: the r's quadrature equals a midpoint-rectangle rule of Eq. (14) with 2^18 steps to 1e-6 (rule error about `h^1.5` ~ 1e-7) |
| C2 | Appendix 1 fits against the integrals, relative gap | AF-011; the 19 Table 2 `eps` and 41 `eps` log-spaced 0.01-100, x 3 integrals, rows with integral `J_ra < 5e-3` excluded (as printed) | 1 % (stated by Hernot) |
| C3 | (a) `K delta = F` with `F` from Eq. (9) (Sjovall `J_a`, `J_r` of power `n`, a separate quadrature); (b) `K_T = n K` with `K_T` the derivative of Eq. (9) by the chain rule (`dA/d delta`, `d eps/d delta` of Eq. 8, `dJ/d eps` by Leibniz's rule: the integrand vanishes at the zone edge) | AF-012; `alpha` 40 deg, `eps` 0.3, 0.5, 0.8, 1, 1.5, 5 (`n` 1.5), `eps` 0.7 (`n` 10/9), `alpha` 0 (`eps` 0.5), pure axial ((a) only) | rel 1e-10 (max over the matrix / vector) |
| C4 | Table 6.1: `a*`, `b*`, `delta*` from Eqs 6.30-6.32, 6.44-6.46 at the printed `F(rho)` | AF-014, 63 | 1 unit (`F(rho)` printed rounded); `F(rho)` 0.4795 `delta*` RECORD (AF-F9): records printed 0.9429 and computed, asserts the computed value 0.94320 to half a unit of the 5th digit |
| C5 | `eps -> inf`: `stiffness_integrals` and `hernot_fits` at `eps = inf` give 1, 0, 1/2; the integrals approach them as `1/eps`: `eps (1 - J_aa) -> (n-1)/2`, `eps J_ra -> (n-1)/4`, `eps (1/2 - J_rr) -> (n-1)/4` at `eps = 1e6` | Table 2 last row | exact at infinity; rel 1e-5 at `eps = 1e6` (next term `O(1/eps)`) |
Domain errors (section 3) are tested too (`test_domain_errors`; validity, not a criterion).

Result (first run, 2026-11-30, `318 passed, 6 skipped`):
| ID | Verdict |
|---|---|
| C1 | RECORD, 57 rows. At the printed labels 41 of 57 within half a unit; with 10/9, 10/7, 5/3, 10/3 for the rounded labels all 12 of those rows fall within half a unit (largest 0.50 unit), leaving 7 rows beyond: `eps` 0.30 `J_aa` +4.1 units (AF-F13), `J_ra` -0.8, `J_rr` -0.6; 0.70 `J_aa` +1.5, `J_ra` -1.1; 0.80 `J_aa` -1.1; 1.25 `J_aa` -0.50. Quadrature = fine rectangle rule: pass |
| C2 | PASS, 165 rows (6 excluded, `J_ra < 5e-3` at `eps` >= 25); largest gap 0.99 % (`J_ra`, `eps` 25.1) |
| C3 | PASS, `K delta = F` 9 cases, `K_T = n K` 8 cases, rel 1e-10 |
| C4 | PASS 62 of 62 within 1 unit (largest 0.82 unit, `a*` at 0.4795); RECORD `delta*` at 0.4795: computed 0.943198, printed 0.9429 (3.0 units) |
| C5 | PASS (limits exact at infinity; `1/eps` approach at `eps = 1e6`, `n` 1.5, 10/9, 2) |

## 7. Depends on
NumPy, SciPy (`quad` with Jacobi weights, `brentq`, `ellipkm1`, `ellipe`) and the standard library. Nothing from
`studies/`, AxisForge, SlipPY or the bridge (rule 13, `tests/test_imports.py`). Written at design-studies `c3db1ab`
(branch `refactor/references-p1`). Blockers: none.

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r000_axisforge\r004_bearing_stiffness
```
No `study.py` and no `results/`: the tests against the published tables are the case.
