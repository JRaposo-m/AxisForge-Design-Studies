# r03_load_zone: static load zone of a single-row rolling bearing

## 1. Reference
The static distribution of the load among the rolling elements of a single-row bearing with rigid rings
(Harris and Kotzalas 2007, vol. 1, ch. 7): each element is a nonlinear spring `Q = K_n delta^n` between the
rings; a relative ring displacement (`delta_r`, `delta_a`) compresses the elements on one side, the
compression falls off with the azimuth `psi` and stops at the limiting angle `psi_l`; the element forces
balance the applied `F_r`, `F_a`. It holds the Stribeck constant, the Sjovall integrals `J_r(eps)`,
`J_a(eps)` (point and line contact, Tables 7.1 and 7.4), the element loads `Q_j` at given azimuths for a
given displacement, the displacement that balances given loads (element by element or in the continuous
form of the tables), and the Hertz series of the two contacts of an element: `K_n` from the contact
constants `K_i`, `K_o`, the total approach `delta_i + delta_o`, and the ring shift `delta_r` from `Q_max`
(radial bearing). The contact constants are inputs: r03 computes no Hertz contact (a v case takes them
from r02 `hertz(...).delta_m`, `K = Q / delta^1.5`). Reference of v003 (load zone: `Q_j`, `Q_max`, `eps`,
`delta_r`, `delta_a`), v004 (stiffness), v105 (the `c_p` row: series of the two contacts, with r02's
contacts) and s004 (`delta_r` from `Q_max`). An independent judge (D-0036 amendment rule 13): NumPy,
SciPy and the standard library; it imports no other r. Of the library functions rule 13 allows
(`R_VERIFIED` in `tests/test_imports.py`: SlipPY `hertz_full`) it needs none.

## 2. Sources
| Key | What | Equation / table | PDF page |
|---|---|---|---|
| Harris2007_vol1 | load-deflection `Q = K delta^n`, n = 3/2 and 10/9; Hertz series of two contacts | Eqs 7.1-7.7 | 155-156 |
| Harris2007_vol1 | radial load with diametral clearance: `delta_psi`, `eps`, `psi_l`, `Q_psi` | Eqs 7.10-7.15, Fig. 7.1 | 156-157 |
| Harris2007_vol1 | radial equilibrium, `J_r(eps)`, `Q_max = K_n (delta_r - P_d/2)^n` | Eqs 7.16-7.22, Table 7.1 | 158 |
| Harris2007_vol1 | Stribeck 4.37 (balls), 5 (with clearance, approximate), 4.08 (rollers) | Eqs 7.23-7.25 | 159 |
| Harris2007_vol1 | combined load, zero clearance: `delta_psi`, `eps`, `psi_l`, `J_r`, `J_a`, `Q_max` | Eqs 7.58-7.71, Fig. 7.13, Table 7.4 | 169-171 |
| Harris2007_vol1 | angular-contact ball bearing under thrust: contact angle changing with load (`thrust_contact_angle`) | Eqs 7.26-7.36 (7.30, 7.36) | 160-163 |
| Harris2007_vol1 | thrust bearing under eccentric load: `2e/d_m`, `J_m`, `J_a` (= `sjovall_integrals`) | Eq. 7.48, Table 7.2 | 165 |
| Harris2007_vol1 | two-row thrust bearing: `eps1 + eps2 = 1`, `J_m`, `J_a`, `Q_max2/Q_max1` (`two_row_integrals`) | Eqs 7.49-7.52, Table 7.3 | 165-168 |
| Harris2007_vol1 | double-row radial bearing under `F_r + F_a`: `J_r`, `J_a`, `Q_max2/Q_max1`, `F_r2/F_r1` (`two_row_integrals`) | Eqs 7.77-7.83, Table 7.5 | 173-174 |
| Harris2007_vol1 | life integrals `J_1`, `J_2`, point contact; rating constants 0.407, 0.389 (`life_integrals`) | Eqs 11.81-11.88, Table 11.1 | 237-238 |
| Harris2007_vol1 | life integrals `J_1`, `J_2`, line contact; rating constants 0.377, 0.363 (`life_integrals`) | Eqs 11.149-11.154, Table 11.5 | 249-250 |
| ISO_TR_1281 | Part 1: rating constants 0.407, 0.389 (information); loaded contact angle `cos a' = 0.972402 cos a` | Formulae (7)-(8); Table 9 and the unnumbered text below Formula (79) ("obtained from Formula (64)") | printed 6, 34 (PDF 12, 40) |
| Hamrock1983 | ball-bearing relative radii `R_x`, `R_y` (for a v case building `K_i`, `K_o`; not used here) | (23)-(26) | 16-17 |
Every value of Tables 7.1 and 7.4 read from the page image at 130 dpi (the text layer of Table 7.1
interleaves its two halves; Table 7.4 text and image agree). Tables 7.2, 7.3, 7.5, 11.1, 11.5 and ISO/TR 1281
Table 9 are copied (by script, not retyped) from the reference harvest (`06_Library/_evidence/reference_harvest/
test_data/`, catalogue rows AF-001..005, 007..009, 023, Fable-checked); AF-006 (Table 11.1 double row) is left
out: its definition is not on the rendered pages (NEEDS-INPUTS). Pages are PDF pages (the Harris
text layer carries no printed page numbers; PDF pages are used throughout).

## 3. Scope and validity
- Rigid rings, rigid housing and shaft; static (no centrifugal or gyroscopic load, Harris Sec. 7.6); the
  contact angle is the same for every element and **does not change under load** (Harris Sec. 7.5.1: "the
  values of the integrals are approximate"). A model whose contact angle follows the load (AxisForge
  ISO/TS 16281) differs from r03 by that effect: a v case states it or keeps `alpha` small.
- Element compression: `delta_psi = delta_a sin(a) + delta_r cos(a) cos(psi) - P_d/2`. It is Harris Eq.
  7.10 at `a = 0` and Eq. 7.58 at `P_d = 0`; **both at once is r03's own combination** (clearance along
  the contact normal at a fixed angle; Harris treats clearance at `a != 0` by the change of the contact
  angle, Eqs 7.27-7.36, PDF p. 160-163). OPEN R5-06.
- The Sjovall integrals are the continuous limit (many elements). The printed `eps = 0` rows ("1/Z") are
  the discrete one-element limit and are checked with the element sums (OPEN R5-02).
- No Hertz contact in r03: `K_i`, `K_o`, `K_n` are inputs (balls: r02 in the v case; rollers: the caller's,
  Harris Eq. 7.9 Palmgren is steel-only and empirical, OPEN R5-07).
- `delta_r` from `Q_max` (`ball_deflection`) is for a radial bearing (contact angle 0) only; at `a > 0` the
  shift depends on `delta_a` too, use `solve_ring_displacement`.
- **What r03 judges exactly, and what it does not** (bearing-expert review, for v003):
  - **Deep-groove ball bearing** under `F_r` (any clearance, `F_a = 0`): r03 at `alpha = 0` with
    `clearance_m` = AxisForge `s` (diametral, the same `P_d`) and `K_n` = AxisForge `c_p` is the exact judge
    of `Q_j`, `delta_j`, `delta_r`, `eps`. Not `delta_a`: AxisForge measures it from the `alpha_0` touching
    state (`-A sin(alpha_0)` at `F_a = 0`), r03 has none.
  - **Angular-contact ball bearing**: AxisForge's contact angle follows the load (curvature-centre model);
    r03 keeps it fixed (its first-order linearisation, gap of order `delta/A`: a few % in `delta_r`, more at
    the zone edge). Outside r03's exact scope: v003 records it (criterion on `Q_max`, `delta_r` with a
    tolerance from `delta/A`). Pass `clearance_m = 0` for it (AxisForge's derived `s` is not a clearance).
  - **Cylindrical roller bearing**: AxisForge applies the ISO/TS 16281 reference profile in laminae; r03
    has no laminae and no profile (one spring `K_n delta^n` per roller). Outside r03's exact scope: v003
    records it, with `n = 10/9` and `K_n` = AxisForge `c_L` (whole roller), not `N_LINE`.
  - Clearance is always the diametral `P_d` (Harris Eq. 7.10).
- **Two rows** (`two_row_integrals`): both rows share one rigid displacement, zero clearance, the same `Z`,
  `alpha`, `K_n`; `eps1 + eps2 = 1` holds for `0.5 <= eps1 <= 1` only (above 1 row 2 has separated: one row).
- **Life integrals** (`life_integrals`): the `w`-mean of the continuous element load (Lundberg-Palmgren `w` = 3,
  10/3 point; 4, 9/2 line), single row only; the bracket is Eq. 7.48's (Eqs 11.81, 11.83 misprint it, AF-F15).
- **Contact angle under thrust** (`thrust_contact_angle`): the only function here whose angle follows the load
  (Harris Eqs 7.30, 7.36): centric thrust, equal ball loads, rigid rings, `K_n` independent of the angle, static.
  It is the judge of v003 L8 (AxisForge `ISO16281BallSolver` under pure `F_a`).
- Domain errors raise `ValueError`: `eps < 0` or nan, `n < 1`, non-positive contact constants,
  `delta_r < 0`, an angle outside `[0, pi/2)`, an axial load at `a = 0`, no axial load at `a > 0`, a load
  beyond the single-row limit (`F_r tan(a)/F_a` at or above about 1; a balance worse than 1e-6 of the load
  is refused), an empty azimuth list; `eps1` outside `[0.5, 1]`; a life-integral `n` other than 1.5 or 1.1;
  a negative thrust, `Z < 1`, non-positive `D`, `B`, `K_n`, a free angle outside `[0, pi/2)`.

## 4. Public API
```python
from studies.references.r_analytical.r000_axisforge.r002_load_zone import (
    N_POINT, N_LINE, sjovall_integrals, stribeck_constant, ball_deflection, ring_load_distribution,
    solve_ring_displacement, two_row_integrals, life_integrals, thrust_contact_angle)
sjovall_integrals(eps, *, n=N_POINT) -> dict          # J_r, J_a, psi_l_rad, Fr_tan_alpha_over_Fa
stribeck_constant(*, n=N_POINT) -> float              # 1 / J_r(0.5): 4.370 balls, 4.077 rollers
two_row_integrals(eps1, *, n=N_POINT) -> dict
    # eps2, Q_max2_over_Q_max1, J_r (= Harris J_m), J_a, Fr_tan_alpha_over_Fa (= 2e/d_m), Fr2_over_Fr1
life_integrals(eps, *, n=N_POINT) -> dict             # J_1 (rotating ring), J_2 (stationary ring); n 1.5 or 1.1
thrust_contact_angle(F_a, *, Z, D, B, alpha0_rad, K_n) -> dict
    # alpha_rad (Eq. 7.30 by brentq), delta_a [m] (Eq. 7.36); SI: N, m, N/m^1.5; B = f_o + f_i - 1
ball_deflection(Q_N, *, K_i, K_o, n=N_POINT, clearance_m=0.0) -> dict
    # delta_i_m, delta_o_m, delta_n_m, K_n_N_per_m_pow_n (Eq. 7.6), delta_r_m = delta_n + P_d/2 (a = 0)
ring_load_distribution(delta_r_m, delta_a_m=0.0, *, psi_rad, K_n, n=N_POINT, alpha_rad=0.0,
                       clearance_m=0.0) -> dict
    # psi_rad, delta_psi_m, Q_N (per element); delta_max_m, Q_max_N, epsilon, psi_l_rad, J_r, J_a,
    # Fr_N, Fa_N (element sums), Fr_continuous_N, Fa_continuous_N (Z Q_max J cos/sin a)
solve_ring_displacement(Fr_N, Fa_N=0.0, *, psi_rad, K_n, n=N_POINT, alpha_rad=0.0, clearance_m=0.0,
                        continuous=False) -> dict
    # ring_load_distribution at the solution + delta_r_m, delta_a_m, converged, n_radial_evaluations,
    # n_axial_iterations, residual_Fr_N, residual_Fa_N, continuous
```
**Conventions.** SI throughout (m, N, Pa; `K_n` in N/m^n). `psi` is measured from the direction of
`delta_r` (`psi = 0` = most loaded element, Harris Figs 7.1, 7.13); `delta_r >= 0`; `delta_a > 0` loads
contacts of `a > 0`. `clearance_m` is the diametral clearance `P_d`, negative for interference. Forces are
those the elements exert on the displaced ring. How `psi` maps on AxisForge's azimuth and load direction is
the v case's (convention-dependent, R-003; OPEN R5-08). AxisForge gives mm and MPa: a caller multiplies
lengths by 1e-3, moduli by 1e6, and `K_n` [N/mm^n] by 1e3^n.

**Solver.** `scipy.optimize.brentq` on bracketed monotone functions (no Newton: an r imports nothing from
`numerical_solvers`, rule 13). After the root, a balance worse than 1e-6 of the load raises: past the
single-row limit brentq would otherwise return a roundoff root at a huge `delta_r` (bearing-expert review). At `a = 0` one unknown `delta_r`; at `a > 0` the axial balance is solved
for `delta_a` inside each radial evaluation. Tolerances `xtol = 1e-14` times the displacement scale,
`rtol = 4 machine epsilon`; residuals below 1e-11 N in the tests.

## 5. Data
`published/harris2007_vol1_table7_4.csv` (Table 7.4, PDF p. 171: `eps`, `F_r tan(a)/F_a`, `J_r`, `J_a`, point
and line, 15 rows each) and `published/harris2007_vol1_table7_1.csv` (Table 7.1, PDF p. 158: `eps`, `J_r`,
point and line, 16 rows each), values as printed (strings, "1/Z" kept), with `source_key`, `location`,
`pdf_page`, `read_from`, `note`. One row per `eps` and contact (wide), not the long schema of r04: the
columns are the table's. Table 7.1 repeats the `J_r` of Table 7.4 for the same `eps` (only `eps = 0.1` is
new); it is kept as a check of the two printings.

Findings on the tables (never tuned; the tests carry the reason):
- **`eps = 1.67` is `5/3`** in both tables: all six values match `5/3` to half a unit, none match 1.67
  (OPEN R5-03).
- **Line contact is computed with `n = 1.1`**, not the `10/9` of Eq. 7.4 (1.1: 4 misses of 26 values, 10/9:
  26; a scan 1.09-1.12 has its minimum at 1.1; Eq. 7.62, PDF p. 170, prints `n = 1.11`, which misses as 10/9
  does; librarian count over all 39 printed line values: 1.1 misses 12, 10/9 and 1.11 miss 38). `N_LINE = 1.1`
  (OPEN R5-01).
- **Table 7.4, point, `eps = 1.25`: `F_r tan(a)/F_a` printed 0.4338, a misprint of 0.4538** (`J_r/J_a` =
  0.2289/0.5044 = 0.4538; integral 0.453778).
- Table 7.4, point, `eps = 0.3`: ratio printed 0.8964, integral 0.896470 (truncated, not rounded).
- Table 7.4, line: the ratio column is the ratio of the printed (rounded) `J_r`, `J_a` (8 rows miss the
  integral by 0.8-3.1 units; all 13 match the printed ratio, `test_line_ratio_column`).
- Line `J`: Tables 7.1/7.4 `J_r(0.2)` 0.1737 (0.173637), `J_r(1.25)` 0.2078 (0.207867), Table 7.4
  `J_a(0.8)` 0.4098 (0.409876), `J_a(0.9)` 0.4439 (0.444059): 0.6-1.6 units of the last digit.
  OPEN R5-04 for all of these.
- **Eq. 7.70 prints `Q_max = F_r / (J_r Z sin a)`; Eq. 7.66 gives `cos a`.** r03 uses `cos a`
  (tested both ways round with Eq. 7.71; OPEN R5-05).

New files (same wide schema; values as printed, strings): `harris2007_vol1_table7_2.csv` (Table 7.2, PDF p. 165:
`eps`, `2e_over_dm`, `J_m`, `J_a`, point and line, 14 rows each), `harris2007_vol1_table7_3.csv` (Table 7.3, PDF
p. 168: `eps1`, `2e_over_dm`, `J_m`, `J_a`, `Q_max2_over_Q_max1`, 6 rows each), `harris2007_vol1_table7_5.csv`
(Table 7.5, PDF p. 174: `eps1`, `Fr_tan_alpha_over_Fa`, `J_r`, `J_a`, `Q_max2_over_Q_max1`, `Fr2_over_Fr1`, 6 rows
each), `harris2007_vol1_table11_1.csv` (Table 11.1 single row, PDF p. 238: `eps`, `J_1`, `J_2`, 14 rows),
`harris2007_vol1_table11_5.csv` (Table 11.5 single row, PDF p. 250, 14 rows), `iso_tr_1281_table9.csv` (ISO/TR
1281-1 Table 9, printed p. 34: free angle `a`, loaded angle `a'`, 6 rows; the printed inputs `2r/D_w = 1.0475`,
`c_c = 0.00045835`, `F_a/(Z D_w^2 sin a') = 4.9033 MPa` are not used by r03). In Tables 7.3 and 7.5
`eps2 = 1 - eps1` (Eq. 7.51).

Findings on the new tables (harvest `findings.md`; never tuned):
- **AF-F1: Table 7.2, point, `eps = 1.25`: `2e/d_m` printed 0.4338, its own `J_m/J_a` = 0.2289/0.5044 = 0.4538**
  (integral 0.45378; the same misprint as Table 7.4).
- **AF-F2: Table 7.3, `eps1 = 0.51`**: neither the point nor the line row follows Eqs 7.49-7.52 (computed point
  20.00 / 0.4444 / 0.0222 / 0.9418 against 25.72 / 0.4476 / 0.0174 / 0.941); cause unknown. The other rows reproduce.
- **AF-F3: Eq. 7.82** prints the label `Q_max2/Q_max2` for `Q_max2/Q_max1`; no value affected.
- **AF-F4: Table 11.1**: the row labelled `eps = 1.24` carries `J(1.25)` (label misprint); `J_1(0.8)` 0.6104 vs
  quadrature 0.6115 and `J_2(0.1)` 0.4608 vs 0.4591: cause unknown.
- **AF-F5: Table 11.5**: the printed exponents 4.4, 4.95 give `J_1` 1.3e-3 to 3.6e-3 above the table (no exponent
  reproduces it); joins OPEN R5-01.
- **AF-F6: the point constant 0.389** is the ratio of the rounded table values (0.2288/0.5875 = 0.38945); the
  integrals give 0.38954. **AF-F7**: Harris 0.377/0.363 against the table ratios 0.3777/0.3637 and ISO/TS 16281's
  0.378/0.364 (Harris truncates, ISO rounds).
- **AF-F12: line columns of Tables 7.2, 7.3, 7.5** differ from `n = 1.1` by up to 7e-4 (joins OPEN R5-01).
- **AF-F15: Eqs 11.81, 11.83 (PDF p. 237)** print the bracket `[1 - 1/(2 eps (1 - cos psi))]`; the values follow
  Eq. 7.48's `[1 - (1 - cos psi)/(2 eps)]`, which r03 uses.
- `eps = 1.67` is read as `5/3` in Tables 7.2, 11.1 and 11.5, as in Tables 7.1, 7.4 (OPEN R5-03).

## 6. Criteria (`tests/test_r03.py`), fixed before running
| ID | Quantity | Role | Tolerance | Result |
|---|---|---|---|---|
| C1 | Table 7.4: every printed `J_r`, `J_a`, `F_r tan(a)/F_a`, point and line (eps 0 in C2) | published | half a unit of the last printed digit | 70 of 84 pass; 14 misses of section 5, xfail strict |
| C1b | Table 7.1: every printed `J_r` | published | same | 28 of 30; 2 line misses (section 5) |
| C1c | all printed `J` within 2 units; line ratio = printed `J_r/J_a` | record bound | 2e-4 / half unit | pass |
| C2 | `eps = 0` rows: one element loaded, `F_r/(Z Q_max) = 1/Z`, ratio 1 (radial with clearance, combined) | discrete limit | rel 1e-12 | pass |
| C3 | Stribeck 4.37 (Eq. 7.23) and 4.08 (Eq. 7.25, n = 1.1 and 10/9); radial zero-clearance solve: `eps = 0.5`, `psi_l = 90 deg`, `Q_max Z / F_r` = constant | published / identity | half a unit / 1e-10 | pass (4.3701, 4.0766) |
| C4 | `n = 1` closed form of `J_r`, `J_a` (partial and full zone); `eps -> inf`: `J_r eps -> n/4`, `(1 - J_a) eps -> n/2`; `eps -> 0` limits; line vs point | closed form / limit | rel 1e-11 / 1e-5 | pass |
| C5 | Eqs 7.12-7.13, 7.22 (clearance and interference), 7.61, 7.65 (combined), 7.66 and 7.71 at the combined solve, zone edge | identity | rel 1e-12 to 1e-14 | pass |
| C6 | discrete solves balance `F_r`, `F_a` (5 cases: clearance, interference, offset azimuths, combined); Z = 360 discrete vs continuous | identity / limit | 1e-9 F / rel 1e-4 | pass |
| C7 | just beyond the single-row limit (`F_r tan(a)/F_a` = 1.05, 1.2), discrete and continuous: raises | validity | exact | pass |
| C8 | Hertz series (Eqs 7.5-7.7), `delta_r` from `Q_max` round trip through the radial solve | identity | rel 1e-12 | pass |
| C9 | domain errors raise | validity | exact | pass |

Criteria C10-C16 (`tests/test_r002_rows.py`), fixed from plan `refs_p1_plan/items.md` sections 1 and 7 before the
first run (decision D1: the harvest's C9-C14 are C10-C15 here). "Half a unit" is of the last printed digit. The
printed `inf`, `0` and `1` at `eps1 = 0.5` and `1.0` are exact values of identities (`r = 1`, `J_a = 0`; `r = 0`)
and are judged exactly. Rows the harvest screen (`90_Archive/reference_harvest_2026-11-29/_work/
af_check_integrals_out.txt`) shows outside half a unit, named before the run: Table 7.3 point, only `eps1 = 0.51`
(RECORD, AF-F2); not listed by the plan and therefore judged (expected MISS, raised with the lead before the
run): Table 7.2 point `eps = 0.3` `2e/d_m` (0.8964 vs 0.89647, the truncation already seen in Table 7.4) and
Table 11.1 `J_2(0.5)` (0.5875 vs 0.58743), `J_2(5)` (0.8693 vs 0.86937).

| ID | Quantity | Role | Tolerance | Expected misprints / RECORD | Result |
|---|---|---|---|---|---|
| C10 | Table 7.2 point: `2e/d_m`, `J_m`, `J_a` (14 eps) = `sjovall_integrals` | published | half a unit (`eps = 0.2` `J_m` printed 0.159: 5e-4) | AF-F1 `eps = 1.25` `2e/d_m`: strict XFAIL. Result (after the run): MISS `eps = 0.3` `2e/d_m` (same value and cause as C1 `_TRUNC`, R5-04) | 40 PASS, 1 XFAIL (AF-F1), **1 MISS** (strict xfail): `eps = 0.3` `2e/d_m` 0.896470 vs 0.8964 (0.70 unit) |
| C10b | Table 7.2 line, `n = 1.1` | published | RECORD | AF-F12, R5-01 | 42 RECORD; largest gap 6.2e-4 (`2e/d_m`, `eps = 0.6`), `J_a` 1.6e-4, `J_m` 0.7e-4 |
| C11 | Table 7.3 point: `2e/d_m`, `J_m`, `J_a`, `Q_max2/Q_max1`, `eps1` 0.50-0.90 (`two_row_integrals`) | published | half a unit; `eps1 = 0.50`: `inf`, `J_a = 0` exact | `eps1 = 0.51`: RECORD (AF-F2) | 20 PASS; 4 RECORD (`eps1 = 0.51`: 20.00 / 0.4444 / 0.0222 / 0.9418) |
| C11b | Table 7.3 line columns | published | RECORD | AF-F12, R5-01 | 1 exact PASS (`inf`), 23 RECORD; `eps1 = 0.51` as AF-F2, other rows within 1.8e-3 (`2e/d_m`) |
| C12 | Table 7.5 point: `F_r tan a/F_a`, `J_r`, `J_a`, `Q_max2/Q_max1`, `F_r2/F_r1`, `eps1` 0.5-1.0 | published | half a unit; `inf`, `0`, `1` exact | none on values (AF-F3 label only) | 30 PASS |
| C12b | Table 7.5 line columns | published | RECORD | AF-F12, R5-01 | 6 exact PASS (`inf`, `0`, `1`), 24 RECORD; largest gap 1.8e-3 (`F_r tan a/F_a`, `eps1 = 0.6`) |
| C13 | Table 11.1 single row point `J_1`, `J_2` (`life_integrals`) | published | half a unit | label 1.24 = 1.25 (AF-F4): values judged at 1.25, the label (values at 1.24) strict XFAIL; `J_1(0.8)`, `J_2(0.1)`: RECORD. Result (after the run): MISS `J_2(0.5)`, `J_2(5)`, `J_1(5/3)` | 23 PASS, 2 XFAIL (label), 2 RECORD (gaps 1.1e-3, 1.7e-3), **3 MISS** (strict xfail): `J_2(0.5)` 0.587428 vs 0.5875 (0.72 unit), `J_2(5)` 0.869366 vs 0.8693 (0.73), `J_1(5/3)` 0.706343 vs 0.7064 (0.57; at 1.67 the gap is 2.5 units) |
| C14 | Table 11.5 line `J_1`, `J_2` (4.4 with 1/4, 4.95 with 2/9) | published | RECORD (largest gap per column) | AF-F5, R5-01 | 28 RECORD; largest gap `J_1` 3.4e-3 (`eps = 2.5`), `J_2` 9.7e-4 (`eps = 5/3`) |
| C15 | rating constants at `eps = 0.5`: `J_r/J_1`, `J_r/J_2` from the r's own integrals | published | half a unit of the third digit (5e-4) | point 0.407, line 0.377, 0.363 judged; point 0.389: RECORD (AF-F6); information: table ratios 0.3777, 0.3637, ISO/TS 16281 0.378, 0.364 (AF-F7) | 3 PASS (0.40680, 0.37673, 0.36342); 0.389 RECORD (0.38954); table ratios 0.40676, 0.38945, 0.37768, 0.36373 |
| C16 | `thrust_contact_angle`: Eq. 7.30 balance and Eq. 7.36 (against `(A + delta_n) sin a - A sin a0`); ISO/TR 1281 Table 9 `a'` from `cos a' = 0.972402 cos a`, and the angle `thrust_contact_angle` returns at the load of that ratio | identity / published | rel 1e-12 / 0.005 deg / rel 1e-12 | none | 19 PASS (12 load cases, 6 Table 9 rows, zero/growing thrust) |
| I | two rows at `eps1 = 1` = one row; `eps1 = 0.5`: `r = 1`, `J_a = 0`; `J_1 <= J_2`, `eps = inf` gives 1; domain errors of the new functions | identity / validity | rel 1e-12 / exact | none | pass |

C16's Table 9 part judges the arithmetic of `cos a' = 0.972402 cos a` against the printed `a'` and the inversion of
Eq. 7.30 by `thrust_contact_angle` at that ratio (test geometry `B = 0.04`, arbitrary `K_n`); it does not judge Harris
Eqs 7.30/7.36 against ISO's Formula (64). Proposal (priority 2): a RECORD row with ISO's `B = 0.0475` and its load
`F_a/(Z D_w^2 sin a') = 4.9033 MPa` (`c_c = 0.00045835`).

Result (first run, 2026-11-30): 4 MISS (ruling of the lead: kept MISS, not misprints, shown as strict xfail whose reason starts
"MISS of C<n>" so the suite stays green): C10 `eps = 0.3` `2e/d_m`; C13 `J_2(0.5)`, `J_2(5)`, `J_1(5/3)`.

## 7. Depends on
NumPy, SciPy (`quad` with Jacobi weights, `brentq`, `beta`) and the standard library. Nothing from
`studies/`, AxisForge, SlipPY or the bridge (rule 13, `tests/test_imports.py`). Written at
design-studies `84344df` (branch `layout/studies-levels`). Blockers: none.

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r000_axisforge\r002_load_zone
```
No `study.py` and no `results/` (SQ-08): the tests against the published tables are the case.
