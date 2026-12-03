# r301 EHL film formulas

## 1. Reference
The published dimensionless groups and curve-fit formulas of the elastohydrodynamic film thickness, written in the r
itself as an independent judge (D-0036 amendment rule 13): Hamrock-Dowson (point), Nijenbanning (elliptic), Moes and
CELINE as given by Canzi (line, circular, elliptic), Pan-Hamrock and Masjedi-Khonsari (line). It judges the film
formulas of the system models and, later, the numerical EHL cases v301-v303 (SlipPY through the bridge EHL wrapper,
not on this branch: RH-LU-02). The lubricant property laws (Barus, Roelands, Dowson-Higginson, Walther, the
shear-thinning film factor) are in r302; the folder keeps its old name `..._and_rheology` so that no import path
moves.

## 2. Sources
| Key | What | Location (printed page, PDF page) |
|---|---|---|
| HamrockDowson1977 | Eqs (28) H_min, (29) k, (33) H_c; Tables 5-6 (34 cases, fit columns) | pp. 272-274, PDF 9-11 |
| Canzi2010 | Moes line Eqs (1)-(11), circular (12)-(18), ellipse and equivalent line (19)-(23), CELINE (24); Tables 2, 3, 6; notation | pp. 917-923, PDF 1-7 |
| Nijenbanning1994 | Table 1 (cases A, B), Table 2 (level 8), Eqs (4)-(10) | pp. 220, 226-227, PDF 4, 10-11 |
| MasjediKhonsari2012 | Eqs (19)-(21), Tables 2-4 (23 rows), worked example | pp. 011503-6 to -8, PDF 6-8 |
| PanHamrock1989 | Eqs (19)-(20), Table 3 (numerical H_m) | pp. 247, 250-251 |
Rows in `published/` are copied unchanged from the vault harvest (`06_Library/_evidence/reference_harvest/test_data/`,
checked by Fable on the page renders) and, for Pan-Hamrock, from the L5a verification
(`06_Library/lubrication/ehl/_evidence/slippy_sources_l5a/`): catalogue rows LU-001..004, LU-013, LU-014, LU-016,
LU-017, LU-019, LU-022, LU-025..029 (READY) and LU-047 (**READY-INHERITED** from L5a, not re-checked in the
harvest). Findings: `06_Library/_evidence/reference_harvest/findings.md` (F-LU-*).

## 3. Scope and validity
Smooth, isothermal, Newtonian, fully flooded steady films; the fit ranges of each paper (H-D: k 1-8, G 3491-4522,
U 1.7e-12..3.4e-11; Pan-Hamrock: W 2e-5..5e-4, U 1e-12..5e-11; Masjedi: W 2e-5..5e-4, U 1e-12..1e-10, G 2500-7500,
Lambda >= 0.5; Nijenbanning and Canzi D <= 1). Every dimensional argument in SI. Speeds: `groups` takes the MEAN
entrainment speed and doubles it, in that one place, for the sum-speed groups of Moes, Canzi and Nijenbanning (M, L
in the sum convention); Pan-Hamrock and Masjedi use the mean speed; Hamrock-Dowson Part III does not define u (R-092).
The ellipse uses the exact Hertz relation for kappa = a_x/a_y and the complete elliptic integral of the second kind
for E_c (Canzi prints a first-kind integrand with upper limit 2 pi: OPEN GL-13).

## 4. Public API
```python
from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import (
    e_prime, groups, ellipse, canzi_moes, moes, celine, dowson_higginson_density, film_scalings,
    hamrock_dowson, hamrock_dowson_k, nijenbanning, pan_hamrock, masjedi_khonsari)
e_prime(E1_Pa, nu1, E2_Pa, nu2) -> dict(E_prime_Pa, E_star_Pa)
groups(*, u_mean_m_per_s, eta0_Pa_s, E_prime_Pa, R_x_m, alpha_per_Pa, load_N=None, w_N_per_m=None)
    -> dict(U_mean, U_sum, G, W, M, L)
ellipse(D) -> dict(kappa, E_c)
canzi_moes(*, alpha_bar, M_canzi, line, D=None) -> dict(M, L[, M1, L1])
moes(*, M, L, line, compressible, p_h_Pa=None) -> dict(H_c)
celine(*, M, L, D, compressible=False, p_h_Pa=None) -> dict(H_c, H_C1D, H_C2D, weight, M1)
film_scalings(*, h_m, R_x_m, s_x_ref_m, U_mean) -> dict(H_venner, H_moes, H_hd)
hamrock_dowson(*, U, G, W, k) -> dict(H_min, H_c); hamrock_dowson_k(*, Ry_over_Rx) -> float
nijenbanning(*, M, L, D) -> dict(H_cen, h_RI, h_min_RI, h_EI, h_RP, h_EP, h_00, s)
pan_hamrock(*, W, U, G, C_min=1.714) -> dict(H_min, H_c)
masjedi_khonsari(*, W, U, G, sbar=0.0, V=0.01) -> dict(H_c, H_min, L_a)
```
`moes_inverse` inverts `groups` for the numerical EHL cases (v301-v304): `(M, L)` and the bodies, the speed and the Roelands constants give `eta0`, the initial `alpha` and the load; the round trip through `groups` holds to 1e-12 (`tests/test_r301_film.py`). The Roelands `p_0` is not printed by the sources of the cases (assumed, OPEN GL-18).

## 5. Data
`published/HamrockDowson1977_test_data.csv`, `Canzi2010_test_data.csv`, `Nijenbanning1994_test_data.csv`,
`MasjediKhonsari2012_test_data.csv`, `PanHamrock1989_test_data.csv` (unchanged copies, section 2).

## 6. Criteria (`tests/test_r301_film.py`; fixed 2026-11-30 before the first run, Jose's rulings of the same day)
"Half unit": a printed value is matched within half a unit of its last printed digit plus the change of the formula
when each printed input moves by half a unit of its last digit (the tables print rounded inputs: with the output
half unit alone 12 of the 68 H-D cells and 3 Masjedi cells sit 1-2 half units off, all from input rounding).
| ID | Quantity | Rows | Verdict rule |
|---|---|---|---|
| F1 | H-D Eq. (28) H~_min, 34 cases | LU-001, LU-003 | half unit; case 33 with the printed G 3491: strict XFAIL `F-LU-09`; with 3591 (Table 6): half unit |
| F2 | H-D Eq. (33) H~_c, 34 cases | LU-002, LU-004 | half unit; case 23 (22.61e-6 printed, 22.617e-6 computed, 1.01 x the tolerance): strict XFAIL `F-LU-14` (new) |
| F3 | H-D Eq. (29) k = 1.03 (R_y/R_x)^0.64 | LU-004 | formula identity (no table prints R_y/R_x) |
| F4 | Nijenbanning Table 1: M, L from the dimensional inputs (cases A, B) | LU-019 | half unit |
| F5 | Nijenbanning Eqs (4)-(10): limits to h_RI (small M) and h_EI (large M) | LU-022 | rel 1e-6 / 1e-3; RECORD: alpha_bar vs Table 1 and Eq. (9) with D-H at p_h = alpha_bar/alpha vs Table 2 level 8 |
| F6 | Masjedi Eqs (19)-(21) fit columns, 23 rows x 3 | LU-025..028 | half unit; worked example RECORD (`F-LU-01`; w printed in N, `F-LU-02`) |
| F7 | Canzi Tables 2-3 "Moes formula" (compressible), 12 cells | LU-013, LU-014 | the alpha_bar = 20 cell of each block calibrates p_h (RECORD); the other 8 cells half unit |
| F8 | Canzi Table 6 CELINE, 30 cells, Eq. (24) read as atan(1/D - 1) (F-LU-08) | LU-016, LU-017 | D = 1 and D = 0.01: half unit with the Table 3 p_h; D = 0.5-0.05: RECORD (`F-LU-13`) |
| F9 | Pan-Hamrock Eq. (19) vs the numerical H_m of Table 3 (14 cases) | LU-047 | error (numerical - fit)/numerical within the paper's band -7.72..+6.69 % (+-0.05 points for the rounded 1.714); the printed 1.174: strict XFAIL (L5A-PanHamrock1989-2) |
| F11 | `ellipse`: kappa = 1 at D = 1; Hamrock-Brewe fit k = 1.0339 (R_y/R_x)^0.636 for D 0.5-0.05 | - | rel 1.5 % |
| F10 | Canzi groups: Eqs (3), (14) inverted; equivalent line M1 = 17.97 for M2 100; M1 independent of D | LU-013..016 | rel 1e-12 |

**Inferred p_h (F7).** Canzi prints no dimensional Hertz pressure (R-114), and the Dowson-Higginson correction
(Eq. 11) needs one. It is inferred from one cell per block, `rho = H_inc/H_printed`; the test records it and its
range (the p_h that keeps the calibration cell within half a unit): about 0.80 GPa for line M1 17.97 and circular
M2 100 (the same contact: M1 17.97 is the equivalent line of M2 100), 1.42 GPa for line M1 52.55 and 1.34 GPa for
circular M2 500. Plausible: 0.8-1.4 GPa is the steel EHL range, and with one E', R_x and U the scaling p_h ~ M^(1/2)
(line) or M^(1/3) (circular) predicts 1.37 GPa for both high-load blocks; the two inferred values lie +3.5 % and -2 %
from it, inside the wide range the slow change of rho at 1.4 GPa leaves. The p_h values are a finding (never
printed), not an input of the paper.

**Eq. (15), outer exponent.** The page prints t/s; with t/s the incompressible circular film is below the printed
compressible one (impossible), with 1/s every cell passes: a misprint, confirmed (closes GL-12 / R-308).

## 7. Depends on
Standard library only (`math`); the tests read `published/` with `csv`. Nothing in this repository, AxisForge, SlipPY
or the bridge (rule 13). `tests/test_r05.py` (the earlier checks of `e_prime`, `groups`, `moes` inputs and SlipPY's
Dowson-Higginson units, C4) imports SlipPY in the test only.

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r300_lubrication\r301_ehl_film_and_rheology
```
No `study.py` and no `results/` (an r).
