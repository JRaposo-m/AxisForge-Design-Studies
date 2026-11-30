# r302 lubricant properties

## 1. Reference
The published laws of lubricant properties that the EHL film depends on, written in the r itself as an independent
judge (D-0036 amendment rule 13): viscosity against pressure (Barus; Roelands in Houpert's form, with the indices Z
and S0 from the slopes alpha and beta), the reduced pressure of Barus, density against pressure (Dowson-Higginson),
kinematic viscosity against temperature (Walther / Ubbelohde-Walther) and Bair's shear-thinning correction of a
Newtonian film. It judges AxisForge `core/lubricants` and SlipPY `contact.lubricant_models` in v307. New case
(2026-11-30); the number is the next free one of the r300 series.

## 2. Sources
| Key | What | Location (printed page, PDF page) |
|---|---|---|
| Houpert1985 | Roelands Eq. (4); Z Eq. (11), S0 Eq. (12); App. 1 worked values (Mobil Jet II, Shell Turbo 33) | pp. 241-245, PDF 1-5 |
| SeabraCamposSottomayor2002 | reduced pressure q, Tabela 2.3 (alpha 20e-9 1/Pa) | p. 76/200, PDF 86 |
| Bair2019 | Eq. (12.1) shear-thinning film factor and its worked example | p. 303 (ch. 12 file, PDF 3) |
| ISO_TR_14179-2_2001 | operating viscosity nu(60 degC) = 103.6 mm2/s of the sample VG 320 oil (Ubbelohde-Walther) | sec. 8.2.2, p. 28 (PDF 34) |
Rows in `published/` are copied unchanged from `06_Library/_evidence/reference_harvest/test_data/` (checked by
Fable on the page renders): catalogue LU-038, LU-040, LU-041, LU-044 and GR-001 (all READY). Findings `F-LU-03`
(Turbo 33 Z), `F-LU-10` (h_NN 167). Barus and Dowson-Higginson have no printed worked table: identities only (P6).

## 3. Scope and validity
Isothermal laws at the inlet: Barus at low pressure, Roelands to about 0.5-1 GPa, Dowson-Higginson for mineral oils,
Walther above about 2 mm2/s. SI units except Walther (mm2/s and K, as the law is written; the constant a is in
mm2/s). Walther constant: two published conventions, **ASTM D341 a = 0.7 mm2/s** and **a = 0.8 mm2/s, which
reproduces ISO/TR 14179-2 (DIN 51563 Ubbelohde-Walther)**; neither is an error.

## 4. Public API
```python
from studies.references.r_analytical.r300_lubrication.r302_lubricant_properties import (
    barus, reduced_pressure, roelands_houpert, houpert_Z, houpert_S0, dowson_higginson,
    walther_from_two_points, walther, shear_thinning_factor)
barus(p_Pa, *, eta0_Pa_s, alpha_per_Pa) -> eta [Pa s]
reduced_pressure(p_Pa, *, alpha_per_Pa) -> q [Pa]
roelands_houpert(p_Pa, T_K, *, eta0_Pa_s, T0_K, Z, S0) -> eta [Pa s]
houpert_Z(*, alpha_per_Pa, eta0_Pa_s) -> Z; houpert_S0(*, beta_per_K, T0_K, eta0_Pa_s) -> S0
dowson_higginson(p_Pa) -> rho/rho0
walther_from_two_points(T1_K, nu1_mm2_s, T2_K, nu2_mm2_s, *, a_mm2_s) -> dict(A, B, a_mm2_s); walther(T_K, line) -> nu
shear_thinning_factor(*, mu0_Pa_s, u_mean_m_per_s, h_N_m, G_Pa, n) -> dict(Gamma, kappa, h_NN_m)
```
Constants: `HOUPERT_LN_ETA_P` 9.67, `HOUPERT_INV_P_P` 5.1e-9 1/Pa, `HOUPERT_T_INF_K` 138 K, `WALTHER_A_ASTM_D341` 0.7,
`WALTHER_A_ISO_TR_14179_2` 0.8.

## 5. Data
`published/Houpert1985_test_data.csv`, `SeabraCamposSottomayor2002_test_data.csv`, `Bair2019_test_data.csv`,
`ISO_TR_14179-2_2001_test_data.csv` (unchanged copies; the ISO/TR file also holds gear-unit rows used by no test here).

## 6. Criteria (`tests/test_r302.py`; fixed 2026-11-30 before the first run)
"Half unit" as in r301: half a unit of the last printed digit plus the change of the result when each printed input
moves by half a unit of its last digit.
| ID | Quantity | Rows | Verdict rule |
|---|---|---|---|
| P1 | Mobil Jet II: eta0(340.4 K), eta0(342.4 K) from the printed law; delta; S0 (Eq. 12); Z at 323 / 373 K ("0.47 to 0.60") | LU-040 | half unit |
| P2 | Turbo 33: S0 = 1.1 | LU-041 | half unit; Z = 0.567 RECORD (`F-LU-03`: Eq. 11 gives 0.601, p. 242 says 0.6) |
| P3 | Seabra alpha q at 0.05-1 GPa (5 values) | LU-044 | half unit of the 6th digit |
| P4 | Bair Gamma 0.744, kappa 1.32 | LU-038 | half unit; h_NN 167 nm strict XFAIL `F-LU-10` (222/1.3230 = 167.8, 222/1.32 = 168.2) |
| P5 | Walther nu(60 degC) of VG 320 (nu40 320, nu100 22) with a = 0.8 | GR-001 | half unit of the output alone (103.550 vs 103.6); a = 0.7 RECORD (103.39) |
| P6 | Barus: dq/dp = eta0/eta, alpha q -> 1; Dowson-Higginson: 1 at 0, 1.34 asymptote; Roelands-Houpert slopes = alpha, -beta | - | rel 1e-6 |

## 7. Depends on
Standard library only (`math`); the tests read `published/` with `csv`. Nothing in this repository, AxisForge, SlipPY
or the bridge (rule 13). Used by v307 (`check.py`).

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r300_lubrication\r302_lubricant_properties
```
No `study.py` and no `results/` (an r).
