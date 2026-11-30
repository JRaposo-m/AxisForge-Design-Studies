# r005 bearing ratings

## 1. Reference
The basic dynamic radial load rating `C_r` of a radial ball bearing (ISO/TR 1281-1:2021 clause 6.2, Formulae
(13)-(15)) with the rating factor `b_m` of ISO 281 for contemporary steel and manufacturing (Harris and Kotzalas
2007, vol. 1, Eq. 11.172, Table 11.11); the rolling element loads for the basic dynamic load rating `Q_ci`, `Q_ce`
that ISO/TS 16281:2008 writes back from `C_r` (Eqs (19)-(20) as corrected by Technical Corrigendum 1:2009); and the
constants of the life modification factor `A_ISO` (Harris and Kotzalas 2007, vol. 2, Eq. 8.50, Table 8.13). r005
writes these formulas itself and judges them against the print. The judge, later, of AxisForge
`PointContactCapacityRadial.Cr` and `.Q_elements` (`families/capacity.py`, `b_m` a required input since AxisForge
`a04284e`): that comparison is a v criterion (v003 V1-V2, decision D7), not r005's (rule 13). An independent judge:
the standard library only; it imports no other r and no library function.

## 2. Sources
| Key | What | Equation / table | Page |
|---|---|---|---|
| ISO_TR_1281 | `C_1 = 0.407 Q_c1 Z cos a`, `C_2 = 0.389 Q_c2 Z cos a`; `C_r = C_1 [1 + (C_1/C_2)^((c-h+2)/3)]^(-3/(c-h+2))` (product law) | Formulae (6)-(9) | printed 6-7 (PDF 12-13) |
| ISO_TR_1281 | general `C_r` and `f_c` in `e`, `c`, `h` | Formulae (10)-(12) | printed 7-8 (PDF 13-14) |
| ISO_TR_1281 | `e = 10/9`, `c = 31/3`, `h = 7/3`; `C_r = f_c (i cos a)^0.7 Z^(2/3) D_w^1.8` (`D_w <= 25.4 mm`), `3.647 f_c (...) D_w^1.4` (above); `f_c` with `0,089 A_1 = 98,066 5` | Formulae (13)-(15) | printed 8 (PDF 14) |
| Harris2007_vol1 | `C = b_m f_c (i cos a)^0.7 Z^(2/3) D^1.8`; `b_m` per bearing type (13 rows); footnote: `3.647` and `D^1.4` above 25.4 mm (ANSI) | Sec. 11.7, Eq. 11.172, Table 11.11 | PDF 257 |
| ISO_TS_16281_2008 | `Q_ci`, `Q_ce` from `C_r`, denominator `0,407 Z (cos a)_i^0,7` (uncorrected); brace factor `1,044` | 4.3.1.2, Eqs (19)-(20) | printed 7 (PDF 13) |
| ISO_TS_16281_2008 Cor. 1:2009 | "replace `(cos a)_i^0,7` in the denominator with `(cos a) i^0,7`"; corrected Eqs (19)-(20) | p. 1 | PDF 1 |
| ISO_TS_16281_2008 | symbol `C_r` "basic dynamic radial load rating" (Clause 3 defers to ISO 281:2007); `P_ref,r = C_r / L_10r^(1/3)` (balls), `3/10` (rollers) | Clause 3; Eqs (30), (66) | printed 2, 9, 16 (PDF 8, 15, 22) |
| Harris2007_vol2 | `A_ISO = 0.1 [1 - (x1 - x2/kappa^e1)^e2 (C_L F_lim/F_e)^e3]^e4`; `x1`, `x2`, `e1`-`e4` per type and `Lambda` band | Sec. 8.9, Eq. 8.50, Table 8.13 | PDF 271 |
Equations read from the page images (`Tese/06_Library/_evidence/reference_harvest/_evidence/pages/axisforge/`
ISO_TR_1281_p12-p15, Harris2007_vol1_p257, Harris2007_vol2_p271, ISO_TS_16281_2008_p13, ISO_TS_16281_2008_Cor1_2009_p1);
ISO/TS 16281 Clause 3 and Eqs (30), (66) from the text of the library PDF. Values copied from the harvest
(`06_Library/_evidence/reference_harvest/test_data/`, rows AF-019, AF-021, AF-022, AF-027), not retyped.

## 3. Scope and validity
- Radial ball bearings only (`0 <= alpha < 90 deg`); `D_w` and lengths in mm, forces in N (the constants are
  empirical and hold in these units). Thrust ratings (Formulae (16)-(25)) and roller ratings (Formula (33)) are not
  written: no harvest row prints them (AF-022 covers the radial ball formulae).
- `gamma = D_w cos(alpha) / D_pw` is computed from `D_pw`. The standards use the **nominal** contact angle; AxisForge
  passes its initial contact angle `alpha_0` (`capacity.py` Warnings): a v comparison feeds r005 the same angle.
- **Formulae (13)-(15) from (10)-(12).** With `e = 10/9`, `c = 31/3`, `h = 7/3` (`c - h + 2 = 10`) the exponents of
  (13) and (15) are exact: 0.7, 2/3, 1.8, 0.3, 1.39, 1/3, 10/3, -3/10. Three printed constants are roundings:
  the brace exponent 1.72 is `(1.59c + 1.41h + 3e - 5.82)/10 = 1.7233`; 0.089 is `1.3 / (4^2.1 0.5^(1/3)) = 0.08912`
  (the constant of (12)); 3.647 is `25.4^0.4 = 3.64698`, the factor that joins (13) and (14) at `D_w = 25.4 mm`
  (the two branches differ there by `3.647/25.4^0.4 - 1 = +5.2e-6`). 98.0665 is numerically `10 x 9.80665` (10 kgf
  in N); the TR does not say so.
- **The brace factors 1.04 and 1.044.** The brace of `f_c` (TR Formula (15)) prints 1,04, that of `Q_ci`, `Q_ce`
  (TS Eqs (19)-(20)) prints 1,044. In TR Formula (9) the brace is `C_1/C_2 = (0.407/0.389) (Q_c1/Q_c2)`, with
  `Q_c1/Q_c2 = G^0.41 ((1 - gamma)/(1 + gamma))^1.72` from Formula (6). The factor is `J_2/J_1` at zero clearance:
  r002's integrals give `0.40680/0.38954 = 1.0443` (r002 C15), i.e. 1.044; the ratio of the rounded constants is
  `0.407/0.389 = 1.0463`. So in the Cor. 1 form, with 0.407, 0.389 and 1.044, `Q_ci/Q_ce` is 0.998 times the ratio
  of Formula (6): a rounding of the standard, information only (no criterion).
- **`b_m` and `Q_c` (issue BM-02).** ISO/TS 16281 uses one symbol `C_r`, "basic dynamic radial load rating"
  (Clause 3 defers to ISO 281:2007), both in Eqs (19)-(20) (`Q_ci`, `Q_ce`, hence `L_10r`, Eq. (29)) and in
  Eqs (30)/(66) (`P_ref`). Cor. 1 changes only the denominator, not `C_r`. Read as printed, both carry the same
  `C_r`: with `b_m` in `C_r` (ISO 281:2007 form, Harris Eq. 11.172; ISO 281:2007 itself is not in the library,
  BM-01) both carry it. AxisForge's decision A (José, 2026-11-30) takes `Q_ci`, `Q_ce` from `C_r / b_m` and `P_ref`
  from `C_r`: then `P_ref` is `b_m` times the load that gives `L_10r`. r005 does not choose: `element_capacities`
  takes the `C_r` the caller gives; the choice is José's (BM-02).
- `A_ISO` (Eq. 8.50) is not computed: a_ISO is not coded in AxisForge, so the formula has no judge yet; r005 holds
  only the constants. Table 8.13 prints `e4` negative (-9.3, -9.185) with exponent `+e4`; the band column is
  `Lambda`, the equation's variable `kappa` (harvest note AF-021). The thrust rows print the radial numbers of the
  same element (catalogue AF-021); `a_iso_constants` maps them.
- Domain errors raise `ValueError`: `Z`, `i` not an integer >= 1, `D_w <= 0`, `alpha` outside `[0, pi/2)`, a groove
  radius `<= D_w/2`, `gamma` outside `(0, 1)`, `lam <= 0`, `b_m` missing, None or `<= 0`, `C_r <= 0`, an unknown
  bearing type, `Lambda` outside `[0.1, 4]`.

## 4. Public API
```python
from studies.references.r_analytical.r000_axisforge.r005_bearing_ratings import (
    B_M, A_ISO_CONSTANTS, DW_THRESHOLD_MM, basic_dynamic_radial_rating, element_capacities, a_iso_constants)
basic_dynamic_radial_rating(Z, D_w, D_pw, alpha, r_i, r_e, lam, *, b_m, i=1) -> dict   # f_c, gamma, C_r_N
element_capacities(C_r, Z, D_w, D_pw, alpha, r_i, r_e, *, i=1) -> dict                # Q_ci_N, Q_ce_N, B
a_iso_constants(bearing_type, Lambda) -> dict                                          # x1, x2, e1..e4
B_M["radial ball"]                                                                     # 1.3 (Table 11.11)
```
`b_m` is a required keyword (ruling 1 of the plan): `b_m = 1` gives the ISO/TR form.

## 5. Data
`published/harris2007_vol1_table11_11.csv` (Table 11.11, 13 rows, AF-019) and
`published/harris2007_vol2_table8_13.csv` (Table 8.13, radial ball and radial roller x 3 bands x 6 = 36 rows, AF-021):
the harvest rows copied unchanged (long schema `case, quantity, unit, value, printed_page, kind, resolution, note`).
Table 8.13 prints `e3` of the balls as `1/3`. The ISO/TR 1281-1 constants 98.0665, 3.647, 0.407, 0.389 are in the
harvest `ISO_TR_1281_test_data.csv` (clause 6.2 rows); 0.407 and 0.389 are judged in r002 C15.

## 6. Criteria (`tests/test_r005.py`; fixed 2026-11-30 before the first run)
| ID | Quantity | Rows | Verdict rule |
|---|---|---|---|
| R1 | `B_M` against Table 11.11 | AF-019, 13 | exact (data transcription) |
| R2 | (a) `C_r(b_m = 1)` = ISO/TR Formula (13) / (14) with the r's `f_c`, both branches (`D_w` 12.7, 25.4, 30 mm); (b) `C_r(b_m)` = `b_m C_r(1)` for the three ball rows of Table 11.11 (Harris Eq. 11.172); (c) the exponents of (13), (15) from (11), (12) with `e`, `c`, `h` | AF-022 Formulae (13)-(15); AF-019 | rel 1e-12. Information (RECORD): 1.72, 0.089, 3.647 against the values they round (section 3); certain: the two branches at 25.4 mm differ by exactly `3.647/25.4^0.4` |
| R3 | `Q_ci`, `Q_ce` in the Cor. 1 form: (a) `C_1 [1 + (C_1/C_2)^(10/3)]^(-3/10) = C_r` with `C_1 = 0.407 Q_ci Z cos a i^0.7`, `C_2 = 0.389 Q_ce Z cos a i^0.7` (TR (7)-(9)); (b) `Q_ci`, `Q_ce` do not depend on `i` (with `C_r(i)` from R2) | AF-027; `alpha` 0, 15, 40 deg; `i` 1, 2, 3; `D_w` 12.7, 30 mm | rel 1e-12. The printed uncorrected denominator `0.407 Z (cos a)_i^0.7` (PDF 13) fails (a) and (b) at `alpha` 40 deg, `i` 2: **strict XFAIL** (proven by Cor. 1:2009) |
| R4 | `a_iso_constants` against Table 8.13 at a `Lambda` inside each band; band edges 0.4, 1 belong to the upper band, 4 to the last | AF-021, 36 | exact |
| R5 | 0.407, 0.389 | ISO/TR 1281-1 (7)-(8) | cross-reference to r002 C15 (judged there; no duplicate test) |
Domain errors (section 3) are tested too (`test_domain_errors`; validity, not a criterion).

Result (first run, 2026-11-30, uncommitted tree on `c67fb24`, `91 passed, 1 xfailed`):
| ID | Verdict |
|---|---|
| R1 | PASS, 13 of 13 exact |
| R2 | PASS: (a) 5 geometries (`D_w` 12.7, 25.4, 30 mm; `alpha` 0-40 deg; `i` 1-3), (b) 15 (3 ball rows x 5), (c) 8 exponents, all rel 1e-12. RECORD: 1.72 vs 1.72333, 0.089 vs 0.0891170, 3.647 vs 3.646981 (jump at 25.4 mm +5.24e-6, exactly `3.647/25.4^0.4`); `98.0665/9.80665` = 10 |
| R3 | PASS: (a) 18 geometries, (b) 12, rel 1e-12. Printed uncorrected denominator (PDF 13): strict XFAIL (AF-027, Cor. 1:2009) |
| R4 | PASS, 36 of 36 exact (and the thrust rows mapped); band edges as printed |
| R5 | cross-reference: r002 C15 (0.40680 PASS; 0.389 RECORD, AF-F6) |

## 7. Depends on
The standard library (`math`). Nothing from `studies/`, AxisForge, SlipPY or the bridge (rule 13,
`tests/test_imports.py`). Written at design-studies `c67fb24` (branch `refactor/references-p1`), AxisForge `a04284e`
read for the v comparison only. Blockers: none. Open: BM-01 (ISO 281:2007 not in the library), BM-02 (which `C_r`
in `Q_ci`, `Q_ce`).

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r000_axisforge\r005_bearing_ratings
```
No `study.py` and no `results/`: the tests against the published tables and the identities are the case.
