# v307 lubricant laws

## 1. Question
Do the lubricant property laws coded in AxisForge (`axisforge.core.lubricants`, branch `feature/core-lubricants`) and
in SlipPY (`slippy.contact.lubricant_models`, branch `review-fixes-sr1`) reproduce the published laws (r302) and the
printed worked values of Houpert 1985, Seabra 2002 and ISO/TR 14179-2? One validation, of the laws the EHL solve and
the system models use: Barus, Roelands (Houpert's form, Z and S0), Dowson-Higginson, the reduced pressure, Walther;
plus the reference values of the tables the AxisForge unit tests use (Larsson-Andersson 2000, Seeton 2006), re-hosted
as data. First v300 case; v301-v306 are kept for the numerical EHL items (lubrication.md section 4). The numerical EHL
solve (v301, v302) is not here: the bridge EHL wrapper is not on this branch (RH-LU-02) and the transient term is
open (K2).

## 2. Sources
| key | item | page |
|---|---|---|
| Houpert1985 | Eqs (4), (11), (12); App. 1 Mobil Jet II and Shell Turbo 33 | pp. 241-245 |
| SeabraCamposSottomayor2002 | Tabela 2.3, alpha q of Barus at alpha 20e-9 1/Pa | p. 76/200 |
| ISO_TR_14179-2_2001 | VG 320 oil, nu40 320, nu100 22, nu(60 degC) 103.6 mm2/s (Ubbelohde-Walther) | sec. 8.2.2, p. 28 |
| LarssonAndersson2000 | Tables 2-3 (conductivity, rho cp coefficients) | p. 340 |
| Seeton2006 | Tables 2, 4 (Walther-type coefficients A, B) | p. 77 |
Rows: `literature/published/` holds the three harvest files copied unchanged (as r302) and
`axisforge_inherited_tables.csv`, the Larsson-Andersson and Seeton tables as transcribed in the AxisForge unit tests
(`test_thermal.py`, `test_mixtures.py`): **READY-INHERITED** (catalogue LU-054, LU-055), not re-checked in this run.
Catalogue rows of the harvest: LU-040, LU-041, LU-044, GR-001.

## 3. Model
The "system" is the set of laws, built with the published constants and not evaluated (`construction.py`,
`LawCase`): AxisForge `Exponential`, `RoelandsHoupert` (at T0), `Roelands` (pressure form, Bair's pole constants),
`DowsonHigginson` with the 0.59 GPa / 1.34 set (`K0 = 0.59/0.34 GPa`, `K0' = 1 + 2/0.34`) and with its universal
default, `p_iv` of `Exponential`; SlipPY `barus`, `nd_barus`, `roelands`, `nd_roelands` (with `p_0 = 1/5.1e-9 Pa`,
Houpert's constant, and with the source value 1.96e8 Pa), `dowson_higginson`, `nd_dowson_higginson`. Constants: Mobil
Jet II (eta0 9.80e-3 Pa s at 340.4 K, alpha 1.32e-8 1/Pa, delta 2.6e-2 1/K), p_h 1 GPa for the non-dimensional forms.
Pressures 0, 0.1, 0.5, 1, 2 GPa. AxisForge's `houpert_Z`, `houpert_S0`, `Walther.from_two_points`,
`ConductivityLarssonAndersson`, `RhoCpLarssonAndersson`, `seeton_mix` are called on the published rows in `check.py`.
SI units; Walther's mm2/s are converted in `construction.walther_vg320` only.

## 4. Public API
```python
build() -> list[LawCase]; pressure_laws() -> list[LawCase]; walther_vg320(a_mm2_s) -> Walther
check(cases) -> list[dict]            # records: id, library, name, quantity, measured, reference, err, tol, verdict
literature.rows(key); literature.value(key, case_start, quantity); literature.inherited(case_start)
```

## 5. Inputs
As section 3. Tolerances are module constants of `check.py`: `TOL_SAME`, `TOL_QUADRATURE`, `P_GRID_PA`.

## 6. Criteria (fixed 2026-11-30 before the run; Jose's rulings of the same day)
| id | check | reference | tolerance |
|---|---|---|---|
| L1 | each law with the same constants vs r302, max over the pressure grid; AxisForge `houpert_Z`, `houpert_S0` vs r302 | r302 | rel 1e-12; `p_iv` (Gauss-Legendre) rel 1e-9 |
| L1 RECORD | laws written with another published constant set: AxisForge `Roelands` (pole 6.31e-5 Pa s, -1.96e8 Pa, Bair 6.33), `DowsonHigginson()` (classic 0.6/1.7), SlipPY `roelands` with p_0 = 1.96e8 Pa | r302 | RECORD (the difference is the constant set, not an error) |
| S1 | SlipPY vs AxisForge: barus / Exponential, roelands / RoelandsHoupert, dowson_higginson / DowsonHigginson (0.59/1.34): the agreement of SR1a-03 and SR1a-31, re-run | each other | rel 1e-12 |
| R1 | AxisForge `houpert_Z`: Jet II Z at 323 / 373 K, "0.47 to 0.60" | Houpert App. 1 | half unit (+ the half unit of the printed alpha) |
| R2 | AxisForge `houpert_S0`: Jet II 1.04, Turbo 33 1.1 | Houpert App. 1 | half unit (+ printed inputs) |
| R3 | Turbo 33 Z 0.567 | Houpert App. 1 | RECORD (`F-LU-03`: Eq. 11 gives 0.601) |
| R4 | AxisForge `p_iv` of `Exponential`: alpha q at 0.05-1 GPa | Seabra Tabela 2.3 | half unit of the 6th digit |
| R5 | AxisForge `Walther.from_two_points(..., a = 0.8 mm2/s)`: nu(60 degC) 103.6 | ISO/TR 14179-2 | half unit; the default a = 0.7 (ASTM D341): RECORD |
| R6 | AxisForge Larsson-Andersson laws at the reference state: k(295 K, 0) = lambda0 (7 rows), rho cp(295 K, 0) = (rho cp)0 (2 rows) | LA Tables 2-3 (inherited) | rel 1e-12 |
| R7 | k(1 GPa)/k0 vs "about doubles"; Seeton K3A nu(40, 100 degC); HFC407C mixing rule vs the printed mixture fit | LA text, Seeton | RECORD (no printed number to judge) |
**Walther constant.** a = 0.7 mm2/s (ASTM D341) and a = 0.8 mm2/s (ISO/TR 14179-2, DIN 51563 Ubbelohde-Walther)
are two published conventions: AxisForge's default is the ASTM one and is not an error; the ISO/TR value is judged with
0.8, passed as an argument.

## 7. How to run
`python -m studies.references.v_numerical.v300_lubrication.v307_lubricant_laws.study` writes `results/v307_check.csv`
and prints the table; `notebook.ipynb` runs the same. Tests:
`python -m pytest studies/references/v_numerical/v300_lubrication/v307_lubricant_laws`.
Depends on r302 (judge), AxisForge, SlipPY, `axisforge.outputs._format`.

## 8. Result (report run of 2026-11-30, design-studies `6f8b0a5`, AxisForge `feature/core-lubricants` ce2cb91, SlipPY `review-fixes-sr1` e68f95d)
**36 PASS, 0 MISS of 36 judged; 15 RECORD.** Copied from `results/v307_check.csv` of the clean run.
| id | judged | verdict | worst |
|---|---|---|---|
| L1 | 10 laws (AxisForge 4, SlipPY 6) + houpert_Z, houpert_S0 (4) vs r302 | 14 PASS | 2.2e-15 rel (RoelandsHoupert); p_iv 2.2e-16 |
| S1 | SlipPY vs AxisForge, 3 pairs (SR1a-03, SR1a-31) | 3 PASS | 3.9e-16 rel |
| R1 | Jet II Z at 323 / 373 K | 2 PASS | 0.4658 vs 0.47 (tol 0.0068) |
| R2 | S0 Jet II, Turbo 33 | 2 PASS | 1.0432 vs 1.04; 1.0993 vs 1.1 |
| R4 | alpha q, 5 pressures | 5 PASS | 4.4e-7 vs half unit 5e-7 (0.05 GPa) |
| R5 | Walther a = 0.8: nu(60 degC) | 1 PASS | 103.550 vs 103.6 (half unit 0.05) |
| R6 | Larsson-Andersson reference values, 9 rows | 9 PASS | 0 |
RECORD: AxisForge `Roelands` with Bair's pole constants 0.52 % from Houpert's form at 2 GPa; `DowsonHigginson()`
universal 0.79 % at 2 GPa; SlipPY `roelands` with p_0 = 1.96e8 Pa 0.33 % at 2 GPa; Turbo 33 Z 0.601 vs printed 0.567
(F-LU-03); Walther a = 0.7: 103.39; Larsson-Andersson k(1 GPa)/k0 1.89-2.23 ("about doubles"); Seeton K3A 2.921 /
1.161 mm2/s at 40 / 100 degC; HFC407C rule / fit 1.015 at 250 K.
