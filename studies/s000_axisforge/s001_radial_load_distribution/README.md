# s001 radial load distribution: bearing families and levels onto Harris Eq. 7.22

## 1. Question
When the diametral clearance `s` of a radially loaded bearing changes, does AxisForge's load distribution follow
the load equation of Harris, `F_r = Z K_n (delta_r - s/2)^n J_r(eps)` (Harris 2007 vol. 1, Eq. 7.22, PDF p. 158)?
Each AxisForge run gives one point `(eps, J_r)`; the sweep lays the points on the curve `J_r(eps)` of Harris
Fig. 7.2 and on the exact discrete sum (Eq. 7.17) that the curve approximates. One study, run family by family.

## 2. Sources
- Harris & Kotzalas (2007) vol. 1, ch. 7: Eqs 7.4-7.23 (PDF pp. 156-159), Table 7.1, Figs 7.1-7.3.
  Vault PDF `06_Library/bearings/_pdf/Harris2007_vol1_EssentialConcepts.pdf`.
- ISO/TS 16281:2008, Eqs (10)-(17) (PDF pp. 11-13), (38)-(45) for rollers.
  Vault PDF `06_Library/standards/bearings/ISO_16281/_pdf/ISO_TS_16281_2008.pdf`.
- Derivations for the report (vault `80_Inbox/2026-11-25/s001_derivations/`): D1 proof of Eq. 7.22 from ISO Eq. (12)
  (hypotheses H1-H6, one approximation A1: sum to integral), D2 the dimensionless clearance `s_hat` and the master
  curve, D4 reproduction of Fig. 7.2 (Table 7.1 line contact uses n = 1.1).

## 3. Scope
- One bearing alone per run, rigid rings, load at the ring centre, no shaft and no FEM node: AxisForge's
  `solve_contact` on the assembled bearing. Hypotheses H1-H6 of D1 hold by construction.
- The cases are organised by **family** and **level** (`study.FAMILIES`): a family fixes the AxisForge solver
  (`kind`) and Harris's exponent `n`; a level fixes what is varied and the question.
  - `deep_groove` (balls, `n = 3/2`): N0 one bearing, clearance sweep; N1 the geometries of the family.
  - `cylindrical_roller` (`n = 10/9`): N0 one bearing, clearance sweep; N1 later.
- Angular contact bearings are out: a single row with `alpha_0 > 0` carries no pure radial load (Harris
  Sec. 7.5.1); combined load is a later study (D3).
- Pure radial load, untilted rings, static. Clearance `s >= 0` (the families reject `s < 0`): branch `eps <= 0.5`.
- Rollers: the family always applies the ISO reference profile (Eq. (41), R5-BE3), so the roller law is not a pure
  `delta^(10/9)`; roller runs are recorded against r03, not judged (as in v003).

Physics expected (D1, D2, D4): every ball run satisfies Eq. 7.17 exactly; `J_r` depends on `eps` only (every `F_r` on
one curve); the points leave the continuous curve Eq. 7.20 only through the finite `Z` (A1), and at small `eps`
the discrete value tends to `1/Z` (one element loaded). Across geometries (N1), Eq. 7.22 divided by
`Z cp delta_star^n = F_r` leaves one relation between `eps` and `s_hat = (s/2) / delta_star` (D2),
`s_hat^-n = (2 eps / (1 - 2 eps))^n J_r(eps)`, the same for every envelope, ball size, ball count and load.
Rollers: `Z Q_max / F_r` and `J_r` depend on the load: the ISO reference profile (crowning) shortens the contact at light load, so the roller behaves close to point contact (`n = 1.5`) at 2 kN and moves toward line contact (`n = 1.1`) as the load rises (F3: the points lie between the two curves). The difference to Stribeck 4.08 is the profile and the finite `Z`, not `Z` alone.

## 4. Files and public API
Package `study/` (run: section 9), one sub-package per family:
- `_base.py` `Family(name, kind, n, levels)` and `Level(name, question, cases, C_source, C0_source, tol)`;
  `cases()` returns `[{"bearing", "Fr_N", "tags"}]` (bearings unsolved; tags = the domain of the case).
- `common.py` steel, `E'`, the N0 clearance grid.
- `<family>/inputs.py` the data and the bearing builder (`deep_groove`: `ENVELOPES`, `CLEARANCE`, N1 ranges,
  `K_CLASSES`, `bearing`, `conrad_Z`, `clearance_groups`); `<family>/levels.py` the levels, their cases and declared
  rating sources; `<family>/figures.py` the figures (`FIGURES`, section 7); `<family>/__init__.py` `FAMILY`.
- `master.py` Harris's side, shared by the families: `j_r_discrete` (r03 Eq. 7.17 at a given `eps`), `s_hat_master` /
  `eps_master` (the master curve of D2 and its inverse), `judge` (r03 at the same azimuths, `K_n`, `s`, `F_r`),
  `criteria` (section 6), `jr_line`.
- `ratings.py` C and C0 by the declared source (section 6.2); `application.py` rules A1-A4 (section 6.3);
  `report.py` the application report; `results.py` `solve_bearing`, `records`, `run_level`, `write_summary`,
  `export` (section 9); `__main__.py` the entry.
- No `construction.py` (no system is built) and no `model.py` (the model is one AxisForge call).

## 5. Data
Steel for every family (`study/common.py`): `E` 210 GPa, `nu` 0.3, `E' = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2)`.

**Deep groove, N0** (39 runs): the 6210-like of v003, `D_w` 12.7, `D_pw` 70 mm, `Z` 9; `s` = 0-120 um (10 um) at
`F_r` = 1, 5, 20 kN; at 1 kN, 120 um gives `eps` about 0.11.

**Deep groove, N1** (5040 runs = 7 envelopes x 3 `D_w` x 3 `phi_max` x 5 clearance groups x 2 limits x 8 load
classes; `phi_max` gives the same `Z` for some geometries, so 50 distinct bearings). Solver `tol = 1e-8` (6.1).
Dimensionless groups of the domain (tags and records of each case): `gamma = D_w / D_pw` (pitch-circle
conformity), `k = F_r / C0` (load class, C0 of the level's declared source), `Lambda = F_r / (Z E' D_w^2)` (the
exact collapse group, recorded), `s / D_w` (clearance), `cp_tilde = cp / (E' D_w^0.5)`
(stiffness, an output of AxisForge).

| | what | value | source (written in `study/deep_groove/inputs.py`) |
|---|---|---|---|
| fixed | groove radii `r_i = r_e = f D_w` (AxisForge family) | `f` = 0.52 | range: Harris 2007 vol. 1 Sec. 1.2.1.1 (PDF p. 29), 51.5-53 % of `D_w`; Hamrock 1983 NASA RP-1105 (PDF p. 13), 0.51-0.54, 0.52 the most common |
| deduced | `d`, `D`, `B` of 6204, 6206, 6208, 6210, 6212, 6216, 6220; `D_pw = (d + D)/2`, section `(D - d)/2` | | ISO 15, as SKF PUB BU/P1 10000/2 (2015), printed pp. 324-332 |
| deduced | radial clearance groups C2, CN, C3, C4, C5 (min, max) of the bore | | ISO 5753-1, as SKF (same publication) Table 6, printed p. 314 |
| deduced | `Z`, the largest with `2 (Z - 1) D_w / D_pw <= phi_max` (Conrad assembly) | | Harris 2007 vol. 1 Eq. 1.1 |
| ASSUMED | `D_w / section` | 0.55, 0.60, 0.65 | none found (6210-like: 0.635) |
| ASSUMED | `phi_max` | 165, 180, 195 deg | none found (6210-like: 166 deg) |
| ASSUMED | `k = F_r / C0` | 0.002, 0.005, 0.01, 0.03, 0.1, 0.3, 1.0, 1.5 | chosen so that both F4 panels are populated: low `k` fires A2, high `k` A4 |

The N1 ranges are first proposals (OPEN: José fixes them).

**Cylindrical roller, N0** (39 runs): NU210-like, `D_we` 11, `L_we` 12, `D_pw` 70 mm, `Z` 14, 40 laminae; same
`s`; `F_r` = 2, 10, 40 kN.

References: r03 (`studies/r00_analytical_references/r03_load_zone`): `sjovall_integrals` (Eq. 7.20),
`solve_ring_displacement` + `ring_load_distribution` (Eqs 7.16-7.17), `stribeck_constant` (Eqs 7.23, 7.25).

## 6. Criteria (per family and level; limits are proposals until the first run)
| id | what | judge | limit |
|---|---|---|---|
| S0 | every case solved | AxisForge returns a result | all |
| C0 | element azimuths | first on the load line, spacing `2 pi / Z` (families: `linspace(0, 2 pi, Z, endpoint=False)`) | `1e-9` rad |
| C1 | AxisForge = discrete Eq. 7.17 (balls) | `Q_j` vs r03 `solve_ring_displacement` at the same azimuths, `K_n = cp`, `s`, `F_r` | `max abs(dQ_j)/Q_max <= 1e-4` |
| C2 | radial balance | `abs(residual) <= 1e-6 F_r` (ISO Eq. (16)); AxisForge's `ok` recorded (R-1021) | all |
| C3 | `J_r` depends on `eps` only | `J_r` vs r03 discrete `J_r` at the run's `eps` (load-free) | balls `<= 1e-4`; rollers recorded |
| C4 | zero clearance | `eps = 0.5`; `Z Q_max / F_r` vs Stribeck 4.37 / 4.08 (Eqs 7.23, 7.25) | `eps` to `1e-9`; Stribeck reported (A1) |
| C5 | ring axially centred (balls) | `delta_a = -A sin(alpha_0)` under `F_a = 0` (D1 step 1: ISO (12) -> Harris 7.10) | `1e-6` mm |
| R1 | distance to the continuous curve Eq. 7.20 | `J_r / J_r,cont - 1` | reported (finite `Z`; rollers also the profile) |
| R2 | distance to the continuous master curve (balls) | `eps - eps_cont(s_hat)`, `eps_cont` from `s_hat^-n = (2 eps/(1 - 2 eps))^n J_r(eps)` (D2) | reported (finite `Z`, as R1) |

R1, balls, N0: near `eps = 0.5` the points are within 0.5 % of Eq. 7.20. The difference changes sign with `eps` (the
finite-`Z` effect A1 of derivation D1, `Z = 9`) and grows at small `eps`, where only one or two balls are loaded and
`J_r` tends to `1/Z = 0.111` (-11 % at `eps = 0.12`). C3 (exact discrete sum) is at 3e-8: not an AxisForge error.

R1, balls, N1 (5040 runs, 2026-11-26): `J_r / J_r,cont - 1` from -13.2 % to +211 %; the finite-`Z` deviation is not
"a few tenths of %". By ball count: `Z = 6` -6.2 % to +211 %, `Z = 9` -11.3 % to +84 %, `Z = 12` -13.2 % to +24 %.
The large positive values are the light loads with clearance (`k <= 0.03`): one ball loaded, `J_r = 1/Z`, while the
continuous `J_r(eps)` tends to 0 (worst: 6204, `D_w` 8.1, `Z` 6, `s` 48 um, `k` 0.002, `eps` 0.021). Those runs are
misapplications (A1, A3). Over the 1410 correct applications (6.3) R1 lies between -3.7 % and +1.4 % and R2
between -0.0009 and +0.0021. C3 is at 4e-9 for every run: not an AxisForge error.

C4 and R1, rollers: `Z Q_max / F_r` and `J_r` depend on the load: the ISO reference profile (crowning) shortens the contact at light load, so the roller behaves close to point contact (`n = 1.5`) at 2 kN and moves toward line contact (`n = 1.1`) as the load rises (F3: the points lie between the two curves). The difference to Stribeck 4.08 is the profile and the finite `Z`, not `Z` alone.

### 6.1 Solver tolerance
N1 solves with `tol = 1e-8` (`Level.tol`). With AxisForge's default 1e-6 one N1 run (6210, `D_w` 13.0, `Z` 9,
`s` 45 um) missed C2 by 0.3 % (residual 1.003e-6 `F_r`, R-1021); with 1e-8 every N1 run passes C2.

### 6.2 Load ratings C and C0 (`study/ratings.py`)
Each level declares `C_source` and `C0_source` in {`input`, `axisforge`, `study`}. The declared source is the one
used; a source that gives no value raises (case id, source); there is no fallback. N0 and N1 declare `study` for both
(the decision note of 2026-11-26 leaves the default open).
- `input`: `C_N`, `C0_N` of the case dict.
- `axisforge`: C is `Bearing.C` (ISO/TR 1281-1 formulae, without `b_m`, with `cos(alpha_0)` of the free contact
  angle). C0 does not exist in AxisForge (OPEN R5-40): declaring it raises.
- `study`, at the nominal contact angle 0 (ISO 281, ISO 76), so the rating does not change with the clearance.
  C = `b_m` x AxisForge `f_c (i cos a)^0.7 Z^(2/3) D_w^1.8` (rollers `f_c (i L_we cos a)^(7/9) Z^(3/4) D_we^(29/27)`),
  `b_m` 1.3 balls, 1.1 rollers (Harris 2007 vol. 1 Eq. 11.172, Table 11.11, PDF p. 257). TO CHECK: ISO 281 is not in
  the vault, so `f_c` is AxisForge's formula, not the ISO 281 table. C0 balls: Harris Eq. 9.5 `0.2 i Z Q_lim cos a`,
  `Q_lim` the ball load that gives 4200 MPa (Table 9.1) at the governing (inner) contact, Hertz with AxisForge's
  curvature sums and ellipse ratio of the actual geometry (Eqs 9.6-9.7, PDF p. 194). C0 rollers: Eq. 9.9
  `44 (1 - gamma) i L_we Z D_we cos a` (4000 MPa).

Every case records `C_N, C_source, C0_N, C0_source` and, as a cross-check only, the other sources that give a value
and their ratio to the declared one. `C_study / C_axisforge` is 1.30 at `s = 0` (`b_m`) and up to 1.39 in N1
(AxisForge's `cos(alpha_0)` at large clearance). 6210-like of N0: C = 32.7 kN, C0 = 20.3 kN.

### 6.3 Application rules A1-A4 (`study/application.py`)
Separate from the criteria: a criterion asks whether AxisForge reproduces Harris; a rule asks whether the case lies
where Eq. 7.22 and the ratings are meant to be used. A rule fires (a finding) when its condition is true; a case is a
correct application when no rule fires. Each case records `rules_failed` (e.g. `A1;A3`) and `first_rule`.

| id | finding when | source | recommended analysis |
|---|---|---|---|
| A1 | `St = Z Q_max / F_r > 5` (`s_hat > 1.32`), no margin | Harris Eqs 7.24, 9.5 | discrete Eq. 7.17 with the real `Z` and phase |
| A2 | `F_r < 0.01 C` (balls), `0.02 C` (rollers), C of `C_source` | SKF PUB BU/P1 10000/2 (2015) p. 86 | skidding check, minimum load |
| A3 | `n_loaded <= 2` | derivation D1 (A1), N1 | discrete solver, phase sensitivity |
| A4 | `Q_max > 5 C0 / Z`, C0 of `C0_source` | Harris Eqs 9.5-9.7, 9.9 | static safety `s0 = C0 / P0` (ISO 76) |

N1 (2026-11-26): 1410 of 5040 runs are correct applications; A1 fires on 2815, A2 on 1890, A3 on 1015, A4 on 635.
`s001_application_report.txt` gives, per bearing with findings, the data, the ratings with their source and each
finding (value vs limit, the load cases affected, why, recommended analysis); `findings.csv` has one row per case
and fired rule.

## 7. Figures (drawn by `studies/outputs/l000_axisforge/plots/bearing_loads.py`, in `results/<family>/<level>/figures/`)
Each file name starts with its id (`<id>_s001_bearing_loads_<function>_<variant>.png`). The ids are declared in
`study/<family>/figures.py` (`FIGURES`); the test checks this list against them.

N0 (variant suffix `<family>_N0`):
- F0 `ring_displacement` (deep groove): before / after `delta_r` (Harris Fig. 7.1 type), overlap = ball compression
  (Eq. 7.10).
- F1 `load_field` (deep groove): zero clearance and clearance, same force scale (Harris Fig. 7.3 type); balls
  AxisForge, field Eq. 7.15.
- F2 `element_loads(polar=True)` (deep groove): `Q_j(phi_j)` for three clearances, markers joined by thin lines,
  `F_r` dash-dotted (Romax GRC GB3 type).
- F3 `load_zone_sweep(x="epsilon")`, one per family: AxisForge points by `F_r` on Eq. 7.20 (rollers: `n` = 1.5,
  10/9 and 1.1).

Style of F0, F1: the grey style of the 2026-11-25 drafts (`thesis_gray.mplstyle`), indicative.

N1, deep groove (`load_zone_sweep`, variant suffix `deep_groove_N1`):
- F4a `master_correct`: `eps` against `s_hat` (log axis; the `s = 0` runs, `eps = 0.5`, are not shown), the
  correct applications; line the master curve of D2.
- F4b `master_misapplied`: the same axes and line; the runs where a rule fires, marker by the first rule that fires.
- F5 `jr_curve`: `J_r` against `eps`, series by `Z`; line Eq. 7.20 (r03).
- F6 `cp_gamma`: `cp_tilde / mean - 1` [%] against AxisForge's `gamma = D_w cos(alpha_0) / D_pw`, one point per
  geometry and clearance, series by envelope; lines AxisForge `cp` (ISO/TS 16281 Eq. (11)) on a fine `gamma` grid
  and exact Hertz (r02 `hertz`, SlipPY `hertz_full`, the two contacts in series). Total range 0.34 %; exact Hertz
  lies 0.07 % above Eq. (11).

## 8. Depends on
AxisForge (ISO/TS 16281 ball and roller solvers, `solve_contact`); v003 (families validated); r03 `load_zone`;
derivations D1, D2, D4.

## 9. How to run, results
`python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L] [--export]`
(all families and levels by default; N0 about 3 s, N1 about 10 s). Tests:
`pytest studies/s000_axisforge/s001_radial_load_distribution/tests`.

`results/<family>/<level>/` is cleared and rewritten at each run: `_run.json` (repository and AxisForge commits with
a dirty flag, date, tol, run time, counts, declared rating sources, input constants), `s001_cases.csv`,
`s001_elements.csv`, `s001_judge.csv`, `s001_criteria.csv`, `findings.csv`, `s001_application_report.txt`,
`figures/`. `results/_summary.md` (one row per level: cases, solved, correct, per rule, sources, run time, commit)
and `results/_criteria_all.csv` are rebuilt from the level folders present. `--export` copies the level folders run
to the vault `07_Data/studies/s001/<family>/<level>/<commit>/` and refuses a run made from a dirty tree. Manual only.
