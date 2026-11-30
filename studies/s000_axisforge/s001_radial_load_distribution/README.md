# s001 radial load distribution: bearing families and levels onto Harris Eq. 7.22

## 1. Question
When the diametral clearance `s` of a radially loaded bearing changes, does AxisForge's load distribution follow
the load equation of Harris, `F_r = Z K_n (delta_r - s/2)^n J_r(eps)` (Harris 2007 vol. 1, Eq. 7.22, PDF p. 158)?
Each AxisForge run gives one point `(eps, J_r)`; the sweep lays the points on the curve `J_r(eps)` of Harris
Fig. 7.2 and on the exact discrete sum (Eq. 7.17) that the curve approximates. One study, run family by family.
Second question: where do the approximations built on Eq. 7.22 stop applying (the continuous integral, the rating
approximation Eq. 7.24, the static ratings)?

## 2. Sources
- Harris & Kotzalas (2007) vol. 1, ch. 7: Eqs 7.4-7.25 (PDF pp. 156-159), Table 7.1, Figs 7.1-7.3; ch. 9 Eqs 9.5-9.9,
  Table 9.1 (PDF p. 194); Eq. 11.172, Table 11.11 (PDF p. 257); rating conditions (PDF p. 259).
  Vault PDF `06_Library/bearings/_pdf/Harris2007_vol1_EssentialConcepts.pdf`.
- ISO/TS 16281:2008, Eqs (10)-(17) (PDF pp. 11-13), (38)-(45) for rollers.
  Vault PDF `06_Library/standards/bearings/ISO_16281/_pdf/ISO_TS_16281_2008.pdf`.
- Derivations for the report (vault `80_Inbox/2026-11-25/s001_derivations/`): D1 proof of Eq. 7.22 from ISO Eq. (12)
  (hypotheses H1-H6, one approximation A1: sum to integral), D2 the dimensionless clearance `s_hat` and the master
  curve, D4 reproduction of Fig. 7.2 (Table 7.1 line contact uses n = 1.1), D5 the profiled roller: one law
  `Phi(u)` and two ring groups `s_hat_p`, `F_hat` (the master surface).
- Reviews: vault `80_Inbox/2026-11-26/code_s001_restructure/_review_fable.md` (findings F1.1-F4.9 cited below);
  rollers: `80_Inbox/2026-11-26/code_s001_roller/_review_concepts.md` (review of D5 before the code: rows, N-1 to N-5);
  the restructure into family studies: `80_Inbox/2026-11-27/s001_restructure_plan/` (decisions of José, 2026-11-27).

## 3. Scope
- One bearing alone per run, rigid rings, load at the ring centre, no shaft and no FEM node: AxisForge's
  `solve_contact` on the assembled bearing. Hypotheses H1-H6 of D1 hold by construction.
- The cases are organised by **family** (a family study: the AxisForge solver, Harris's exponent `n`, the inputs) and
  **level** (what is varied and the question):
  - `deep_groove` (balls, `n = 3/2`): N0 one bearing, clearance sweep; N1 the geometries of the family; N2 the
    limits of the continuous integral (phase of the ball set, r03) and of the rating approximation Eq. 7.24; N3 the
    groove conformity, analytical (the family fixes `f = 0.52`).
  - `cylindrical_roller` (`n = 10/9`, ISO profile: law `Phi(u)` of D5): N0 one bearing, clearance sweep, the law of
    one roller; N1 the geometries of the family (NU2xx envelopes, ASSUMED internal geometry) on the master surface
    `eps(s_hat_p; F_hat)`; N2 the phase of the roller set and the limit of the continuous ring (6.7). No roller N3:
    no conformity; another profile amplitude only rescales `delta_p` (review of D5, section 3).
- Angular contact bearings are out: a single row with `alpha_0 > 0` carries no pure radial load (Harris
  Sec. 7.5.1); combined load is study s002 (D3).
- Pure radial load, untilted rings, static. Clearance `s >= 0` (the families reject `s < 0`): branch `eps <= 0.5`.
- **Phase 0 only in AxisForge.** AxisForge places the elements at `phi_j = 2 pi j / Z` from the load line whatever
  the load direction (`family.py`, `contact_solver.py`): an element always sits on the load line, the phase with the
  largest `Q_max` (review F1.1; flagged as an AxisForge limitation). Every AxisForge statement below is at phase 0;
  N2 varies the phase with r03 (any azimuths) and checks whether phase 0 is the phase of the largest `Q_max` (6.4).
- Rollers: the family always applies the ISO reference profile (Eq. (42), R5-BE3), so the roller law is not a pure
  `delta^(10/9)`; roller runs are judged against r03 given the roller's own law (`CylindricalRollerStudy.roller_law`:
  AxisForge's lamina model of one roller, ISO Eqs (36), (38)-(44), passed to r03 as a callable). The law itself is
  judged against the continuous law of derivation D5 (r03 `phi_roller`): `Q = c_L delta_p^(10/9) Phi(u)`,
  `u = delta / delta_p`, `delta_p = 0.0007 D_we`; it tends to `u^(29/18)` at light load and to `(u - 0.614)^(10/9)` at
  heavy load, so the roller ring needs two groups, `s_hat_p = s / (2 delta_p)` and `F_hat = F_r / (Z c_L
  delta_p^(10/9))`. Only `L_we <= 2.5 D_we` (ISO Eq. (42)); long rollers are out of scope (r03 `phi_roller_long` only).

Physics expected (D1, D2, D4): every ball run satisfies Eq. 7.17 exactly; `J_r` depends on `eps` only (every `F_r` on
one curve); at phase 0 the points leave the continuous curve Eq. 7.20 only through the finite `Z` (A1), and at small
`eps` the discrete value tends to `1/Z` (one element loaded). Across geometries (N1), Eq. 7.22 divided by
`Z cp delta_star^n = F_r` leaves one relation between `eps` and `s_hat = (s/2) / delta_star` (D2),
`s_hat^-n = (2 eps / (1 - 2 eps))^n J_r(eps)`, the same for every envelope, ball size, ball count and load.

Two `Q_max` (review F1.2): `Q_max_N` is the largest actual element load; `Q_line_N = cp (delta_r - s/2)^n` is
Harris's `Q_max` of Eqs 7.15-7.22, the load of a (possibly virtual) element on the load line. Both are recorded; they
coincide at phase 0.

## 4. Files and public API
The package is the API (`__init__.py`, `__all__`): `DeepGrooveStudy`, `DeepGrooveInputs`, `CylindricalRollerStudy`,
`CylindricalRollerInputs`, `FamilyStudy`, `FamilyInputs`, `Level`, `LevelRun`, `STUDIES`. Another study runs a family
with its own inputs and its own folder, never a module inside s001:

```python
import dataclasses
from studies.s000_axisforge.s001_radial_load_distribution import DeepGrooveInputs, DeepGrooveStudy

inputs = dataclasses.replace(DeepGrooveInputs(), levels=("N1",), envelopes=(("6210", (50, 90, 20)),))
runs = DeepGrooveStudy(inputs).run(my_results_dir)      # writes my_results_dir/deep_groove/N1/
runs["N1"].cases                                       # the records in memory (LevelRun)
DeepGrooveInputs.from_json(my_results_dir / "deep_groove" / "N1" / "s001_provenance.json") == inputs   # True
```

- `_base.py`: `FamilyInputs` (frozen dataclass, data only, validated, `from_json`); `FamilyStudy` (abstract: `run`,
  `main`, `record`, `geometries`, `clearances`, the hooks of the family: `solve`, `bearing`, `groups`, `z_rule`,
  `geometry`, `case_tags`, `judge_case`, `family_criteria`, `figures`, the N2 procedures); `Level` (abstract: the
  template `run`, `needs`, `validated_by`); `LevelRun` (what one level produced, in memory).
- `study_levels.py`: `N0`, `N1`, `N2`, written once for both families (N2: the shared ring steps `azimuths`, `forces`,
  `solve_2dof`, `ring_1dof`, `n_zone_limits`, `band_table`, `st5_table`; criteria B1, R14, R6).
- `evaluation.py`: `Ratings` (C, C0 by the declared source, 6.2), `Rule`, `Rules` (A1, A2, A4 and the indicators,
  6.3), the judge as functions (`judge`, `criteria`, `criterion`; the master curve `s_hat_master`, `eps_master`,
  `s_hat_at_st`, `phi_zone_at_st`, `jr_line`), the criteria tolerances (`TOLERANCES`).
- `outputs.py`: `write_level`, `provenance`, `write_report`, `write_summary`, `export`, `write_readme_results`, and the
  figure frame (`plot`: short name and `figures.csv`; the shared builder `jr_curve`). The plot and report models are
  in `studies/outputs` (`plots/bearing_loads.py`, `reports/application_report.py`).
- `deep_groove/`: `inputs.py` (`DeepGrooveInputs`), `study.py` (`DeepGrooveStudy`, the ball-only level `ConformityN3`,
  `cp_hertz`, the figures F0-F10; entry point). `cylindrical_roller/`: `inputs.py` (`CylindricalRollerInputs`),
  `study.py` (`CylindricalRollerStudy`: roller law, lamina sum, law check, N0/N1 analyses, N2 hooks, figures F3,
  F11-F18; entry point).
- `study.py`: the whole s001 (both families). No `construction.py` (no system is built) and no `model.py` (the model is
  one AxisForge call, `FamilyStudy.solve`: a hook only because the two families call `solve_contact` with different
  arguments after AxisForge's readiness check).

## 5. Data
Every value is a field of the family inputs (`deep_groove/inputs.py`, `cylindrical_roller/inputs.py`, shared fields in
`_base.FamilyInputs`), with its source or ASSUMED in a comment; the provenance file of every level records the whole
inputs object. Study steel for every family: `E` 210 GPa, `nu` 0.3; Johnson's contact modulus
`E* = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2)` (`FamilyInputs.E_STAR`; Hamrock's `E' = 2 E*` only inside
`Ratings.q_limit_ball`). The ratings use the rating steel (207 GPa, section 6.2).

**Deep groove, N0**: the 6210-like of v003, `D_w` 12.7, `D_pw` 70 mm, `Z` 9; `s` = 0-120 um (10 um) at `F_r` = 1, 5,
20 kN.

**Deep groove, N1**: 7 envelopes x 3 `D_w` x 3 `phi_max` x 5 clearance groups x 2 limits x 7 load classes, kept once
per physical key `(envelope, D_w, Z, s, k)`; the origins are joined in the tags `phi_max_deg` and `clearance` (review
F4.1). Solver `tol = 1e-8` (6.1). Dimensionless groups of the domain (tags and records of each case):
`gamma = D_w / D_pw`, `k = F_r / C0` (C0 of the declared source, computed once per geometry and used for the load and
the record), `Lambda = F_r / (Z E* D_w^2)` (the exact collapse group), `s / D_w`, `cp_tilde = cp / (E* D_w^0.5)`.

| | what | value | source (`deep_groove/inputs.py`) |
|---|---|---|---|
| fixed | groove radii `r_i = r_e = f D_w` (AxisForge family) | `f` = 0.52 | range: Harris 2007 vol. 1 Sec. 1.2.1.1 (PDF p. 29), 51.5-53 % of `D_w`; Hamrock 1983 NASA RP-1105 (PDF p. 13), 0.51-0.54, 0.52 the most common |
| deduced | `d`, `D`, `B` of 6204, 6206, 6208, 6210, 6212, 6216, 6220; `D_pw = (d + D)/2`, section `(D - d)/2` | | ISO 15, as SKF PUB BU/P1 10000/2 (2015), printed pp. 324-332 |
| deduced | radial clearance groups C2, CN, C3, C4, C5 (min, max) of the bore, unmounted | | ISO 5753-1, as SKF (same publication) Table 6, printed p. 314 |
| deduced | `Z`, the largest with `2 (Z - 1) D_w / D_pw <= phi_max` (Conrad assembly) | | Harris 2007 vol. 1 Eq. 1.1 |
| ASSUMED | `D_w / section` | 0.55, 0.60, 0.65 | none found (6210-like: 0.635) |
| ASSUMED | `phi_max` | 165, 180, 195 deg | none found (6210-like: 166 deg) |
| ASSUMED | `k = F_r / C0` | 0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5 | from practice (review F3.1: `P / C` 0.02-0.25 is `k` 0.03-0.4); 0.005 below (minimum load) and 1.5 above (static overload) are demonstrations |

The N1 ranges are first proposals (OPEN: José fixes them).

**Deep groove, N2**: N2a r03 dimensionless (`K_n = 1`, `delta* = 1`, `F_r = Z`, `s = 2 s_hat`): `Z` 6-12, 41 `s_hat`
from 0.005 to 50, 11 phases `psi_0 = i/10 pi/Z`, each with r03's 1-DOF ring and a 2-DOF ring. N2b r03 1-DOF ring at
fixed `eps` (`psi_l` 0.5-90 deg, 180 values), `Z` 6-12, 14, 16, 20, 24, 30 (`N_zone <= Z/2` under pure radial load),
11 phases. N2c AxisForge: one geometry per envelope, **ASSUMED** (`D_w / section` 0.60, `phi_max` 180 deg; no printed
`Z`, `D_w` of the 62xx bearings in the vault: searched Harris vol. 1-2, Hamrock 1983, ISO/TR 1281, ISO/TS 16281 and
the SKF extract on 2026-11-26), every clearance group at both limits, `P / C` = 0.02, 0.05, 0.1, 0.2 with `P = F_r`
and C of ISO 281 (study). The SKF catalogue C, C0 (Explorer) are recorded beside the study ratings for comparison only.

**Cylindrical roller, N0**: NU210-like, `D_we` 11, `L_we` 12, `D_pw` 70 mm, `Z` 14, 40 laminae (ASSUMED geometry);
same `s`; `F_r` = 2, 10, 40 kN; for F12 `s = 0` at 13 `k` from 0.01 to 3.

**Cylindrical roller, N1**: 7 envelopes x 3 `D_we` x 2 roller gaps (geometries distinct on `(envelope, D_we, Z)`) x
(5 clearance groups x 2 limits + `s = 0`) x 7 load classes, kept once per `(envelope, D_we, Z, s, k)`. `tol = 1e-8`,
40 laminae. Groups recorded per case: `s_hat_p`, `F_hat`, `u_max`, `lambda_c`, `n_eff(u_max)` (descriptors of the
regime, not a rule A5).

| | what | value | source (`cylindrical_roller/inputs.py`) |
|---|---|---|---|
| deduced | `d`, `D`, `B` of NU 204, 206, 208, 210, 212, 216, 220 (ECP); `D_pw = (d + D)/2`, section `(D - d)/2` | | ISO 15, as SKF PUB BU/P1 10000/2 (2015), printed pp. 604-624 (`skf_NU2xx_ECP.csv`) |
| deduced | radial clearance groups C2-C5 (min, max), cylindrical roller bearings, cylindrical bore | | ISO 5753-1, as SKF (same publication) Table 3, printed p. 590 |
| deduced | `Z`, the largest with `D_pw sin(pi / Z) >= (1 + gap) D_we` (the family does not check that the rollers fit) | | geometry |
| ASSUMED | `D_we / section` | 0.50, 0.55, 0.60 | none found (NU210-like: 0.55) |
| ASSUMED | gap between neighbouring rollers / `D_we` (cage bars) | 0.15, 0.30 | none found (NU210-like: 0.416) |
| ASSUMED | `L_we / B` | 0.60 | none found (NU210-like: 0.60); every geometry has `L_we <= 2.5 D_we` |
| ASSUMED | `k = F_r / C0` | as the deep groove N1 | C0 Harris Eq. 9.9 |

**Cylindrical roller, N2**: as the deep groove N2 in the units of D5 (element law `Phi`, `F_r = Z F_hat`,
`s = 2 s_hat_p`): `F_hat` 0.1, 0.5, 2 (about `k` 0.03, 0.15, 0.6), `Z` 9-19 and 24, 30, 31 `s_hat_p` from 0 to 50,
11 phases; N2c one ASSUMED geometry per envelope (`D_we / section` 0.55, gap 0.30).

References: r03 (`studies/references/r_analytical/r000_axisforge/r002_load_zone`): `sjovall_integrals` (Eq. 7.20),
`solve_ring_displacement` + `ring_load_distribution` (Eqs 7.16-7.17; optional `law=` callable for an element law that
is not a power), `stribeck_constant` (Eqs 7.23, 7.25); the profiled roller of D5: `phi_roller`, `n_eff_roller`,
`K_LIGHT_ROLLER`, `DELTA_P_OVER_DWE` (0.0007), `ring_roller(s_hat_p, F_hat)` (the continuous ring); r02
(`r02_hertz_contact`): `hertz` (C6, F6, N3, the 4200 MPa check of C0). Section 8 for why s001 imports them.

## 6. Criteria (per family and level)
Fixed before the run (D-0036 B.2; `evaluation.TOLERANCES`). The results are in section 9.2, generated by the run.

| id | what | judge | limit |
|---|---|---|---|
| S0 | every case solved (levels with AxisForge cases) | AxisForge returns a result | all |
| C0 | element azimuths | first on the load line, spacing `2 pi / Z` | `1e-9` rad |
| C1 | AxisForge = discrete Eq. 7.17 | `Q_j` vs r03 `solve_ring_displacement` at the same azimuths, `s`, `F_r`; balls `K_n = cp`, `n = 3/2`; rollers the roller's own law (`law=`) | `max abs(dQ_j)/Q_max <= 1e-4` |
| C2 | radial balance | `abs(residual) <= 1e-6 F_r` (ISO Eq. (16)); AxisForge's `ok` recorded (R-1021) | all |
| C3 | `J_r` of the discrete sum | balls: vs r03 discrete `J_r` at the run's `eps` (load-free); rollers: vs r03 with the roller's law at the same `F_r`, `s` (not a power law: `J_r` depends on the load) | `<= 1e-4` |
| C4 | zero clearance | `eps = 0.5`; `Z Q_max / F_r` vs Stribeck (Eqs 7.23, 7.25) | `eps` to `1e-9`; Stribeck reported |
| C5 | ring axially centred (balls) | `delta_a = -A sin(alpha_0)` under `F_a = 0` (D1 step 1: ISO (12) -> Harris 7.10) | `1e-6` mm |
| C6 | stiffness (balls) | AxisForge `cp` (ISO/TS 16281 Eq. (11)) vs exact Hertz (r02, the two contacts in series) at AxisForge's `gamma`, per geometry | `abs(cp / cp_r02 - 1) <= 2e-3` |
| C6f | stiffness over the conformity (N3) | the same over `f_i`, `f_e` 0.51-0.54 and three `gamma` | `<= 2e-3` |
| C7a | one roller: AxisForge law = ISO lamina sum | `roller_law` against `roller_lamina_sum` (ISO Eqs (35)-(37), (41), (42) with the literal constants, not AxisForge's `cs`, `P_xk`), `u` 0.3-20 | `<= 1e-10` |
| C7 | one roller: AxisForge law = continuous law of D5 | `e = Q_AF / (c_L delta_p^(10/9) Phi(u)) - 1` on 60 `u` in 0.3-20; the midpoint rule is first order here | `abs(e) <= min(0.15, 0.8/max(u, 1)) / n_s` |
| C8 | similarity (rollers, N1) | the states `(s_hat_p, F_hat)` = (0, 0.3), (2, 0.5), (5, 2) on every envelope, `Z` 12, `n_s` 40 (`tol` 1e-12): `eps`, `St` independent of the envelope (D5) | relative spread `<= 1e-8` |
| C9 | ring: AxisForge against the continuous ring of D5 | `St / St_cont(s_hat_p, F_hat) - 1` (r03 `ring_roller`) | recorded (finite `Z` and `n_s`; band in N2) |
| C10 | rating ratio (rollers) | `C_study / C_axisforge` (`alpha_0 = 0`; both carry `b_m` since AxisForge a04284e; before it AxisForge printed C without `b_m` and the rule was `abs(ratio - 1.1) <= 1e-12`) | `abs(ratio - 1) <= 1e-12` |
| B1 | N2: AxisForge N1 points inside their r03 band | phase-0 member of the band at the point's `Z`, `eps` (balls) or `(Z, s_hat_p, F_hat)` (rollers, 40-lamina law) | `1e-6` |
| R1 | distance to the continuous curve Eq. 7.20 | `J_r / J_r,cont - 1` | recorded |
| R2 | distance to the continuous master curve (balls) | `eps - eps_cont(s_hat)` (D2) | recorded |
| R3-R6, R13 | N2: phase of the largest `St`, 1-DOF against 2-DOF ring, the `N_zone` limits, `St <= 5` in N2c, roller band against ball band | r03 | recorded |
| R7, R8, R10 | roller N0: `n_eff`, `Z Q_max / F_r` at `s = 0`, `St(s = 0)` against `k` | r03 | recorded |
| R9 | N3: `cp_tilde(f_i, f_e) / cp_tilde(0.52, 0.52) - 1` | r02 | recorded |
| R11, R12 | roller N1: ratings against the catalogue; A1 boundary on the continuous surface | r03 | recorded |
| R14 | N2: coverage of the N1 points of B1 by the N2 grids (`Z`, `s_hat` or `s_hat_p`, `F_hat`) | inputs | recorded |

C1 and C3 give r03 the same `cp` as AxisForge, so they judge the kinematics and the balance, not the stiffness; C6
judges the stiffness (review F1.3). N1 and N2 state the verdict of N0 at the same commits of design-studies, AxisForge
and SlipPY (`validated_by`, read from the N0 folder, never run).

### 6.1 Solver tolerance
N1 and N2 solve with `tol = 1e-8` (`FamilyInputs.tol`): with AxisForge's default 1e-6 one N1 run missed C2 by 0.3 %
(R-1021).

### 6.2 Load ratings C and C0 (`evaluation.Ratings`)
Each family declares `C_source` and `C0_source` in {`input`, `axisforge`, `study`} (`FamilyInputs`). The declared
source is the one used; a source that gives no value raises (case id, source); there is no fallback. Both families
declare `study` (the decision note of 2026-11-26 leaves the default open; D-0043). The case records the source by
name and content.
- `input`: `C_N`, `C0_N` of the case dict.
- `axisforge`: C is `Bearing.C` (ISO/TR 1281-1 formulae times `b_m` of the family since AxisForge a04284e, with
  `cos(alpha_0)` of the free contact angle). C0 does not exist in AxisForge (OPEN R5-40): declaring it raises (at construction of the inputs).
- `study`, at the nominal contact angle 0 (ISO 281, ISO 76), so the rating does not change with the clearance.
  C = AxisForge `Cr` with `b_m` passed (one factor, plan refs_p1 D10): `b_m` x `f_c (i cos a)^0.7 Z^(2/3) D_w^1.8` (`3.647 ... D_w^1.4` above 25.4 mm; rollers
  `f_c (i L_we cos a)^(7/9) Z^(3/4) D_we^(29/27)`), `b_m` 1.3 balls, 1.1 rollers (Harris 2007 vol. 1 Eq. 11.172,
  Table 11.11, PDF p. 257). TO CHECK: ISO 281 is not in the vault, so `f_c` is AxisForge's formula, not the ISO 281
  table. C0 balls: Harris Eq. 9.5 `0.2 i Z Q_lim cos a`, `Q_lim` the ball load that gives 4200 MPa (Table 9.1) at the
  governing (inner) contact, Hertz with AxisForge's curvature sums and ellipse ratio of the actual geometry (Eqs
  9.6-9.7, PDF p. 194) and the **rating steel** `RATING_STEEL` (207 GPa, 0.3); the study steel (210 GPa) would lower C0
  by `(207/210)^2` (review F2.1). C0 rollers: Eq. 9.9 `44 (1 - gamma) i L_we Z D_we cos a` (4000 MPa).

Every case records `C_N, C_source, C0_N, C0_source`, as a cross-check the other sources that give a value and their
ratio to the declared one, and for the rules `C_iso281_N` and `Q_lim_N`. AxisForge's `cos(alpha_0)` of the free
contact angle grows with the clearance: flagged AxisForge discrepancy, review F1.4.

### 6.3 Application limits of the ratings and the load-zone indicators (`evaluation.Rules`)
Separate from the criteria: a criterion asks whether AxisForge reproduces Harris; a rule asks whether the case lies
where an approximation built on Eq. 7.22 is meant to be used. Eq. 7.22 with the discrete sum holds at any `eps`; each
rule names the equation it limits. A rule fires (a finding) when its condition is true. Each case records
`rules_failed` (all fired rules, e.g. `A1;A2`), `St_over_5` and its band.

| id | finding when | limits | source | recommended analysis |
|---|---|---|---|---|
| A1 | `St = Z Q_max / F_r > 5` (balls, continuous curve: `s_hat > 1.32`, `phi_zone < 0.3994`); `St / 5` in bands <= 1, 1-1.1, 1.1-1.25, > 1.25 | Eq. 7.24 and the ratings on it | Harris Eqs 7.24, 9.5; rating condition 4 "only a nominal internal clearance" (PDF p. 259) | `Q_max` of the discrete solver, not `5 F_r / Z` |
| A2 | `F_r < 0.01 C` (balls), `0.02 C` (rollers), always the ISO 281 C | the static model | SKF PUB BU/P1 10000/2 (2015) p. 86 (roller value to confirm) | skidding check, minimum load |
| A4 | `Q_max > Q_lim` (balls 4200 MPa; rollers `C0 / (0.2 Z)` of Eq. 9.9) | the static rating and the elastic law | Harris Eqs 9.5-9.9, Table 9.1 | static safety `s0 = C0 / P0` (ISO 76) |

A1: `St = 5` is `eps` = 0.345, a load zone of about 144 deg (zero clearance: 4.37, 180 deg); above it the most loaded
element carries `St / 5` times what Eq. 7.24 and the ratings assume. The clearances are unmounted (ISO 5753-1): fits
and temperature reduce them in service. A2: the SKF general rule; the speed- and viscosity-dependent minimum load of
deep groove bearings is not evaluated by a static study. A4 for rollers is the rating's condition on the total roller
load, not a computed contact stress (the ISO profile); in the groups of D5 it is `Phi(u_max) = 5 F_hat(k = 1)`. For
rollers A1 is a line in `(s_hat_p, F_hat)` (F14, R12). The counts of fired rules follow from the chosen domain (load
classes, clearances), not from the family (review F3.1); the content is the boundaries in the plane `(s_hat, k)`
(figure F4b). A5 (regime of the most loaded roller, proposed in D5) is not a rule: `u_max`, `lambda_c` and `n_eff` are
recorded instead.

**The former rule A3** (few elements in the load zone, `N_zone` below the N2b limit) left the rules on 2026-11-27
(José's decision 7, D-0043). On the continuous ball curve `St > 5` (A1) is `phi_zone < 0.3994` (r03: `eps = 0.34459`,
`psi_l = 71.89` deg), so a one-sided limit on `N_zone = Z phi_zone` adds no case to A1 for `Z >= 7`; the two-sided limit
fired on every ball case (`N_zone <= Z/2`). `N_zone` and its neighbours are **indicators**, recorded per case and in the
report, never a finding:

| indicator | definition |
|---|---|
| `phi_zone` | `psi_l / pi`, the fraction of the ring in the load zone (a function of `eps` only) |
| `N_zone` | `Z phi_zone`, the phase-average number of elements in the zone |
| `N_zone_lo`, `N_zone_hi` | `ceil(N_zone) - 1`, `ceil(N_zone)`: the integers the number of loaded elements lies between at any phase (floor / ceil only for a non-integer `N_zone`: an element on the zone edge carries `Q = 0`) |
| `n_load` | elements with `Q > 0` at the case's phase (phase 0 in AxisForge) |
| `Q1_over_Qmax`, `Q2_over_Qmax` | solver load of the elements `j = 1, 2` from the load line (by azimuth `2 pi j / Z`; `j`, `-j` equal) over `Q_max` |
| `Q1_over_Qmax_cf`, `Q2_over_Qmax_cf` (balls) | `[1 - sin^2(pi j / Z) / sin^2(pi N_zone / (2 Z))]^n`, bracket clamped at 0: Harris Eq. 7.15, `Q(psi) = Q_max [1 - (1 - cos psi) / (2 eps)]^n`, with `2 eps = 1 - cos psi_l = 2 sin^2(psi_l / 2)` and `psi_l / 2 = pi N_zone / (2 Z)`; for small angles `[1 - (2 j / N_zone)^2]^n`. Rollers have no power law (D5): no closed form |
| `band_half_width` | half-width over the phase of the N2b band at the case (balls: `Z`, `eps`, every level; rollers: `Z`, `s_hat_p`, `F_hat`, N2 only, José's decision 6) |

On discrete cases (phase 0, finite `Z`) the equivalence `St > 5` iff `phi_zone < 0.3994` holds on the continuous curve
only; the report counts the cases on the other side instead of asserting it. `s001_report.txt` gives, per bearing with
findings, the data, the ratings with their source and each finding (value vs limit, the load cases affected, why,
recommended analysis), and the indicator ranges; `s001_findings.csv` has one row per case and fired rule.

### 6.4 N2: the phase of the ball set, the limit of the continuous integral, the rating approximation
- N2a: `psi_0` in `[0, pi/Z]`; `St = Z Q_max / F_r` with the largest actual ball load and Harris's `Q_line`; r03's
  1-DOF ring (displacement along the load line, H6 of D1) and a 2-DOF ring (`N2.solve_2dof`: the displacement vector
  that balances `F_r` with zero transverse force; potential minimised with BFGS, polished with `root`).
- N2b: at fixed `eps` the band of `J_r,disc / J_r,cont - 1` over the phase against `N_zone`; R5 the `N_zone` above
  which every phase and `Z` stays within 2, 5, 10 % (`N2.n_zone_limits`; the unsafe side recorded apart).
- B1: every AxisForge N1 point (phase 0) inside the band at its `Z`, `eps` and equal to its phase-0 member; R14 the
  range of those points against the N2 grids (the grids are inputs chosen to cover N1, not derived from it).
- N2c: where `St <= 5` holds (Eq. 7.24 conservative), AxisForge at phase 0, `St / 5` from the group's lower to upper
  clearance limit (`s001_N2c_St5_table.csv`, R6).

### 6.5 N3: groove conformity, analytical (closed: by derivation D2, not run)
The AxisForge deep groove family fixes `r_i = r_e = 0.52 D_w` (`DeepGrooveBallFamily.RI_OVER_DW`, `RE_OVER_DW`, class
constants, no argument), so no AxisForge run at another `f` is possible without changing AxisForge. With `F_a = 0`,
`f` enters Eq. 7.22 only through `cp` (D2): it moves a case along the master curve `eps(s_hat)` through
`delta* = (F_r / (Z cp))^(1/n)`, it does not change the curve. N3 records `cp_tilde(f_i, f_e)` for `f` = 0.51-0.54 at
three `gamma` (r02 and AxisForge `PointContactStiffness`, which takes any groove radii): C6f, R9. N3 has no AxisForge
case (`ConformityN3.AXISFORGE_CASES = False`): no case CSV, no S0. The conformity moves to s002, where the contact
angle and the groove-centre distance `A = (f_i + f_e - 1) D_w` matter.

### 6.6 Rollers, N1: the family on the master surface
C7a, C7, C8, C10 judge the roller law and the similarity of D5; the surface (F13) compares every case with the
continuous surface `E(s_hat_p; F_hat)` of D5 and its two limit curves (`n = 29/18` lightest class, `n = 10/9`
heaviest); C9 compares `St` with the continuous ring; F15 `F_hat(k)` and `St(s = 0)`.

### 6.7 Rollers, N2: the phase of the roller set, the limit of the continuous ring, Eq. 7.24
As the deep groove N2 (6.4), with the roller law: r03 in the units of D5, law `phi_fast` (r03 `phi_roller` through a
monotone cubic, within 1e-7, tested), the 2-DOF ring with the roller's elastic energy `Psi = int Phi`
(`energy_fast`). N2b per `(Z, F_hat, s_hat_p)`, beside the balls through the same procedure (`ball_band`: law
`u^1.5`; the deep groove N2b band at fixed `eps` is not the same quantity below `N_zone` 4, close review I-1), R13.
B1 with the 40-lamina law (`lamina_phi`, = AxisForge's law by C7a), the `s = 0` points skipped (N0's F12).

## 7. Figures (drawn by `studies/outputs/l000_axisforge/plots/bearing_loads.py`, in `results/<family>/<level>/figures/`)
Each file is `<id>_s001_<dg|cr>_<level>_<what>.png`; `figures.csv` of the level lists id, file, plot model, variant and
caption. The ids are declared by the family studies (`FIGURES`); the test checks this list against them. Values in
captions come from the records; every AxisForge point is at phase 0.

N0:
- F0 `ring_displacement` (deep groove): before / after `delta_r` (Harris Fig. 7.1 type), overlap = ball compression
  (Eq. 7.10).
- F1 `load_field` (deep groove): zero clearance and clearance, same force scale (Harris Fig. 7.3 type); balls
  AxisForge, field Eq. 7.15.
- F2 `element_loads` (deep groove, polar): `Q_j(phi_j)` for three clearances, one marker per ball, load line down as
  in F1, `F_r` dash-dotted.
- F3 `jr_curve`, one per family (shared builder `outputs.jr_curve`): AxisForge points by `F_r` on Eq. 7.20 (rollers:
  the two limit curves of D5, `n` = 29/18 and 10/9).
- F11 `n_eff` (rollers): `n_eff(u)` of one roller, line the continuous law (r03 `n_eff_roller`), markers the AxisForge
  40-lamina law by finite difference and the most loaded roller at `s = 0` (three loads); lines 29/18, 1.5, 10/9.
- F12 `St_zero_k` (rollers): `St(s = 0)` against `k = F_r / C0`: AxisForge (phase 0), r03 with the AxisForge law at
  phase `pi/Z`, line the continuous ring of D5; marks Harris's design loads 0.25 C, 0.5 C (PDF p. 254) and A4.

Style of F0, F1: the grey style of the 2026-11-25 drafts (`thesis_gray.mplstyle`), indicative.

N1, deep groove:
- F4a `master`: `eps` against `s_hat` (log axis; the `s = 0` runs are not shown), every case, colour by `Z`; line the
  master curve of D2; lower panel the residual `eps - eps_cont(s_hat)` by `Z`.
- F4b `limits`: upper panel `St / 5` against `s_hat` with the line at 1 and the bands shaded; lower panel the plane
  `(s_hat, k)` with the boundaries A1, A2 (band over the `C / C0` of the family), A4; cases marked by all fired rules.
- F5 `jr_curve`: `J_r` against `eps`, sequential colour by `Z`; line Eq. 7.20 (r03).
- F6 `cp_gamma`: `cp_tilde / mean - 1` [%] against AxisForge's `gamma = D_w cos(alpha_0) / D_pw`, one point per
  geometry and clearance, series by envelope; lines AxisForge `cp` (Eq. (11)) on a fine `gamma` grid and exact Hertz
  (r02).

N2, deep groove:
- F7 `phase`: upper `St` against `s_hat` by `Z` (2-DOF ring), dashed the max over the phase (phase 0), dotted the
  min, line the continuous `1 / J_r`; lower the error of the 1-DOF ring, `max |St_1DOF / St_2DOF - 1|` over the phase.
- F8 `band`: `J_r,disc / J_r,cont - 1` [%] against `N_zone`, band over the phase for `Z` 6, 9, 12, 20, 30 (the limits
  use all `Z`), the AxisForge N1 points (phase 0) in grey, vertical lines at the 10 %, 5 %, 2 % limits.
- F9 `st5`: `St / 5` against `s_hat`, the N2c AxisForge cases by envelope, the continuous line, the r03 range over
  phase and `Z` 6-12, the line at 1 and the bands of A1.

N1, rollers:
- F13 `surface`: `eps` against `s_hat_p` (log), every case with `s > 0` coloured by load class `k`; lines the
  continuous surface of D5 at the median `F_hat` of each class; grey the limit curves `n = 29/18` (lightest class)
  and `n = 10/9` (heaviest); lower panel `eps - E(s_hat_p; F_hat)`.
- F14 `limits`: `St / 5` against `s_hat_p` with the A1 bands; lower panel the plane `(s_hat_p, k)` with the A1 and A4
  boundaries on the continuous surface (median geometry factor) and the A2 band; cases by all fired rules.
- F15 `F_hat_k`: `F_hat` against `k` (`s = 0` cases by envelope, D5 Eq. `F_hat(k)` at the extreme geometry factors)
  and `St(s = 0)` against `k` with the continuous ring and the limits 4.448, 4.085.

N2, rollers:
- F16 `phase`: one panel per `F_hat`, `St` against `s_hat_p` (2-DOF ring, law `Phi`), max (dashed) and min (dotted)
  over the phase for `Z` 9, 12, 15, 19; line the continuous ring.
- F17 `band`: `J_r,disc / J_r,cont - 1` [%] against `N_zone`, max and min over the phase per `(Z, s_hat_p)` coloured by
  `F_hat`, the same for balls (law `u^1.5`, same procedure) in black, the AxisForge N1 points (phase 0) in grey,
  vertical lines at the 10, 5, 2 % limits.
- F18 `st5`: `St / 5` against `s_hat_p`, the N2c AxisForge cases by envelope, the continuous ring at the lightest and
  heaviest `P/C`, the line at 1 and the bands of A1.

N3, deep groove:
- F10 `conformity`: `cp_tilde / cp_tilde(0.52, 0.52) - 1` [%] against `f` at the `gamma` of the 6210-like, for
  `f_i = f_e = f` and one side at 0.52; lines exact Hertz (r02), markers AxisForge Eq. (11).

## 8. Depends on
AxisForge (ISO/TS 16281 ball and roller solvers, `solve_contact`); SlipPY through r02 (`hertz_full`: C6, F6, N3; its
commit is in the provenance); v003 (families validated); r03 `load_zone`; r02 `hertz`; derivations D1, D2, D4, D5;
`studies/outputs` (plot and report models).

**Exception to the layer law (D-0036 item 4, amendment item 6), José's ruling of 2026-11-27 (layer_law.md option C):**
s001 imports r03 and r02 directly, as **the model the study is about**, not as the judge of a library. N1 asks whether
AxisForge collapses on r03's master curve; N2 asks where r03's continuous integral stops holding; the roller law of
D5 (r03) is the object of N0 and N1. The judge of AxisForge (C1, C3, C6, C7) still uses r03 / r02 directly until v003
is extended for rollers and the judge goes through v003 (option B, a later phase that moves C1 / C6 at round-off).
`tests/test_imports.py` checks this with an allow-list (s001 -> r02, r03, with the reason and the date); every other
s case importing r00 fails.

## 9. How to run, results
### 9.1 How to run
`python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--levels N1 N2] [--results DIR]
[--export] [--readme]` (all families and levels by default; one family alone:
`python -m studies.s000_axisforge.s001_radial_load_distribution.deep_groove.study [--levels ...]`, the same for
`cylindrical_roller`). N2 needs N1: asked alone, N2 runs N1 in memory first and does not write the N1 folder. About
7-9 min in all (rollers N1 and N2 the longest; the run times are in each provenance file and `results/_summary.md`).
Tests: `pytest studies/s000_axisforge/s001_radial_load_distribution/tests`.

`results/<family>/<level>/` is cleared and rewritten at each run: `s001_provenance.json` (provenance only: commits and
dirty flags of design-studies, AxisForge, SlipPY; Python, NumPy, SciPy, Matplotlib versions; date with time zone; run
time; solver and criteria tolerances; the inputs object, rebuilt by `<Family>Inputs.from_json`; its hash; the named
constants of `evaluation.py`; the dependencies; `validated_by`; the figures), `s001_cases.csv`, `s001_elements.csv`,
`s001_judge.csv`, `s001_findings.csv` (levels with AxisForge cases), `s001_criteria.csv`, the level's tables,
`s001_report.txt`, `figures.csv`, `figures/`. `results/_summary.md` (per level: cases, solved, no rule, per rule,
sources, tol, run time, commit; then the indicator ranges) and `results/_criteria_all.csv` are rebuilt from the level
folders whose run finished. `--export` copies the level folders run to
`<TESE_VAULT>/07_Data/studies/s001/<family>/<level>/<commit>/` (environment variable `TESE_VAULT`, the vault root); it
refuses a run made from a dirty or unidentified tree of this repository, AxisForge or SlipPY and a non-empty target.
Manual only. `--readme` regenerates section 9.2 from `results/` (refused unless every level comes from one clean
commit); the README change is committed alone, after the code.

### 9.2 Results
<!-- results:start (generated by outputs.write_readme_results; do not edit) -->
Run at design-studies `2977132`, AxisForge `ce2cb91`, SlipPY `df5916c` (all clean), 2026-11-27; Python 3.12.13. Generated from `results/` by `--readme`.

**cylindrical_roller N0**: 39 cases, 39 solved, 13 with no rule (A1 26, A2 0, A4 0); run 5 s. Indicators: phi_zone 0.1805-0.5000, N_zone 2.528-7.000, n_load 3-7, Q1/Q_max 0.2237-0.8810, band half-width -.

| id | verdict | detail |
|---|---|---|
| S0 | PASS | 39/39 |
| C0 | PASS | max 8.88e-16 rad |
| C1 | PASS | max \|dQ\|/Q_max = 9.64e-11 |
| C2 | PASS | 39/39; AxisForge ok flag 39/39 |
| C3 | PASS | max \|J_r/J_r,r03 - 1\| = 9.64e-11 (power law 10/9 instead: 1.19e-01, recorded) |
| C4 | PASS | max \|eps - 0.5\| = 0.0e+00; Z Q_max/F_r = [4.1874, 4.3007, 4.3942] vs 4.0850 (continuous; the difference is the ISO profile and the finite Z at phase 0, README sec. 6) |
| C7a | PASS | max \|Q/Q_sum - 1\| = 8.9e-16 over 1 roller laws (D_we, L_we, n_s), u 0.3-20 |
| C7 | PASS | max \|e\|/bound = 0.97 at u = 16.15 (\|e\| 1.20e-03); largest \|e\| 2.95e-03 at u = 5.55 |
| C9 | RECORD | from -2.15% to +2.37% (finite Z and n_s; judged in N2) |
| C10 | PASS | max \|ratio - 1.1\| = 0.0e+00 |
| R1 | RECORD | J_r/J_r,cont - 1 from -10.98% to -2.08% |
| R7 | RECORD | F_r 2 kN: u 0.8291, 1.506 [1.506]; F_r 10 kN: u 2.4964, 1.363 [1.355]; F_r 40 kN: u 7.2003, 1.211 [1.209] |
| R8 | RECORD | F_r 2 kN: 4.3942 (continuous 4.3871); F_r 10 kN: 4.3007 (continuous 4.2975); F_r 40 kN: 4.1874 (continuous 4.1841) vs 4.0766 (n = 1.1), 4.0850 (10/9) |
| R10 | RECORD | k 0.01-3: continuous 4.416-4.110; phase 0 4.417-4.111; phase pi/Z 4.241-3.990; max phase spread 4.19% |

Figures: `F3_s001_cr_N0_jr_curve.png`, `F11_s001_cr_N0_n_eff.png`, `F12_s001_cr_N0_St_zero_k.png`

**cylindrical_roller N1**: 3024 cases, 3024 solved, 528 with no rule (A1 2022, A2 432, A4 432); run 209 s. Indicators: phi_zone 0.0975-0.5000, N_zone 0.880-9.500, n_load 1-9, Q1/Q_max 0.0000-0.9377, band half-width -.

| id | verdict | detail |
|---|---|---|
| S0 | PASS | 3024/3024 |
| C0 | PASS | max 1.05e-15 rad |
| C1 | PASS | max \|dQ\|/Q_max = 7.88e-12 |
| C2 | PASS | 3024/3024; AxisForge ok flag 3024/3024 |
| C3 | PASS | max \|J_r/J_r,r03 - 1\| = 7.88e-12 (power law 10/9 instead: 1.41e-01, recorded) |
| C4 | PASS | max \|eps - 0.5\| = 0.0e+00; Z Q_max/F_r = 4.1194-4.4394 (254 values) vs 4.0850 (continuous; the difference is the ISO profile and the finite Z at phase 0, README sec. 6) |
| C7a | PASS | max \|Q/Q_sum - 1\| = 8.9e-16 over 21 roller laws (D_we, L_we, n_s), u 0.3-20 |
| C7 | PASS | max \|e\|/bound = 0.97 at u = 16.15 (\|e\| 1.20e-03); largest \|e\| 2.95e-03 at u = 5.55 |
| C9 | RECORD | from -40.65% to +12.03% (finite Z and n_s; judged in N2) |
| C10 | PASS | max \|ratio - 1.1\| = 0.0e+00 |
| R1 | RECORD | J_r/J_r,cont - 1 from -22.19% to +77.54% |
| C8 | PASS | max relative spread 5.4e-16 over 7 envelopes x 3 states |
| R11 | RECORD | C/C_cat 0.71-1.14; C0/C0_cat 0.76-1.24 over 42 geometries |
| R12 | RECORD | F_hat 0.01: 0.08; F_hat 0.0398: 0.21; F_hat 0.158: 0.58; F_hat 0.631: 1.88; F_hat 2.51: 7.01; F_hat 10: 25.54; A4 at u_max 12.0-13.5 (Phi(u) = 5 F_hat(k = 1)) |

Figures: `F13_s001_cr_N1_surface.png`, `F14_s001_cr_N1_limits.png`, `F15_s001_cr_N1_F_hat_k.png`

**cylindrical_roller N2**: 280 cases, 280 solved, 28 with no rule (A1 252, A2 0, A4 0); run 189 s. Indicators: phi_zone 0.1568-0.5000, N_zone 1.568-7.339, n_load 1-7, Q1/Q_max 0.0000-0.8856, band half-width 1.43%-49.19%.

| id | verdict | detail |
|---|---|---|
| S0 | PASS | 280/280 |
| C0 | PASS | max 8.88e-16 rad |
| C1 | PASS | max \|dQ\|/Q_max = 1.62e-12 |
| C2 | PASS | 280/280; AxisForge ok flag 280/280 |
| C3 | PASS | max \|J_r/J_r,r03 - 1\| = 1.62e-12 (power law 10/9 instead: 1.27e-01, recorded) |
| C4 | PASS | max \|eps - 0.5\| = 0.0e+00; Z Q_max/F_r = 4.2618-4.4076 (8 values) vs 4.0850 (continuous; the difference is the ISO profile and the finite Z at phase 0, README sec. 6) |
| C7a | PASS | max \|Q/Q_sum - 1\| = 8.9e-16 over 7 roller laws (D_we, L_we, n_s), u 0.3-20 |
| C7 | PASS | max \|e\|/bound = 0.97 at u = 16.15 (\|e\| 1.20e-03); largest \|e\| 2.95e-03 at u = 5.55 |
| C9 | RECORD | from -7.72% to +11.97% (finite Z and n_s; judged in N2) |
| C10 | PASS | max \|ratio - 1.1\| = 0.0e+00 |
| R1 | RECORD | J_r/J_r,cont - 1 from -20.93% to +1.35% |
| B1 | PASS | 2730 points; max outside 7.9e-12, max phase-0 error 7.9e-12 |
| R14 | RECORD | 2730 points; Z 9-19 in n2_Z_band 9-30: inside; s_hat_p 0.298-9.52 in n2_s_hat_p 0-50: inside; F_hat 0.0149-5.14 in n2_F_hat 0.1-2: NOT inside |
| R3 | RECORD | phase 0 on 1209/1209 (Z, F_hat, s_hat_p); otherwise at psi_0/(pi/Z) = [] |
| R4 | RECORD | max \|transverse\| 0.311 F_r; \|St_1DOF/St_2DOF - 1\| max 77.00%; 2-DOF converged 13299/13299 |
| R5 | RECORD | F_hat 0.1: 2% 9.69, 5% 6.09, 10% 4.51; F_hat 0.5: 2% 9.14, 5% 5.76, 10% 4.22; F_hat 2.0: 2% 8.83, 5% 5.40, 10% 3.95; F_hat all: 2% 9.69, 5% 6.09, 10% 4.51 |
| R13 | RECORD | N_zone 1-2: balls 61.6%, rollers 77.4%/58.1%/39.2%; N_zone 2-3: balls 39.1%, rollers 39.4%/36.5%/33.4%; N_zone 3-4: balls 7.7%, rollers 8.4%/6.3%/6.1%; N_zone 4-5: balls 6.5%, rollers 6.3%/6.0%/6.1%; N_zone 5-6: balls 4.1%, rollers 4.2%/3.8%/3.4%; N_zone 6-7: balls 2.6%, rollers 2.5%/2.4%/2.4%; N_zone 7-8: balls 2.0%, rollers 2.0%/1.8%/1.7%; N_zone 8-9: balls 1.4%, rollers 1.4%/1.3%/1.2% |
| R6 | RECORD | 1/140 cells (envelope x group x P/C) |

Figures: `F16_s001_cr_N2_phase.png`, `F17_s001_cr_N2_band.png`, `F18_s001_cr_N2_st5.png`

**deep_groove N0**: 39 cases, 39 solved, 16 with no rule (A1 23, A2 0, A4 0); run 2 s. Indicators: phi_zone 0.2259-0.5000, N_zone 2.033-4.500, n_load 3-5, Q1/Q_max 0.0054-0.6705, band half-width 5.22%-38.32%.

| id | verdict | detail |
|---|---|---|
| S0 | PASS | 39/39 |
| C0 | PASS | max 3.33e-16 rad |
| C1 | PASS | max \|dQ\|/Q_max = 2.85e-08 |
| C2 | PASS | 39/39; AxisForge ok flag 39/39 |
| C3 | PASS | max \|J_r/J_r,disc - 1\| = 2.97e-08 |
| C4 | PASS | max \|eps - 0.5\| = 0.0e+00; Z Q_max/F_r = [4.3852] vs 4.3701 (continuous; the difference is the finite-Z effect A1 of derivation D1, at phase 0) |
| C5 | PASS | max \|delta_a + A sin(alpha_0)\| = 6.8e-09 mm |
| C6 | PASS | max \|cp/cp_r02 - 1\| = 6.49e-04 over 13 geometries |
| R1 | RECORD | J_r/J_r,cont - 1 from -11.28% to +1.60% |
| R2 | RECORD | eps - eps_cont(s_hat) from -0.0012 to +0.0060 |

Figures: `F0_s001_dg_N0_ring_displacement.png`, `F1_s001_dg_N0_load_field.png`, `F2_s001_dg_N0_element_loads.png`, `F3_s001_dg_N0_jr_curve.png`

**deep_groove N1**: 3402 cases, 3402 solved, 1084 with no rule (A1 1782, A2 486, A4 486); run 23 s. Indicators: phi_zone 0.1238-0.5000, N_zone 0.743-5.988, n_load 1-5, Q1/Q_max 0.0000-0.8053, band half-width 2.55%-76.22%.

| id | verdict | detail |
|---|---|---|
| S0 | PASS | 3402/3402 |
| C0 | PASS | max 8.88e-16 rad |
| C1 | PASS | max \|dQ\|/Q_max = 8.34e-10 |
| C2 | PASS | 3402/3402; AxisForge ok flag 3402/3402 |
| C3 | PASS | max \|J_r/J_r,disc - 1\| = 9.27e-10 |
| C4 | PASS | max \|eps - 0.5\| = 0.0e+00; Z Q_max/F_r = [4.3373, 4.3457, 4.4328] vs 4.3701 (continuous; the difference is the finite-Z effect A1 of derivation D1, at phase 0) |
| C5 | PASS | max \|delta_a + A sin(alpha_0)\| = 7.7e-10 mm |
| C6 | PASS | max \|cp/cp_r02 - 1\| = 6.49e-04 over 204 geometries |
| R1 | RECORD | J_r/J_r,cont - 1 from -12.72% to +132.26% |
| R2 | RECORD | eps - eps_cont(s_hat) from -0.0190 to +0.0063 |

Figures: `F4a_s001_dg_N1_master.png`, `F4b_s001_dg_N1_limits.png`, `F5_s001_dg_N1_jr_curve.png`, `F6_s001_dg_N1_cp_gamma.png`

**deep_groove N2**: 280 cases, 280 solved, 121 with no rule (A1 159, A2 0, A4 0); run 31 s. Indicators: phi_zone 0.2328-0.5000, N_zone 1.662-4.978, n_load 1-5, Q1/Q_max 0.0000-0.7258, band half-width 4.19%-43.89%.

| id | verdict | detail |
|---|---|---|
| S0 | PASS | 280/280 |
| C0 | PASS | max 8.88e-16 rad |
| C1 | PASS | max \|dQ\|/Q_max = 4.22e-10 |
| C2 | PASS | 280/280; AxisForge ok flag 280/280 |
| C3 | PASS | max \|J_r/J_r,disc - 1\| = 4.69e-10 |
| C4 | PASS | max \|eps - 0.5\| = 0.0e+00; Z Q_max/F_r = [4.3373] vs 4.3701 (continuous; the difference is the finite-Z effect A1 of derivation D1, at phase 0) |
| C5 | PASS | max \|delta_a + A sin(alpha_0)\| = 3.2e-10 mm |
| C6 | PASS | max \|cp/cp_r02 - 1\| = 6.49e-04 over 68 geometries |
| R1 | RECORD | J_r/J_r,cont - 1 from -10.67% to +8.23% |
| R2 | RECORD | eps - eps_cont(s_hat) from -0.0042 to +0.0061 |
| B1 | PASS | 3353 points; max outside 9.4e-10, max \|R1 - dev(0)\| 9.4e-10 |
| R14 | RECORD | 3353 points; Z 6-12 in n2_Z_band 6-30: inside; s_hat 0.00556-43.6 in n2_s_hat 0.005-50: inside |
| R3 | RECORD | phase 0 on 245/287 (Z, s_hat); otherwise at psi_0/(pi/Z) = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] |
| R3 | RECORD | phase 0 on 287/287 (Z, s_hat); otherwise at psi_0/(pi/Z) = [] |
| R4 | RECORD | max \|transverse\| 0.475 F_r; \|St_1DOF/St_2DOF - 1\| max 73.22%; 2-DOF converged 3157/3157, max residual 6.2e-15 |
| R5 | RECORD | 2%: 9.50 (1-DOF band 9.50, 2-DOF Z 6-12 inf; unsafe side only 4.17); 5%: 6.04 (1-DOF band 6.04, 2-DOF Z 6-12 inf; unsafe side only 2.42); 10%: 4.50 (1-DOF band 4.50, 2-DOF Z 6-12 4.49; unsafe side only 2.23) |
| R6 | RECORD | 40/140 cells (envelope x group x P/C) |

Figures: `F7_s001_dg_N2_phase.png`, `F8_s001_dg_N2_band.png`, `F9_s001_dg_N2_st5.png`

**deep_groove N3**: 0 cases, 0 solved, 0 with no rule (A1 0, A2 0, A4 0); run 4 s. Indicators: phi_zone -, N_zone -, n_load -, Q1/Q_max -, band half-width -.

| id | verdict | detail |
|---|---|---|
| C6f | PASS | max \|cp/cp_r02 - 1\| = 6.49e-04 over 147 (gamma, f_i, f_e) |
| R9 | RECORD | from -20.6% to +28.0%; master curve unchanged (D2), N3 not run (the AxisForge family fixes f = 0.52) |

Figures: `F10_s001_dg_N3_conformity.png`
<!-- results:end -->
