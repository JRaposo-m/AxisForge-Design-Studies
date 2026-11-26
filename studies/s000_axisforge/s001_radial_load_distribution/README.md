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
  rollers: `80_Inbox/2026-11-26/code_s001_roller/_review_concepts.md` (review of D5 before the code: rows, N-1 to N-5).

## 3. Scope
- One bearing alone per run, rigid rings, load at the ring centre, no shaft and no FEM node: AxisForge's
  `solve_contact` on the assembled bearing. Hypotheses H1-H6 of D1 hold by construction.
- The cases are organised by **family** and **level** (`study.FAMILIES`): a family fixes the AxisForge solver
  (`kind`) and Harris's exponent `n`; a level fixes what is varied and the question.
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
  N2 varies the phase with r03 (any azimuths) and confirms phase 0 as the phase of the largest `Q_max` (6.4).
- Rollers: the family always applies the ISO reference profile (Eq. (42), R5-BE3), so the roller law is not a pure
  `delta^(10/9)`; roller runs are judged against r03 given the roller's own law (`master.roller_law`: AxisForge's
  lamina model of one roller, ISO Eqs (36), (38)-(44), passed to r03 as a callable). The law itself is judged against
  the continuous law of derivation D5 (r03 `phi_roller`): `Q = c_L delta_p^(10/9) Phi(u)`, `u = delta / delta_p`,
  `delta_p = 0.0007 D_we`; it tends to `u^(29/18)` at light load and to `(u - 0.614)^(10/9)` at heavy load, so the
  roller ring needs two groups, `s_hat_p = s / (2 delta_p)` and `F_hat = F_r / (Z c_L delta_p^(10/9))`. Only
  `L_we <= 2.5 D_we` (ISO Eq. (42)); long rollers are out of scope (r03 `phi_roller_long` only).

Physics expected (D1, D2, D4): every ball run satisfies Eq. 7.17 exactly; `J_r` depends on `eps` only (every `F_r` on
one curve); at phase 0 the points leave the continuous curve Eq. 7.20 only through the finite `Z` (A1), and at small
`eps` the discrete value tends to `1/Z` (one element loaded). Across geometries (N1), Eq. 7.22 divided by
`Z cp delta_star^n = F_r` leaves one relation between `eps` and `s_hat = (s/2) / delta_star` (D2),
`s_hat^-n = (2 eps / (1 - 2 eps))^n J_r(eps)`, the same for every envelope, ball size, ball count and load.

Two `Q_max` (review F1.2): `Q_max_N` is the largest actual element load; `Q_line_N = cp (delta_r - s/2)^n` is
Harris's `Q_max` of Eqs 7.15-7.22, the load of a (possibly virtual) element on the load line. Both are recorded; they
coincide at phase 0.

## 4. Files and public API
Package `study/` (run: section 9), one sub-package per family:
- `_base.py` `Family(name, kind, n, levels)` and `Level(name, question, cases, C_source, C0_source, tol)`;
  `cases(level)` returns `[{"bearing", "Fr_N", "tags"}]` (bearings unsolved; tags = the domain of the case).
- `common.py` study steel, Johnson's `E_STAR`, the N0 clearance grid.
- `<family>/inputs.py` the data and the bearing builder (`deep_groove`: `ENVELOPES`, `CLEARANCE`, N0 geometry and
  loads, N1 ranges, `K_CLASSES`, `bearing`, `conrad_Z`, `clearance_groups`; `cylindrical_roller`: `NU210`, N0 loads, `ENVELOPES` (NU2xx), `CLEARANCE` (roller groups), N1 ranges,
  `roller_Z`, `bearing`); `cylindrical_roller/n2.py` the r03 analyses of the roller N2 (6.7): `phi_fast`,
  `energy_fast`, `lamina_phi`, `phase_sweep`, `band`, `limits`, `compare_ball_band`, `axisforge_in_band`, `analyses`;
  `<family>/levels.py` the levels, their cases and declared rating sources; `<family>/figures.py` the figures
  (`FIGURES`, section 7); `<family>/__init__.py` `FAMILY`. `deep_groove/n2.py` the r03 analyses of N2 (a different
  tool from the AxisForge cases, hence its own module): `phase_sweep`, `solve_2dof`, `band`, `n_zone_limits`,
  `axisforge_in_band`, `st5_table`, `analyses` (the level's `Level.extra`, run by `run_level` after the cases).
- `master.py` Harris's side, shared by the families: `j_r_discrete` (r03 Eq. 7.17 at a given `eps`), `s_hat_master` /
  `eps_master` (the master curve of D2 and its inverse), `cp_hertz` (exact Hertz `cp`, r02), `roller_law` and
  `n_eff` (the law of one AxisForge roller and its local exponent, finite difference, recorded only),
  `roller_lamina_sum` (the law written from ISO alone, C7a), `roller_groups` (`delta_p`, `s_hat_p`, `F_hat`),
  `law_check` (C7a, C7 of one roller geometry), `judge` (r03 at the
  same azimuths, `K_n`, `s`, `F_r`; r02 for C6), `criteria` (section 6), `jr_line`.
- `ratings.py` C and C0 by the declared source (section 6.2); `application.py` rules A1-A4 (section 6.3);
  `report.py` the application report; `results.py` `solve_bearing`, `records`, `run_level`, `write_summary`,
  `export` (section 9); `__main__.py` the entry.
- No `construction.py` (no system is built) and no `model.py` (the model is one AxisForge call).

## 5. Data
Study steel for every family (`study/common.py`): `E` 210 GPa, `nu` 0.3; Johnson's contact modulus
`E* = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2)` = 115 385 MPa (`E_STAR`; Hamrock's `E' = 2 E*` is used only inside
`ratings.q_limit_ball`). The ratings use the rating steel (207 GPa, section 6.2).

**Deep groove, N0** (39 runs): the 6210-like of v003, `D_w` 12.7, `D_pw` 70 mm, `Z` 9; `s` = 0-120 um (10 um) at
`F_r` = 1, 5, 20 kN; at 1 kN, 120 um gives `eps` about 0.11.

**Deep groove, N1** (3402 distinct cases on 50 bearing geometries: 7 envelopes x 3 `D_w` x 3 `phi_max` x 5 clearance
groups x 2 limits x 7 load classes, kept once per physical key `(envelope, D_w, Z, s, k)`; the origins are joined in
the tags `phi_max_deg` and `clearance`, review F4.1). Solver `tol = 1e-8` (6.1).
Dimensionless groups of the domain (tags and records of each case): `gamma = D_w / D_pw` (pitch-circle
conformity), `k = F_r / C0` (load class; C0 of the level's declared source, computed once per geometry and used for
the load and the record), `Lambda = F_r / (Z E* D_w^2)` (the exact collapse group, recorded), `s / D_w` (clearance),
`cp_tilde = cp / (E* D_w^0.5)` (stiffness, an output of AxisForge).

| | what | value | source (written in `study/deep_groove/inputs.py`) |
|---|---|---|---|
| fixed | groove radii `r_i = r_e = f D_w` (AxisForge family) | `f` = 0.52 | range: Harris 2007 vol. 1 Sec. 1.2.1.1 (PDF p. 29), 51.5-53 % of `D_w`; Hamrock 1983 NASA RP-1105 (PDF p. 13), 0.51-0.54, 0.52 the most common |
| deduced | `d`, `D`, `B` of 6204, 6206, 6208, 6210, 6212, 6216, 6220; `D_pw = (d + D)/2`, section `(D - d)/2` | | ISO 15, as SKF PUB BU/P1 10000/2 (2015), printed pp. 324-332 |
| deduced | radial clearance groups C2, CN, C3, C4, C5 (min, max) of the bore, unmounted | | ISO 5753-1, as SKF (same publication) Table 6, printed p. 314 |
| deduced | `Z`, the largest with `2 (Z - 1) D_w / D_pw <= phi_max` (Conrad assembly) | | Harris 2007 vol. 1 Eq. 1.1 |
| ASSUMED | `D_w / section` | 0.55, 0.60, 0.65 | none found (6210-like: 0.635) |
| ASSUMED | `phi_max` | 165, 180, 195 deg | none found (6210-like: 166 deg) |
| ASSUMED | `k = F_r / C0` | 0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5 | from practice (review F3.1: `P / C` 0.02-0.25 is `k` 0.03-0.4); 0.005 below (minimum load) and 1.5 above (static overload) are demonstrations |

The N1 ranges are first proposals (OPEN: José fixes them).

**Deep groove, N2** (`study/deep_groove/inputs.py`, `N2_*`).
- N2a, r03, dimensionless (`K_n = 1`, `delta* = 1`, `F_r = Z`, `s = 2 s_hat`): `Z` 6-12, 41 `s_hat` from 0.005 to 50
  (the N1 range), 11 phases `psi_0 = i/10 pi/Z` (3157 states), each with r03's 1-DOF ring and a 2-DOF ring.
- N2b, r03 1-DOF ring at fixed `eps` (`psi_l` 0.5-90 deg, 180 values), `Z` 6-12, 14, 16, 20, 24, 30 (the larger `Z`
  because `N_zone <= Z/2` under pure radial load), 11 phases.
- N2c, AxisForge (280 cases): one geometry per envelope, **ASSUMED** (`D_w / section` 0.60, `phi_max` 180 deg; no
  printed `Z`, `D_w` of the 62xx bearings in the vault: searched Harris vol. 1-2, Hamrock 1983, ISO/TR 1281, ISO/TS
  16281 and the SKF extract on 2026-11-26), every clearance group at both limits, `P / C` = 0.02, 0.05, 0.1, 0.2 with
  `P = F_r` and C of ISO 281 (study). The SKF catalogue C, C0 (Explorer) are recorded beside the study ratings for
  comparison only: the ASSUMED geometries give C 10-20 % and C0 8-18 % below the catalogue.

**Cylindrical roller, N0** (39 runs): NU210-like (`NU210`), `D_we` 11, `L_we` 12, `D_pw` 70 mm, `Z` 14, 40 laminae
(ASSUMED geometry); same `s`; `F_r` = 2, 10, 40 kN; for F12 `s = 0` at 13 `k` from 0.01 to 3.

**Cylindrical roller, N1** (3024 distinct cases on 42 geometries: 7 envelopes x 3 `D_we` x 2 roller gaps, the
geometries distinct on `(envelope, D_we, Z)`; x (5 clearance groups x 2 limits + `s = 0`) x 7 load classes, kept once
per `(envelope, D_we, Z, s, k)`). `tol = 1e-8`, 40 laminae. Groups recorded per case: `s_hat_p`, `F_hat`, `u_max`,
`lambda_c`, `n_eff(u_max)` (the review keeps these as descriptors of the regime, not as a rule A5).

| | what | value | source (written in `study/cylindrical_roller/inputs.py`) |
|---|---|---|---|
| deduced | `d`, `D`, `B` of NU 204, 206, 208, 210, 212, 216, 220 (ECP); `D_pw = (d + D)/2`, section `(D - d)/2` | | ISO 15, as SKF PUB BU/P1 10000/2 (2015), printed pp. 604-624 (`skf_NU2xx_ECP.csv`) |
| deduced | radial clearance groups C2-C5 (min, max), cylindrical roller bearings, cylindrical bore | | ISO 5753-1, as SKF (same publication) Table 3, printed p. 590 |
| deduced | `Z`, the largest with `D_pw sin(pi / Z) >= (1 + gap) D_we` (the family does not check that the rollers fit) | | geometry |
| ASSUMED | `D_we / section` | 0.50, 0.55, 0.60 | none found (NU210-like: 0.55) |
| ASSUMED | gap between neighbouring rollers / `D_we` (cage bars) | 0.15, 0.30 | none found (NU210-like: 0.416) |
| ASSUMED | `L_we / B` | 0.60 | none found (NU210-like: 0.60); every geometry has `L_we / D_we` 0.85-1.24 <= 2.5 |
| ASSUMED | `k = F_r / C0` | as the deep groove N1 | C0 Harris Eq. 9.9 |

The SKF catalogue C, C0 are recorded beside the study ratings for comparison only (R11): the ASSUMED geometries give
`C / C_cat` 0.71-1.14 and `C0 / C0_cat` 0.76-1.24 (NU220 the lowest).

References: r03 (`studies/r00_analytical_references/r03_load_zone`): `sjovall_integrals` (Eq. 7.20),
`solve_ring_displacement` + `ring_load_distribution` (Eqs 7.16-7.17; optional `law=` callable for an element law
that is not a power, added for the roller judge, old calls unchanged), `stribeck_constant` (Eqs 7.23, 7.25); the
profiled roller of D5 (added for this study, tested in r03): `phi_roller`, `dphi_roller`, `n_eff_roller`,
`phi_roller_long`, `K_LIGHT_ROLLER` (0.646812), `DELTA_P_OVER_DWE` (0.0007), `ring_roller(s_hat_p, F_hat)` (the
continuous ring: `eps`, `St`, `psi_l`, `u_max`);
r02 (`r02_hertz_contact`): `hertz` (C6, F6, the 4200 MPa check of C0).

## 6. Criteria (per family and level)
| id | what | judge | limit |
|---|---|---|---|
| S0 | every case solved | AxisForge returns a result | all |
| C0 | element azimuths | first on the load line, spacing `2 pi / Z` (families: `linspace(0, 2 pi, Z, endpoint=False)`) | `1e-9` rad |
| C1 | AxisForge = discrete Eq. 7.17 | `Q_j` vs r03 `solve_ring_displacement` at the same azimuths, `s`, `F_r`; balls `K_n = cp`, `n = 3/2`; rollers the roller's own law (`law=`) | `max abs(dQ_j)/Q_max <= 1e-4` |
| C2 | radial balance | `abs(residual) <= 1e-6 F_r` (ISO Eq. (16)); AxisForge's `ok` recorded (R-1021) | all |
| C3 | `J_r` of the discrete sum | balls: `J_r` vs r03 discrete `J_r` at the run's `eps` (load-free: depends on `eps` only); rollers: vs r03 with the roller's law at the same `F_r`, `s` (not a power law: `J_r` depends on the load) | `<= 1e-4` |
| C4 | zero clearance | `eps = 0.5`; `Z Q_max / F_r` vs Stribeck 4.37 / 4.08 (Eqs 7.23, 7.25) | `eps` to `1e-9`; Stribeck reported (A1, phase 0) |
| C5 | ring axially centred (balls) | `delta_a = -A sin(alpha_0)` under `F_a = 0` (D1 step 1: ISO (12) -> Harris 7.10) | `1e-6` mm |
| C6 | stiffness (balls) | AxisForge `cp` (ISO/TS 16281 Eq. (11)) vs exact Hertz (r02 `hertz`, the two contacts in series) at AxisForge's `gamma`, per geometry | `abs(cp / cp_r02 - 1) <= 2e-3` |
| C7a | one roller: AxisForge law = ISO lamina sum | `roller_law` against `roller_lamina_sum` (Eqs (35)-(37), (41), (42) written from the standard, not from AxisForge's `cs`, `P_xk`), `u` 0.3-20 | `<= 1e-10` |
| C7 | one roller: AxisForge law = continuous law of D5 | `e = Q_AF / (c_L delta_p^(10/9) Phi(u)) - 1` on 60 `u` in 0.3-20; bound of the review: the midpoint rule is first order here, `(10/9) ln 2 / (n_s u)` at heavy load from the logarithmic ends, `n_s abs(e) <= 0.126` from the moving contact edge | `abs(e) <= min(0.15, 0.8/max(u, 1)) / n_s` |
| C9 | ring: AxisForge against the continuous ring of D5 | `St / St_cont(s_hat_p, F_hat) - 1` (r03 `ring_roller`) | recorded (finite `Z` and `n_s`; band in N2) |
| C10 | rating ratio (rollers) | `C_study / C_axisforge` (`alpha_0 = 0`, AxisForge prints C without `b_m`) | `abs(ratio - 1.1) <= 1e-12` |
| C8 | similarity (rollers, N1) | the states `(s_hat_p, F_hat)` = (0, 0.3), (2, 0.5), (5, 2) built on every envelope with `Z` 12, `n_s` 40 (`tol` 1e-12): `eps`, `St` independent of the envelope (D5) | relative spread `<= 1e-8` |
| R1 | distance to the continuous curve Eq. 7.20 | `J_r / J_r,cont - 1` | reported (finite `Z` at phase 0; rollers also the profile) |
| R2 | distance to the continuous master curve (balls) | `eps - eps_cont(s_hat)`, `eps_cont` from `s_hat^-n = (2 eps/(1 - 2 eps))^n J_r(eps)` (D2) | reported (finite `Z` at phase 0, as R1) |

C1 and C3 give r03 the same `cp` as AxisForge, so they judge the kinematics and the balance, not the stiffness; C6
judges the stiffness (review F1.3).

Results (run of 2026-11-26): deep groove N0 and N1 pass S0, C0-C6. N1: C1 8.3e-10, C3 9.3e-10, C5 7.7e-10 mm, C6
6.5e-4 over 204 geometries (`cp` of Eq. (11) is 0.065 % below exact Hertz at most).

R1, balls, N0 (phase 0): near `eps = 0.5` the points are within 0.5 % of Eq. 7.20. The difference changes sign with
`eps` (the finite-`Z` effect A1 of derivation D1, `Z = 9`) and grows at small `eps`, where only one or two balls are
loaded and `J_r` tends to `1/Z = 0.111` (-11 % at `eps = 0.12`). C3 (exact discrete sum) is at 3e-8: not an AxisForge
error.

R1, balls, N1 (3402 cases, phase 0): `J_r / J_r,cont - 1` from -12.7 % to +132 %. By ball count: `Z = 6` -6.2 % to
+132 %, `Z = 9` -11.3 % to +38 %, `Z = 12` -11.4 % to +2.4 %. The large positive values are the light loads with
clearance: one ball loaded, `J_r = 1/Z`, while the continuous `J_r(eps)` tends to 0 (worst: 6204, `D_w` 8.1, `Z` 6,
`s` 48 um, `k` 0.005, `eps` 0.037). Over the 1084 cases where only A3 fires (A1, A2, A4 pass; 6.3) R1 lies between
-3.7 % and +1.4 % and R2 between -0.0009 and +0.0022. R2 over all cases: -0.019 to +0.006 (figure F4a, lower panel).

Rollers, N0: C1 and C3 pass at 9.6e-11 against r03 with the roller's own law (`s001_roller_law.csv`, the tabulated
`Q(delta)` of one roller); with the power law `n = 10/9` instead C3 would be 1.2e-1. The law itself is D5's: C7a 4.4e-16
(AxisForge = the lamina sum written from ISO alone), C7 `abs(e)/bound` 0.97 at most, at `u` 16.2 (`abs(e)` 1.20e-3,
the first-order end error `0.77/(n_s u)`; the review found the same 0.97); the largest `abs(e)` is 2.95e-3 at `u` 5.55. The law is not a power: the continuous
exponent `n_eff(u)` at the most loaded roller with `s = 0` is 1.506 at 2 kN (`u` 0.829, `delta_r` 6.4 um), 1.363 at
10 kN (`u` 2.496, 19.2 um), 1.211 at 40 kN (`u` 7.200, 55.4 um) (F11; the 40-lamina finite difference ripples around
it, 1.506 / 1.355 / 1.209, recorded only). So the crowned roller is point-like at light load (29/18) and approaches
line contact (10/9) only at heavy load, which is why `Z Q_max / F_r` at `s = 0` depends on the load: 4.394 (2 kN),
4.301 (10 kN), 4.187 (40 kN), against the continuous ring of D5 4.387, 4.298, 4.184 and Stribeck's 4.08 (Eq. 7.25;
r03 4.085 with 10/9, 4.077 with 1.1). Over `k` 0.01-3 (R10, F12) phase 0 stays within 0.2 % of the continuous ring
(4.42 to 4.11); the other symmetric phase `pi/Z` is 3.0-4.0 % lower (r03 with the AxisForge law): the phase moves
`St` as much as the load does (review N-5). 38 of the 39 F3 points lie between the curves `n = 29/18` and
`n = 10/9` of Eq. 7.20, the two limits of D5; the 2 kN, 120 um point (`eps` 0.078, few rollers loaded) lies 0.28 %
below the `n = 29/18` curve (finite `Z`). The curves are bounds of the continuous ring, not judges (review N-3). C10: `C_study / C_axisforge` = 1.1 exactly.

### 6.1 Solver tolerance
N1 solves with `tol = 1e-8` (`Level.tol`). With AxisForge's default 1e-6 one N1 run (6210, `D_w` 13.0, `Z` 9,
`s` 45 um) missed C2 by 0.3 % (residual 1.003e-6 `F_r`, R-1021); with 1e-8 every N1 run passes C2.

### 6.2 Load ratings C and C0 (`study/ratings.py`)
Each level declares `C_source` and `C0_source` in {`input`, `axisforge`, `study`}. The declared source is the one
used; a source that gives no value raises (case id, source); there is no fallback. N0 and N1 declare `study` for both
(the decision note of 2026-11-26 leaves the default open). The case records the source by name and content:
`C_source = "study (ISO 281, Harris 11.172)"`, `C0_source = "study (Harris 9.5, Hertz 4200 MPa, 207 GPa)"` (rollers
`"study (Harris 9.9, 4000 MPa)"`).
- `input`: `C_N`, `C0_N` of the case dict.
- `axisforge`: C is `Bearing.C` (ISO/TR 1281-1 formulae, without `b_m`, with `cos(alpha_0)` of the free contact
  angle). C0 does not exist in AxisForge (OPEN R5-40): declaring it raises.
- `study`, at the nominal contact angle 0 (ISO 281, ISO 76), so the rating does not change with the clearance.
  C = `b_m` x AxisForge `f_c (i cos a)^0.7 Z^(2/3) D_w^1.8` (`3.647 ... D_w^1.4` above 25.4 mm; rollers
  `f_c (i L_we cos a)^(7/9) Z^(3/4) D_we^(29/27)`), `b_m` 1.3 balls, 1.1 rollers (Harris 2007 vol. 1 Eq. 11.172,
  Table 11.11, PDF p. 257). TO CHECK: ISO 281 is not in the vault, so `f_c` is AxisForge's formula, not the ISO 281
  table. C0 balls: Harris Eq. 9.5 `0.2 i Z Q_lim cos a`, `Q_lim` the ball load that gives 4200 MPa (Table 9.1) at the
  governing (inner) contact, Hertz with AxisForge's curvature sums and ellipse ratio of the actual geometry
  (Eqs 9.6-9.7, PDF p. 194) and the **rating steel** `RATING_STEEL` (207 GPa, 0.3), the steel inside the constants of
  Eqs 9.6-9.9; the study steel (210 GPa) would lower C0 by `(207/210)^2` (review F2.1). C0 rollers: Eq. 9.9
  `44 (1 - gamma) i L_we Z D_we cos a` (4000 MPa, 207 GPa inside the 44).

Every case records `C_N, C_source, C0_N, C0_source`, as a cross-check only the other sources that give a value and
their ratio to the declared one, and for the rules `C_iso281_N` and `Q_lim_N`. `C_axisforge / C_study` is 0.769 at
`s = 0` (`1 / b_m`) and down to 0.718 in N1 (AxisForge's `cos(alpha_0)` of the free contact angle, which grows with the
clearance: flagged AxisForge discrepancy, review F1.4). 6210-like of N0: C = 32.7 kN, C0 = 20.9 kN; the real 6210
(`Z` 10): C 35.1 kN, C0 23.2 kN (tests).

### 6.3 Application limits of the ratings and of the continuous load integral (`study/application.py`)
Separate from the criteria: a criterion asks whether AxisForge reproduces Harris; a rule asks whether the case lies
where an approximation built on Eq. 7.22 is meant to be used. Eq. 7.22 with the discrete sum holds at any `eps`; each
rule names the equation it limits. A rule fires (a finding) when its condition is true. Each case records
`rules_failed` (all fired rules, e.g. `A1;A3`), `St_over_5` and its band.

| id | finding when | limits | source | recommended analysis |
|---|---|---|---|---|
| A1 | `St = Z Q_max / F_r > 5` (continuous curve: `s_hat > 1.32`); `St / 5` in bands <= 1, 1-1.1, 1.1-1.25, > 1.25 | Eq. 7.24 and the ratings on it | Harris Eqs 7.24, 9.5; rating condition 4 "only a nominal internal clearance" (PDF p. 259) | `Q_max` of the discrete solver, not `5 F_r / Z` |
| A2 | `F_r < 0.01 C` (balls), `0.02 C` (rollers), always the ISO 281 C | the static model | SKF PUB BU/P1 10000/2 (2015) p. 86 (roller value to confirm) | skidding check, minimum load |
| A3 | `N_zone = Z psi_l / pi < 6.05` (N2b: +-5 % over every phase), balls only (band computed with `n = 3/2`; rollers record `N_zone`) | the continuous integral (sum -> integral) | D1 (A1), s001 N2b | discrete solver over the phase |
| A4 | `Q_max > Q_lim` (balls 4200 MPa; rollers `C0 / (0.2 Z)` of Eq. 9.9) | the static rating and the elastic law | Harris Eqs 9.5-9.9, Table 9.1 | static safety `s0 = C0 / P0` (ISO 76) |

A1: `St = 5` is `eps` = 0.345, a load zone of about 144 deg (zero clearance: 4.37, 180 deg); above it the most loaded
element carries `St / 5` times what Eq. 7.24 and the ratings assume. The clearances of N1 are unmounted (ISO 5753-1):
fits and temperature reduce them in service. A2: the SKF general rule; the speed- and viscosity-dependent minimum load
of deep groove bearings is not evaluated by a static study. A3: the limit is the `N_zone` above which the discrete
`J_r` stays within +-5 % of the continuous one over every phase of the ball set (6.4); under pure radial load
`N_zone <= Z/2`, so A3 fires on every bearing with `Z <= 12`, i.e. on every case of N0, N1 and N2: the continuous
`J_r` of Eq. 7.20 is never within +-5 % over all phases for these bearings. On the unsafe side only (continuous `J_r`
too large, `Q_max` underestimated, phase 0) the 5 % limit is `N_zone` 2.42. OPEN for José: keep A3 two-sided (as
specified) or one-sided. A4 for rollers is the rating's condition on the total roller load, not a computed contact
stress (the ISO profile); in the groups of D5 it is `Phi(u_max) = 5 F_hat(k = 1)`, `u_max` 12.0-13.5 over the N1
geometries (R12).

The counts of fired rules follow from the chosen domain (load classes, clearances), not from the family (review
F3.1); the content is the boundaries in the plane `(s_hat, k)` (figure F4b): A1 `s_hat = 1.32`, A2
`k = 0.01 C / C0` (`C / C0` = 1.25-2.15 in N1), A4 `k = 5 / St(s_hat)`. With A3 at 6.05 no deep groove case of
N0-N2 passes every rule (A1, A2, A4 counts in `_summary.md`). N1 `St / 5` bands: <= 1 on 1620 cases,
1-1.1 on 554, 1.1-1.25 on 524, > 1.25 on 704; at the common load `k = 0.1`, 188 of 486 cases are <= 1 and 38 above
1.25. Roller N0: A1 fires at 10 kN with `s` = 40 um (`St` 5.41, `k` 0.15), a normal load at a normal clearance; Harris
calls Eq. 7.24 "also a valid approximation for radial roller bearings having nominal radial clearance" (PDF p. 159):
for this roller model it is optimistic. For rollers A1 is a line in `(s_hat_p, F_hat)` (F14, R12): `St = 5` at
`s_hat_p` 0.40, 0.58, 1.24, 2.90, 7.01 for `F_hat` 0.1, 0.16, 0.4, 1, 2.5. A3 is recorded, not applied, for rollers
(the ball band does not hold for the roller law; the roller band is in 6.7). A5 (regime of the most loaded roller,
`n_eff` 1.5 / 1.2, proposed in D5) is not a rule: the thresholds have no source and Harris's own modified-line
criterion with the profile's osculating crown radius gives other limits (review of D5, section 3); `u_max`,
`lambda_c` and `n_eff` are recorded per case instead.
`s001_application_report.txt` gives, per bearing with findings, the data, the ratings with their source and each
finding (value vs limit, the load cases affected, why, recommended analysis); `findings.csv` has one row per case
and fired rule.

### 6.4 N2: the phase of the ball set, the limit of the continuous integral, the rating approximation
Criteria of N2 beside C0-C6 of its AxisForge cases: **B1** every AxisForge N1 point (phase 0) lies inside the r03
band over the phase at its `Z` and `eps`, and equals its phase-0 member (`1e-6`); **B2** the A3 limit of
`application.py` is the 5 % `N_zone` of the run (rounded up within 0.05); R3-R6 recorded.

Stop criteria and results (run of 2026-11-26):
- N2a, phase of the largest `St`: with the 2-DOF ring, phase 0 on 287 of 287 `(Z, s_hat)`. r03's 1-DOF ring (H6 of D1)
  puts it elsewhere on 42 of 287: off the symmetric phases (0, `pi/Z`) the 1-DOF ring leaves a transverse force up to
  0.475 `F_r` and `abs(St_1DOF / St_2DOF - 1)` reaches 73 % (at `psi_0 = pi/(2Z)`: 0.27 `F_r`, 31 %), both at one-
  or two-ball zones (F7, lower panel); at `psi_0 = pi/(2Z)`, for
  `N_zone >= 3` the transverse force is at most 0.030 `F_r` and the `St` error 1.1 %, for `N_zone >= 4` 0.016 `F_r`
  and 0.5 %. So the 1-DOF ring of Harris and r03 is enough at the symmetric phases and in wide zones only.
  `St` over the phase (2-DOF): at zero clearance from 3.46 to 4.43 (`Z` 6, spread 28 %) and 4.15 to 4.36 (`Z` 12,
  5 %); at large `s_hat` the spread reaches 73 % (`Z` 6) to 93 % (`Z` 12): one ball at phase 0, two at `pi/Z` (F7).
- N2b, the limit of the continuous integral: band of `J_r,disc / J_r,cont - 1` over the phase (`s001_N2b_band_table`):

  | `N_zone` | 1-2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-7 | 7-8 | 8-9 | 9-10 | 10-11 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | band half-width (max) | 82 % | 42 % | 13.8 % | 7.0 % | 4.1 % | 2.8 % | 2.0 % | 1.5 % | 1.1 % | 0.9 % |
  | largest abs. deviation | (no ball at some phase) | 70 % | 26 % | 12.1 % | 8.1 % | 5.2 % | 4.0 % | 2.9 % | 2.2 % | 1.9 % |

  The continuous `J_r` is within 2 %, 5 %, 10 % over every phase for `N_zone` >= 9.50, 6.04, 4.50 (1-DOF band,
  `Z` 6-30; the 2-DOF sweep gives 4.49 at 10 % and cannot reach 5 % with `Z <= 12`). A3 = 6.05. On the unsafe side
  only (phase 0, `Q_max` underestimated) the limits are 4.17, 2.42, 2.23. B1: 3353 AxisForge N1 points inside the
  band, largest distance 9.4e-10 (F8).
- N2c, where `St <= 5` holds (Eq. 7.24 conservative), AxisForge, phase 0 (the largest `St`, N2a), `St / 5` from the
  group's lower to upper clearance limit (ASSUMED geometry, unmounted clearance, `s001_N2c_St5_table.csv`):

  | group | `P/C` 0.02 | 0.05 | 0.1 | 0.2 |
  |---|---|---|---|---|
  | C2 | 0.87-1.10 | 0.87-0.99 | 0.87-0.95 | 0.87-0.92 |
  | CN | 0.95-1.29 | 0.92-1.11 | 0.90-1.03 | 0.89-0.97 |
  | C3 | 1.08-1.40 | 0.98-1.20 | 0.94-1.09 | 0.91-1.01 |
  | C4 | 1.22-1.50 | 1.08-1.28 | 1.00-1.14 | 0.95-1.05 |
  | C5 | 1.34-1.70 | 1.14-1.38 | 1.04-1.23 | 0.98-1.10 |

  (range over the seven envelopes 6204-6220; per envelope in the CSV.) `St <= 5` holds over the whole group for C2
  from `P/C` 0.05 and for CN at `P/C` 0.2 in all 7 envelopes, for CN at 0.1 and C3 at 0.2 in 6 of 7; at the lower
  clearance limit only: CN at every `P/C`, C3 at 0.1 (7 of 7) and 0.05 (2 of 7), C4 at 0.2 (7 of 7), C5 at 0.2 (2 of 7).
  Elsewhere it fails (`St/5` up to 1.70 at `P/C` 0.02, C5): there the ratings underestimate `Q_max` by up to 70 %. 40 of 140 cells hold at both limits (R6). Light loads with large clearance are
  where Eq. 7.24 is unconservative, as Harris's rating condition 4 (nominal clearance) says.

### 6.5 N3: groove conformity, analytical (closed: by derivation D2, not run)
The AxisForge deep groove family fixes `r_i = r_e = 0.52 D_w` (`DeepGrooveBallFamily.RI_OVER_DW`, `RE_OVER_DW`,
class constants, no argument; read only, 2026-11-26), so no run at `f` = 0.515, 0.52, 0.53 is possible without
changing AxisForge. With `F_a = 0`, `f` enters Eq. 7.22 only through `cp` (D2): it moves a case along the master
curve `eps(s_hat)` through `delta* = (F_r / (Z cp))^(1/n)`, it does not change the curve. N3 records
`cp_tilde(f_i, f_e)` for `f` = 0.51-0.54 at `gamma` 0.15, 0.181 (6210-like), 0.25 (`s001_N3_conformity.csv`, r02 and
AxisForge `PointContactStiffness`, which takes any groove radii): C6f passes (Eq. (11) = exact Hertz within 6.5e-4
over 147 combinations). At `gamma` 0.181, `cp_tilde` (r02) is 0.9142 at `f_i = f_e = 0.52`, 1.1701 at 0.51 / 0.51
(+28.0 %) and 0.7260 at 0.54 / 0.54 (-20.6 %); the two contacts weigh about equally (one side at 0.52, the other
at 0.51: +12.1 % to +13.1 %, at 0.54: -10.9 % to -11.7 %); `gamma` changes these by at most 0.4 % (F10). For a given bearing and load that
is a factor 0.86-1.18 on `s_hat` (`cp^(1/n)`). The conformity moves to s002, where the contact angle and the
groove-centre distance `A = (f_i + f_e - 1) D_w` matter.

### 6.6 Rollers, N1: the family on the master surface
Results (run of 2026-11-26): S0, C0-C4, C7a, C7, C8, C10 pass on 3024 cases and 42 geometries (21 roller laws): C1
7.9e-12, C3 7.9e-12, C7a 6.7e-16, C7 `abs(e)/bound` 0.97, C8 5.4e-16 (the lamina model is exactly similar in
`(s_hat_p, F_hat, Z, n_s)`: one surface for every envelope). Domain: `s_hat_p` 0.30-9.5, `F_hat` 0.015-5.1, `u_max`
0.25-18.3, `F_hat / k` 2.98-3.43 (D5 Eq. `F_hat(k)`, exact, test). By load class the most loaded roller sits at
`u_max` 0.25-0.64 (`n_eff` 1.53-1.58, loaded length 47-69 %) at `k` 0.005, 1.8-3.0 (1.34-1.42) at 0.1, 4.9-7.0
(1.21-1.26) at 0.4 and 14-18 (1.15-1.16) at 1.5: the practical range lies in the transition, as N0.
- Surface (F13): every case lies on the continuous surface `E(s_hat_p; F_hat)` of D5 within `eps` -0.0089 to +0.0074
  (the finite `Z` at phase 0, N2); the two limit curves bound the lightest (`n = 29/18`) and the heaviest
  (`n = 10/9`) class.
- C9, `St` against the continuous ring: -40.6 % to +12.0 % over all cases; the 252 cases beyond 5 % are light loads
  (`k` <= 0.1) with `N_zone` <= 2.4 (one or two rollers loaded); with `N_zone >= 4`: -0.6 % to +1.9 %.
- `St(s = 0)` (F15): 4.41-4.44 at `k` 0.005 down to 4.12-4.16 at `k` 1.5, every geometry on the continuous ring
  within the phase-0 finite-`Z` scatter; the phase `pi/Z` would lower it by 3-4 % (N0).
- Rules (F14): A1 2022, A2 432 (all `k` 0.005), A4 432 (all `k` 1.5), no rule 528 cases (counts follow the domain).
  `St / 5` bands: <= 1 on 1002, 1-1.1 on 342, 1.1-1.25 on 438, > 1.25 on 1242; at `k` 0.1, 72 of 432 are <= 1. With
  CN clearance A1 stops firing only from `k` 0.2 (31 of 84 cases), 0.4 (68 of 84): Eq. 7.24 is optimistic for these
  rollers over most of the practical range (the review's estimate: `k` about 0.2-0.4 for the NU210-like).

### 6.7 Rollers, N2: the phase of the roller set, the limit of the continuous ring, Eq. 7.24
As the deep groove N2 (6.4), with the roller law (`study/cylindrical_roller/n2.py`, reusing `deep_groove/n2.py`):
r03 dimensionless in the units of D5 (element law `Phi`, `F_r = Z F_hat`, `s = 2 s_hat_p`), three loads `F_hat` 0.1,
0.5, 2 (about `k` 0.03, 0.15, 0.6), `Z` 9-19 (the N1 counts) and 24, 30 (band only matters there), 31 `s_hat_p` from
0 to 50, 11 phases: 13 299 states. Law `phi_fast` (r03 `phi_roller` through a monotone cubic, 1.6e-8). The 2-DOF ring
(`solve_2dof`, now with an optional `law` and its energy `Psi = int Phi`, `energy_fast`) converges on every state;
without the energy (root on the forces alone) 245 light-load states with one or two rollers loaded did not.
Criteria: **B1** every AxisForge N1 point (phase 0) equals the phase-0 member of its own r03 band (law: the 40-lamina
sum `lamina_phi`, = AxisForge's law by C7a) and lies inside it (`1e-6`); R3-R6, R13 recorded.

Results (run of 2026-11-26):
- N2a: phase 0 gives the largest `St` on 1209 of 1209 `(Z, F_hat, s_hat_p)` (2-DOF), as for balls; spread over the
  phase at `s = 0`: 0.8-10.4 % (`F_hat` 0.1), 0.7-9.0 % (`F_hat` 2), up to 97 % at large `s_hat_p` (one roller at
  phase 0, two at `pi/Z`; F16). The 1-DOF ring leaves a transverse force up to 0.31 `F_r` and an `St` error up to 77 %
  off the symmetric phases; for `N_zone >= 3` at most 0.043 `F_r` and 1.7 %, for `N_zone >= 4` 0.023 `F_r` and 1.1 %.
- N2b, band of `J_r,disc / J_r,cont - 1` over the phase (F17, `s001_N2_band_vs_ball`), rollers per `F_hat` against
  balls run through the same procedure (`ball_band`: law `u^1.5`, fixed load, same `Z`, `s_hat_p` and phases; the
  deep groove N2b band is at fixed `eps` on a `psi_l` grid with `Z` 6-30 and differs from it below `N_zone` 4: 82 /
  42 / 13.8 % there, close review I-1), at equal `N_zone`:

  | `N_zone` | 1-2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-7 | 7-8 | 8-9 |
  |---|---|---|---|---|---|---|---|---|
  | balls (same procedure), half-width max | 62 % | 39 % | 7.7 % | 6.5 % | 4.1 % | 2.6 % | 2.0 % | 1.4 % |
  | rollers `F_hat` 0.1 / 0.5 / 2 | 77 / 58 / 39 % | 39 / 37 / 33 % | 8.4 / 6.3 / 6.1 % | 6.3 / 6.0 / 6.1 % | 4.2 / 3.8 / 3.4 % | 2.5 / 2.4 / 2.4 % | 2.0 / 1.8 / 1.7 % | 1.4 / 1.3 / 1.2 % |

  The continuous ring of D5 is within 2, 5, 10 % over every phase and `Z` for `N_zone` >= 9.69, 6.09, 4.51 (per
  `F_hat`: 9.69 / 9.14 / 8.83, 6.09 / 5.76 / 5.40, 4.51 / 4.22 / 3.95): the ball limits (9.50, 6.04, 4.50) hold for
  rollers within 0.2 in `N_zone`; the heavier the load (law closer to 10/9), the narrower the band. From
  `N_zone` 4 up rollers and balls agree within 0.7 points; below, the light roller (`F_hat` 0.1, exponent near 29/18)
  is wider than the ball (77 % against 62 % in 1-2) and the heavy one narrower (39 %). A roller A3 limit is therefore
  not needed apart from the ball one; it stays recorded until José decides A3 (6.3).
  B1: 2730 AxisForge N1 points (`s > 0`) equal the phase-0 member of their band within 7.9e-12 (so they lie inside
  it; the 294 `s = 0` points are N0's F12 question).
- N2c, `St / 5` (AxisForge, phase 0, one ASSUMED geometry per envelope, `D_we / section` 0.55, gap 0.30, unmounted
  clearance; `s001_N2c_St5_table.csv`), from the group's lower to upper limit, range over the seven envelopes:

  | group | `P/C` 0.02 | 0.05 | 0.1 | 0.2 |
  |---|---|---|---|---|
  | C2 | 0.88-1.53 | 0.87-1.28 | 0.86-1.13 | 0.85-1.03 |
  | CN | 1.32-1.93 | 1.16-1.49 | 1.06-1.28 | 0.98-1.12 |
  | C3 | 1.52-2.00 | 1.29-1.67 | 1.16-1.37 | 1.05-1.20 |
  | C4 | 1.67-2.15 | 1.40-1.83 | 1.24-1.47 | 1.11-1.27 |
  | C5 | 1.92-2.37 | 1.52-1.96 | 1.32-1.58 | 1.18-1.34 |

  `St <= 5` holds over a whole group in 1 of 140 cells (NU220, C2, `P/C` 0.2) and at the group's lower limit in 27.
  For these rollers Eq. 7.24 is optimistic with any clearance above C2 at practical loads (balls, 6.4: 40 of 140
  cells): the roller clearances are large against `delta_p` (`s_hat_p` 1.6-8.7 for CN-C5 in N2c, up to 9.5 in N1) and the light-load law
  (exponent above 1.5) narrows the zone further. Harris's "valid approximation ... nominal radial clearance"
  (PDF p. 159) does not hold for the ISO reference profile.

## 7. Figures (drawn by `studies/outputs/l000_axisforge/plots/bearing_loads.py`, in `results/<family>/<level>/figures/`)
Each file name starts with its id (`<id>_s001_bearing_loads_<function>_<variant>.png`). The ids are declared in
`study/<family>/figures.py` (`FIGURES`); the test checks this list against them. Values in captions come from the
records; every AxisForge point is at phase 0.

N0 (variant suffix `<family>_N0`):
- F0 `ring_displacement` (deep groove): before / after `delta_r` (Harris Fig. 7.1 type), overlap = ball compression
  (Eq. 7.10).
- F1 `load_field` (deep groove): zero clearance and clearance, same force scale (Harris Fig. 7.3 type); balls
  AxisForge, field Eq. 7.15.
- F2 `element_loads(polar=True)` (deep groove): `Q_j(phi_j)` for three clearances, one marker per ball (no joining
  lines), load line down as in F1, `F_r` dash-dotted.
- F3 `load_zone_sweep(x="epsilon")`, one per family: AxisForge points by `F_r` on Eq. 7.20 (rollers: the two limit
  curves of D5, `n` = 29/18 and 10/9).
- F11 `n_eff` (rollers): `n_eff(u)` of one roller, line the continuous law (r03 `n_eff_roller`), markers the AxisForge
  40-lamina law by finite difference and the most loaded roller at `s = 0` (three loads); lines 29/18, 1.5, 10/9.
- F12 `St_zero_k` (rollers): `St(s = 0)` against `k = F_r / C0`: AxisForge (phase 0), r03 with the AxisForge law at
  phase `pi/Z`, line the continuous ring of D5; marks Harris's design loads 0.25 C, 0.5 C (PDF p. 254) and A4.

Style of F0, F1: the grey style of the 2026-11-25 drafts (`thesis_gray.mplstyle`), indicative.

N1, deep groove (`load_zone_sweep`, variant suffix `deep_groove_N1`):
- F4a `master`: `eps` against `s_hat` (log axis; the `s = 0` runs, `eps = 0.5`, are not shown), every case, colour
  by `Z`; line the master curve of D2; lower panel the residual `eps - eps_cont(s_hat)` by `Z`.
- F4b `limits`: upper panel `St / 5` against `s_hat` with the line at 1 and the bands shaded; lower panel the plane
  `(s_hat, k)` with the boundaries A1, A2 (band over the `C / C0` of the family), A4; cases marked by all fired rules.
- F5 `jr_curve`: `J_r` against `eps`, sequential colour by `Z`; line Eq. 7.20 (r03).
- F6 `cp_gamma`: `cp_tilde / mean - 1` [%] against AxisForge's `gamma = D_w cos(alpha_0) / D_pw`, one point per
  geometry and clearance, series by envelope; lines AxisForge `cp` (ISO/TS 16281 Eq. (11)) on a fine `gamma` grid
  and exact Hertz (r02). The spread along `gamma` within one envelope is the clearance, through AxisForge's
  `cos(alpha_0)` (F1.4).

N2, deep groove (`load_zone_sweep`, variant suffix `deep_groove_N2`):
- F7 `phase`: upper `St` against `s_hat` by `Z` (2-DOF ring), dashed the max over the phase (phase 0), dotted the
  min, line the continuous `1 / J_r`; lower the error of the 1-DOF ring, `max |St_1DOF / St_2DOF - 1|` over the phase.
- F8 `band`: `J_r,disc / J_r,cont - 1` [%] against `N_zone`, band over the phase for `Z` 6, 9, 12, 20, 30 (the limits
  use all `Z`), the AxisForge N1 points (phase 0) in grey, vertical lines at the 10 %, 5 % (A3), 2 % limits.
- F9 `st5`: `St / 5` against `s_hat`, the N2c AxisForge cases by envelope, the continuous line, the r03 range over
  phase and `Z` 6-12, the line at 1 and the bands of A1.

N1, rollers (`load_zone_sweep`, variant suffix `cylindrical_roller_N1`):
- F13 `surface`: `eps` against `s_hat_p` (log), every case with `s > 0` coloured by load class `k`; lines the
  continuous surface of D5 at the median `F_hat` of each class; grey the limit curves `n = 29/18` (lightest class)
  and `n = 10/9` (heaviest); lower panel `eps - E(s_hat_p; F_hat)`.
- F14 `limits`: `St / 5` against `s_hat_p` with the A1 bands; lower panel the plane `(s_hat_p, k)` with the A1 and A4
  boundaries on the continuous surface (median geometry factor) and the A2 band; cases by all fired rules.
- F15 `F_hat_k`: `F_hat` against `k` (`s = 0` cases by envelope, D5 Eq. `F_hat(k)` at the extreme geometry factors)
  and `St(s = 0)` against `k` with the continuous ring and the limits 4.448, 4.085.

N2, rollers (`load_zone_sweep`, variant suffix `cylindrical_roller_N2`):
- F16 `phase`: one panel per `F_hat`, `St` against `s_hat_p` (2-DOF ring, law `Phi`), max (dashed) and min (dotted)
  over the phase for `Z` 9, 12, 15, 19; line the continuous ring.
- F17 `band`: `J_r,disc / J_r,cont - 1` [%] against `N_zone`, max and min over the phase per `(Z, s_hat_p)` coloured by
  `F_hat`, the same for balls (law `u^1.5`, same procedure) in black, the AxisForge N1 points (phase 0) in grey,
  vertical lines at the 10, 5, 2 % limits.
- F18 `st5`: `St / 5` against `s_hat_p`, the N2c AxisForge cases by envelope, the continuous ring at the lightest and
  heaviest `P/C`, the line at 1 and the bands of A1.

N3, deep groove (variant suffix `deep_groove_N3`):
- F10 `conformity`: `cp_tilde / cp_tilde(0.52, 0.52) - 1` [%] against `f` at the `gamma` of the 6210-like, for
  `f_i = f_e = f` and one side at 0.52; lines exact Hertz (r02), markers AxisForge Eq. (11).

## 8. Depends on
AxisForge (ISO/TS 16281 ball and roller solvers, `solve_contact`); v003 (families validated); r03 `load_zone`;
r02 `hertz`; derivations D1, D2, D4, D5.

## 9. How to run, results
`python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L] [--export]`
(all families and levels by default, in the order N0, N1, N2: N2 reads the N1 folder; about 6.5 min: deep groove
about 40 s (N1 13 s, N2 21 s), rollers N1 about 170 s, N2 about 160 s, as in `results/_summary.md`). Tests:
`pytest studies/s000_axisforge/s001_radial_load_distribution/tests`.

`results/<family>/<level>/` is cleared and rewritten at each run: `_run.json` (repository and AxisForge commits with
a dirty flag, Python / numpy / scipy versions, date with time zone, tol, criteria tolerances, rule limits, run time
`seconds_cases` / `seconds_total`, counts, declared rating sources, the constants of `common`, the family's
`inputs`, `ratings` and `application`), `s001_cases.csv`, `s001_elements.csv`, `s001_judge.csv`,
`s001_criteria.csv`, `findings.csv`, `s001_application_report.txt`, `figures/`. `results/_summary.md` (one row per
level: distinct cases, solved, cases with no rule, per rule, sources, run time, commit) and
`results/_criteria_all.csv` are rebuilt from the level folders whose run finished (`_run.json`). `--export` copies
the level folders run to `<TESE_VAULT>/07_Data/studies/s001/<family>/<level>/<commit>/` (environment variable
`TESE_VAULT`, the vault root); it refuses a run made from a dirty or unidentified tree of this repository or of
AxisForge and a non-empty target. Manual only.
