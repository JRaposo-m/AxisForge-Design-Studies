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
- The cases are organised by **family** and **level** (`inputs.FAMILIES`): a family fixes the AxisForge solver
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
- `inputs/` (one module per family): `_base.py` `Family(name, kind, n, levels)` and `Level(name, question,
  cases)`, where `cases()` returns `[{"bearing", "Fr_N", "tags"}]`, the bearings unsolved and the tags the domain
  of the case (family, level, envelope, `gamma`, `Z`, `s_um`, `Lambda`, ...); `common.py` steel, `E'`, the N0
  clearance grid; `deep_groove.py` (`bearing`, `conrad_Z`, `clearance_groups`, N0, N1); `cylindrical_roller.py`
  (`bearing`, N0); `__init__.py` `FAMILIES`. New bearings, families and levels go here.
- `study.py`: `solve_bearing(kind, bearing, Fr_N)` (ball / roller `solve_contact`, readiness check first),
  `records(family, bearing, result, Fr_N, tags)` (tags merged into the case and into every element record; case:
  `epsilon` Eq. 7.12, `J_r` Eq. 7.19, `balanced`, balls `delta_star_mm`, `s_hat`, `cp_tilde`), `j_r_discrete`
  (r03 discrete `J_r` at a given `eps`, load-free), `s_hat_master` / `eps_master` (the master curve of D2 and its
  inverse), `judge(family, ...)` (r03 at the same azimuths, `K_n`, `s`, `F_r`), `criteria(family, level, ...)`,
  `run(family=None, level=None)`, `figures`.
- No `construction.py` (no system is built) and no `model.py` (the model is one AxisForge call).

## 5. Data
Steel for every family (`inputs/common.py`): `E` 210 GPa, `nu` 0.3, `E' = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2)`.

**Deep groove, N0** (39 runs): the 6210-like of v003, `D_w` 12.7, `D_pw` 70 mm, `Z` 9; `s` = 0-120 um (10 um) at
`F_r` = 1, 5, 20 kN; at 1 kN, 120 um gives `eps` about 0.11.

**Deep groove, N1** (2520 runs = 7 envelopes x 3 `D_w` x 3 `phi_max` x 5 clearance groups x 2 limits x 4 loads).
Dimensionless groups of the domain (tags and records of each case): `gamma = D_w / D_pw` (pitch-circle
conformity), `Lambda = F_r / (Z E' D_w^2)` (load), `s / D_w` (clearance), `cp_tilde = cp / (E' D_w^0.5)`
(stiffness, an output of AxisForge).

| | what | value | source (written in `inputs/deep_groove.py`) |
|---|---|---|---|
| fixed | groove radii `r_i = r_e = f D_w` (AxisForge family) | `f` = 0.52 | range: Harris 2007 vol. 1 Sec. 1.2.1.1 (PDF p. 29), 51.5-53 % of `D_w`; Hamrock 1983 NASA RP-1105 (PDF p. 13), 0.51-0.54, 0.52 the most common |
| deduced | `d`, `D`, `B` of 6204, 6206, 6208, 6210, 6212, 6216, 6220; `D_pw = (d + D)/2`, section `(D - d)/2` | | ISO 15, as SKF PUB BU/P1 10000/2 (2015), printed pp. 324-332 |
| deduced | radial clearance groups C2, CN, C3, C4, C5 (min, max) of the bore | | ISO 5753-1, as SKF (same publication) Table 6, printed p. 314 |
| deduced | `Z`, the largest with `2 (Z - 1) D_w / D_pw <= phi_max` (Conrad assembly) | | Harris 2007 vol. 1 Eq. 1.1 |
| ASSUMED | `D_w / section` | 0.55, 0.60, 0.65 | none found (6210-like: 0.635) |
| ASSUMED | `phi_max` | 165, 180, 195 deg | none found (6210-like: 166 deg) |
| ASSUMED | `Lambda` | 3e-6, 1e-5, 3e-5, 1e-4 | around the 6210-like at 5 kN (3.0e-5) |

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

R1, balls: near `eps = 0.5` the points are within 0.5 % of Eq. 7.20. The difference changes sign with `eps` (the finite-`Z` effect A1 of derivation D1, `Z = 9`) and grows at small `eps`, where only one or two balls are loaded and `J_r` tends to `1/Z = 0.111` (-11 % at `eps = 0.12`). C3 (exact discrete sum) is at 3e-8: not an AxisForge error.

C4 and R1, rollers: `Z Q_max / F_r` and `J_r` depend on the load: the ISO reference profile (crowning) shortens the contact at light load, so the roller behaves close to point contact (`n = 1.5`) at 2 kN and moves toward line contact (`n = 1.1`) as the load rises (F3: the points lie between the two curves). The difference to Stribeck 4.08 is the profile and the finite `Z`, not `Z` alone.

## 7. Figures (drawn by `studies/outputs/l000_axisforge/plots/bearing_loads.py`, in `results/<family>/<level>/`)
N0 (variant suffix `<family>_N0`):
- F0 `ring_displacement`: before / after `delta_r` (Harris Fig. 7.1 type), overlap = ball compression (Eq. 7.10).
- F1 `load_field`: zero clearance and clearance, same force scale (Harris Fig. 7.3 type); balls AxisForge, field
  Eq. 7.15.
- F2 `element_loads(polar=True)`: `Q_j(phi_j)` for three clearances, markers joined by thin lines, `F_r`
  dash-dotted (Romax GRC GB3 type).
- F3 `load_zone_sweep(x="epsilon")`, one per family: AxisForge points by `F_r` on Eq. 7.20 (rollers: `n` = 1.5,
  10/9 and 1.1).
Style of F0, F1: the grey style of the 2026-11-25 drafts (`thesis_gray.mplstyle`), indicative.

N1, deep groove (`load_zone_sweep`, variant suffix `deep_groove_N1`):
- (a) `master`: `eps` against `s_hat`, every geometry, series by envelope; line the master curve of D2.
- (b) `jr_curve`: `J_r` against `eps`, series by `Z`; line Eq. 7.20 (r03).
- (c) `cp_gamma`: `cp_tilde` against `gamma`, one point per geometry, series by envelope.

## 8. Depends on
AxisForge (ISO/TS 16281 ball and roller solvers, `solve_contact`); v003 (families validated); r03 `load_zone`;
derivations D1, D2, D4.

## 9. How to run
`python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L]` (csv and PNG to
`results/<family>/<level>/`; all families and levels by default);
`pytest studies/s000_axisforge/s001_radial_load_distribution/tests`.
