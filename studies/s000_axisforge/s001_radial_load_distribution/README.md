# s001 radial load distribution: clearance sweeps onto Harris Eq. 7.22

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
  (hypotheses H1-H6, one approximation A1: sum to integral), D4 reproduction of Fig. 7.2 (Table 7.1 line contact
  uses n = 1.1).

## 3. Scope
- One bearing alone per family, rigid rings, load at the ring centre, no shaft and no FEM node: AxisForge's
  `solve_contact` on the assembled bearing. Hypotheses H1-H6 of D1 hold by construction.
- Families (`inputs.SWEEPS`): deep groove ball (6210-like, Z 9) and cylindrical roller (NU210-like, Z 14,
  40 laminae). Didactic geometries (`OPEN R5-41`), as v003. Angular contact bearings are out: a single row with
  `alpha_0 > 0` carries no pure radial load (Harris Sec. 7.5.1); combined load is a later study (D3).
- Pure radial load, untilted rings, static. Clearance `s >= 0` (the families reject `s < 0`): branch `eps <= 0.5`.
- Rollers: the family always applies the ISO reference profile (Eq. (41), R5-BE3), so the roller law is not a pure
  `delta^(10/9)`; roller runs are recorded against r03, not judged (as in v003).

Physics expected (D1, D4): every ball run satisfies Eq. 7.17 exactly; `J_r` depends on `eps` only (every `F_r` on
one curve); the points leave the continuous curve Eq. 7.20 only through the finite `Z` (A1), and at small `eps`
the discrete value tends to `1/Z` (one element loaded).
Rollers: `Z Q_max / F_r` and `J_r` depend on the load: the ISO reference profile (crowning) shortens the contact at light load, so the roller behaves close to point contact (`n = 1.5`) at 2 kN and moves toward line contact (`n = 1.1`) as the load rises (F3: the points lie between the two curves). The difference to Stribeck 4.08 is the profile and the finite `Z`, not `Z` alone.

## 4. Files and public API
- `inputs.py`: `deep_groove(s_mm, ...)`, `cylindrical_roller(s_mm, ...)` (unsolved), `S_UM`, `SWEEPS`
  (per family: builder, `kind`, Harris's `n`, `s_um`, `Fr_N`). New bearings and sweeps go here.
- `study.py`: `solve_bearing(kind, bearing, Fr_N)` (ball / roller `solve_contact`, readiness check first),
  `records` (case: `epsilon` Eq. 7.12, `J_r` Eq. 7.19, `balanced`; elements: `phi_deg`, `Q_N`),
  `j_r_discrete` (r03 discrete `J_r` at a given `eps`, load-free), `judge` (r03 at the same azimuths, `K_n`, `s`,
  `F_r`), `criteria`, `run`, `figures`.
- No `construction.py` (no system is built) and no `model.py` (the model is one AxisForge call).

## 5. Data
- Deep groove: `D_w` 12.7, `D_pw` 70 mm, `Z` 9, `f` 0.52 (family), steel `E` 210 GPa, `nu` 0.3.
  Sweep `s` = 0-120 um (10 um) at `F_r` = 1, 5, 20 kN (39 runs); at 1 kN, 120 um gives `eps` about 0.11.
- Cylindrical roller: `D_we` 11, `L_we` 12, `D_pw` 70 mm, `Z` 14, 40 laminae; same `s`; `F_r` = 2, 10, 40 kN
  (first guess, to tune on the stiffness `cL`).
- References: r03 (`studies/r00_analytical_references/r03_load_zone`): `sjovall_integrals` (Eq. 7.20),
  `solve_ring_displacement` + `ring_load_distribution` (Eqs 7.16-7.17), `stribeck_constant` (Eqs 7.23, 7.25).

## 6. Criteria (limits are proposals until the first run)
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

R1, balls: near `eps = 0.5` the points are within 0.5 % of Eq. 7.20. The difference changes sign with `eps` (the finite-`Z` effect A1 of derivation D1, `Z = 9`) and grows at small `eps`, where only one or two balls are loaded and `J_r` tends to `1/Z = 0.111` (-11 % at `eps = 0.12`). C3 (exact discrete sum) is at 3e-8: not an AxisForge error.

C4 and R1, rollers: `Z Q_max / F_r` and `J_r` depend on the load: the ISO reference profile (crowning) shortens the contact at light load, so the roller behaves close to point contact (`n = 1.5`) at 2 kN and moves toward line contact (`n = 1.1`) as the load rises (F3: the points lie between the two curves). The difference to Stribeck 4.08 is the profile and the finite `Z`, not `Z` alone.

## 7. Figures (drawn by `studies/outputs/l000_axisforge/plots/bearing_loads.py`)
- F0 `ring_displacement`: before / after `delta_r` (Harris Fig. 7.1 type), overlap = ball compression (Eq. 7.10).
- F1 `load_field`: zero clearance and clearance, same force scale (Harris Fig. 7.3 type); balls AxisForge, field
  Eq. 7.15.
- F2 `element_loads(polar=True)`: `Q_j(phi_j)` for three clearances, markers joined by thin lines, `F_r`
  dash-dotted (Romax GRC GB3 type).
- F3 `load_zone_sweep(x="epsilon")`, one per family: AxisForge points by `F_r` on Eq. 7.20 (rollers: `n` = 1.5,
  10/9 and 1.1).
Style of F0, F1: the grey style of the 2026-11-25 drafts (`thesis_gray.mplstyle`), indicative.

## 8. Depends on
AxisForge (ISO/TS 16281 ball and roller solvers, `solve_contact`); v003 (families validated); r03 `load_zone`;
derivations D1, D4.

## 9. How to run
`python -m studies.s000_axisforge.s001_radial_load_distribution.study` (csv and PNG to `results/`);
`pytest studies/s000_axisforge/s001_radial_load_distribution/tests`.
