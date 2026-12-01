# v108 subsurface stress

## 1. Question
Does the subsurface stress field computed from a surface pressure given on a grid reproduce the closed forms?
The numerical path is `slippy.jose.stresses.subsurface_stress` (SlipPY axis names; v108 keeps its own, `check.SLIPPY_COMPONENT`): SlipPY's Love 1929 kernels for a
uniform pressure on one cell (`normal_conv_kernels`), one zero-padded convolution per depth, the six components
on v108's axes (x = array axis 0, rolling), principal stresses, `tau_max = (s1 - s3)/2`, von Mises. One validation: **numerical
superposition vs the analytical stress references r101 (Hertz fields) and r102 (Love patch)** (José 2026-11-29;
plan `80_Inbox/2026-11-29/references_restructure_plan/boussinesq_spec.md`). v108 is the number the catalogue gave
subsurface (`studies_proposals_2026-10-27`, its judge then called "r08": now r101 and r102). Normal pressure only:
tangential traction (T1) and Hamilton 1983 (H3) later (decision 9, RR-07). Not SlipPY's `SubsurfaceStress`
sub-model (R-727, Q-03).

## 2. Sources
| key | item | page |
|---|---|---|
| Love1929 | uniform pressure on a rectangle (the kernels, via SlipPY; the judge r102) | sec. 2.5, p. 383-388 |
| Love1929 | uniform circle, sigma = 1/4: max stress difference 0.689 p at z = 0.620 a on the axis; s_rr changes sign at z/a 1.448 | p. 418, p. 415 |
| Johnson1985 | Hertz circle axis (3.45), line field (4.48)-(4.49), App. 4 (through r101) | r101 README |
Rows: `literature/published/love1929_test_data.csv` (copied unchanged from the vault L5a verification
`06_Library/lubrication/ehl/_evidence/slippy_sources_l5a/Love1929_test_data.csv`, checked on the page images).

## 3. Model
Prescribed pressures, not BEM solves (v101-v104 test the contact solve; v108 the stress superposition only),
`construction.py`, SI units, v108's axes (x = array axis 0, rolling):
- **one cell**: p = 1 on the centre cell of a 9 x 9 grid, `d0 = d1` (K1) and `d0/d1` = 2, 0.5 (K2);
- **Hertz circle**: 12.7 mm steel ball on a steel flat, 500 N (E 210 GPa, nu 0.3; r101 `hertz`: a 0.2743 mm,
  p0 3.173 GPa), the exact `p0 sqrt(1 - r^2/a^2)` on the nodes (a node on the axis), `a/d` 8, 16, 32, 64 (H1, S1);
  the same at `d0 = 2 d1`, `a/d0 = 32` (G1);
- **Hertz line**: the r101 rollers (10 and 20 mm, 1e5 N/m; b 0.08577 mm, p0 742.24 MPa), exact `p(x)` on a strip
  of length `L = 400 b` along y, 41 cells along the line (`d1 = 9.76 b`: exact for a pressure uniform along y;
  `d0 != d1`), x to +-2 b, `b/d0` 8, 16, 32 (H2); the section at mid-length; finite-length bias about
  0.4 p0 b/L = 0.001 p0 on the in-plane normal stresses;
- **uniform circle**: p = 1 on the nodes with `r <= a` (staircase), nu = 1/4 (Love's sigma), `a/d` 16, 32, 64 (U1).
Depths `z/a` (b for the line) from 0.02 to 3 (150 values). Errors are absolute, divided by the pressure scale p0.

## 4. Public API
```python
check(system) -> list[dict]          # records of one prescribed pressure (K1/K2, H1 + S1, G1, H2 or U1)
one_cell(d0, d1, *, n=4, nu=0.3); hertz_circle(a_over_d, *, d0_over_d1=1.0, nu=0.3)
hertz_line(b_over_d, *, length_over_b=400, n_y=41, x_extent_over_b=2, nu=0.3); uniform_circle(a_over_d, *, nu=0.25)
literature.cases(); literature.love_circle_axis(); PressureGrid (frozen dataclass)
```

## 5. Inputs
As section 3. Tolerances and the judged resolution are module constants of `check.py`: `TOL_KERNEL`,
`TOL_FIELD`, `TOL_SYMMETRY`, `A_OVER_D_JUDGED`, `SIGN_FLOOR`.

## 6. Criteria (fixed before the run, 2026-11-29; plan boussinesq_spec.md section 2)
| id | check | reference | tolerance |
|---|---|---|---|
| K1 | one cell, `d0 = d1`: the six components at every lag of the grid, 5 depths | r102 `patch_stresses` | max abs <= 1e-10 p |
| K2 | the same with `d0/d1` = 2 and 0.5 (SlipPY takes `grid_spacing[0]` along axis 0) | r102 | max abs <= 1e-10 p |
| H1 | Hertz circle, axis: s_xx = s_r, s_yy = s_theta, s_zz, tau_max, von Mises | r101 `sphere_axis_stresses` (Johnson (3.45); tau_max 0.31 p0 at 0.48 a) | max abs error <= 0.01 p0 at `a/d >= 32`; below: RECORD; the peak tau_max and its depth RECORD; observed order (Richardson, `numerical_solvers.richardson_triple`) RECORD |
| H2 | Hertz line, mid-length section, `|x| <= 2b`: s_xx, s_zz, s_yy (axial), tau_xz (rolling-plane shear), tau_max; the sign of tau_xz where `|tau_xz| > 0.01 p0` (SR1a-12, fixed in SlipPY 70790ac) | r101 `line_stresses` (McEwen; App. 4 checked in r101) | max abs error <= 0.01 p0 at `b/d0 >= 32`; sign: every point agrees |
| S1 | parity of the full field of the circle (even pressure): xx, yy, zz even; xz odd in x; yz odd in y; xy odd in both | the field itself | max abs <= 1e-12 max abs f |
| G1 | the circle on `d0 = 2 d1` at `a/d0 = 32`: as H1 | r101 | as H1 (SR1a-27 is about the displacement kernel; K2 covers the stress kernel) |
| U1 | uniform circle, nu = 1/4: max of S = s1 - s3 on the axis | Love 1929 p. 418: 0.689 p (at z 0.620 a) | abs <= 0.01 p at `a/d >= 32` (staircase circle); the depth and the s_rr sign change (1.448 a, p. 415) RECORD |
| X1 | the supervisor's code (`ellipticmaincode.py`, `elasticcontact`): RECORD only, run once in the vault evidence of the code run, never in this repository | his printed maxima and depths | RECORD, each difference explained (section 8) |

## 7. How to run
`python -m studies.references.v_numerical.v100_dry_contact.v108_subsurface_stress.study` writes
`results/v108_check.csv`, `v108_convergence.csv`, `v108_contact_relative_errors.png`,
`v108_contact_stress_section_{tau_max,tau_xz}_line_bd32.png`. `notebook.ipynb` runs the same. Tests:
`python -m pytest studies/references/v_numerical/v100_dry_contact/v108_subsurface_stress`.
Study rules (SlipPY `review-fixes-sr1`): the stress kernels are evaluated in space (no frequency path); `d0 != d1`
is allowed here (K2, G1 check it; SR1a-27 is applied and PASSES on `review-fixes-sr1` for the displacement `K_zz`,
other displacement components still need `dx = dy`); Reynolds `time_step = 0` until K2 / SRF-01 is fixed (not
used here).

## 8. Result (report run of 2026-11-30, design-studies `2ad84f2`, SlipPY `review-fixes-sr1` e68f95d)
**41 PASS, 4 MISS of 45 judged.** First run from a committed state: `6bb0cbf` (2026-11-29), same verdicts.
| id | judged at | verdict | worst |
|---|---|---|---|
| K1 | one cell, d0 = d1 | 6 PASS | 1.8e-15 p |
| K2 | one cell, d0/d1 = 2 and 0.5 | 12 PASS | 7.2e-15 p |
| S1 | circle, a/d 8 to 64 | 4 PASS | 5.7e-14 max abs f |
| H1 | circle axis, a/d 32 and 64 | 10 PASS (a/d 8, 16 RECORD) | s_zz 1.4e-4 p0 (a/d 32), 3.6e-5 (64) |
| G1 | circle axis, d0 = 2 d1, a/d0 32 | 5 PASS | s_zz 9.0e-5 p0 |
| U1 | uniform circle, nu 1/4, a/d 32 and 64 | 2 PASS | S max 0.6892 p vs Love 0.689 (1.7e-4, 2.0e-4); depth 0.62 a (Love 0.620); s_rr turns tensile at 1.46 a (Love 1.448), RECORD |
| H2 | line section, b/d0 32 | **4 MISS** (s_xx 1.27e-2, s_zz 3.53e-2, s_yy 1.12e-2, tau_xz 1.27e-2 p0), 2 PASS (tau_max 7.5e-3 p0; the sign of the rolling shear agrees at every point) | |
Observed order of the axis peak of tau_max (Richardson, RECORD): 1.58 (a/d 8-16-32), 2.16 (16-32-64);
extrapolated 0.31002 p0 (Johnson 0.31).

**Why H2 misses (José 2026-11-30: the MISS is kept).** The pressure is constant on each cell; the Hertz line
pressure has a square-root edge at x = +-b. Near the surface at the edges the cell-constant pressure cannot follow
it: the largest error sits at x = +-b, z/b = 0.02, less than one step below the surface (d0/b = 0.031 at b/d0 32).
Away from that band the field converges: at z >= 2 d0 the worst is 1.2e-2 p0 (s_zz), on the axis x = 0 it is
6.9e-4 p0 (diagnostic of the code run, `80_Inbox/2026-11-29/references_restructure_code/evidence/G3/h2_diagnostic.txt`).
The criterion was fixed before the run and is not changed; a criterion H2b (judged at z >= 2 d0, the edge band
RECORD) is proposed for the next version, to be declared before its run (issue RR-18 of the code run).

**X1 (RECORD).** The supervisor's `elasticcontact` (sphere, 500 N, `nodes` 33, his own CG pressure) against this
path with the exact Hertz pressure on his grid: his peaks follow his p_max (+0.11 %); his surface s_xx at the edge
is 13 % below ours on the same coarse grid (a/dx 8, both under-resolved there); his tau_max is the xz-plane value,
equal to the 3-D one on the axis (9.83e8 Pa vs 9.82e8 Pa); tau_xz is odd in x in both. Run once in the vault
(`80_Inbox/2026-11-29/references_restructure_code/evidence/X1/x1_comparison.md`), not in this repository.

## 9. Depends on
r101 (`hertz`, `line_stresses`, `sphere_axis_stresses`), r102 (`patch_stresses`), v101 (`LiteratureCase`),
`slippy.jose.stresses.subsurface_stress` (SlipPY `normal_conv_kernels`), `numerical_solvers.richardson_triple`,
`studies/outputs` (`relative_errors`, `stress_section`). SlipPY `review-fixes-sr1` e68f95d (read only).
Not covered: tangential traction (T1), Hamilton 1983 off-axis circle (H3), BEM pressures (a solved contact; a
study passes `StaticResult.p` to `subsurface_stress`).
