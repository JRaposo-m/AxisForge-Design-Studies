# v302 smooth ellipse

## 1. Question
Does SlipPY, through `studies.methods.l300_lubrication` (`solve_ehl`), reproduce the central film `H_c` and minimum film `H_m` of the
elliptical EHL contacts that Nijenbanning, Venner and Moes (1994) solved for the two cases of Kweh et al. (ellipse of curvature ratio
`D = R_x/R_y` 0.125, rolling along the short axis, `M` 221.6 and 1000)? One validation: **smooth elliptical EHL contact vs the finest level of
the paper** (mirror of v102). It also settles the scale of the ellipse that `solve_ehl` takes (review J4 of C1).

## 2. Sources
| key | item | page |
|---|---|---|
| Nijenbanning1994 | Table 1: cases A, B (inputs, `M`, `L`, `alpha_bar`, `lambda`), Table 2: `h_min`, `h_cen` [um] on levels 5-8 and Kweh et al.; Eqs (1)-(3) with `X = x/a_x`, `Y = y/a_x`, `H = h R_x/a_x^2`, `D = R_x/R_y`; domain X -2.5..1.5, Y -8..8, finest grid 257 x 1025, first order, accuracy about 1 % | 218-220 |
| Nijenbanning1994 | Eq. (9): the central-film fit, with `M`, `L`, `D` | 228-229 |
Rows: `literature/published/Nijenbanning1994_kweh_cases.csv` (slim copy of the vault harvest rows; `n_x` of level `l` is `2^l + 1`). The paper prints no
dimensionless `H` for these cases: Table 2 is in micrometres, so `H` of the reference is `h R_x / a_x^2` with the Hertz scales of the printed contact.
CELINE (Canzi 2010) and Hamrock-Dowson 1977 Table 5 are not compared here (their `M` convention for `D < 1` is not settled in this case).

## 3. Model
A ball (`R_x` 0.01905 m, `R_y = R_x / D`) on a flat, steel, load 992.4 N, sum speed 49.74 m/s (`u_mean` = half), Barus viscosity (`eta_0`, `alpha` of the case),
Dowson-Higginson density (0.59 GPa / 1.34), isothermal, Newtonian, smooth, load control (`construction.py`).
**The scale of the ellipse** (decided here): the rolling direction is x and lies along the short axis (`R_x < R_y`: `psi` 0); `R_x` and `a_x` are the Hertz
values of that contact, read by `solve_ehl` from the geometry (`a_x` = the half-extent along x); the domain is in units of `a_x`, `Grid.around(span_x=(2.5, 1.5),
span_y = 8 a_x/a_y)`; `a_x / a_y` is Nijenbanning's `kappa(D)` (r301 `ellipse`, tested). The printed contact is scaled by geometric similarity (`R -> kR`, `F -> k^2 F`,
`u -> k u`; `E`, `eta_0`, `alpha` fixed): `p_h` (so Dowson-Higginson in Pa), `M`, `L`, `D` and `H` are unchanged and `k` gives a power-of-two `h` with
the published node count (`node_scale`). y has one node more than the paper (514 against 513).
**Settings of every judged run** (`l300_lubrication.REYNOLDS`, in the records): `rtol_pressure = rtol_interference = 1e-6`, `max_it_pressure = 30000`,
`relaxation_factor` 0.05, `time_step` 0, planner `FFTW_ESTIMATE`. SlipPY `local-fixes` (F1-F6). `solve_ehl` warns (E5) when the pressure reaches the inlet
edge (`inlet_reach`, in the records): the paper's inlet of 2.5 half-widths is short for an ellipse on coarse grids.

## 4. Public API
```python
check(result, case) -> list[dict]       # a SOLVED elliptical EHL contact (EhlResult) vs the Nijenbanning Table 2 rows
system(case, n_x) -> System             # contact, solve_ehl lubricant arguments, Grid.around arguments (unsolved)
CASES: {"A", "B"} of KwehCase; printed_scales(case) -> (R_x, a_x) of the printed contact; literature.rows / films / level_of / printed
```

## 5. Inputs
`CASES["A"]` (`eta_0` 17.9e-3 Pa s, `alpha` 1.48e-8 1/Pa; `M` 221.56, `L` 12.74) and `CASES["B"]` (2.4e-3, 0.96e-8; `M` 1000, `L` 5). Judged grid `n_x` 129
(the paper's level 7, `dX` 1/32 half-widths, 129 x 514 nodes); `n_x` 257 (level 8) is RECORD (`--fine`).

## 6. Criteria (fixed before the first run; `t3_v300.csv` v302, with the reference level stated)
Judged: both cases at `n_x` 129. The reference is the paper's level 8; its level 7 (same `dX`) is within 0.4 % (A) and 1.1 % (B) in `H_c` and 0.9 % (A) / 1.2 % (B) in `H_m` of it, and
the paper states about 1 % for its discretisation.
| id | quantity | reference | tolerance |
|---|---|---|---|
| C0 | converged and `|sum p h^2 / load - 1|` | 0 | 1e-5 (precondition) |
| C1 | `H_c` | Table 2 `h_cen`, level 8 (A 1.430 um, B 0.285 um) as `h R_x / a_x^2` | 3 % |
| C2 | `H_m` | Table 2 `h_min`, level 8 (A 1.257 um, B 0.246 um) | 5 % |
| I1 | `alpha p_h` | printed `alpha_bar` (15.686, 10.174) | RECORD (the paper derives `p_h` with its own Hertz fits, about 0.3 % from the exact ellipse) |
| S1, S2 | `H_c`, `H_m` against the paper's level of the same `dX` | RECORD | |
| K1, K2 | against Kweh et al. as printed in Table 2 | RECORD | Kweh's `h_cen` is 6 % below level 8 in case A (finding RH-LU-04), 0.7 % in case B |
| F1 | `H_c` against Nijenbanning Eq. (9) (r301 `nijenbanning`, density as Canzi Eq. 11) | RECORD | the paper's accuracy for Eq. (9) |
A MISS stays a MISS. SlipPY's scheme is second order in the wedge (F6); the paper's is first order: the tolerances allow for that and for the paper's grid error.
Not in this case: CELINE and Hamrock-Dowson fits, `D` other than 0.125 (Nijenbanning Table 3, fits only), skewed ellipses (`psi` not 0 or `pi/2`: `solve_ehl` refuses).

## 7. How to run
`python -m studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse.study [--fine | --figures | --readme]` (judged grid, a few minutes per case) writes
`results/v302_{ehl,check}.csv`. `notebook.ipynb` runs the same (outputs from the clean run at C4); the figures of the run (`figures()`: `results/*.png` and `.pdf`, `figures.csv`) are drawn from the stored fields and records, never from the solver.
Tests: `python -m pytest studies/references/v_numerical/v300_lubrication/v302_ehl_smooth_ellipse`.

## 8. Depends on
`studies.methods.l100_dry_contact` (`contact_of`, `hertz`, `Grid`, `hertz_tools.half_extents`), `studies.methods.l300_lubrication` (`solve_ehl`, `node_scale`,
`REYNOLDS`), r301 (`ellipse` in the tests, `groups` in the tests, `nijenbanning`, `film_scalings`, `dowson_higginson_density`), SlipPY `lubricant_models`.

## 9. Result
<!-- results:start (generated by --readme; do not edit) -->
Run at design-studies `fcc01af`, AxisForge `12aeb45`, SlipPY `d483cbf` (all clean). Generated from `results/` by `--readme`.

2 solves (0 not converged), settings `rtol_pressure` 1e-06, `rtol_interference` 1e-06, `max_it_pressure` 30000. 5 PASS, 1 MISS of 6 judged; 12 RECORD.

| system | id | quantity | grid | run | measured | reference | error [%] | tol [%] | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Nijenbanning1994_A | C0 | err_load | 129 x 514 |  | 1.9709e-07 | 0 | +0.000 | 0.001 | PASS |
| Nijenbanning1994_A | C1 | H_c | 129 x 514 |  | 0.23612 | 0.23742 | -0.549 | 3 | PASS |
| Nijenbanning1994_A | C2 | H_m | 129 x 514 |  | 0.20758 | 0.2087 | -0.535 | 5 | PASS |
| Nijenbanning1994_A | I1 | alpha_bar | 129 x 514 |  | 15.645 | 15.686 | -0.259 |  | RECORD |
| Nijenbanning1994_A | S1 | H_c | 129 x 514 |  | 0.23612 | 0.23642 | -0.130 |  | RECORD |
| Nijenbanning1994_A | S2 | H_m | 129 x 514 |  | 0.20758 | 0.20687 | +0.343 |  | RECORD |
| Nijenbanning1994_A | K1 | H_c | 129 x 514 |  | 0.23612 | 0.22264 | +6.051 |  | RECORD |
| Nijenbanning1994_A | K2 | H_m | 129 x 514 |  | 0.20758 | 0.20853 | -0.456 |  | RECORD |
| Nijenbanning1994_A | F1 | H_c | 129 x 514 |  | 0.23612 | 0.2458 | -3.941 |  | RECORD |
| Nijenbanning1994_B | C0 | err_load | 129 x 514 |  | 1.7956e-07 | 0 | +0.000 | 0.001 | PASS |
| Nijenbanning1994_B | C1 | H_c | 129 x 514 |  | 0.04562 | 0.047318 | -3.589 | 3 | MISS |
| Nijenbanning1994_B | C2 | H_m | 129 x 514 |  | 0.039948 | 0.040843 | -2.191 | 5 | PASS |
| Nijenbanning1994_B | I1 | alpha_bar | 129 x 514 |  | 10.148 | 10.174 | -0.252 |  | RECORD |
| Nijenbanning1994_B | S1 | H_c | 129 x 514 |  | 0.04562 | 0.04682 | -2.563 |  | RECORD |
| Nijenbanning1994_B | S2 | H_m | 129 x 514 |  | 0.039948 | 0.040345 | -0.983 |  | RECORD |
| Nijenbanning1994_B | K1 | H_c | 129 x 514 |  | 0.04562 | 0.046986 | -2.908 |  | RECORD |
| Nijenbanning1994_B | K2 | H_m | 129 x 514 |  | 0.039948 | 0.041341 | -3.369 |  | RECORD |
| Nijenbanning1994_B | F1 | H_c | 129 x 514 |  | 0.04562 | 0.046171 | -1.193 |  | RECORD |

Figures (`results/`, PNG and PDF):

- **E1** `v302_ehl_profiles.png`: P and H against X at Y = 0 (a) and against Y at X = 0 (b), Nijenbanning 1994 contacts A (solid), B (dashed), D 0.125; dotted: Hertz pressure. Grid 129 x 514 nodes, rtol 1e-06, design-studies fcc01af.
- **E2** `v302_ehl_film_map_A.png`: Contours of H at Delta H = 0.02 (+: h_c, x: h_min, dotted: Hertz ellipse) and pseudo-interferometry picture of H (fringe period Delta H), case A, D 0.125, Barus, Dowson-Higginson. Grid 129 x 514 nodes, rtol 1e-06, design-studies fcc01af.
- **E3** `v302_ehl_surfaces_A.png`: P (left) and H (right) over (X, Y), case A, D 0.125, Barus, Dowson-Higginson. Grid 129 x 514 nodes, rtol 1e-06, design-studies fcc01af.
- **E2** `v302_ehl_film_map_B.png`: Contours of H at Delta H = 0.005 (+: h_c, x: h_min, dotted: Hertz ellipse) and pseudo-interferometry picture of H (fringe period Delta H), case B, D 0.125, Barus, Dowson-Higginson. Grid 129 x 514 nodes, rtol 1e-06, design-studies fcc01af.
- **E3** `v302_ehl_surfaces_B.png`: P (left) and H (right) over (X, Y), case B, D 0.125, Barus, Dowson-Higginson. Grid 129 x 514 nodes, rtol 1e-06, design-studies fcc01af.
- **E4** `v302_ehl_against_reference.png`: Relative error of each compared quantity against its reference; shaded: tolerance, filled: judged, open: RECORD. Grid 129 x 514 nodes, rtol 1e-06, design-studies fcc01af.
<!-- results:end -->
