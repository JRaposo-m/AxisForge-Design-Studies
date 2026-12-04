# v303 smooth line

## 1. Question
Does SlipPY, through `studies.methods.l300_lubrication` (`solve_ehl` on a strip periodic along axis 1), reproduce the
converged central film `H_c` and minimum film `H_m` of the line EHL contact of Venner and Bos (1994), `M` 20, `L` 10, with
Roelands viscosity and Dowson-Higginson density and with an incompressible lubricant? One validation: **smooth line
EHL contact vs Venner and Bos Table 1** (mirror of v103).

## 2. Sources
| key | item | page |
|---|---|---|
| VennerBos1994 | Table 1 (M 20, L 10; D-H, incompressible, Jacobson-Vinet; levels 5-12, `n` 225 to 28673), text `H_c/H_m` 1.14 (D-H) and 1.33, `p_h` 1.05 GPa, `G` 4730, `U` 1e-11, `W` 8.94e-5, domain X -4..1.5, Roelands `alpha` 1.7e-8 and `z` 0.69, D-H 0.59 GPa / 1.34 | 152-157 |
| Canzi2010, PanHamrock1989 | Moes line formula (Eqs 4-10, 11), Pan-Hamrock Eq. (20) central film | via r301 |
Rows: `literature/published/VennerBos1994_line.csv` (slim copy of the vault harvest rows, tag `studies-pre-sweep`, with pages;
column `n_x` is the book's node count, the same `dX` as SlipPY's to 0.15 % at 225 and 449 nodes and 0.10 % at 897: the node count
fixes `dX` only up to the last node). The D-H `H_m` of level 6 (7.928e-2) breaks the monotone
sequence of the table (7.076, ?, 7.339, 7.354, ...): an apparent misprint, excluded (LP-05).

## 3. Model
A roller (radius `R_x`) on a flat, load per unit length `w`, one period of a strip periodic along y (`line=True`: frequency kernel,
Reynolds solver periodic along y, set together by `solve_ehl`), `n_y` nodes along the strip, mean entrainment speed along +x,
isothermal, Newtonian, smooth. Dimensional inputs from the printed `M`, `L`, `G`, `U`, `alpha`, `z` (`construction.py`): `E' = L
(2U)^(-1/4) / alpha` (`G = alpha E'` 4730), `eta_0` from `alpha p_0 / z = ln(eta_0) + 9.67` with `p_0` 1.96e8 Pa (not printed
for these cases: assumed as in Venner and Lubrecht 2000, OPEN GL-18), speed and `w` from r301 `moes_inverse`; `p_h` 1.0495 GPa
(printed 1.05). `R_x` is the free length scale: `node_scale` gives a power-of-two `h` and exactly the published node count.
**Settings of every judged run** (`l300_lubrication.REYNOLDS`, in the records): `rtol_pressure = rtol_interference = 1e-6`
(`rtol 1e-5` hid the line result: -1.6 % against the book only at 1e-6; source: SlipPY F6-b / probe C12, 2026-12-02, converged
with `max_it_pressure` 2e6; 2026-12-04: the judged run of section 9 stops at the 30000 cap, -2.70 %), `max_it_pressure = 30000`, `relaxation_factor` 0.05,
`time_step` 0, planner `FFTW_ESTIMATE`. SlipPY `local-fixes` (F1-F6).

## 4. Public API
```python
check(result, case) -> list[dict]       # a SOLVED line EHL contact (EhlResult) vs the Venner-Bos Table 1 rows
system(case, n_x, n_y=16) -> System     # contact, solve_ehl lubricant arguments, Grid.around arguments (unsolved)
CASES: dict[str, LineCase]; literature.rows(key); literature.films(key, case=, density=); literature.printed(...)
```

## 5. Inputs
`CASES`: `VB1994_line_M20_dh` (Roelands + Dowson-Higginson) and `VB1994_line_M20_incompressible` (Roelands, constant density).
Judged grid `n_x` x `n_y` = 449 x 16 (`dX` 5.5/448 half-widths, the book's level 6; LD-3). RECORD: 897 x 16 (`--fine`),
strip widths `n_y` 8 and 32 at 449 nodes (`--widths`).

## 6. Criteria (fixed before the first run)
Judged: both cases at 449 x 16. The reference is the book's finest level 12 (28673 nodes), the converged film. The book's level 5
(225 nodes) is 1.9 % (`H_c`) and 3.9 % (`H_m`, D-H) off level 12, so level 5 cannot be the judged grid; the book's level 6 (449 nodes,
the judged `dX`) is 0.4 % off in `H_c` (its D-H `H_m` is a misprint). The tolerances 2 % / 3 % are those of `t3_v300.csv` v303.
| id | quantity | reference | tolerance |
|---|---|---|---|
| C0 | converged and `|sum p h^2 / load - 1|` | 0 | 1e-5 (precondition) |
| C1 | `H_c` (D-H case) | 8.401e-2 (level 12) | 2 % |
| C2 | `H_m` (D-H case) | 7.364e-2 (level 12) | 3 % |
| C4 | the incompressible case, ids C1, C2 | `H_c` 9.923e-2, `H_m` 7.468e-2 (level 12) | 2 %, 3 % |
| C3 | `max |P(i, j) - mean_j P(i, :)|` over the strip, `P = p / p_h` | 0 | 1e-3 (a line does not vary along its axis) |
| I2 | `p_h` | printed 1.05 GPa | half unit of the printed value |
| S1, S2 | `H_c`, `H_m` against the book's level of the same `dX` | RECORD | (D-H level 6 `H_m` absent: misprint) |
| F1, F2 | `H_c` against Moes line (r301 `moes`, with the density correction) and Pan-Hamrock Eq. (20) | RECORD | stated fit accuracy (Pan-Hamrock Eq. (20): no accuracy stated by the paper, Eq. (19): -7.7 to +6.7 %) |
| (no id) | the same records at the finer grid 897 x 16 (`--fine`) and at strip widths `n_y` 8 / 32 (`--widths`) | RECORD (every row of a non-judged grid) | |
A MISS stays a MISS; the tolerances are not moved to fit a result. Not in this case: Venner and Bos Table 2 (M 200, p_h 3.3 GPa),
the Jacobson-Vinet law, Masjedi-Khonsari fits.

## 7. How to run
`python -m studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line.study [--fine] [--widths] [--figures | --readme]` (judged grid, about
2 minutes per case) writes `results/v303_{ehl,check}.csv`. `notebook.ipynb` runs the same (outputs from the clean run at C4); the figures of the run (`figures()`: `results/*.png` and `.pdf`, `figures.csv`) are drawn from the stored fields and records, never from the solver.
Tests: `python -m pytest studies/references/v_numerical/v300_lubrication/v303_ehl_smooth_line`.

## 8. Depends on
`studies.methods.l100_dry_contact` (`contact_of`, `hertz`, `Grid`), `studies.methods.l300_lubrication` (`solve_ehl`,
`node_scale`, `REYNOLDS`), r301 (`moes_inverse`, `groups`, `moes`, `pan_hamrock`, `film_scalings`), SlipPY `lubricant_models`.

## 9. Result
<!-- results:start (generated by --readme; do not edit) -->
Run at design-studies `fcc01af`, AxisForge `12aeb45`, SlipPY `d483cbf` (all clean). Generated from `results/` by `--readme`.

2 solves (2 not converged), settings `rtol_pressure` 1e-06, `rtol_interference` 1e-06, `max_it_pressure` 30000. 6 PASS, 4 MISS of 10 judged; 7 RECORD.

| system | id | quantity | grid | run | measured | reference | error [%] | tol [%] | verdict |
|---|---|---|---|---|---|---|---|---|---|
| VB1994_line_M20_dh | C0 | err_load | 449 x 16 |  | 9.4456e-07 | 0 | +0.000 | 0.001 | MISS |
| VB1994_line_M20_dh | C1 | H_c | 449 x 16 |  | 0.081741 | 0.08401 | -2.701 | 2 | MISS |
| VB1994_line_M20_dh | C2 | H_m | 449 x 16 |  | 0.071619 | 0.07364 | -2.744 | 3 | PASS |
| VB1994_line_M20_dh | C3 | p_nonuniformity | 449 x 16 |  | 2.1319e-05 | 0 | +0.002 | 0.1 | PASS |
| VB1994_line_M20_dh | I2 | p_h | 449 x 16 |  | 1.0495e+09 | 1.05e+09 | -0.049 | 0.476 | PASS |
| VB1994_line_M20_dh | S1 | H_c | 449 x 16 |  | 0.081741 | 0.08367 | -2.306 |  | RECORD |
| VB1994_line_M20_dh | F1 | H_c | 449 x 16 |  | 0.081741 | 0.082244 | -0.611 |  | RECORD |
| VB1994_line_M20_dh | F2 | H_c | 449 x 16 |  | 0.081741 | 0.07859 | +4.009 |  | RECORD |
| VB1994_line_M20_incompressible | C0 | err_load | 449 x 16 |  | 1.0141e-06 | 0 | +0.000 | 0.001 | MISS |
| VB1994_line_M20_incompressible | C1 | H_c | 449 x 16 |  | 0.096291 | 0.09923 | -2.962 | 2 | MISS |
| VB1994_line_M20_incompressible | C2 | H_m | 449 x 16 |  | 0.072627 | 0.07468 | -2.749 | 3 | PASS |
| VB1994_line_M20_incompressible | C3 | p_nonuniformity | 449 x 16 |  | 8.0379e-05 | 0 | +0.008 | 0.1 | PASS |
| VB1994_line_M20_incompressible | I2 | p_h | 449 x 16 |  | 1.0495e+09 | 1.05e+09 | -0.049 | 0.476 | PASS |
| VB1994_line_M20_incompressible | S1 | H_c | 449 x 16 |  | 0.096291 | 0.09885 | -2.589 |  | RECORD |
| VB1994_line_M20_incompressible | S2 | H_m | 449 x 16 |  | 0.072627 | 0.07435 | -2.318 |  | RECORD |
| VB1994_line_M20_incompressible | F1 | H_c | 449 x 16 |  | 0.096291 | 0.10014 | -3.847 |  | RECORD |
| VB1994_line_M20_incompressible | F2 | H_c | 449 x 16 |  | 0.096291 | 0.07859 | +22.523 |  | RECORD |

Figures (`results/`, PNG and PDF):

- **E1L** `v303_ehl_line_profile_VB1994_line_M20_dh.png`: Line contact, M 20, L 10, Roelands, Dowson-Higginson: (a) P (left axis) and H (right axis) against X, dotted: Hertz pressure; (b) H zoomed on the central region and the exit constriction. Grid 449 x 16 nodes, rtol 1e-06, design-studies fcc01af.
- **E1L** `v303_ehl_line_profile_VB1994_line_M20_incompressible.png`: Line contact, M 20, L 10, Roelands, incompressible: (a) P (left axis) and H (right axis) against X, dotted: Hertz pressure; (b) H zoomed on the central region and the exit constriction. Grid 449 x 16 nodes, rtol 1e-06, design-studies fcc01af.
- **E4** `v303_ehl_against_reference.png`: Relative error of each compared quantity against its reference; shaded: tolerance, filled: judged, open: RECORD. Grid 449 x 16 nodes, rtol 1e-06, design-studies fcc01af.
<!-- results:end -->
