# v301 smooth point

## 1. Question
Does SlipPY, through `studies.methods.l300_lubrication` (`solve_ehl`), reproduce the converged central film `H_c` and
minimum film `H_m` of Venner's own circular EHL code (Venner and Lubrecht 2000, Tables 6.9-6.15), at `M` 20 and `M` 200,
`L` 10, with a Barus incompressible lubricant and with Roelands viscosity and Dowson-Higginson density, on the same grid
spacing? One validation: **smooth circular EHL contact vs the book** (mirror of v101).

## 2. Sources
| key | item | page |
|---|---|---|
| VennerLubrecht2000 | Tables 6.2-6.3 inputs (`M`, `L`, `alpha_bar`, `p_h`, `alpha`, `eta_0`); domain X -4.5..1.5, Y -3..3 (M 20), X -2.5..1.5, Y -2..2 (M 200); Tables 6.9-6.10 (M 20 Barus, incompressible), 6.12-6.13 (M 200), 6.14 (M 20 Roelands + D-H), 6.15 (M 200); Eqs (6.3), (6.4), (6.22) | 180, 184, 195-214 |
| VennerBos1994 | Table 3 (M 50, L 10; levels 3-7, incompressible and D-H), text `H_c/H_m` 1.62, Roelands `alpha` 1.7e-8, `z` 0.69, domain p. 159 | 152, 159-160 |
| Canzi2010, Nijenbanning1994 | Moes circular formula (Eqs 15-18, 11), Nijenbanning Eq. (9) at `D = 1` | via r301 |
| HamrockDowson1977 | Eqs (28), (33) at `k = 1`; `U` with the mean speed (Part I Eq. 13, as read by the v301 judge) | via r301 |
Rows: `literature/published/VennerLubrecht2000_circular.csv`, `VennerBos1994_circular_M50.csv` (slim copies of the vault
harvest with pages; column `n_x` is the SlipPY node count with the same `dX`: VL2000 counts intervals, `128 x 128` is
`n_x` 129; VB counts nodes). The Venner-Bos Table 3 incompressible `H_c` at level 3 (2.762e-2) is an apparent misprint
and is excluded (LP-05).

## 3. Model
A ball (radius `R_x`) on a flat, two steel-like bodies of equal `E`, `nu` 0.3, load control, mean entrainment speed
along +x, isothermal, Newtonian, smooth. The dimensionless problem is fixed by `M`, `L`, the viscosity law and the density law
(`CircularCase`); the dimensional inputs are built so that the printed derived inputs are reproduced
(`construction.py`): `alpha` (VL2000 2.2e-8; VB 1.7e-8), `eta_0` (VL2000 0.04 Pa s with `z` 0.668 from Eq. 6.22; VB
`z` 0.69, `p_0` 1.96e8 Pa assumed, OPEN GL-18), `E' = L (2U)^(-1/4)/alpha`, load and speed from r301 `moes_inverse`. `R_x` is the
one free length scale: `node_scale` chooses it so that `h` is a power of two and `Grid.around` gives exactly `n_x`
nodes with the book's `dX`. Dowson-Higginson with 0.59 GPa / 1.34. The y extent has one node more than the book
(`n_y` 130 at `n_x` 129; the extent is 2 x 3 half-widths).
**Settings of every judged run** (`l300_lubrication.REYNOLDS`, written to the records): `rtol_pressure = rtol_interference =
1e-6`, `max_it_pressure = 30000`, `relaxation_factor` 0.05, `time_step` 0, planner `FFTW_ESTIMATE`. SlipPY `local-fixes`
(F1-F6: second-order wedge, SR1a-05 in the code).

## 4. Public API
```python
check(result, case) -> list[dict]     # a SOLVED circular EHL contact (EhlResult) vs the published rows of case
system(case, n_x) -> System           # contact, solve_ehl lubricant arguments, Grid.around arguments (unsolved)
CASES: dict[str, CircularCase]; literature.rows(key); literature.films(key, case=, density=); literature.printed(...)
```

## 5. Inputs
`CASES`: `VL2000_M20_barus`, `VL2000_M20_roelands`, `VL2000_M200_barus`, `VL2000_M200_roelands` (judged);
`VB1994_M50_roelands_dh`, `VB1994_M50_roelands_incompressible` (RECORD). Judged grid `n_x` 129 (`dX` 6/128 and 4/128
half-widths, the book's 128 x 128); `n_x` 257 (the book's 256 x 256) is RECORD (`--fine`).

## 6. Criteria (fixed before the first run; V1, V2 of the v301 judge ruling, 2026-12-02)
Judged cases: the four VL2000 cases at `n_x` 129. Everything else RECORD.
| id | quantity | reference | tolerance |
|---|---|---|---|
| C0 | converged (SlipPY's flag) and `|sum p h^2 / load - 1|` | 0 | 1e-5 (precondition) |
| C1 | `H_c` (central film, node `X = Y = 0`) | book, same `dX` (Tables 6.9, 6.12, 6.14, 6.15) | 1 % (V2) |
| C2 | `H_m` (minimum film) | same | 1 % |
| I1 | `alpha p_h` | printed `alpha_bar` 9.89 / 21.31 | half unit of the printed value |
| I2 | `p_h` | printed 0.45 / 0.97 GPa | half unit of the printed value |
| C1f, C2f | `H_c`, `H_m` against the book's finest grid (512 x 512) | RECORD | the grid error of the judged grid |
| F1, F2 | `H_c` against Moes circular (r301 `moes`, with the density correction) and Nijenbanning `D = 1` | RECORD | the stated fit accuracy (Moes up to 10 %) |
| F3, F4 | `H_c`, `H_m` against Hamrock-Dowson 1977 Eqs (33), (28) at `k = 1` (r301 `hamrock_dowson`; `U` with the mean speed, `W = F/(E' R_x^2)`, `G = alpha E'`; no density correction: the fit is of compressible Roelands numerics) | RECORD | the stated fit accuracy (+-10 % central, +-5 % minimum, of the authors' coarse numerics) |
| VB | Venner and Bos Table 3 (M 50), same rows and `T1` `H_c/H_m` against 1.62 | RECORD | errata doubt LP-11 (SlipPY about 14-20 % below the printed alpha; reproduced with `alpha_bar` about 29 % larger, inference from the numbers) |
1 % is the upper bound of the book's own grid convergence (V2), not taken from SlipPY's result. A MISS stays a MISS.
Not in this case: Venner and Bos M 1000 (Table 4, not grid-confirmed), SlipPY's own test ball, the spatial vs frequency
influence-matrix path of a point (v304 G5, not offered by `solve_ehl`).

## 7. How to run
`python -m studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point.study [--fine | --figures | --readme]` (judged grid, about a
minute per case) writes `results/v301_{ehl,check}.csv`. `notebook.ipynb` runs the same (outputs from the clean run at C4); the figures of the run (`figures()`: `results/*.png` and `.pdf`, `figures.csv`) are drawn from the stored fields and records, never from the solver.
Tests: `python -m pytest studies/references/v_numerical/v300_lubrication/v301_ehl_smooth_point`.

## 8. Depends on
`studies.methods.l100_dry_contact` (`contact_of`, `hertz`, `Grid`), `studies.methods.l300_lubrication` (`solve_ehl`,
`node_scale`, `REYNOLDS`, `SPAN_EHL`), r301 (`moes_inverse`, `groups`, `moes`, `nijenbanning`, `hamrock_dowson`, `film_scalings`,
`dowson_higginson_density`), SlipPY `lubricant_models` (`roelands`, `barus`, `dowson_higginson`).

## 9. Result
<!-- results:start (generated by --readme; do not edit) -->
Not run (generated from a clean committed run: `python -m studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point.study --readme`).
<!-- results:end -->
