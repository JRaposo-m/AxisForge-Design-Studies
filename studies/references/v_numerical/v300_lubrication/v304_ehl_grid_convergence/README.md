# v304 grid convergence

## 1. Question
How do the central film `H_c` and minimum film `H_m` of SlipPY's smooth EHL solve (through `studies.methods.l300_lubrication`) change with
the grid spacing, the inlet length of the domain and the solver tolerance, for the circular and the line contact, and which settings give
a stated error? One validation: **grid, domain and tolerance sensitivity of the smooth EHL film** (mirror of v104); the grid rule (the
smallest grid meeting the tolerance) is its result.

## 2. Sources
| key | item | page |
|---|---|---|
| VennerLubrecht2000 | case 1 (M 20, L 10, Roelands + Dowson-Higginson): Table 6.14 grids 32 x 32 to 512 x 512, inputs Tables 6.2-6.3, domain X -4.5..1.5, Y -3..3 | 195, 213-214 |
| VennerBos1994 | Table 1 (M 20, L 10, line, D-H; levels 5-12, finest 28673 nodes), inputs and domain X -4..1.5 | 152-157 |
| Liu2006 (via the vault) | first-order upwind convergence of EHL grids (the order SlipPY showed before the second-order wedge F6) | Tables 1-2 |
Rows: `literature/published/VennerLubrecht2000_circular_M20.csv`, `VennerBos1994_line.csv` (slim copies of the vault harvest rows with pages; `n_x`
is the SlipPY node count with the same `dX`: VL2000 counts intervals, `512 x 512` is `n_x` 513). The D-H `H_m` of VB level 6 is an apparent
misprint and is excluded (LP-05). Point reference (LC1-R4, `rulings_lubrication_code_1_C1_2026-12-03.md`): Venner and Lubrecht 2000, M 20,
Roelands + Dowson-Higginson, tolerance 1 %; Venner and Bos Table 3 (M 50) is not a judge (V3, LP-11).

## 3. Model
Two systems, each built from the printed `M`, `L`, `alpha`, `z`, `p_0` as in v301 and v303 (own copies: a v case imports no other v):
`POINT` (VL2000 case 1) and `LINE` (VB 1994 Table 1, `p_0` 1.96e8 Pa assumed, OPEN GL-18). `node_scale` gives a power-of-two `h` and exactly
the node count of each published grid. The sequences double the grid (nominal spacing ratio 2; the node count fixes `dX` up to the last node, so
the actual ratio is within 1 % of 2: the order of G1 is computed with the nominal ratio).
- Grids: point `n_x` 33, 65, 129 (y extent 2 x 3 half-widths); line `n_x` 113, 225, 449 with `n_y` 16 nodes along the strip. RECORD: 257 and 897 x 16 (`--fine`).
- Domain: inlet 3.5, 4.5 and 6 half-widths at one `dX` (the `n_x` 65 grid of the point; `n_x` 55, 65, 81; the inlet reached is 3.5625 for 3.5, whole nodes).
- Tolerance: `rtol_pressure = rtol_interference` 1e-6 and 1e-7 at the finest judged grids (point `n_x` 129, line 449 x 16; LC2-R1), and 1e-5, 1e-6, 1e-7 at point `n_x` 65 and line 225 x 16 (RECORD).
**Settings** (`l300_lubrication.REYNOLDS`, in every record): `rtol` 1e-6 unless the sweep changes it, `max_it_pressure = 30000`, `relaxation_factor` 0.05,
`time_step` 0, planner `FFTW_ESTIMATE`. SlipPY `local-fixes` (F1-F6).

## 4. Public API
```python
check(runs) -> list[dict]     # runs: {"point_grids", "line_grids", "point_inlets", "point_rtols", "line_rtols"}: solved EhlResult lists / dicts
grid_convergence(results, case) -> list[dict]; richardson(f1, f2, f3) -> (order, limit)
system(case, n_x, n_y=16, *, span_x=None) -> System;  POINT, LINE: EhlCase;  literature.rows / films
```

## 5. Inputs
As section 3. `INLETS` is (3.5, 4.5, 6.0) as in the plan (LC2-R2); each inlet is a whole number of nodes at one `dX`, so 3.5 is reached as 3.5625.

## 6. Criteria (fixed before the first run; the tolerances and judged rows of `t3_v300.csv` v304 with LC1-R4)
Judged: the triples point 33-65-129 and line 113-225-449 (by node counts) and the G3 and G4 pairs below. Every solve has one C0 row
(a solve shared by two sequences counts once); C0 is judged for the solves of the judged triples and pairs, RECORD for the others. A judged
triple or pair with a solve that fails C0 is a MISS in G1-G4 too. Everything else RECORD.
| id | quantity | reference | tolerance |
|---|---|---|---|
| C0 | converged (SlipPY's flag) and `|sum p h^2 / load - 1|`, per solve | 0 | 1e-5 (precondition, as v301 and v303) |
| G1 | observed order `p = log2((f2 - f1)/(f3 - f2))` of `H_c`, `H_m` (point and line) | 1 (first order) .. 2 | 0.7 .. 2.3 |
| G2 | Richardson limit `f3 + (f3 - f2)/(2^p - 1)` of `H_c`, `H_m` | point: VL2000 512 x 512 (0.43177, 0.29237); line: VB level 12 (8.401e-2, 7.364e-2) | 1 % (no monotone limit is a MISS) |
| G3 | change of `H_c`, `H_m` of the point from inlet 4.5 to 6 half-widths at fixed `dX` | 0 | 0.5 % (confirms `SPAN_EHL`); 3.5 -> 4.5 RECORD |
| G4 | change of `H_c`, `H_m` from `rtol` 1e-6 to 1e-7 (point `n_x` 129, line 449 x 16) | 0 | 0.1 % (1e-6 is converged); an unconverged run is a MISS; the same pair at point 65 and line 225 x 16, and 1e-5 -> 1e-6 there, RECORD (what 1e-5 hides, LP-13) |
| G6 | iterations and seconds per grid | | RECORD |
**Differences from `t3_v300.csv`, stated before the run:** G4 judges 1e-6 against 1e-7 instead of 1e-5 against 1e-6, because LP-13 already
shows 1e-5 is not enough for a line (4.3 % thin at 449 x 16): the question that confirms `REYNOLDS` is whether 1e-6 is converged. G4 is judged on the
judged grids, point `n_x` 129 and line 449 x 16 (LC2-R1); the same pair at point 65 and line 225 x 16, and the 1e-5 -> 1e-6 change there (1e-5
is run on those grids only), are RECORD. G3 keeps the
inlet 3.5 of the plan (LC2-R2). G2 of the point is against VL2000 (LC1-R4), not Venner and Bos "finest" at M 50 (RECORD, V3). **G5** (spatial against
frequency influence-matrix path of a point) is **not run**, deferred to lubrication code 2 as RECORD (LC2-R3): `solve_ehl` offers no frequency path for a point contact.
A MISS stays a MISS.

## 7. How to run
`python -m studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study [--fine | --figures | --readme]` (tens of minutes: the 449 x 16 line at `rtol` 1e-7 is the longest solve) writes
`results/v304_{ehl,check}.csv`. `notebook.ipynb` runs the same (outputs from the clean run at C4); the figures of the run (`figures()`: `results/*.png` and `.pdf`, `figures.csv`) are drawn from the stored fields and records, never from the solver.
Tests: `python -m pytest studies/references/v_numerical/v300_lubrication/v304_ehl_grid_convergence`.

## 8. Depends on
`studies.methods.l100_dry_contact` (`contact_of`, `hertz`, `Grid`), `studies.methods.l300_lubrication` (`solve_ehl`, `node_scale`, `SPAN_EHL`, `REYNOLDS`),
r301 (`moes_inverse`), SlipPY `lubricant_models`.

## 9. Result
<!-- results:start (generated by --readme; do not edit) -->
Not run (generated from a clean committed run: `python -m studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence.study --readme`).
<!-- results:end -->
