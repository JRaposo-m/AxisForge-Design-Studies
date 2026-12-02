# v102 ellipses

## 1. Question
Does SlipPY's static BEM, through `studies.methods.l100_dry_contact`, reproduce the Hertz ellipse (approach, p0, semi-axes,
ellipticity, orientation) of two bodies given with their own radii and the angle between them, over the
ellipticity range `alpha = R_y/R_x` 1-100, including a ball in a concave groove? One validation: **elliptical
BEM contacts vs r02 Hertz over alpha 1-100** (v_prerequisites row 3). Ported in spirit from
`v100_dry_contact/v102_hertz_ellipse` (tag `studies-pre-sweep`: ball-raceway and ratio scripts), rebuilt on the
r02 input convention (each body as given, the angle between them).

## 2. Sources
| key | item | PDF page |
|---|---|---|
| HamrockBrewe1983 | Table 1: exact ellipticity `k` (Hamrock-Anderson 1973 numerics) vs `alpha`, `R_x` 1 cm | 4 |
| HamrockBrewe1983 | Table 5: wheel on rail, ball on plane, ball on the outer ring; `E' = 2.197e7 N/cm^2`; printed `D_x`, `D_y`, `delta`, `sigma_max`, `k` (exact columns) | 6 |
| Johnson1985 | crossed cylinders, section 4.1, p. 86 (book) | 96 |
| Hamrock1983 | Table 13 (printed p. 54): the same three contacts, same inputs; exact columns `D_y`, `D_x`, `delta`, `sigma_max`, `k` (simplified, barred columns not used). Catalogue DC-039..041; findings F1 (wheel on rail: the Hertz contact of the printed radii, R = 18.78 cm) and F2 (the ball columns equal Table 5 digit for digit) | 59 |
Rows with the printed strings: `literature/published/hamrock_brewe_1983_t1_t5.csv` (vault extraction of
2026-10-16 through the tag; Table 1 rows as in r02's published table) and
`literature/published/hamrock1983_table13.csv` (copied from the reference harvest
`Hamrock1983_test_data_dry_contact.csv`, 2026-11-30; application names shared with the Table 5 file).

## 3. Model
- **Alpha sweep:** two steel cylinders (`E` 210 GPa, `nu` 0.3) of radius 10 mm, body 1 curved along contact x,
  body 2 the same cylinder turned by `theta = arccos((alpha - 1)/(alpha + 1))` (90 deg at alpha 1), 50 N, at the
  Table 1 alphas 1, 2, 5, 10, 25, 50, 100. The ellipse lies at `psi` from contact x, along neither body.
- **Table 5:** the three contacts as printed (cm, N, `E'`) converted in `construction.py` (x 1e-2, x 1e4,
  `E = E'(1 - nu^2)` with `nu = 0.3`; only `E'` enters Hertz). The ball on the outer ring has body 2 concave in
  both directions (`R_x = -38.9 mm`, `R_y = -6.6 mm`).
- SlipPY BEM through `studies.methods.l100_dry_contact.solve` on a principal grid (`Grid.around(..., angle="principal")`:
  the ellipse axes on the grid lines; the bodies' profiles are turned by their angles to the grid), spatial
  kernel, half-length 2 semi-axes, `b/h` 16 and 32 asked (v104's rule), interference control (J-7) at r02's
  approach for the nominal load.

## 4. Public API
```python
check(result, *, published=None, case="v102") -> list[dict]   # a SOLVED point contact; v101's rows + E1, E2, V1 (+ T5)
orientation(result) -> float                                  # BEM major-axis direction from contact x [rad]
literature.cases() -> [LiteratureCase(...)]                   # 7 Table 1 alphas + 3 Table 5 contacts (each with its Table 13 rows)
crossed_cylinders(alpha, *, R, load), table5(source="HamrockBrewe1983" | "Hamrock1983") -> {application: contact}   # construction, unsolved
```

## 5. Inputs
As section 3; r02 at 50 N: alpha 1 `a` 0.148 mm (`a/R` 0.015) to alpha 100 `a` 0.883 mm, `b` 0.0485 mm
(`a/R` 0.088, the largest of the sweep, inside r02's soft limit 0.1).

## 6. Criteria (fixed before the run)
### Version 1 (fixed before the run of 2026-10-28)
Judged only on the spatial kernel at `b_H/h >= 16`, converged, edge clear, Hertz reference in range (per-body
size ratio <= 0.1); otherwise RECORD. `M = 2 b_H / h`.
| id | quantity | tolerance | source of the tolerance |
|---|---|---|---|
| C1-C5 | v101's rows (approach 0.5 %; p0 `M^-3/2`; `a`, `b` `1/M`; load and `eps_p` RECORD) | as v101 | v101 README section 6 |
| E1 | `k = a/b` vs r02 | `2/M` | C4 on both semi-axes |
| E2 | orientation of the BEM major axis (largest second moment of `p`) vs r02 `alpha_rad`, mod pi | `h/a_H` rad | author's choice: one node at the end of the major semi-axis; RECORD on a circle. On a principal grid it tests that the bodies' profiles are turned as r02's `alpha_rad` says and that the right axis is the major one (exact by symmetry when right); a grid not aligned with the ellipse would be a stronger test |
| V1 | r02 per-body size ratio and governing body | RECORD | MG-08: record only |
| T1 | BEM `a/b` vs Table 1 printed `k` (alpha sweep) | `2/M` + half a unit of the printed digit | C4; the print |
| T5 | Table 5 `2b`, `2a` (smaller / larger printed diameter), `delta`, `sigma_max` (= p0), `k` from the BEM, taken to the printed load by the Hertz exponents (sizes, p0 `~ P^(1/3)`, approach `~ P^(2/3)`; under interference the BEM approach is the one that carries the load found) | v101 tolerance of the quantity (`2/M` for k) + half a unit of the printed digit | v101; the print |
| T5 r02 | the same from r02 at the printed load | RECORD | closed form vs print |

### Version 2 (fixed 2026-11-30, before its run; ruling R-839 / R2-07, plan item 8, decision D6)
Version 1 unchanged except the two lines below; every other criterion, tolerance and verdict rule as above.
Table 13 prints the inputs of Table 5 (checked by `literature.cases()`, which raises if they differ), so one
BEM solve per contact and grid serves both prints: the Table 13 rows ride on the Table 5 case.
| id | quantity | rows | tolerance | verdict |
|---|---|---|---|---|
| T5 (changed) | wheel on rail, all five quantities (`2b`, `2a`, `delta`, `sigma_max`, `k`) | 2 grids x 5 | none | **RECORD**, reason "F1 / R-839" (`check.RECORD_ONLY`): the printed outputs are one Hertz contact of R = 31.41 cm while the printed radii give R = 18.78 cm, a source error. The ball columns of T5 keep their criteria and verdicts |
| T13 (new) | Hamrock1983 Table 13 (PDF p. 59), the T5 rule: `2b`, `2a` (smaller / larger printed diameter), `delta`, `sigma_max` (= p0), `k` from the BEM taken to the printed load by the Hertz exponents | wheel on rail (DC-039), 2 grids x 5 | the v101 tolerance of the quantity (`2/M` for k) + half a unit of the printed digit, as T5 | judged |
| T13 (record) | the same, ball on plane (DC-040) and ball on the outer ring (DC-041) | 2 grids x 5 each | none | **RECORD**, reason "F2": digit for digit the T5 print, a second source, not judged twice. The ball on the outer ring stays RECORD anyway (size ratio 0.145 > 0.1, MG-08) |
| T13 r02 | the same from r02 at the printed load | all three contacts | none | RECORD (closed form vs print) |

Expected (from the version-1 run of 2026-10-28 and the recomputation of finding F1; not a criterion): the
wheel-on-rail BEM within its T13 tolerance (version 1 BEM vs r02: diameters -0.1 %, approach and p0 within
0.01 %; r02 reproduces Table 13 within half a unit of every printed digit); every other verdict as in version
1. Count: 138 judged = 128 kept (version 1 less the 10 T5 wheel-on-rail BEM rows: 8 MISS and the 2 `k` PASS)
+ 10 T13 wheel-on-rail rows, expected 138 PASS, 0 MISS. BEM rows are not bit-reproducible (RR-13): the run is
repeated three times at the version-2 commit and the spread recorded (equivalence of the unchanged rows =
same verdicts, cells within that spread).

## 7. How to run
`python -m studies.references.v_numerical.v100_dry_contact.v102_hertz_ellipses.study` (about 2 min) writes `results/` (git-ignored):
`v102_bem.csv`, `v102_check.csv`, `v102_contact_relative_errors.png`,
`v102_contact_pressure_cut_ball_outer_ring.png`. `notebook.ipynb` runs the same, committed with its outputs.
Since version 2, `v102_check.csv` also holds the T13 rows (on the Table 5 cases) and a column `reason`, filled
on the rows that are RECORD by declaration (F1 / R-839, F2).
Tests: `python -m pytest studies/references/v_numerical/v100_dry_contact/v102_hertz_ellipses` (about 3 s).

## 8. Result
### Version 2 (report run of 2026-11-30, design-studies `d8d83c4`, AxisForge ce2cb91, SlipPY e68f95d; three runs)
**138 judged, 138 PASS, 0 MISS; 184 RECORD** (`results/v102_check.csv`; the three runs give the same verdict on all
322 rows). The 8 MISS of version 1 are now RECORD (T5 wheel on rail, F1 / R-839) and the wheel on rail is judged
against Hamrock 1983 Table 13:
| T13 wheel on rail (BEM at the printed load) | 2b | 2a | delta | sigma_max | k = a/b |
|---|---|---|---|---|---|
| printed | 1.0783 cm | 1.5190 cm | 0.0106 cm | 1.166e5 N/cm2 | 1.4086 |
| grid 1, error (tol) | -0.10 % (2.27 %) | -0.11 % (2.27 %) | -0.08 % (0.97 %) | +0.009 % (0.38 %) | -0.005 % (4.5 %) |
| grid 2, error (tol) | -0.15 % (1.14 %) | -0.14 % (1.14 %) | -0.08 % (0.97 %) | +0.002 % (0.16 %) | +0.017 % (2.3 %) |
Spread of the three runs (max - min over each cell): judged quantities at most 2.6e-14 rel in `measured`; E2
(orientation of the near-circular ball-on-plane ellipse, RECORD) 0.091 rad in `measured`, `rel_err` wrapped by pi.
All other verdicts as in version 1.

### Version 1 (run of 2026-10-28; criteria version 1)
**Alpha sweep: PASS at every alpha 1-100, both grids (C1, C3, C4, E1, E2, T1). Table 5: ball on plane PASS;
wheel on rail MISS on 8 rows (a source error, below); ball on the outer ring RECORD (out of Hertz range).
138 judged, 130 PASS, 8 MISS.**
| alpha (actual b/h, 16 asked) | 1 (19.4) | 2 (31.2) | 5 (24.4) | 10 (20.6) | 25 (16.9) | 50 (29.2) | 100 (25.5) |
|---|---|---|---|---|---|---|---|
| approach vs r02 | -0.015 % | -0.002 % | -0.003 % | -0.003 % | -0.002 % | -0.001 % | -0.001 % |
| p0 vs r02 | +0.008 % | +0.004 % | +0.004 % | +0.005 % | +0.018 % | +0.002 % | +0.001 % |
| b vs r02 | -0.61 % | -0.30 % | -0.49 % | -0.24 % | +0.77 % | -0.32 % | -0.47 % |
| BEM a/b vs printed Table 1 k (T1) | 0 (1.0000) | +0.08 % (1.5858) | +0.32 % (2.8902) | +0.31 % (4.4994) | -0.76 % (7.9440) | +0.35 % (12.0711) | +0.49 % (18.1871) |
| orientation (E2) | (circle) | < 1e-14 rad | < 1e-14 | < 1e-14 | < 1e-14 | < 1e-14 | < 1e-14 |
At `b/h` 32 asked the semi-axis errors halve (T1 within 0.22 %).

**Table 5** (BEM at the printed load, `b/h` 16-56):
- ball on plane: `2a = 2b` +0.31 / +0.04 %, approach +0.06 %, `sigma_max` +0.19 %; r02 itself -0.07 % / +0.06 % /
  +0.17 % against the print (within 1.5 printed digits). PASS.
- **wheel on rail: MISS, and r02 misses by the same amounts**: diameters -15.8 %, approach +19.0 %, `sigma_max`
  +41 %, while `k` agrees (BEM -0.005 %, r02 +0.003 %). Cause (librarian and physics-reviewer, page image
  2026-10-28): the printed outputs are one Hertz contact of the printed F, `E'` and k but of an effective
  radius R = 31.41 cm, while the printed radii give R = 18.78 cm (`1/R = 1/R_x + 1/R_y`; 50.19 cm taken as
  R_y would give 31.41 cm). A source error: not a BEM or r02 defect. The criteria were fixed before the
  run, so the MISS stands (R2-07; ruled R-839 on 2026-11-30: these rows are RECORD in version 2, judged
  against Hamrock 1983 Table 13).
- ball on the outer ring: per-body size ratio 0.145 (the ball governs; the groove 0.14) > 0.1, so RECORD
  (MG-08). r02 vs print within 0.07 %. BEM vs print: approach +0.29 %, `sigma_max` +0.15 %, `2a` -0.84 / -0.81 %,
  `2b` -0.49 / +0.65 %, k -0.3 / -1.4 % (`k` does not converge on refinement: the long thin ellipse at `b/h` 16-33).
  The BEM (exact torus gap) and r02 (paraboloids) differ by +0.23 / +0.24 % in the approach at both grids, a
  stable offset: the non-quadratic gap (profile) effect of a ball in a close groove, recorded.

## 9. Depends on
v101 (`87c3442`, `fc76048`: `check`, `reference`, `bem_load`, `pressure_cuts`, `LiteratureCase`),
v104 (`fc76048`: the grid rule), r02 (`407273d`), `studies.methods.l100_dry_contact` (`contact_of`), `studies/outputs`. AxisForge
`d34ec7f`, SlipPY `df5916c` (read only).
