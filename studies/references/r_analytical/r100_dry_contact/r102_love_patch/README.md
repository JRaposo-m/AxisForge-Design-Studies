# r102 Love patch: uniform pressure patches on a half-space (rectangle, circle, rigid punch, strip)

## 1. Reference
The six stress components at any point of a linear elastic isotropic half-space under a pressure `p` uniform on
the rectangle `|x| <= a`, `|y| <= b` of its surface (Love 1929, sec. 2.5). The analytical brick of the
numerical subsurface field: v108 checks SlipPY's kernels (`normal_conv_kernels`, the same closed form) against it
and builds Hertz fields from it. Written in the r itself from the Boussinesq potentials (D-0036 amendment rule 13:
an r is an independent judge; it does not call SlipPY's `normal_derivative_terms`). Normal pressure only; the
tangential traction (Cho 2001, Hamilton 1983) is later (decision 9 of the plan, RR-07).

Since 2026-11-30 (plan item 10) r102 holds more than Love's patch: the other closed-form pressure patches on a
half-space, in the same module `love.py` (one area, ruling CL-01; the folder name is kept): the uniform pressure on
a circle (surface displacements, axis stresses), the rigid flat circular punch (pressure, displacement, stiffness)
and the uniform pressure on a strip in plane strain (Johnson 1985). They are second sources for r102 C1 (strip) and
the analytical judges of SlipPY's displacement kernels and `ResultContactStiffness` (v111, priority 2).

## 2. Sources
| Key | What | Location |
|---|---|---|
| Love1929 | uniform pressure on a rectangle: potentials and stresses | sec. 1, 2.5 (1)-(9), journal p. 378-388 (PDF = journal - 376); scanned, read through the L5a card `03_Knowledge/tools/slippy_review/sources_l5a/cards/Love1929.md` |
| Love1929 | long strip limit: -0.18169 p, -0.81831 p at depth a on the centre line | sec. 2.6 (3), p. 389 |
| Johnson1985 | Boussinesq potentials psi1, psi; the stresses of a normal surface pressure; the point-load field | Sec. 3.2 (equation numbers to confirm with the librarian: OPEN RR-12) |
| Johnson1985 | uniform pressure on a strip: (2.27a-c) stresses, (2.28) principal stresses, (2.29) principal shear | sec. 2.5(a), p. 21-22 (PDF 31-32), read on the rendered pages |
| Johnson1985 | uniform pressure on a circle: (3.29a,b) inside, (3.30a,b) outside surface displacements, (3.32) surface stresses, (3.33a,b) axis stresses | sec. 3.4(a), p. 56-59 (PDF 66-69), rendered pages |
| Johnson1985 | rigid flat circular punch: (3.34) pressure, (3.36) displacement, (3.37) force, (3.38) outside displacement | sec. 3.4(b), p. 59-60 (PDF 69-70), rendered pages |
The corner functions of `love.py` were derived for this case and checked symbolically (`d2F/(du dv) = kernel`,
code run evidence `derive3.py`); the result is checked numerically below, not taken from Love's printed (scanned)
forms.

## 3. Scope and validity
Half-space `z > 0`, small strains, any `nu` in (-1, 0.5), field independent of Young's modulus. Points must be
inside the solid (`z > 0`); verticals through edges and corners are regular. Far from the patch the corner sum
loses relative accuracy (absolute stays near 1e-16 p).
Circle, punch, strip: the same half-space, frictionless surface; `nu` in (-1, 0.5] (incompressible allowed);
displacements are of one body with `(1 - nu^2)/E` (two elastic bodies: each its share, the sum `1/E*`); the punch
is rigid and its pressure is infinite (integrable) at `r = a`; the strip is plane strain (`s_yy = nu (s_xx + s_zz)`).
The circle stresses are on the axis only (Johnson prints no other points; elsewhere see Love 1929).

## 4. Public API
```python
from studies.references.r_analytical.r100_dry_contact.r102_love_patch import patch_stresses, COMPONENTS
patch_stresses(x, y, z, a, b, nu, p=1.0) -> {"xx", "yy", "zz", "xy", "xz", "yz": ndarray}   # Pa, tension > 0
circle_displacements(r, a, E, nu, p=1.0) -> {"uz", "ur"}       # m; uz into the solid, ur outward
circle_axis_stresses(z, a, nu, p=1.0) -> {"rr", "tt", "zz"}    # Pa, on the axis r = 0
flat_punch(r, a, P, E, nu) -> {"p0", "p", "uz", "k_n"}         # Pa, Pa, m, N/m
strip_stresses(x, z, a, nu, p=1.0) -> {"xx", "zz", "xz", "yy"}  # Pa, plane strain
```

## 5. Data
Love's check values are in `tests/test_r102.py` with their page.
`published/johnson1985_patches.csv`: catalogue rows DC-032, DC-034, DC-035 copied unchanged from
`06_Library/_evidence/reference_harvest/test_data/Johnson1985_test_data_dry_contact.csv` (rows 95-102) with the
row id, PDF page and origin added; DC-033 (surface stresses inside the circle) has no test_data row and is copied
from the `values` column of the catalogue (`02_Plan/references_restructure_2026-11-29/reference_harvest/catalogue.csv`).
All are printed formulas except DC-035 s_x, s_z (5 digits computed from (2.27), equal to Love's -0.18169p,
-0.81831p of C1).

## 6. Criteria (`tests/test_r102.py`, `tests/test_r102_patches.py`)
| ID | Quantity | Reference | Tolerance |
|---|---|---|---|
| C1 | long strip (b = 1e6 a), centre line, depth a: s_xx, s_zz; s_yy = nu (s_xx + s_zz) | Love 1929 sec. 2.6 (3), -(p/pi)(pi/2 -/+ 1) | 1e-5 p (finite length), 5 printed digits |
| C2 | z -> 0+: s_zz = -p inside, 0 outside; s_xz = s_yz = 0 | boundary condition | 1e-6 p |
| C3 | s_xx, s_yy, s_zz, s_xz, s_yz = Boussinesq point load integrated over the rectangle (scipy `dblquad`), 4 points incl. one on a corner vertical | Johnson 1985 Sec. 3.2 | 1e-9 p |
| C4 | equilibrium div(sigma) = 0 (central differences); the check of s_xy | - | 1e-7 p / m |
| C5 | parity: normal stresses even in x and y, s_xz odd in x, s_yz odd in y, s_xy odd in both | - | 1e-14 p |
| C6 | linear in p; z <= 0, a <= 0, nu = 0.5 raise | - | rel 1e-14 |
Note: the point-load tau_xy as recalled first (form with `(1 - z/rho) xy / r^2 - x y z / rho^3`) fails
equilibrium; the potential form `-3 x y z / rho^5 + (1 - 2 nu) x y (2 rho + z) / (rho^3 (rho + z)^2)` passes. The
printed Johnson form is to be read by the librarian (OPEN RR-12); C3 does not use tau_xy.

Circle, punch, strip (`tests/test_r102_patches.py`, plan item 10; fixed 2026-11-30 before the first run; nu = 0.3):
| ID | Quantity | Reference | Tolerance |
|---|---|---|---|
| P1 | circle `uz`, `ur` at r/a = 0 (centre), 0.3, 0.7, 1 (edge) and, for the outside branch, 1.5, 3; the mean `uz` over the circle | Boussinesq point-load surface displacements (Johnson (3.23), (3.22a)) integrated in polar coordinates about the field point (the `1/s` singularity cancels with `s ds`; the `s` integral is exact, the angle integral by `scipy.integrate.quad`); the mean by a second quadrature over r | rel 1e-9 (abs 1e-15 (1 - nu^2) p a / E where the value is 0) |
| P2 | circle axis `s_rr = s_tt`, `s_zz` (3.33) at z/a = 0.1, 0.5, 1, 2, 5; at z = 0 the surface stresses (3.32) | Boussinesq point-load field integrated over annuli (on the axis `s_xx = s_yy` = half the point-load `s_xx + s_yy`; one `quad` in the source radius); (3.32) against Hooke's law with the strains (3.31) of `circle_displacements` (`ur / r`) and `s_zz = -p` | rel 1e-9; (3.32) rel 1e-12 |
| P3 | strip `s_xx`, `s_zz`, `s_xz`, `s_yy` (2.27) at (x/a, z/a) = (0, 1), (0.5, 0.3), (1, 0.5), (2, 1.5); (2.28) principal stresses and (2.29) principal shear from the same components | r102's own long rectangle `patch_stresses` (b = 1e6 a), as C1; (2.28), (2.29) with alpha = t1 - t2 | 1e-5 p; (2.28)-(2.29) rel 1e-12 |
| P4 | punch: P = 2 pi a^2 p0; P / uz(r <= a) = k_n = 2 a E / (1 - nu^2) at r/a = 0, 0.5, 1; the pressure integrates to P (`quad` with the algebraic edge weight) | (3.36), (3.37) | rel 1e-12 |
| P5 | the rows of `published/johnson1985_patches.csv` (DC-032..035) | printed values | printed formulas rel 1e-12 (the mean uz: rel 1e-9, a quadrature as in P1); the 5-digit values half a unit of the last digit (5e-6 p) |
| P6 | bad input raises: a <= 0, nu outside (-1, 0.5], E <= 0, r < 0, z < 0 | - | exact |
Result (first run), P3: 12 of 16 rows PASS, 4 MISS (strict xfail): s_xx, s_zz, s_xz at (0.5 a, 0.3 a) differ by 3.4e-5, 3.4e-5, 1.8e-5 p, s_xz at (a, 0.5 a) by 1.5e-4 p; cause found after the run: round-off of the b = 1e6 a corner sum (sweep: b = 1e5 a passes, largest gap 2.5e-6 p), not the strip. Proposal for Jose: version 2 with b = 1e5 a.

## 7. Depends on
NumPy and SciPy (`scipy.special.ellipe`, `ellipk` for the circle). Nothing else (rule 13).

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r100_dry_contact\r102_love_patch
```
