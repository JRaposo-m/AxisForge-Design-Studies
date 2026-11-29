# r102 Love patch: stresses under a uniform normal pressure on a rectangle

## 1. Reference
The six stress components at any point of a linear elastic isotropic half-space under a pressure `p` uniform on
the rectangle `|x| <= a`, `|y| <= b` of its surface (Love 1929, sec. 2.5). The analytical brick of the
numerical subsurface field: v108 checks SlipPY's kernels (`normal_conv_kernels`, the same closed form) against it
and builds Hertz fields from it. Written in the r itself from the Boussinesq potentials (D-0036 amendment rule 13:
an r is an independent judge; it does not call SlipPY's `normal_derivative_terms`). Normal pressure only; the
tangential traction (Cho 2001, Hamilton 1983) is later (decision 9 of the plan, RR-07).

## 2. Sources
| Key | What | Location |
|---|---|---|
| Love1929 | uniform pressure on a rectangle: potentials and stresses | sec. 1, 2.5 (1)-(9), journal p. 378-388 (PDF = journal - 376); scanned, read through the L5a card `03_Knowledge/tools/slippy_review/sources_l5a/cards/Love1929.md` |
| Love1929 | long strip limit: -0.18169 p, -0.81831 p at depth a on the centre line | sec. 2.6 (3), p. 389 |
| Johnson1985 | Boussinesq potentials psi1, psi; the stresses of a normal surface pressure; the point-load field | Sec. 3.2 (equation numbers to confirm with the librarian: OPEN RR-12) |
The corner functions of `love.py` were derived for this case and checked symbolically (`d2F/(du dv) = kernel`,
code run evidence `derive3.py`); the result is checked numerically below, not taken from Love's printed (scanned)
forms.

## 3. Scope and validity
Half-space `z > 0`, small strains, any `nu` in (-1, 0.5), field independent of Young's modulus. Points must be
inside the solid (`z > 0`); verticals through edges and corners are regular. Far from the patch the corner sum
loses relative accuracy (absolute stays near 1e-16 p).

## 4. Public API
```python
from studies.references.r_analytical.r100_dry_contact.r102_love_patch import patch_stresses, COMPONENTS
patch_stresses(x, y, z, a, b, nu, p=1.0) -> {"xx", "yy", "zz", "xy", "xz", "yz": ndarray}   # Pa, tension > 0
```

## 5. Data
None (`published/` not needed: Love's check values are in the tests with their page).

## 6. Criteria (`tests/test_r102.py`)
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

## 7. Depends on
NumPy (the tests also SciPy). Nothing else (rule 13).

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r100_dry_contact\r102_love_patch
```
