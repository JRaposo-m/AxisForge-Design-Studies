# r02_hertz_contact: Hertz contact of two bodies as given

## 1. Reference
The Hertz solution of two smooth elastic bodies in contact, each given as it is (its own principal radii,
its material) with the load and the angle between them: elliptical or circular point contact and line
contact (plane strain), computed by SlipPY `hertz_full` (D-0036 amendment rule 13: the one library
function an r may import, analytical formulas José verified against Johnson and Hamrock-Brewe on
2026-10-27; SQ-05 reversed for Hertz). The own exact solution of R1b (Carlson `R_D`, with its own
curvature-tensor sum since R1d) is a helper of `tests/test_r02.py`, the check of `hertz_full`. Reference
of v101, v102, v103 (`K_n` for v002) and of the AxisForge ISO/TS 16281 contact stiffness. The v101
criterion "bridge hertz vs r02" is no longer a check: the Hertz the v and s cases size their grids with is
this function, through the library wrapper `studies.methods.l100_dry_contact.hertz` (the bridge Hertz is
gone). Not the same call: r02's default is `root_error = 1e-12`, the wrapper passes SlipPY's 1e-6 (the value
the bridge used), so the two differ by up to 6.5e-8 relative (OPEN RC-01); a v101 tolerance below about
1e-7 between them would test that setting, not Hertz.

Since 2026-11-29 (code run `references_restructure_code`) r101 also gives the **subsurface stress fields** of
the Hertz line and circular contacts, through the same `hertz_full` closures (`stress_f`, `stress_z_axis_b_f`,
`stress_surface_axis_b_f`; José verified them on 2026-11-29 from the SlipPY `review-fixes-sr1` checks SR1a-12
(line field vs Johnson App. 4, after the K1 fix 70790ac) and SR1a-21 (sphere surface), the date is in
`R_VERIFIED`). They are the analytical judge of v108 (numerical superposition), with r102 (Love patch).

## 2. Sources
| Key | What | Equation / table | PDF page |
|---|---|---|---|
| Johnson1985 | geometry of non-conforming surfaces, principal relative curvatures | Sec. 4.1, (4.3)-(4.5) | 95 |
| Johnson1985 | two cylinders crossed at an angle (example) | Sec. 4.1 | 96-97 |
| Johnson1985 | Boussinesq point load on a half-space (test C11) | Sec. 3.2, (3.22b) | 62 |
| Johnson1985 | pressure p0 (1 - r^2/a^2)^(1/2) on an ellipse: displacement L, M, N | Sec. 3.5(b), (3.61)-(3.63) | 75 |
| Johnson1985 | solids of revolution (sphere): a, p0, delta | Sec. 4.2(a), (4.19)-(4.24) | 102-103 |
| Johnson1985 | elliptical contact: semi-axes, approach from K(e), E(e) | Sec. 4.2(b), (4.25)-(4.33) | 105-107 |
| Johnson1985 | line contact: gap, semi-width, p0; approach not defined locally | Sec. 4.2(c), (4.36), (4.43)-(4.45) | 110-111 |
| HamrockBrewe1983 | curvature sum, R_x, R_y, alpha = R_y/R_x | (2), (4)-(6) | 2 |
| HamrockBrewe1983 | k = D_y/D_x; exact D_y, D_x, delta, E', sigma_max; iteration for k | (7)-(17) | 3 |
| HamrockBrewe1983 | fits k_bar (29), E_bar (30), q = pi/2 - 1 (31), F_bar (32), alpha >= 1 | (29)-(32) | 4 |
| HamrockBrewe1983 | Table 1: exact and fitted k, F, E, alpha 1-100 | Table 1 | 4 |
| HamrockBrewe1983 | Table 2: exact and simplified D_y, D_x, sigma_max, delta | Table 2 | 5 |
| (DLMF) | Carlson's R_D form of (K - E)/m and (E - k'^2 K)/(m k'^2) (test helper) | DLMF 19.25.1 | not in the library |
| SlipPY `hertz_full` | the computation: Johnson Sec. 4.2, b/a from Deeg (1996); `slippy/contact/hertz.py`, branch `local-fixes`, commit `df5916c` | - | - |
Every equation number and page checked on the scans (R1b librarian, `_evidence/R1b_librarian.md`); DLMF
19.25.1 unverified (the identities hold numerically to about 1e-13).
Book page = PDF page - 10; HamrockBrewe1983 journal page = PDF page + 170.

Stress fields (2026-11-29):
| Key | What | Equation / table | PDF page |
|---|---|---|---|
| Johnson1985 | line contact field (McEwen): m, n with the signs of z and x | (4.48a, b), (4.49a-c); p. 103 for the signs | 112-114 |
| Johnson1985 | (tau1)max = 0.30 p0 at z = 0.78 a; Table 4.1 line limit 0.300 at 0.785 | (4.47); Table 4.1 | 112; 109 |
| Johnson1985 | max tau_zx = 0.25 p0 at (+-0.87 a, 0.50 a) | Sec. 9.2(b) | 299 |
| Johnson1985 | subsurface stresses under p (tables 1-3) | Appendix 4 | 439 |
| Johnson1985 | circle: surface (3.43), axis (3.45); tau_max 0.31 p0 at 0.48 a (nu 0.3) | Sec. 3.4 | 62 (3.43); (3.45) page to confirm |

First yield and shakedown (2026-11-30):
| Key | What | Equation / table | PDF page |
|---|---|---|---|
| Johnson1985 | yield criteria: von Mises J2 = k^2 = Y^2/3, Tresca 2k = Y, reduced stress k = 2Y/3 | (6.1)-(6.3) | 163 |
| Johnson1985 | first yield, line (Tresca, von Mises, reduced) and load P_Y | (6.4)-(6.7) | 164 |
| Johnson1985 | first yield, circle (Tresca, von Mises) and load P_Y | (6.8)-(6.10) | 165 |
| Johnson1985 | rolling line contact shakedown (Melan), residual stresses at 0.50a | (9.6)-(9.8), Fig. 9.3 | 299 |

## 3. Scope and validity
- Elastic isotropic half-spaces, smooth and frictionless surfaces, normal load only, no adhesion. Each
  body is a paraboloid near the first contact with its own principal axes; the two may be turned by any
  angle (Johnson Sec. 4.1). Line contact: plane strain, both bodies straight along the line.
- **Validity (P-02).** The 0.1 limit is P-02 policy (Johnson Sec. 4.2 asks "much smaller than"). Soft
  range, returned in `validity` (`in_range`, `governing`, `ratio`), not refused: for each body, the
  largest semi-axis `a` (line: the half-width `b`) over the smallest finite `|radius|` of THAT body
  (concave radii count, flats are skipped), the larger of the two against `SIZE_RATIO_MAX = 0.1`;
  `governing` is `"a/r1"`, `"a/r2"`, `"b/r1"` or `"b/r2"`. A v criterion outside it is RECORD. This is
  Johnson's condition (iii) (each body); (i) and (ii), against the relative radii, are not checked (up to
  2x lower for two equal balls; OPEN RD-07). With the bodies given as they are, every radius of a
  conforming groove pair enters, the groove radius included; before R1d a pair at an angle had to be given
  as its equivalent body, which hid the radii of both bodies. The groove radius can never set the ratio:
  a positive relative curvature along a concave radius needs a tighter convex radius on the other body,
  so in a groove the ball radius governs. A ball in a groove leaves the range early (6.35 mm ball, groove
  0.52 D_w: near 70 N): whether the per-body ratio sets the range or is only reported is OPEN MG-08
  (José). Fits: `alpha <= 100` (`ALPHA_FIT_MAX`) soft; `alpha < 1` raises (branch of Table 4 not
  implemented). No clamp: `clamp_acted` is always False.
- **Domain errors** raise. From r02: a radius, modulus or Poisson's ratio that is not a number or a pair
  of them (`TypeError`; NumPy scalars are numbers, `bool` is not), `E <= 0` or not finite, `nu` outside
  (-1, 0.5), a load that is not finite (`hertz_full` checks none of them; its own zero-modulus check never
  runs, OPEN RD-08).
  From `hertz_full`, passed through as they are (`ValueError`): a zero radius, a load `<= 0`, a negative
  relative radius (a concave body tighter than the convex one), two flats (conformal), a line contact
  without `line=True` (one relative radius over 1e5 times the other) and `line=True` on a point contact.
- **Range of `hertz_full`:** a relative curvature ratio above about 7.9e4 raises (its root search for
  b/a is bracketed in [1e-5, 1] and loses the sign change, though the true b/a is about 1.4e-3; OPEN
  RC-02, SlipPY), above 1e5 it is a line contact. The R1b solution reached A/B 1e6; nothing within the
  Hamrock-Brewe range (alpha <= 100) is affected. Two bodies that are both more curved along `y` than
  along `x` raised "There is a bug in this program please report" at any angle on SlipPY `local-fixes`
  (RD-03); closed by SlipPY `review-fixes-sr1` 70790ac (the check is now taken modulo `pi`): the pair as given
  and the same pair with one body's axes swapped and `angle_rad + pi/2` both match the exact solution
  (tested, RR-01, 2026-11-30); `alpha_rad` or `beta_rad` of a swapped body counts from its swapped axes. A line contact (`line=True`) always returns
  `a_m = inf`, also where `hertz_full` leaves a finite relative radius above its 1e5 ratio.

## 4. Public API
```python
from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import hertz, hamrock_brewe_fit
hertz(r1_m, r2_m, E_Pa, nu, load, *, angle_rad=0.0, line=False,
      integration_error=1e-6, root_error=ROOT_ERROR) -> HertzResult      # ROOT_ERROR = 1e-12
    # shape, a_m >= b_m, p0_Pa, pm_Pa, delta_m, area_m2, E_star_Pa, Rx_rel_m, Ry_rel_m, R_e_m,
    # alpha_rad, beta_rad, k_n_N_per_m (= 3 F / (2 delta)), validity, raw (the hertz_full dict)
hamrock_brewe_fit(alpha) -> dict      # k, E, F, validity (Eqs (29)-(32))
Validity(in_range, governing, ratio, clamp_acted)   # frozen; dataclasses.asdict for records
```
`hertz` passes its inputs to `hertz_full` as given (only the type, material and load checks of section 3)
and maps the outputs; the mapping is in its docstring. Results are frozen dataclasses. `Validity` is defined
here; an r imports no other r (each defines the same four fields).

**Conventions (those of `hertz_full`).**
- **Bodies.** `r1_m`, `r2_m`: `(R_x, R_y)` of each body in its OWN principal axes, or one number for a body
  of revolution. A radius is **positive for a convex surface, negative for a concave one**, `math.inf` for
  a flat. Do not pre-reduce the pair to an equivalent body against a flat: the result is the same, but the
  per-body validity then sees only the relative radii.
- **Angle.** `angle_rad` is the angle between the `x` axis of body 1 and the `x` axis of body 2; only its
  value modulo `pi` matters (the result is the same for `-angle_rad` and for a swap of the bodies).
- **Semi-axes and orientation.** `a_m >= b_m` (Johnson; before R1d `b` lay along `x`). The major
  semi-axis `a` lies at `alpha_rad` from the `x` axis of body 1 and at `-beta_rad` from the `x` axis of
  body 2, in the sense of `angle_rad` (`alpha_rad + beta_rad = angle_rad` modulo `pi`, Johnson Sec. 4.1),
  as the tests establish against the eigenvectors of the curvature sum. `hertz_full`'s own `alpha`,
  `beta` (in `raw`) are the direction of the largest summed curvature, along `b`; r02 turns them by `pi/2`
  when `Rx_rel_m < Ry_rel_m`, as `hertz_full` does inside its pressure closure (OPEN RD-05: r02's choice).
  `Rx_rel_m <= Ry_rel_m` are `hertz_full`'s `relative_radii`: the smaller along `b`, the larger along `a`,
  not along the `x` axis of a body. RD-04 (SlipPY, closed by SlipPY fix O2): before it,
  `raw["pressure_f"](x, y, transform=1)` and `raw["surface_displacement_b_f"][i](x, y, transform=1)` were
  the mirror image (`y -> -y`) of that body-1 field; now `transform=0` (contact axes), `1` (body 1) and
  `2` (body 2) all agree with it.
- **Load and units.** SI throughout: radii [m], moduli [Pa], load [N] for a point contact or [N/m]
  with `line=True`. `E_Pa`, `nu`: one number for both bodies or `(body 1, body 2)`.
- **Tolerances.** `integration_error = 1e-6` (SlipPY's default; `hertz_full` uses it in its root function
  only, OPEN RD-09) and `root_error = ROOT_ERROR = 1e-12` (SlipPY's default 1e-6 leaves up to 6.5e-8
  relative on a, b, p0, delta; 1e-12 leaves 6e-12: OPEN RC-01).

Stress fields (tension positive, Pa; x across the line / radial, z depth > 0):
```python
line_stresses(result, x_m, z_m, nu) -> dict             # s_xx, s_yy = nu (s_xx + s_zz), s_zz, tau_xz, s1, s2, s3,
                                                        # tau_max = (s1 - s3)/2, vm   (result.shape == "line")
sphere_axis_stresses(result, z_m, body=1) -> dict       # s_r = s_theta, s_z, tau_max, vm   ("sphere")
sphere_surface_stresses(result, r_m, body=1) -> dict    # s_r, s_theta, s_z for r <= a      ("sphere")
```

First yield and shakedown (dimensionless; `k` shear yield stress, `Y` tensile yield stress; on the axis of
symmetry, where Johnson Sec. 6.1 places the maximum):
```python
first_yield(result, criterion, *, nu=None, body=1) -> dict  # criterion "tresca" | "von_mises" | "reduced";
    # peak_over_p0 (max equivalent shear / p0), p0_Y_over_k, p0_Y_over_Y, z_Y_over_a; nu for a line only
load_at_first_yield(p0_Y_Pa, R_m, E_star_Pa, *, line) -> float   # (6.7) [N/m] line, (6.10) [N] circle
shakedown_limit(result) -> dict   # line: tau_zx_max_over_p0, p0_S_over_k, x_over_a, z_over_a, sx_r_over_p0
```

### Inputs by hand and from AxisForge
Every row: SI, radii signed as above. AxisForge gives mm and MPa: the caller multiplies radii by 1e-3
and moduli (`e1`, `e2` on a bearing assembled with ISO/TS 16281 contact) by 1e6.

| Contact | `r1_m` | `r2_m` | `angle_rad` | `line` | `load` |
|---|---|---|---|---|---|
| ball on a flat | `R` | `inf` | 0 | False | `F` [N] |
| two balls | `R1` | `R2` | 0 | False | `F` |
| crossed cylinders | `(R1, inf)` | `(R2, inf)` | the angle between their axes (90 deg with equal R: a sphere R on a flat) | False; True only at 0 | `F`; `w` [N/m] at 0 |
| ball in a groove, `x` along rolling | `R_ball` | `(R_race, -R_groove)`, `R_race > 0` inner, `< 0` outer | 0 | False | `F` |
| same, groove axes in the other order | `R_ball` | `(-R_groove, R_race)` | 0 (same contact, `alpha_rad` turned by `pi/2`) | False | `F` |
| gear flanks, spur (`CylindricalFamily.pair_values_at`) | `(rho1_t_mm * 1e-3, inf)` | `(rho2_t_mm * 1e-3, inf)`, negative on an internal ring | 0 | True | normal load per unit length of contact line [N/m]: `F_bn / (l_sum_mm * 1e-3)` (`load_sharing`; one pair: `F_bn / b`) |
| gear flanks, helical | `(rho1_n_mm * 1e-3, inf)` | `(rho2_n_mm * 1e-3, inf)`, normal plane, `rho_t / cos(beta_b)` | 0 | True | `F_bn / (l_sum_mm * 1e-3)`, the bridge's L0 (D-0035); OPEN RD-06 |
| ball bearing (`DeepGrooveBallFamily`, `AngularContactFamily`) | `r_rolling_el[0] * 1e-3` = `Dw / 2` | inner `(r_inner[0], r_inner[1]) * 1e-3` = `(r_bx_inner, -ri)`; outer `(-r_outer[0], r_outer[1]) * 1e-3` = `(-r_bx_outer, -re)` | 0 | False | `Q_j` [N] |
| cylindrical roller bearing (`CylindricalRollerFamily`) | `(r_rolling_el[0] * 1e-3, inf)` = `(Dwe / 2, inf)` | inner `(r_inner[0] * 1e-3, inf)`; outer `(-r_outer[0] * 1e-3, inf)` | 0 | True | `Q_j / (Lwe * 1e-3)` [N/m]; per lamina `q_jk / (Lwe * 1e-3 / n_s)` |

AxisForge keys: `pair_values_at` returns `rho1_t_mm`, `rho2_t_mm` (transverse plane), `rho1_n_mm`,
`rho2_n_mm` (plane normal to the contact line), `rho_red_t_mm`, `rho_red_n_mm`, `g_y_mm` [mm], signed (the
concave flank of a ring negative, D-0010 item 8); `load_sharing(pair, g_y)` returns `share`, `l_mm`,
`l_sum_mm`, `n_pairs`. A bearing carries `r_rolling_el`, `r_inner`, `r_outer` [mm] from
`BallBearingGeometry` / `CylindricalRollerBearingGeometry`: `r_by_*` is already negative (concave groove),
but **`r_bx_outer` is a positive magnitude**: the caller puts the minus sign of the concave outer raceway
(as the library's `bearing_contacts` does, `studies.methods.l100_dry_contact`). The ball rows cover the deep-groove and
angular-contact families only (a thrust ball bearing stores `r_inner = [inf, r_by]`). The rolling radii are
at `alpha_0` (the bridge evaluates them at `alpha_j`, SB-48). Helical: OPEN RD-06. The ball-in-groove rows
are checked in the tests (both axis orders; the Hamrock-Brewe Table 2 rows as a ball in a straight groove).

## 5. Data
`published/hamrock_brewe_1983_t1_t2.csv`: the 549 rows of HamrockBrewe1983 Tables 1-2 (exact,
fitted and percent-error columns, 26 values of alpha, and the parameters E' = 2.1972e7 N/cm^2,
F = 4.448 N, R_x = 1.0 cm), moved unchanged from `v100_dry_contact/v102_hertz_ellipse/reference_values.csv`
(schema of that file; `case_id` still `V-DRY-02`; one file for both tables as structure_proposal B.4, not
one per table as B.1: OPEN MG-03). Notes in the rows: the printed percent error is
(z - z_bar) 100 / z, opposite in sign to Eq. (33); several Table 1 cells were read from the image
(OCR prints 1 for 4).
Rounding: Table 2 `sigma_max_bar` at alpha 1.25 is printed 0.440e+05 N/cm^2, Eqs (13)-(17) with the
fits give 0.439499e+05 (0.0003 % below the rounding boundary 0.4395e+05): checked to one unit of the last digit.
Not held: Table 5 and the 0.01 <= alpha < 1 branch.

`published/johnson1985_line_subsurface.csv`: Johnson 1985 Appendix 4 tables 1-3 (normal pressure, 3 x 64
values) and the maxima of (4.47), Table 4.1 and Sec. 9.2(b), copied unchanged from the tag `studies-pre-sweep`
(`v100_dry_contact/v101_hertz_line_subsurface/reference_values.csv`, rows V-SUB-02, read from the page images).

`published/johnson1985_first_yield.csv` (2026-11-30): Johnson 1985 (6.4)-(6.10) and (9.7)-(9.8), rows DC-001..005,
DC-007 of the reference-harvest catalogue, values copied from `reference_harvest/test_data/Johnson1985_test_data_dry_contact.csv`
(read from the rendered pages 154-155, 289; book page = PDF page - 10), same schema as the file above.

## 6. Criteria (`tests/test_r02.py`)
| ID | Quantity | Role | Tolerance |
|---|---|---|---|
| C1 | Table 1 exact k, F, E (26 alpha) from `hertz` | published | half a unit of the last printed digit |
| C2 | Table 1 fitted k, F, E from `hamrock_brewe_fit` | published | same |
| C3 | Table 2 exact D_y, D_x, sigma_max, delta, as the equivalent body on a flat and (R1d) as a ball in a straight conforming groove (25 alpha > 1) | published | same |
| C4 | Table 2 simplified columns, Eqs (13)-(17) with the fits | published | same (one unit at C3's one cell, section 5) |
| C5 | Eqs (13)-(17) with r02's own k, E, F give its a, b, p0, delta | identity | rel 1e-10 |
| C6 | crossed cylinders R 10 / 10 mm at 45 deg, steel, 100 N, as two bodies at 45 deg and as the principal relative radii: p0 1178.488 MPa, b 0.112690 mm, delta 2.97689 um (cowork artifact A10) | reference | half a unit of the last printed digit |
| C7 | line R 10 / 20 mm, 1e5 N/m: p0 742.240 MPa (A10); a line without `line=True` and `line=True` on a point raise | reference | same |
| C8 | the sphere on a flat, a, p0, delta, area; equal cylinders crossed at 90 deg are a sphere R on a flat | closed form | rel 1e-12 |
| C9 | invariances: body swap, angle -> -angle, angle -> angle + pi; the groove in either axis order; a concave radius is the equivalent convex body 1/R_ball - 1/abs(R) | identity | rel 1e-12 / 1e-14 |
| C10 | load tie F = (2/3) pi a b p0, pm, k_n against a finite difference | identity | rel 1e-12 / 1e-7 |
| C11 | Boussinesq: the pressure closes the gap at four points | self-check | rel 1e-8 |
| C12 | line: Johnson (4.43)-(4.45), both forms of p0, pm | closed form | rel 1e-12 |
| C13 | domain and type errors raise (hertz_full's pass through); both bodies more curved along y at three angles, as given and with the swapped axes, match the exact helper (RD-03 closed by SlipPY 70790ac); a line has `a_m = inf` (line along x, ratio above 1e5); the per-body size ratio is a record | validity | exact / rel 1e-10 |
| C14 | `hertz` (`hertz_full`) against the exact solution of the tests (own curvature-tensor sum, Carlson `R_D`), a, b, p0, delta, 19 contacts (12 of R1c at angle 0, 5 at an angle, 2 in a groove); `Rx_rel`, `Ry_rel`, `R_e` against the eigenvalues | check of `hertz_full` | rel 1e-10 (reached 6.0e-12) / 1e-12 |
| C15 | orientation: `alpha_rad`, `-beta_rad` on the eigenvector of the smaller relative curvature (8 contacts); `raw["pressure_f"]` axes for transform 0, 1, 2 (RD-04 closed by SlipPY fix O2) | check of `hertz_full` | 1e-12 / 1e-4 (angle grid) |

Stress fields (`tests/test_r101_stresses.py`, 2026-11-29), `LINE` = the C7 rollers, `BALL` = 12.7 mm on a flat, 500 N:
| ID | Quantity | Tolerance |
|---|---|---|
| S1 | App. 4 tables 1-3 at +x and -x (192 x 2 points); tau_xz odd in x | half a unit of the last printed digit; **3 printed values XFAIL** (table 1 z/a 0.2, x/a 0.4: 0.591 vs 0.59164; table 1 z/a 2.0, x/a 0.4: 0.034 vs 0.03452; table 2 z/a 0.6, x/a 0.2: 0.834 vs 0.83476; finding RR-11) |
| S2 | (tau1)max on the axis = 0.300 p0, at hertz_full's own Deeg depth; the printed depths 0.78 a / 0.785 b are **XFAIL** (closed form 0.786 b) | half a unit / 2e-5 |
| S3 | max tau_zx = 0.25 p0 at (0.87 a, 0.50 a); the mirror point has the opposite sign (SR1a-12) | half a unit (+ grid step) |
| S4 | surface: s_zz = s_xx = -p(x) | 1e-6 p0 |
| S5 | circle axis: tau_max 0.31 p0 at 0.48 a (nu 0.3); s_z -> -p0, s_r -> -(1 + 2 nu) p0 / 2 at z -> 0 | half a unit; rel 1e-6 |
| S6 | circle surface: centre -(1 + 2 nu) p0 / 2 (SR1a-21); r = a: s_r = -s_theta = (1 - 2 nu) p0 / 3 | rel 1e-12 |

First yield and shakedown (`tests/test_r101_yield.py`, 2026-11-30, plan `refs_p1_plan/items.md` item 9, decision D13;
fixed before the first run). Same `LINE` and `BALL`, nu = 0.3; data `published/johnson1985_first_yield.csv`.
Johnson's `a` is the half-width `b_m` of a line and the radius `a_m` of a circle.
| ID | Row | Quantity | Tolerance |
|---|---|---|---|
| Y1 | DC-001 | line, Tresca (6.2), (6.4): (p0)Y = 3.3k = 1.67Y | half a unit of the last printed digit |
| Y2 | DC-002 | line, von Mises (6.1), (6.5): J2max = 0.104 p0^2 at z = 0.70a; (p0)Y = 3.1k = 1.79Y | half a unit |
| Y3 | DC-003 | line, reduced stress (6.3), (6.6): max abs(s_i - s_mean) = 0.37 p0 at z = 0.67a; (p0)Y = 2.7k = 1.80Y | half a unit |
| Y4a | DC-004 | circle axis (3.45), (6.8): abs(s_z - s_r)max = 0.62 p0 at z = 0.48a | half a unit (D13) |
| Y4b | DC-004 | circle (6.8), (6.9): (p0)Y = 1.60Y (Tresca and von Mises); also 3.2k (Tresca), 2.8k (von Mises) | **RECORD** (1/0.62 = 1.613Y; the rounding chain 0.31 -> 3.2k -> 1.60Y is not proven, finding F4) |
| Y5 | DC-005 | load at first yield (6.7) line, (6.10) circle: `hertz` at P_Y gives p0 = (p0)Y | rel 1e-12 |
| K1 | DC-007 | line shakedown (9.6), (9.7): (p0)S = 4.00k (max tau_zx = k) | half a unit |
| K2 | DC-007 | residual stresses at z = 0.50a (9.8): (s_x)r = -0.134 p0, (s_y)r = -0.213 p0 | **RECORD** (printed only, nu-dependent; (s_x)r = s_z - s_x of (9.6) at the point of max tau_zx is recorded beside it, (s_y)r has no formula on the page) |

Result (first run, 2026-11-30): MISS of Y3 (p0)Y/Y, printed 1.80Y, computed 1.8105Y (2.1 half units), strict XFAIL; hypothesis, not a finding: the rounding chain 2.7k / 1.5.

Not here: DC-006 (ellipse, text only: no ellipse stress closure in `hertz_full`); DC-008/009 (tangential, v108);
the **sliding** rows DC-010, DC-011 (T1 surface stresses (7.8) against App. 4 tangential tables, T2 Hamilton tension
0.555 / 0.978 vs Johnson p. 210 0.5 / 1.0) are **priority 2, with r103** (decision D4; D-0036 amendment (d):
tangential traction later).

## 7. Depends on
SlipPY `slippy.contact.hertz.hertz_full` (branch `review-fixes-sr1`, commit `e68f95d` since 2026-11-29: the RD-03 test
and the stress closures need it; before: `local-fixes` `df5916c`; `pip install -e ..\slippy`)
and the standard library; the tests also use NumPy and SciPy. Nothing in `studies/`, AxisForge or the bridge
(rule 13, checked by `tests/test_imports.py` with its allow-list); the AxisForge names of section 4 are
documentation only. Blockers: none.

## 8. How to run
```bat
python -m pytest studies\references\r_analytical\r100_dry_contact\r101_hertz_contact
```
No `study.py` and no `results/` (SQ-08): the tests against the published tables are the case.
