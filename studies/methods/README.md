# studies/methods: the function library of the v and s cases

Functions that several cases need to drive SlipPY (and, later, the lubrication step), imported by v and s cases
like `studies/outputs` (José 2026-12-01, D1, D2 of the no-bridge review). This file is the one text on how the
thesis uses SlipPY; the code says the rest in its docstrings.

```
studies/methods/
    l100_dry_contact/    elements.py (ElementContact, contact_of, bearing_contacts, gear_contacts),
                         hertz_tools.py (hertz, half_extents, pressure_field), grid.py (Grid, SPAN_X_0),
                         surfaces.py (Solid, surface_pair), static.py (Kinematics, solve, StaticResult, commits)
    l300_lubrication/    lubricant.py (slippy_lubricant), ehl.py (solve_ehl, EhlResult, REYNOLDS, SPAN_EHL, node_scale, write_field, read_field)
    tests/               tests of the library (builders and fixtures: tests/cases/contacts.py)
```
`common/` does not exist yet (when a second level needs a function of it: `commits` stays public in `static.py`, LD-6).

## 1. What the library does and does not do
- It does: read what AxisForge does not carry into a contact (`bearing_contacts`, `gear_contacts`: the load, the
  elastic constants and the labels of an element beside AxisForge's `Contact` geometry; `ElementContact` holds them),
  Hertz of a contact (`hertz(geometry, load, materials)`, the one wrapper over r101 `hertz`, with the
  ellipse and its pressure on a turned frame; it refuses the SlipPY dead zone `0 < kappa_min/kappa_max < 1.3e-5`), the grid around a contact and the arguments of the SlipPY step
  (`Grid`), the two SlipPY surfaces of a contact (`surface_pair`), one static BEM solve measured against Hertz
  (`solve`) and its flat record (`StaticResult.record`, written to CSV by `axisforge.outputs._format`).
- It does not: build the geometry of a contact (AxisForge: `family.contact_surfaces`, `family.flank_surfaces`,
  `Contact`), judge a result (a case's `check.py`), draw (`studies/outputs`).
- Hertz precision: the wrapper gives r101 `root_error = 1e-6` (SlipPY's default, `hertz_tools.ROOT_ERROR`), not
  r101's own 1e-12: a, b, p0 and delta then carry up to 6.5e-8 relative (RC-01). Changing it is one line and
  needs its own run (it moves every Hertz value of every case).
- Layer law (`tests/test_imports.py`): the library imports AxisForge, SlipPY, `numerical_solvers`
  and no case, except r101 from `hertz_tools.py` (the dry-contact v and s cases get Hertz from
  the library; s001 keeps its ruled direct use of r101, `S_USES_R`) and r301 from `l300_lubrication/ehl.py` (only
  `film_scalings`, the one definition of `H = h R_x / a^2`; LD-5 granted the edge for a Moes initial guess, F34, not
  written: the solve starts from the Hertz pressure and zero approach); v and s cases import it; an r case does not.
- Units: SI (m, Pa, N; a line load in N/m) for the solve. AxisForge's geometry stays in mm (`MM = 1e-3` in `hertz_tools.py`); the one
  conversion is in `hertz`, `surface_pair` and `bearing_contacts` / `gear_contacts` (loads and E to SI); a case that needs a radius in m
  reads `MM / geometry.kappa_max`.

## 2. Axes and signs
- **Array axis 0 = grid x.** `Grid.X` varies along axis 0, `Grid.Y` along axis 1. Grid x is at `Grid.angle` from the
  rolling direction (contact x); `angle = 0`, the default, puts rolling on axis 0. SlipPY calls array axis 0 "y".
- SlipPY sub-models take `'x'` = array axis 1 (R-156); the Reynolds solver differences the gap along axis 0, so the
  entrainment must lie along +axis 0 (pitfall G3; nothing in `l100` has a direction in the plane).
- Heights given to SlipPY are positive toward the other body: each body is `-sag` with the apex at 0
  (`surface_pair`); the gap is `-(z1 + z2)`, shifted by SlipPY to a minimum of 0.
- `psi` (direction of the minor semi-axis `b`) is measured from contact x, positive toward y, whatever the grid
  angle; the measured `a`, `b` are intrinsic.

## 3. Smooth and rough surfaces
**Decision (José, 2026-11-29 12:00):** no rough-surface code is carried here. SlipPY's surface classes are used
as they are; code that only re-wraps them changes nothing and was removed (commit `beb0cf5`; the earlier package
`contact/roughness/` (`macro`, `micro`), superseded since 2026-11-01, is in the git history). The smooth geometry of a contact
comes from AxisForge (`Contact`, `Body.profile`) through `surface_pair` and `solve` (this library); a study adds the rough heights itself.

### Units and axes
SI (m, Pa, N). One grid spacing `dx = dy` for every surface of a model (SlipPY `Surface.grid_spacing` is a scalar).
Array axis 0 = SlipPY "y" = the rolling direction.

### Build a rough height field
```python
import numpy as np
import slippy.surface as s

np.random.seed(1)          # SlipPY draws from numpy's global state (SR1b-45/46): seed before every draw
hs = s.HurstFractalSurface(0.2e-6, 0.8, 2 * np.pi / 20e-6, grid_spacing=dx, shape=(256, 256), generate=True)
z = hs.profile             # m, periodic; use even shapes (odd sizes grow by one)

gen = s.RandomFilterSurface(target_acf=s.ACF('exp', 0.2e-6, 10e-6, 10e-6), grid_spacing=dx)
gen.linear_transform(filter_shape=(41, 41), symmetric=True)
np.random.seed(1)
z = gen.discretise((256, 256), periodic=True, create_new=True).profile

measured = s.Surface(file_name='scan.txt', grid_spacing=dx)   # level it with your own plane fit (SR1b-13)
```
Sources: `slippy/surface/FFTBased.py:184, 249, 265`; `Random.py:306, 388, 411, 775`; `ACF_class.py:88`;
`Surface_class.py:1227, 1312`.

### Put it in a contact
Add the heights to the smooth profile of the same body on the same grid and build ONE `Surface`:
`s.Surface(profile=z_smooth + z, grid_spacing=dx)`, material `c.Elastic(name, {"E": E, "v": nu}, ...)`
(`slippy/core/elastic_material.py:89`); then `c.ContactModel(name, surface_1, surface_2)`, `c.StaticStep(...)`,
`model.solve()` (`slippy/contact/models.py:19, 191`; `static_step.py:28`). Do not add two `Surface` objects with
different spacings (`Surface.__add__` resamples and crops). Periodic patch (`method='rey'`, `mean_gap` control): both
materials `zero_frequency_value=0` and `periodic_axes=(True, True)` (`_step_utils.py:143-144, 352-355`); read the real
contact area from `contact_nodes`, not from `loads_z > 0`.

### Rules for studies (until the items below are fixed)
- Spatial influence-matrix path (`use_frequency_domain=False`, SR1a-02) unless the case is periodic.
- `dx = dy` unless SR1a-27 is checked for the component used: the SR1a-27 patch is applied on SlipPY
  `review-fixes-sr1` (70790ac) and its check PASSES there for `K_zz`; the other components still raise on non-square
  cells.
- Reynolds steps: `time_step = 0` until K2 / SRF-01 is fixed.
- A step with a sub-model: SRF-06 makes the data check raise; use `model.solve(skip_data_check=True)` and say so.
- Set `NUMBA_CACHE_DIR` before importing slippy if the SlipPY tree must stay clean (SR1b-O5).
- Do not use the `SubsurfaceStress` sub-model (R-727, Q-03); subsurface fields come from
  `slippy.jose.stresses.subsurface_stress` (verified by v108).
- Record the SlipPY commit of every run (`review-fixes-sr1` is not merged into `local-fixes` yet).

### SlipPY pitfalls on `review-fixes-sr1` (e68f95d)
| id | what | status, what to do |
|---|---|---|
| SR1b-11 | `set_moments` kurtosis bias (non-Gaussian heights) | OPEN (patch reverted, SRF-03): Gaussian heights only |
| SR1b-31 | `roughness()` 'sz' returns an array, 'sci' raises IndexError | OPEN (SRF-04): avoid 'sz', 'sci' |
| SR1b-33 | `low_pass_filter` kernel centred on the corner: shifted output | OPEN (SRF-05): do not use; band-limit by FFT yourself |
| SR1b-09 | `get_psd` convention (fft2 of the ACF, no dx^2, no 1/4 pi^2) vs Persson C in `HurstFractalSurface.psd` | OPEN (decision O7): never compare the two directly |
| SR1b-13 | `subtract_polynomial(order=1)` removes a bilinear surface, not the least-squares plane | OPEN (O8): own plane fit |
| SR1b-32 | masks mean keep or drop depending on the function; `find_summits` writes NaN into its input | OPEN (O10): no masks |
| SR1b-35 | `ProbFreqSurface` not normalised, no Hermitian symmetry | OPEN (O12): do not use |
| SR1b-55 | `HurstFractalSurface` has no short-wavelength cut-off q_s | OPEN: dx is the cut-off, or band-limit |
| SR1b-45/46 | random draws from the global numpy state | OPEN: seed before every `discretise` |
| SRF-06 | step data check raises with any sub-model | OPEN: `skip_data_check=True` |
| SR1b-O5 | numba writes cache files into `slippy/surface/__pycache__` | OPEN decision: `NUMBA_CACHE_DIR` |
| K2 / SRF-01 | Reynolds result depends on `time_step` | NOT FIXED: `time_step = 0` |
| SR1a-27 | spatial kernel with dx != dy | FIXED 70790ac for K_zz (check PASS); other components raise on non-square cells |
| SR1b-23, -24, -26 | Hurst transpose; `interpolate` returned z.T; `fir_filter` complex sqrt | FIXED 67c1b31 |
| SR1b-03, -08, -10, -12, -25, -27..-30, -39, -40 | wear rounding, Sal / Str, ACF lag, docstrings, fits | FIXED 67c1b31 |

## 4. Static step (`l100_dry_contact`)
- **Load control**, one of three (`Grid.step_args`, `solve`): nothing given: `normal_load = contact.load` (the one
  source of the load; a caller's `normal_load` is refused); `interference` [m] (rigid approach, solved by BCCG, the
  load is an output and the Hertz reference is taken at the load found); `mean_gap` [m] (SlipPY `method="rey"`
  only, see G6).
- **Line contact = one period** of an infinite strip, periodic along array axis 1: `periodic_geometry=True`,
  `periodic_axes=(False, True)`, load = load per unit length x period `n_y h` (set in `Grid.step_args`, the one
  place). The approach of a line is not defined locally (Johnson 1985, 4.2(c)): `delta` is nan.
- **Kernel**: `use_frequency_domain=True` (SlipPY default) repeats the load every twice the domain on a
  non-periodic axis (G15: check `margin_ok`, and the domain in every study); `False` is the Boussinesq kernel in
  space, no images, refused for a line (G5).
- **Offsets** `off_set_x`, `off_set_y` are SlipPY's, passed through; on a non-periodic geometry SlipPY returns only
  the overlap of the two surfaces and `solve` refuses the smaller field (G9).
- **Measures**: `p0` the maximum, `b` along `psi` and `a` across it on cuts through the peak (edge extrapolated
  below one node), loaded = `p > THRESHOLD_REL p0` (G18), the load `sum p h^2`.

## 5. EHL step (`l300_lubrication/ehl.py`)
- **What it solves**: the steady, smooth, isothermal, Newtonian EHL problem of one contact, load control, at a mean
  entrainment speed `u_mean` (SlipPY `rolling_speed`, the mean `(u1 + u2) / 2`, never the sum). `solve_ehl` builds the
  surfaces (`surface_pair`), the lubricant (`slippy_lubricant`), the `UnifiedReynoldsSolver` and one `IterSemiSystem`
  step with `time_step = 0` (the transient term is wrong before K2, E9) and `no_time=True`, and returns an
  `EhlResult` (pressure, film, `h_c` at the node `X = Y = 0`, `h_min` and its position, `p_max`, `H = h R_x / a^2`,
  load error, convergence, inlet reach) with `record()` for a CSV.
- **Grid**: rolling along array axis 0 toward +x, the inlet on the low index. `Grid.around(..., span_x=SPAN_EHL)`
  with `SPAN_EHL = (4.5, 1.5)` half-widths (Venner and Bos 1994 p. 159); the origin is a node but not `n_x // 2`, so the
  dry solve refuses such a grid (`Grid.step_args`). `h` is a power of two in metres (G1): a case that must match the
  grid of a published table picks the free length scale (`R_x`) so that its `dX` is dyadic: `node_scale(n_x, span_x)`
  returns the dyadic `h` and the half-width `a` (`a / h` just under `(n_x - 1) / (inlet + outlet)`) that give exactly `n_x`
  nodes; the case scales its radius (and load, at fixed `M`) by `a` over the Hertz half-width of a trial contact.
- **Settings** (`REYNOLDS`, every one passed to SlipPY and written to the record, E6): `rtol_pressure = rtol_interference
  = 1e-6`, `relaxation_factor = 0.05`, `max_it_pressure = 30000`, `sweep_direction = "backward"`,
  `unified_threshold = 0.47e-9`. SlipPY's cap of 5000 pressure iterations is too few on the judged grids, and it is the
  only iteration limit read (`max_it_interference` is stored and never read, LP-02); `rtol 1e-5` stops a line film
  too thin (4.3 % at 449 x 16 nodes), at `1e-6` it is 1.6 % below the book (LP-13). A case that changes a setting says so in its README.
- **Influence matrix**: a point contact uses the spatial kernel (`use_frequency_domain=False`, no image loads, SR1a-02);
  a line is one period of a strip with the frequency kernel and the Reynolds solver periodic along y, all three flags
  set from `contact.geometry.line` (E4, E8). The load of a line is its load per unit length times the period.
- **Non-convergence** does not raise in SlipPY (E3): `solve_ehl` raises `RuntimeError` by default;
  `on_fail="record"` returns the result with `converged = False` (the baseline runs use it, so as-is behaviour is kept).
- **SlipPY quirks handled**: the model is solved with `skip_data_check=True` (the data check raises with any
  sub-model, E13); `no_update_warning=False` (a single steady step); SlipPY prints its iteration log to
  `<name>.log`, which is read for the iteration count; the model log and `.sar/.sdb` files go to `output_dir`.
- **Not handled here**: transient and moving surfaces (K2), a rough surface (the roughness is the case's, built before
  the grid), a contact entraining toward -x (refused: mirror it, E10), a contact ellipse off the grid axes (`psi` not 0
  or `pi/2`, refused: `a_x` is the half-width only on the principal axes; v302), sub-models on an EHL state (G3).

## 6. Lubricant coupling (`l300_lubrication/lubricant.py`)
- `slippy_lubricant(viscosity, density, eta_ref, rho_ref, name=...)` takes the laws as functions of the dimensional
  pressure (SlipPY `roelands`, `dowson_higginson`, or a closure over an AxisForge `Oil`) returning Pa s and kg/m^3,
  and gives SlipPY `nd_viscosity = eta / eta_ref`, `nd_density = rho / rho_ref` through `nd_from_dimensional`, with the
  pressure clipped at 0. The reference is the law's value at `p = 0` and is the same `eta_ref` the solver gets (E2).
- SlipPY's `nd_roelands` / `nd_dowson_higginson` are not used: they carry a second Hertz pressure and a second `eta_0`
  (SR1a-03). They are refused (they cannot be called with `pressure=`, or give about 1 at `p = 0`).
- Units are SI: SlipPY's Roelands constant 9.67 holds for Pa s and its Dowson-Higginson constants for Pa (E12). The
  constants of the published cases (Venner and Bos: `0.59e9` Pa, `1.34`) are the case's, passed through its law object;
  the library chooses none.

## 7. Pitfalls of SlipPY and where each is checked
A pitfall that a wrong call hits silently has a check in code; one that raises loudly has text only (José
2026-12-01, D10).

| id | pitfall | silent? | checked where |
|---|---|---|---|
| G1 | grid spacing must be a power of two (SlipPY node count, R-049) | no: shape error | `Grid.__post_init__`; `test_grid_spacing_is_dyadic_and_never_coarser`, `test_hand_built_grid_is_checked` |
| G2 | one spacing for both axes, X on array axis 0 | yes | `Grid.__post_init__`; `test_hand_built_grid_is_checked` |
| G3 | entrainment along +axis 0; sub-model `'x'` = axis 1 (R-156) | yes | `solve_ehl` calls no sub-model and takes the entrainment as `u_mean > 0` (E10); section 2 |
| G4 | a line contact is one period: periodic flags and load x period | yes | `Grid.step_args`; `test_step_args_refuses_a_non_periodic_line`, `test_step_args_line_with_interference_keeps_the_periodic_flags` |
| G5 | line contact with the spatial kernel (p0 +20 %) | yes | `surface_pair` refuses; `test_line_contact_refuses_the_spatial_kernel` |
| G6 | `mean_gap` needs `method="rey"`, which needs a zero zero-frequency term (SB-61) | no: SlipPY raises | text (section 4); `slippy/contact/static_step.py:143-147`, `_step_utils.py:352-355` |
| G7 | material and model names are process-wide (a second model overwrites) | yes | counter `_ids` in `static.py`; `test_two_solves_in_one_process_have_distinct_slippy_names` |
| G8 | `slippy.OUTPUT_DIR` is a global set by `ContactModel(output_dir=)` (R-088, R-511) | yes | saved and restored in `solve`; `test_solve_restores_slippy_output_dir` |
| G9 | an offset on a non-periodic geometry returns the overlap only | no: shape check | `solve` refuses the field; `test_offset_of_the_surfaces_reaches_slippy` |
| G10 | `interference <= 0`: no node in contact, results never set (SB-62) | no: TypeError | text; `slippy/contact/_step_utils.py:190` |
| G11 | `hertz_full` angle branch (R-534) | fixed in SlipPY 70790ac | text: an axisymmetric pair with `angle != 0` raises, pass 0; `hertz_tools.hertz` passes the equivalent body at angle 0 |
| G12 | `pressure_f` of `hertz_full`: frame and mirror at `transform=1` (R-827) | fixed by SlipPY fix O2 | own field: `hertz_tools.pressure_field`; `test_hertz_pressure_on_a_rotated_ellipse`, `test_profiles_and_hertz_on_a_turned_grid` |
| G13 | `hertz_full` fails below `kappa_min/kappa_max = 1.3e-5` | no: raises | `hertz_tools.hertz` (dead zone refused before r101 / SlipPY, G5); a duck-typed geometry in `test_hertz_refuses_the_slippy_dead_zone`. AxisForge `Contact` itself raises on it first: issue CG5-01 |
| G14 | `nu = 0.5` not checked by `Elastic` | yes | `surfaces.Solid` (`0 < nu < 0.5`); `test_bad_material_raises` |
| G15 | frequency-domain kernel: images of the load (R-509), error not monotonic in the domain | yes | `margin_ok` of `solve` (grid x only); `test_short_domain_is_flagged`; section 4 |
| G16 | `SubsurfaceStress` sub-model: `dx = dy`, holds every depth (R-727) | partly | not used: `slippy.jose.stresses.subsurface_stress` (`slippy/jose/README.md`; verified by v108) |
| G17 | stress axis map (SlipPY `'x'` = array axis 1) | yes | `slippy.jose.stresses` uses SlipPY names; a case with other axes maps them in one named place (v108 `check.SLIPPY_COMPONENT`) |
| G18 | threshold of a loaded node in the measures (R-889) | - | `THRESHOLD_REL` in `static.py`; `test_measure_on_the_hertz_field_along_psi` |
| E1 | solver and surface grid spacing are two inputs | yes | `solve_ehl` passes `grid.h` to both and compares them |
| E2 | `p_h` and `eta_0` duplicated between the `nd_*` closures and the solver (SR1a-03) | yes | `slippy_lubricant`: laws of the dimensional pressure over one `eta_ref`; `test_a_slippy_nd_closure_is_refused`, `test_reference_must_be_the_value_at_ambient_pressure` |
| E3 | non-convergence does not raise (SR1a-38) | yes | `solve_ehl(on_fail="raise")`; `test_non_convergence_raises_by_default_and_is_recorded_on_request` |
| E4 | Reynolds periodicity and the step's two periodic flags are three flags | yes | one argument, `contact.geometry.line`; `test_line_strip_is_periodic_along_y` |
| E5 | P = 0 on the domain edge, a short inlet starves the film | yes | `SPAN_EHL`; `inlet_reach` recorded, a warning above 1e-3; `test_a_short_inlet_is_reported`; v304 G3 |
| E6 | stale SlipPY defaults, undocumented `relaxation_factor` | yes | every setting from `REYNOLDS`, in the record; `test_the_record_is_scalar_and_carries_the_settings_and_commits` |
| E7 | `nd_interference` provides mismatch | no (verified 2026-12-02: the state holds `interference`) | text |
| E8 | influence-matrix path: spatial for a point, frequency for a periodic line | yes | set from `contact.geometry.line`; `surface_pair` refuses the line with the spatial kernel (G5) |
| E9 | transient term wrong (K2, SR1a-01); solver `time_step` independent of the step (SR1a-19) | yes | `time_step = 0` forced; `test_inputs_that_would_pass_silently_are_refused` |
| E10 | entrainment toward +axis 0 only; scalar mean speed `> 0` | partly | `u_mean_m_per_s > 0`; a contact with `entrainment_sign_x != 1` refused; `test_a_contact_entraining_toward_minus_x_is_refused` |
| E11 | a dimensional closure registered as `nd_viscosity` is taken as `eta_bar` (SR1a-17); a negative pressure iterate | yes | `slippy_lubricant` registers only its own closures, clipped at 0; `test_negative_pressure_is_clipped_to_zero` |
| E12 | SlipPY lubricant constants are locked to SI (SR1a-14) | yes | laws must be finite and positive at 1 GPa, `solve_ehl` refuses `p_h < 1e6` Pa; `test_a_law_in_the_wrong_units_is_refused`, `test_a_hertz_pressure_in_the_wrong_units_is_refused` |
| E13 | `data_check` raises with any sub-model (SRF-06) | no: raises | `solve(skip_data_check=True)`; text |
| LP-01 | the default `max_it_pressure` 5000 is too few on the judged cases (film 22 x or -72 % within the cap) | yes without E3 | `REYNOLDS["max_it_pressure"] = 30000` and E3 |
| LP-02 | `max_it_interference` is stored and never read | yes | not offered; text |
| LP-03, LP-04 | interference gain fixed at 0.1 of the load error (SR1a-39); class-level lists shared by all `IterSemiSystem` (dead branch) | no effect at convergence / today | text |
| LP-06 | a periodic strip with `FlatSurface()` raises | no: raises | `surface_pair` builds two discretised surfaces |
| LP-13 | `rtol 1e-5` stops a line film too thin (4.3 % at 449 x 16) | yes | `REYNOLDS` 1e-6, stated in each judged case README |

## 8. For more
SlipPY itself (`slippy/contact/static_step.py`, `_step_utils.py`, `_model_utils.py`, `slippy/core/`), at the line
numbers the docstrings give; AxisForge README "Conventions" for its axes and signs.
