# Rough surfaces: use SlipPY directly

**Decision (José, 2026-11-29 12:00):** the bridge carries no rough-surface code. SlipPY's surface classes are used
as they are; code that only re-wraps them changes nothing and was removed (commit `beb0cf5`, which added this
file; the earlier package `contact/roughness/` (`macro`, `micro`), superseded since 2026-11-01, is in the git history). The
bridge still gives the smooth geometry of a contact (`Contact.profiles(grid)`, `surface_pair`, `solve`); a study
adds the rough heights itself.

## Units and axes
SI (m, Pa, N). One grid spacing `dx = dy` for every surface of a model (SlipPY `Surface.grid_spacing` is a scalar).
Array axis 0 = SlipPY "y" = the bridge rolling direction.

## Build a rough height field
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

## Put it in a contact
Add the heights to the smooth profile of the same body on the same grid and build ONE `Surface`:
`s.Surface(profile=z_smooth + z, grid_spacing=dx)`, material `c.Elastic(name, {"E": E, "v": nu}, ...)`
(`slippy/core/elastic_material.py:89`); then `c.ContactModel(name, surface_1, surface_2)`, `c.StaticStep(...)`,
`model.solve()` (`slippy/contact/models.py:19, 191`; `static_step.py:28`). Do not add two `Surface` objects with
different spacings (`Surface.__add__` resamples and crops). Periodic patch (`method='rey'`, `mean_gap` control): both
materials `zero_frequency_value=0` and `periodic_axes=(True, True)` (`_step_utils.py:143-144, 352-355`); read the real
contact area from `contact_nodes`, not from `loads_z > 0`.

## Rules for studies (until the items below are fixed)
- Spatial influence-matrix path (`use_frequency_domain=False`, SR1a-02) unless the case is periodic.
- `dx = dy` unless SR1a-27 is checked for the component used: the SR1a-27 patch is applied on SlipPY
  `review-fixes-sr1` (70790ac) and its check PASSES there for `K_zz`; the other components still raise on non-square
  cells.
- Reynolds steps: `time_step = 0` until K2 / SRF-01 is fixed.
- A step with a sub-model: SRF-06 makes the data check raise; use `model.solve(skip_data_check=True)` and say so.
- Set `NUMBA_CACHE_DIR` before importing slippy if the SlipPY tree must stay clean (SR1b-O5).
- Do not use the `SubsurfaceStress` sub-model (R-727, Q-03); subsurface fields come from
  `slippy_bridge.contact.solvers.static.subsurface_stress` (verified by v108).
- Record the SlipPY commit of every run (`review-fixes-sr1` is not merged into `local-fixes` yet).

## SlipPY pitfalls on `review-fixes-sr1` (e68f95d)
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
