"""One steady, smooth, isothermal, Newtonian EHL solve of a contact on its grid with SlipPY, and its record.

:func:`solve_ehl` is the lubricated mirror of :func:`..l100_dry_contact.static.solve`. It builds the two surfaces
(:func:`..l100_dry_contact.surfaces.surface_pair`), the SlipPY lubricant (:func:`.lubricant.slippy_lubricant`), the
unified Reynolds solver and one ``IterSemiSystem`` step at a given mean entrainment speed and load, solves the
Reynolds equation coupled with the elastic deformation of both bodies, and measures the film: central film ``h_c`` at
the contact centre (the node ``X = Y = 0``, the definition of Venner and Bos and of Hamrock and Dowson), minimum film
``h_min`` and its position, maximum pressure, and the film in the Hertz scaling ``H = h R_x / a^2``.

The grid is the rolling direction along array axis 0 with the inlet at the low index (SlipPY's Reynolds solver
differences along axis 0 and takes the entrainment toward +x), so the domain is longer on the inlet side:
:data:`SPAN_EHL` is the inlet and outlet span in Hertz half-widths of Venner and Bos (1994) p. 159.

Every SlipPY setting that has a silent default is passed explicitly from :data:`REYNOLDS` and written to the record
(pitfall E6); the pitfalls of the plan (E1-E13, ``studies/methods/README.md`` section 5) that can be checked in code
are checked here and raise ``ValueError`` with their id.

References
----------
Venner, C. H. and Bos, J. (1994). Effects of lubricant compressibility on the film thickness in EHL line and point
contacts. *Proc. IMechE J* 208, p. 155-167 (domain p. 156, 159; ``H = h R_x / a^2``).
Venner, C. H. and Lubrecht, A. A. (2000). *Multilevel Methods in Lubrication*. Elsevier, ch. 6.
Azam, A. et al. (2019). Tribol. Int. 131, p. 520-529 (the unified Reynolds equation of SlipPY).
"""
from __future__ import annotations

import math
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import slippy
import slippy.contact as c

from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import film_scalings

from ..l100_dry_contact.hertz_tools import MM, ContactHertz, half_extents, hertz, pressure_field
from ..l100_dry_contact.static import _ids, _rel_err, commits
from ..l100_dry_contact.surfaces import surface_pair
from .lubricant import slippy_lubricant

if TYPE_CHECKING:
    from ..l100_dry_contact.elements import ElementContact
    from ..l100_dry_contact.grid import Grid

__all__ = ["solve_ehl", "EhlResult", "REYNOLDS", "SPAN_EHL", "node_scale", "write_field", "read_field"]

# Settings of the solve, all passed to SlipPY explicitly (E6). ``time_step = 0``: the steady problem (the transient
# term is wrong in SlipPY before K2, E9). ``rtol_*`` 1e-6: 1e-5 stops a line film too thin (4.3 % at 449 x 16 nodes); at
# 1e-6 it is 1.6 % below the book (LP-13). ``max_it_pressure``: SlipPY's default of 5000 is too few on the judged grids and the cap is the only
# iteration limit read (``max_it_interference`` is stored and never read, LP-02), so it is not offered here.
REYNOLDS = {"time_step": 0, "rtol_pressure": 1e-6, "rtol_interference": 1e-6, "relaxation_factor": 0.05,
            "max_it_pressure": 30000, "sweep_direction": "backward", "unified_threshold": 0.47e-9}
# [-] domain of a smooth EHL contact along the rolling direction, (inlet, outlet) in half-widths of the Hertz contact:
# Venner and Bos 1994 p. 159 (X from -4.5 to 1.5). The pressure is 0 on the domain edges (SlipPY), so a short inlet
# starves the film (E5); v304 G3 confirms the span.
SPAN_EHL = (4.5, 1.5)
_SOLVER_KEYS = ("sweep_direction", "unified_threshold")
_STEP_KEYS = ("rtol_pressure", "rtol_interference", "relaxation_factor", "max_it_pressure")
_INLET_ROWS = 3               # rows at the inlet edge read for ``inlet_reach``
_INLET_WARN = 1e-3            # [-] inlet_reach (max P of those rows / p_h) above which the inlet is too short


def node_scale(n_x: int, span_x: tuple[float, float] = SPAN_EHL, *, a_x: float = 8e-5) -> tuple[float, float]:
    """Dyadic spacing ``h`` and half-width ``a`` [m] for which ``Grid.around(..., h=h, span_x=span_x)`` has exactly ``n_x`` nodes.

    A published grid is a node count over a domain in half-widths (Venner and Bos 1994: ``n`` nodes over -4.5..1.5, so
    ``dX = 6/(n - 1)`` half-widths). ``Grid.around`` takes a spacing in metres, rounds it down to a power of two and
    counts the nodes with ``ceil``, so the half-width in nodes ``a/h`` has to be chosen: the EHL problem is fixed by its
    dimensionless groups, and the free length scale (the radius ``R_x``, with the load scaled to keep ``M``) is what
    moves ``a/h``. This gives the ``a/h`` just under ``(n_x - 1) / (inlet + outlet)`` at which the two ``ceil`` of
    ``Grid.around`` add up to ``n_x - 1`` (the origin is on node ``ceil(inlet a/h)``), and the dyadic ``h`` that puts ``a``
    nearest to the given ``a_x``.

    Parameters
    ----------
    n_x : int
        Nodes along grid x, >= 3.
    span_x : (float, float)
        ``(inlet, outlet)`` in half-widths of the contact along x, both > 0.
    a_x : float
        Wanted half-width of the contact along x [m] (the result is within a factor sqrt(2) of it).

    Returns
    -------
    (h, a) : (float, float)
        Spacing [m], a power of two, and the contact half-width [m] to build the contact with (``a / h`` is the ratio
        above). Scale the radius of the contact by ``a / a_hertz`` to get it (the half-width is linear in ``R_x`` at
        fixed ``M``, ``L`` and ellipticity).

    Raises
    ------
    ValueError
        If ``n_x < 3``, a span is not positive, ``a_x`` is not positive, or no ratio gives ``n_x`` nodes: the two ``ceil``
        can step past ``n_x - 1`` together (34 or 66 nodes over (4.5, 1.5), 130 over (2.5, 1.5), 50 over (3.0, 1.5)).
    """
    inlet, outlet = span_x
    if n_x < 3 or not (inlet > 0 and outlet > 0 and a_x > 0):
        raise ValueError(f"node_scale: need n_x >= 3, positive spans and a_x, got {n_x}, {span_x}, {a_x}")
    ratio = (n_x - 1) / (inlet + outlet)                      # half-widths of the domain per node, from above
    while (intervals := math.ceil(inlet * ratio) + math.ceil(outlet * ratio)) > n_x - 1:
        ratio *= 1.0 - 1e-5                                   # the count only falls as the ratio falls: stop at the first <=
    if intervals != n_x - 1:
        raise ValueError(f"node_scale: no a/h gives {n_x} nodes over {span_x}")
    h = 2.0 ** round(math.log2(a_x / ratio))
    return h, ratio * h


@dataclass(frozen=True, eq=False, kw_only=True)
class EhlResult:
    """The solution of one EHL solve, its measures, checks and the inputs that produced it.

    Lengths and pressures SI (m, Pa). Coordinates ``x_min``, ``x_pmax`` are grid x [m] from the contact centre.

    Attributes
    ----------
    contact, grid : the inputs.
    hertz : ContactHertz
        Dry Hertz solution at the applied load: its ``p0_Pa`` (``p_h``) and half-width scale the Reynolds equation.
    p, gap : ndarray
        Pressure [Pa] and film thickness [m] on the grid (the gap includes the elastic deformation).
    R_x, a_x : float
        Reduced radius [m] and Hertz half-width [m] along grid x, the scales of ``H`` and of the Reynolds equation.
    load_applied, load : float
        Applied load and ``sum p h^2`` [N] (a line: on one period of the strip).
    err_load : float
        ``load / load_applied - 1`` [-].
    converged : bool
        SlipPY's own flag (it does not raise, pitfall E3).
    iterations : int or None
        Pressure iterations SlipPY reports in its model log, None when the message is not found.
    h_c, h_min : float
        Film at the node ``X = Y = 0`` and the smallest film [m]; ``x_min``, ``y_min`` its position.
    p_max, x_pmax : float
        Largest pressure [Pa] and its grid x [m].
    H_c, H_m : float
        ``h_c``, ``h_min`` in the Hertz scaling ``h R_x / a_x^2`` (Venner and Bos 1994 p. 161); a line takes its
        half-width as ``a_x``.
    inlet_reach : float
        ``max P`` over the first rows at the inlet edge over ``p_h``: how far the pressure reaches the inlet edge.
    eta_ref, rho_ref, u_mean : float
        Reference viscosity [Pa s] and density [kg/m^3] and mean entrainment speed [m/s].
    settings : dict
        The :data:`REYNOLDS` settings used.
    solve_time : float
        Wall-clock seconds of the SlipPY solve.
    commits : dict
        Commits of the three repositories (:func:`..l100_dry_contact.static.commits`).
    """

    contact: ElementContact
    grid: Grid
    hertz: ContactHertz
    p: np.ndarray = field(repr=False)
    gap: np.ndarray = field(repr=False)
    R_x: float
    a_x: float
    load_applied: float
    load: float
    err_load: float
    converged: bool
    iterations: int | None
    h_c: float
    h_min: float
    x_min: float
    y_min: float
    p_max: float
    x_pmax: float
    H_c: float
    H_m: float
    inlet_reach: float
    eta_ref: float
    rho_ref: float
    u_mean: float
    settings: dict
    solve_time: float
    commits: dict

    def record(self) -> dict:
        """Scalar columns of the result for a records CSV (``axisforge.outputs._format.write_records_csv``)."""
        g = self.grid
        return {"label": self.contact.label, "kind": self.contact.kind, "line": self.contact.geometry.line,
                "n_x": g.X.shape[0], "n_y": g.X.shape[1], "h_m": g.h, "dX": g.h / self.a_x,
                "converged": self.converged, "iterations": self.iterations, "load_applied_N": self.load_applied,
                "load_N": self.load, "err_load": self.err_load, "h_c_m": self.h_c, "h_min_m": self.h_min,
                "x_min_over_a": self.x_min / self.a_x, "y_min_over_a": self.y_min / self.a_x,
                "p_max_Pa": self.p_max, "p_max_over_p_h": self.p_max / self.hertz.p0_Pa,
                "x_pmax_over_a": self.x_pmax / self.a_x, "H_c": self.H_c, "H_m": self.H_m,
                "ratio_Hc_over_Hm": self.H_c / self.H_m, "inlet_reach": self.inlet_reach,
                "p_h_Pa": self.hertz.p0_Pa, "a_x_m": self.a_x, "R_x_m": self.R_x, "eta_ref_Pa_s": self.eta_ref,
                "rho_ref_kg_m3": self.rho_ref, "u_mean_m_per_s": self.u_mean,
                **{f"set_{k}": v for k, v in self.settings.items()}, "solve_time_s": self.solve_time,
                **{f"commit_{k}": v for k, v in self.commits.items()}}


def solve_ehl(contact: ElementContact, grid: Grid, viscosity, density, *, eta_ref: float, rho_ref: float,
              u_mean_m_per_s: float, output_dir, hertz_result: ContactHertz | None = None,
              settings: dict | None = None, on_fail: str = "raise") -> EhlResult:
    """Solve the steady smooth EHL problem of ``contact`` on ``grid`` and measure the film.

    Two elastic half-spaces with their exact profiles, separated by a Newtonian film whose viscosity and density depend
    on the pressure (``viscosity``, ``density``), loaded by ``contact.load`` and entraining the fluid at the mean speed
    ``u_mean_m_per_s`` along grid x (the film depends on that speed only: the Couette term of the Reynolds equation
    carries the mean of the two surface speeds). Load control; the approach of the bodies is an output. Initial guess:
    the Hertz pressure, zero approach.

    A point contact uses the spatial influence matrix (no image loads, SR1a-02); a line contact is one period of a strip
    periodic along y, with the frequency kernel and the Reynolds solver periodic along y, set together from
    ``contact.geometry.line`` (pitfalls E4, E8). The load of a line is its load per unit length times the period.

    Parameters
    ----------
    contact : ElementContact
        Geometry (mm), load [N] or [N/m], materials. Its ``label`` is used in SlipPY file names. A contact whose
        ``labels`` carry ``entrainment_sign_x`` other than +1 is refused (E10): mirror it first.
    grid : Grid
        From ``Grid.around(..., span_x=SPAN_EHL)`` (a pair span, the origin on the node ``X = Y = 0``); grid x =
        rolling = array axis 0, ``grid.angle`` 0 (the entrainment is along grid x).
    viscosity, density : callable
        ``law(pressure=...)`` of the dimensional pressure [Pa] returning Pa s and kg/m^3 (:func:`.slippy_lubricant`).
    eta_ref, rho_ref : float
        Their values at ``p = 0``; ``eta_ref`` is the one reference of the closure and of the solver (E2).
    u_mean_m_per_s : float
        Mean entrainment speed ``(u1 + u2)/2`` [m/s], > 0.
    output_dir : path
        Where SlipPY writes its files (the iteration log ``<name>.log`` among them); created if missing.
    hertz_result : ContactHertz, optional
        The Hertz solution at ``contact.load`` the grid was built with; computed with :func:`hertz` when None.
    settings : dict, optional
        Entries of :data:`REYNOLDS` to replace (a judged run states them in its README). ``time_step`` must stay 0 (E9).
    on_fail : {"raise", "record"}
        What a non-converged solve does (SlipPY returns the state and a flag, E3). ``"raise"``: ``RuntimeError`` with
        the load error and the iteration count; ``"record"``: return the result with ``converged = False`` (baseline
        runs keep the as-is behaviour).

    Returns
    -------
    EhlResult

    Raises
    ------
    ValueError
        ``u_mean_m_per_s`` not > 0 (E10); an unknown key or ``time_step != 0`` in ``settings`` (E6, E9); ``grid.angle !=
        0``; spacing of grid and surfaces differ (E1); a grid whose origin is not on a node; ``geometry.psi`` not 0 or
        ``pi/2`` (``a_x`` is the half-width only on the principal axes); a Hertz pressure below 1e6 Pa (E12, a unit
        error); from :func:`.slippy_lubricant` (E2, E11, E12); from :func:`surface_pair`.
    RuntimeError
        The solve did not converge and ``on_fail = "raise"`` (E3).
    """
    geometry = contact.geometry
    if not u_mean_m_per_s > 0:
        raise ValueError(f"solve_ehl (E10): u_mean_m_per_s must be > 0 (SlipPY entrains toward +x), got {u_mean_m_per_s}")
    if contact.labels.get("entrainment_sign_x", 1) != 1:
        raise ValueError("solve_ehl (E10): the contact entrains toward -x; mirror it before the solve")
    if on_fail not in ("raise", "record"):
        raise ValueError(f"solve_ehl: on_fail must be 'raise' or 'record', got {on_fail!r}")
    settings = {**REYNOLDS, **(settings or {})}
    if set(settings) != set(REYNOLDS):
        raise ValueError(f"solve_ehl (E6): unknown settings {sorted(set(settings) - set(REYNOLDS))}")
    if settings["time_step"] != 0:
        raise ValueError("solve_ehl (E9): time_step must be 0; SlipPY's transient term is wrong before K2 (SR1a-01)")
    if grid.angle != 0:
        raise ValueError(f"solve_ehl: the entrainment is along grid x, grid.angle must be 0, got {grid.angle}")
    i0, j0 = int(np.argmin(np.abs(grid.X[:, 0]))), int(np.argmin(np.abs(grid.Y[0, :])))
    if grid.X[i0, 0] != 0.0 or grid.Y[0, j0] != 0.0:
        raise ValueError("solve_ehl: the contact centre (origin) must lie on a grid node (use Grid.around)")

    t = geometry.psi
    # half_extents gives the bounding-box half-extent along grid x; it is the Hertz half-width only on the principal
    # axes (the v302 skewed cases lift this)
    if min(abs(t), abs(t - math.pi / 2)) > 1e-12:
        raise ValueError(f"solve_ehl: the contact ellipse must lie on the grid axes (psi 0 or pi/2), got psi = {t}")

    line = geometry.line
    hz = hertz_result if hertz_result is not None else hertz(geometry, contact.load, contact.materials)
    if not hz.p0_Pa >= 1e6:
        raise ValueError(f"solve_ehl (E12): Hertz pressure {hz.p0_Pa} Pa below 1 MPa: SlipPY's lubricant constants are "
                         f"in SI (a load or modulus in the wrong units?)")
    # scales along grid x, the rolling direction (grid.angle = 0): curvature of the equivalent body and half-width
    R_x = 1.0 / ((geometry.kappa_max * math.cos(t) ** 2 + geometry.kappa_min * math.sin(t) ** 2) / MM)    # [m]
    a_x = half_extents(hz, hz.psi, grid.angle)[0]
    load = contact.load * grid.length_y_m if line else contact.load

    name = f"{contact.label or contact.kind or 'ehl'}_{next(_ids)}"
    s1, s2 = surface_pair(contact, grid, name=name, use_frequency_domain=line)            # E8
    oil = slippy_lubricant(viscosity, density, eta_ref, rho_ref, name=name)
    # E1: SlipPY keeps the surface spacing and the solver spacing as two inputs; both are the grid's
    reynolds = c.UnifiedReynoldsSolver(time_step=0, grid_spacing=grid.h, hertzian_pressure=hz.p0_Pa,
                                       radius_in_rolling_direction=R_x, hertzian_half_width=a_x,
                                       dimentional_viscosity=eta_ref, dimentional_density=rho_ref, periodic=line,
                                       **{k: settings[k] for k in _SOLVER_KEYS})
    if not (s1.grid_spacing == reynolds.grid_spacing == grid.h):
        raise ValueError(f"solve_ehl (E1): grid spacings differ: surface {s1.grid_spacing}, solver "
                         f"{reynolds.grid_spacing}, grid {grid.h}")
    guess = pressure_field(hz, hz.psi, grid.X, grid.Y, grid.angle)
    step = c.IterSemiSystem("main", reynolds, u_mean_m_per_s, 1, no_time=True, normal_load=load,
                            initial_guess=[0.0, guess], periodic_geometry=line, periodic_axes=(False, line),
                            no_update_warning=False, **{k: settings[k] for k in _STEP_KEYS})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = slippy.OUTPUT_DIR                      # ContactModel(output_dir=) sets SlipPY's global (G8)
    try:
        model = c.ContactModel(name, s1, s2, oil, output_dir=str(out_dir))
        model.add_step(step)
        t0 = time.perf_counter()
        state = model.solve(skip_data_check=True)                                   # E13: data_check raises with sub-models
        solve_time = time.perf_counter() - t0
    finally:
        slippy.OUTPUT_DIR = saved
    # SlipPY prints the iteration summary into the model log (<name>.log), not to the console
    found = re.search(r"after (\d+) iterations", (out_dir / f"{name}.log").read_text(encoding="utf-8", errors="replace"))

    p, gap = np.asarray(state["pressure"], dtype=float), np.asarray(state["gap"], dtype=float)
    err_load = _rel_err(float(p.sum() * grid.h**2), load)
    converged = bool(state["converged"])
    iterations = int(found.group(1)) if found else None
    if not converged and on_fail == "raise":
        raise RuntimeError(f"solve_ehl (E3): SlipPY did not converge after {iterations} iterations (load error "
                           f"{err_load:.3g}, settings {settings}); on_fail='record' keeps the result")
    k_min = np.unravel_index(int(np.argmin(gap)), gap.shape)
    k_pmax = np.unravel_index(int(np.argmax(p)), p.shape)
    h_c, h_min = float(gap[i0, j0]), float(gap[k_min])
    inlet_reach = float(p[:_INLET_ROWS, :].max() / hz.p0_Pa)
    if inlet_reach > _INLET_WARN:
        warnings.warn(f"solve_ehl (E5): pressure {inlet_reach:.2g} p_h at the inlet edge: the inlet is too short")
    # r301 holds the definition H = h R_x / a^2 (Venner and Bos); its speed group U = eta_ref u_mean / (E' R_x), E' = 2 E*
    U_mean = eta_ref * u_mean_m_per_s / (2.0 * hz.E_star_Pa * R_x)
    scale = {k: film_scalings(h_m=h, R_x_m=R_x, s_x_ref_m=a_x, U_mean=U_mean)["H_venner"]
             for k, h in (("c", h_c), ("m", h_min))}
    return EhlResult(contact=contact, grid=grid, hertz=hz, p=p, gap=gap, R_x=R_x, a_x=a_x, load_applied=load,
                     load=float(p.sum() * grid.h**2), err_load=err_load, converged=converged, iterations=iterations,
                     h_c=h_c, h_min=h_min, x_min=float(grid.X[k_min]), y_min=float(grid.Y[k_min]),
                     p_max=float(p.max()), x_pmax=float(grid.X[k_pmax]), H_c=scale["c"], H_m=scale["m"],
                     inlet_reach=inlet_reach, eta_ref=eta_ref, rho_ref=rho_ref, u_mean=u_mean_m_per_s,
                     settings=settings, solve_time=solve_time, commits=dict(commits()))


def write_field(result: EhlResult, path) -> Path:
    """Store the pressure and film fields of ``result`` and what is needed to draw them, as one ``.npz``; return the path.

    The arrays are in the scaling of the sources (Venner and Lubrecht 2000): ``X = x / a_x``, ``Y = y / a_x`` (``a_x`` the Hertz
    half-width along grid x), ``P = p / p_h`` and ``H = h R_x / a_x^2`` (``h`` the film including the elastic deformation),
    all shaped as the grid (axis 0 = rolling). Scalars: ``a_y_over_a_x`` (the Hertz half-width across the rolling direction
    over ``a_x``, ``nan`` for a line), ``H_c``, ``H_m``, ``x_min``, ``y_min`` (in half-widths), ``converged``, ``line``, the
    SlipPY ``rtol_pressure`` and the three commits ``commit_<repo>`` of the solve (as in ``EhlResult.record()``, so that a figure
    refuses a field of another run). Figures read this file and never call the solver (``studies.outputs.l300_lubrication``).

    Raises
    ------
    ValueError
        ``path`` does not end in ``.npz`` (numpy would append it and the returned path would not be the file).
    """
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"write_field: {path} is not a .npz path")
    path.parent.mkdir(parents=True, exist_ok=True)
    a_x, g = result.a_x, result.grid
    a_y = half_extents(result.hertz, result.hertz.psi, g.angle)[1]
    np.savez_compressed(path, X=g.X / a_x, Y=g.Y / a_x, P=result.p / result.hertz.p0_Pa, H=result.gap * result.R_x / a_x**2,
                        a_y_over_a_x=a_y / a_x if math.isfinite(a_y) else math.nan, H_c=result.H_c, H_m=result.H_m,
                        x_min=result.x_min / a_x, y_min=result.y_min / a_x, converged=result.converged,
                        line=result.contact.geometry.line, rtol_pressure=result.settings["rtol_pressure"],
                        **{f"commit_{k}": v for k, v in result.commits.items()})
    return path


def read_field(path) -> dict:
    """The arrays and scalars :func:`write_field` stored, as a dict (scalars as Python floats / bools / str)."""
    with np.load(path) as z:
        return {k: (v if v.ndim else v.item()) for k, v in ((k, z[k]) for k in z.files)}
