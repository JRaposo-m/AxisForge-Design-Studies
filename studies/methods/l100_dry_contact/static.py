"""One static (dry, normal) BEM solve of a contact on its grid with SlipPY, and its record.

:func:`solve` builds the two surfaces (:func:`surfaces.surface_pair`), the SlipPY ``ContactModel`` and one
``StaticStep``, solves, measures the pressure field and fills a :class:`StaticResult` with the Hertz reference, the
relative errors, the checks and the commits of the three repositories.

:class:`StaticResult` is one flat dataclass with its fields grouped (contact, grid, profile, load, solver, fields,
measured, Hertz reference, errors, checks, provenance), and :meth:`StaticResult.record`, one flat dict of every
scalar for a CSV row (written through ``axisforge.outputs._format``, D-0008).

The contact is an :class:`.elements.ElementContact` (AxisForge geometry in mm, the load, the two :class:`.surfaces.Solid`);
the record converts the geometry to SI here, once. :class:`Kinematics` (surface speeds of a gear contact, data only: dry
normal contact does not use them) is defined here because the record reads it.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import numbers
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import slippy
import slippy.contact as c
from scipy.ndimage import map_coordinates

from .grid import SPAN_X_0
from .hertz_tools import MM, ContactHertz, hertz
from .surfaces import surface_pair

if TYPE_CHECKING:
    from .elements import ElementContact
    from .grid import Grid

__all__ = ["solve", "StaticResult", "Kinematics", "commits"]

_ids = itertools.count()       # SlipPY model and material names are process-wide
# [-] a node is loaded when p > THRESHOLD_REL p0: the numerical zero of the measures (_measure, edge_clear);
# probe C2 (R4): p > 0 and p > 1e-3 p0 gave the same area to 0.1 %. Moved here from the removed roughness package
# (2026-11-29), its only user (R-889)
THRESHOLD_REL = 1e-6
_EDGE = THRESHOLD_REL



@dataclass(frozen=True, eq=False, kw_only=True)
class Kinematics:
    """Surface speeds of one contact, along the rolling direction (contact x) [m/s].

    Meanings and signs of AxisForge ``CylindricalFamily.surface_speeds`` (``u1``, ``u2`` the speeds
    of the two surfaces relative to the contact point); the names drop its ``_m_per_s`` suffix. Gear
    speeds will come from AxisForge (``surface_speeds``, ``contact_inputs``).

    Contact x is the rolling axis (array axis 0); the sense of the entrainment along it is the
    contact's: SlipPY's Reynolds solver (inlet at array index 0) needs it along +x and ``ue > 0``;
    not checked here because nothing uses this class yet. A gear contact keeps AxisForge's
    magnitudes here and records the sense apart (the ``entrainment_sign_x`` label of
    :func:`.elements.gear_contacts`: -1 with gear 1 driving, contact +x pointing toward the tip of
    gear 1; SB-68). No SlipPY Reynolds step
    reads a sliding speed; ``RollingSliding1D`` takes the creep ``vg / ue`` (its sign to be checked
    when wired). In SlipPY's sub-models ``direction='x'`` is array axis 1, so contact x (axis 0) is
    SlipPY ``'y'`` there (R-156).

    Parameters
    ----------
    ue : float
        MEAN entrainment speed ``(u1 + u2) / 2`` [m/s], never the sum ``u1 + u2``: the rolling
        speed of SlipPY's Reynolds solver is this mean.
    vg : float
        Sliding speed ``u1 - u2`` [m/s], signed, body 1 referenced.
    u1, u2 : float, optional
        Surface speeds of body 1 and body 2 [m/s] when known; None otherwise.

    Raises
    ------
    ValueError
        If a given speed is not a finite real number (a bool is refused); if ``u1`` and ``u2`` are
        given and ``ue != (u1 + u2)/2`` or ``vg != u1 - u2`` (rel 1e-9, abs 1e-12 m/s): this catches
        the sum given as ``ue`` (R-075).
    """

    ue: float
    vg: float
    u1: float | None = None
    u2: float | None = None

    def __post_init__(self) -> None:
        # OPEN SB-23: ue > 0 (contact +x along the entrainment) not enforced until a sub-model uses Kinematics
        for name in ("ue", "vg", "u1", "u2"):
            value = getattr(self, name)
            if value is None and name in ("u1", "u2"):
                continue
            if isinstance(value, bool) or not (isinstance(value, numbers.Real) and math.isfinite(value)):
                raise ValueError(f"Kinematics: {name} must be a finite real number [m/s], got {value!r}")
        if self.u1 is not None and self.u2 is not None:
            for name, value, expected in (("ue", self.ue, (self.u1 + self.u2) / 2), ("vg", self.vg, self.u1 - self.u2)):
                if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Kinematics: {name} = {value} m/s is not {expected} m/s from u1 = {self.u1}, "
                                     f"u2 = {self.u2} (ue is the MEAN (u1 + u2)/2, vg = u1 - u2)")


@dataclass(frozen=True, eq=False, kw_only=True)
class StaticResult:
    """Static BEM solution of one contact (SlipPY ``StaticStep``) with its Hertz reference and checks.

    Parameters
    ----------
    contact : ElementContact
        The contact solved.
    grid : Grid
        The grid of the solve (grid x = array axis 0, at ``grid.angle`` from contact x).
    z1, z2 : ndarray
        Profiles of body 1 and body 2 on the grid [m] (SlipPY sign: ``-sag``, apex 0).
    gap0 : ndarray
        Initial gap of the undeformed surfaces [m]: SlipPY ``just_touching_gap``, ``-(z1 + z2)``
        shifted to a minimum of 0, so >= 0.
    load_applied : float
        Load given to the step [N] (a line: load per unit length x period); ``nan`` under
        ``interference`` or ``mean_gap`` control (no load given).
    period : float
        Period of a line contact along grid y = contact y [m]; ``nan`` for a point contact.
    load_control : {"normal_load", "interference", "mean_gap"}
        What the step was given: the load (``contact.load``), the rigid approach of the bodies, or
        the mean gap (``Grid.step_args``).
    load_found : float
        Total normal load of the step [N], SlipPY ``total_normal_load`` (under every control; under
        ``normal_load`` it equals ``load_applied`` within the solver tolerance; the same sum as
        ``load``). A line: on one period, the load per unit length is ``load_found / period``
        (``w_N_per_m`` of the record stays the contact's nominal load).
    interference, mean_gap : float
        The approach and the mean gap given to the step [m]; ``nan`` when not given.
    off_set_x, off_set_y : float
        Offsets of body 2 given to the step [m] (SlipPY ``off_set_x`` along array axis 0, grid x);
        ``nan`` when not given (SlipPY's default is 0). See :func:`solve` for what an offset
        changes in the measurements.
    use_frequency_domain : bool
        How the SlipPY influence matrix is defined (``Elastic(use_frequency_domain=...)``): True in
        the frequency domain, False in space. Periodicity comes from ``periodic_axes`` of the step.
    method : str
        SlipPY solution method of the step, as given (not used under ``interference``: BCCG).
    tolerance : float
        Convergence tolerance given to the step [-].
    converged : bool
        SlipPY's convergence flag of the step.
    solve_time : float
        Wall time of the step [s].
    p : ndarray
        Contact pressure on the grid [Pa] (SlipPY ``loads_z``).
    total_displacement_z, surface_1_displacement_z, surface_2_displacement_z : ndarray or None
        Normal surface displacements [m], SlipPY solution keys of the same names (always returned
        with ``Elastic`` materials; None only if a key is absent).
    delta : float
        Approach of the two bodies [m]: SlipPY ``interference``, the mean of
        ``just_touching_gap + total_displacement_z`` over the loaded nodes. Its absolute level
        depends on the kernel's zero-frequency term and on the domain, so ``err_delta`` is
        meaningful for a point contact on a large enough domain; ``nan`` for a line (not defined
        locally).
    p0 : float
        Measured maximum pressure [Pa].
    a, b : float
        Measured semi-axes of the loaded region [m]: ``b`` along ``psi``, ``a`` across (``inf``
        for a line), whatever the grid angle (intrinsic); the edge is extrapolated below one node.
    load : float
        Measured load [N]: SlipPY ``total_normal_load``, ``sum p h^2`` over the grid.
    apex_offset_nodes : float
        Distance of the pressure maximum from the grid centre node [nodes]: a node-level
        indicator (on a flat top the maximum may fall one node off, e.g. on a true raceway whose
        pressure centre moves a fraction of a node), not a measured shift.
    hertz : ContactHertz
        Hertz reference of the contact, at ``contact.load`` under ``normal_load`` control and at the
        load found (``load_found``, a line: over ``period``) under ``interference`` or ``mean_gap``.
    err_p0, err_a, err_b, err_delta, err_load : float
        Relative errors ``(measured - reference)/reference`` [-] against Hertz (``err_load``
        against ``load_applied``, so ``nan`` under ``interference`` or ``mean_gap``); ``nan`` when the
        reference is not finite or zero.
    load_ok, edge_clear, margin_ok, resolution_ok, within_reference : bool
        Checks of the solve: load balance; no pressure on the domain edge; domain margin around
        the contact; nodes across the contact; errors within the reference tolerance. With
        ``converged`` and :attr:`hertz_valid` they are the checks of the record.
    commits : dict
        Provenance: ``{"axisforge", "slippy", "design_studies"} -> commit hash`` or ``"unknown"``.
    """

    # contact
    contact: ElementContact
    # grid
    grid: Grid
    # profile
    z1: np.ndarray
    z2: np.ndarray
    gap0: np.ndarray
    # load
    load_applied: float
    period: float
    load_control: str
    load_found: float
    interference: float
    mean_gap: float
    off_set_x: float
    off_set_y: float
    # solver
    use_frequency_domain: bool
    method: str
    tolerance: float
    converged: bool
    solve_time: float
    # fields
    p: np.ndarray
    delta: float
    total_displacement_z: np.ndarray | None = None
    surface_1_displacement_z: np.ndarray | None = None
    surface_2_displacement_z: np.ndarray | None = None
    # measured
    p0: float
    a: float
    b: float
    load: float
    apex_offset_nodes: float
    # Hertz reference
    hertz: ContactHertz
    # errors
    err_p0: float
    err_a: float
    err_b: float
    err_delta: float
    err_load: float
    # checks
    load_ok: bool
    edge_clear: bool
    margin_ok: bool
    resolution_ok: bool
    within_reference: bool | None
    # provenance
    commits: dict = field(default_factory=dict)

    @property
    def hertz_valid(self) -> bool:
        """Hertz validity of the reference (``hertz.valid``), a check of the record."""
        return self.hertz.valid

    def record(self) -> dict:
        """One flat dict of every scalar of the result (no arrays), the unit in the key (OPEN SB-10).

        Groups, in order:

        * identification: ``contact`` (class name), ``label``, ``line`` and the contact's own scalar
          fields under their names (bearing: ``race``, ``alpha_rad``, ``j``, ``phi_rad``, ...; gear:
          ``g_y_mm``, ``zeta1``, ``d_end_tip_1_m``, ``entrainment_sign_x``, ...); a contact with a
          ``kinematics`` field adds ``ue_m_per_s``, ``vg_m_per_s``, ``u1_m_per_s``, ``u2_m_per_s``
          (nan when None or not known);
        * geometry: ``body1_class``, ``body2_class`` (the Body subclasses: a local torus and a
          true raceway have the same radii), ``r1_x_m``, ``r1_y_m``, ``r2_x_m``, ``r2_y_m`` (signed
          body radii in the body frames), ``E1_Pa``, ``E2_Pa``, ``nu1``, ``nu2``, ``angle_rad``, ``kappa_max_per_m``,
          ``kappa_min_per_m``, ``psi_rad``, ``R_x_m = 1/kappa_max`` and ``R_y_m = 1/kappa_min``
          (principal relative radii along ``psi`` and across it; they are along contact x and y
          only when ``psi = 0``; ``R_y_m = inf`` for a line), ``E_star_Pa``;
        * grid: ``h_m``, ``n_x``, ``n_y``, ``grid_angle_rad`` (gamma, grid x from contact x),
          ``x_min_m``, ``x_max_m``, ``y_min_m``, ``y_max_m`` (along the grid axes), ``span_x`` and
          ``span_y`` (the shorter side of the domain in half-extents of the Hertz ellipse on the
          grid axes, as ``Grid.around``; ``span_y`` nan for a line). ``psi_rad`` and the measured
          ``a_m``, ``b_m`` do not depend on the grid angle;
        * profile ``build`` (always ``"two_profiles"``, the exact profiles: the key is kept so the
          records keep their columns after the rough code left the bridge, 2026-11-29); load:
          ``Q_N`` (the load of a point contact, nan for a line) and
          ``w_N_per_m`` (of a line contact, nan for a point; both the contact's nominal load),
          ``load_applied_N``, ``period_m``, ``load_control``, ``interference_m``, ``mean_gap_m``,
          ``off_set_x_m``, ``off_set_y_m`` (nan when not given), ``load_found_N``;
        * solver: ``use_frequency_domain``, ``method``, ``tolerance``, ``converged``,
          ``solve_time_s``;
        * measured: ``p0_Pa``, ``a_m``, ``b_m``, ``load_N``, ``apex_offset_nodes``, ``delta_m``;
        * Hertz reference, from the ``ContactHertz`` under the names the records have always had:
          ``p0_ref_Pa``, ``a_ref_m``, ``b_ref_m``, ``delta_ref_m``, ``b_over_a_ref`` (``b/a``, 0 for a line),
          ``size_ratio_ref``, the flank ends ``d_end_<...>_over_b_ref``; ``valid`` and ``reason`` are the
          check ``hertz_valid`` and ``hertz_reason``. When ``hertz_reason``
          names an end (``d_end_*_over_b < 1``) the measured ``p0_Pa``, ``b_m``, ``delta_m`` and the
          ``err_*`` belong to an edge contact and the mesh (OPEN SB-70: no check of the solve
          flags it);
        * errors ``err_*``, checks, and ``commit_axisforge``, ``commit_slippy``,
          ``commit_design_studies``;
        """
        c, g, hz = self.contact, self.grid, self.hertz
        geo, (m1, m2) = c.geometry, c.materials
        ident = {"contact": c.kind, "label": c.label, "line": geo.line}
        for name, value in c.labels.items():
            if value is None or isinstance(value, (bool, int, float, str)):
                ident[name] = value
        if "kinematics" in c.labels:                         # a gear contact: the four speed columns, nan if unknown
            k = c.labels["kinematics"]
            for name in (f.name for f in dataclasses.fields(Kinematics)):
                value = None if k is None else getattr(k, name)
                ident[f"{name}_m_per_s"] = math.nan if value is None else value
        # the geometry is AxisForge's (mm, 1/mm): SI here, with MM
        (r1x, r1y), (r2x, r2y) = geo.body1.r, geo.body2.r
        kappa_max, kappa_min = geo.kappa_max / MM, geo.kappa_min / MM
        geometry = {"body1_class": type(geo.body1).__name__, "body2_class": type(geo.body2).__name__,
                    "r1_x_m": r1x * MM, "r1_y_m": r1y * MM, "r2_x_m": r2x * MM, "r2_y_m": r2y * MM,
                    "E1_Pa": m1.E, "E2_Pa": m2.E, "nu1": m1.nu, "nu2": m2.nu,
                    "angle_rad": geo.angle, "kappa_max_per_m": kappa_max, "kappa_min_per_m": kappa_min,
                    "psi_rad": geo.psi, "R_x_m": 1.0 / kappa_max,
                    "R_y_m": math.inf if kappa_min == 0 else 1.0 / kappa_min, "E_star_Pa": hz.E_star_Pa}
        span_x, span_y = g.spans(hz)
        x, y = g.X[:, 0], g.Y[0, :]
        grid = {"h_m": g.h, "n_x": g.X.shape[0], "n_y": g.X.shape[1], "grid_angle_rad": g.angle,
                "x_min_m": float(x.min()), "x_max_m": float(x.max()),
                "y_min_m": float(y.min()), "y_max_m": float(y.max()),
                "span_x": span_x, "span_y": span_y}
        ref = {"p0_ref_Pa": hz.p0_Pa, "a_ref_m": hz.a_m, "b_ref_m": hz.b_m, "delta_ref_m": hz.delta_m,
               "b_over_a_ref": hz.b_m / hz.a_m, "size_ratio_ref": hz.size_ratio,
               **{f"{key}_ref": value for key, value in hz.ends_over_b.items()}}
        return {**ident, **geometry, **grid, "build": "two_profiles",
                "Q_N": math.nan if geo.line else c.load, "w_N_per_m": c.load if geo.line else math.nan,
                "load_applied_N": self.load_applied, "period_m": self.period,
                "load_control": self.load_control, "interference_m": self.interference,
                "mean_gap_m": self.mean_gap, "off_set_x_m": self.off_set_x, "off_set_y_m": self.off_set_y,
                "load_found_N": self.load_found,
                "use_frequency_domain": self.use_frequency_domain, "method": self.method,
                "tolerance": self.tolerance, "converged": self.converged, "solve_time_s": self.solve_time,
                "p0_Pa": self.p0, "a_m": self.a, "b_m": self.b, "load_N": self.load,
                "apex_offset_nodes": self.apex_offset_nodes, "delta_m": self.delta,
                **ref,
                "err_p0": self.err_p0, "err_a": self.err_a, "err_b": self.err_b, "err_delta": self.err_delta,
                "err_load": self.err_load,
                "load_ok": self.load_ok, "edge_clear": self.edge_clear, "margin_ok": self.margin_ok,
                "resolution_ok": self.resolution_ok, "within_reference": self.within_reference,
                "hertz_valid": self.hertz_valid, "hertz_reason": hz.reason,
                **{f"commit_{k}": self.commits.get(k, "unknown") for k in ("axisforge", "slippy", "design_studies")}}


# OPEN SB-09: span_x_min, min_nodes, rtol_reference kept because the checks need them
# OPEN SB-18: solve takes the HertzResult the grid was built with, so Hertz runs once per contact
def solve(contact: ElementContact, grid: Grid, output_dir, *, hertz_result: ContactHertz | None = None,
          use_frequency_domain: bool = True, method: str = "pk", tolerance: float = 1e-9,
          span_x_min: float = SPAN_X_0, min_nodes: float = 8.0, rtol_reference: float = 0.03,
          **step_kwargs) -> StaticResult:
    """Solve the dry normal contact of ``contact`` on ``grid`` with the SlipPY BEM and measure it.

    Both bodies are elastic half-spaces with their exact profiles. The pressure field is measured and compared with Hertz. Load control
    (``Grid.step_args``), one of three:

    * ``"normal_load"`` (nothing given): the load is ``contact.load`` (a line: load per unit
      length x period on a strip periodic along y); the Hertz reference is ``hertz_result``
      (or :func:`hertz` of ``contact``);
    * ``"interference"`` [m] (the rigid approach of the bodies, solved by SlipPY's BCCG at that
      approach; ``method`` is then not used) or ``"mean_gap"`` [m] (``method="rey"`` only, which no
      contact can use: ``Grid.step_args``, OPEN SB-61) in ``step_kwargs``: the load is an output, SlipPY
      ``total_normal_load`` of the step (``HeightOptimisationFunction.results``,
      ``slippy/contact/_step_utils.py:226-241``). The Hertz reference and every ``err_*`` are
      then computed at that load (a line: the found load / period [N/m]), and ``hertz_result``
      is not used for the comparison (only the grid was built with it). Hertz at the found load
      hides the kernel's approach error in the load (it shows in ``err_delta`` only, OPEN SB-57).
      The approach of a line contact is not defined locally (Johnson 1985, 4.2(c)): the
      interference given to a line is a number of its grid and kernel (the zero-frequency term
      is summed over the padded domain), meaningful only on the grid it came from.

    Offsets ``off_set_x``, ``off_set_y`` [m] are passed to SlipPY (``off_set_x`` shifts body 2
    along array axis 0, grid x; ``_model_utils.get_gap_from_model``). The measurements assume the
    apex on the grid centre node. With an offset ``s`` the contact moves to the minimum of the
    shifted gap, ``x* = (K1 + K2)^-1 K2 s`` for paraboloids (not ``s`` itself), shown by
    ``apex_offset_nodes``; ``p0``, ``a``, ``b`` (cuts through the peak) and ``delta`` do not
    depend on it, but ``margin_ok`` counts the spans from the grid centre and overstates the
    margin by up to ``|x*|`` (OPEN SB-63). With ``periodic_geometry=False`` (a point contact by
    default) SlipPY keeps only the overlap of the two surfaces (``_model_utils.py:137-150``), so
    a pressure field smaller than the grid comes back and is refused below;
    ``periodic_geometry=True`` keeps the grid (and wraps body 2 along both axes).

    Parameters
    ----------
    contact : ElementContact
        Its ``label`` is used in SlipPY file names: keep it file-name safe.
    grid : Grid
        From ``Grid.around`` (origin on node ``(n_x//2, n_y//2)``).
    output_dir : path
        Where SlipPY writes its .sar/.sdb/.log files; created if missing. SlipPY's global
        ``OUTPUT_DIR`` is restored after the solve.
    hertz_result : ContactHertz, optional
        The Hertz solution the grid was built with (``Grid.around``), used as is; computed with
        :func:`hertz` when None.
    use_frequency_domain : bool, optional
        Influence matrix of both bodies (:func:`surface_pair`).
    method, tolerance, **step_kwargs
        Passed to ``slippy.contact.StaticStep`` unchecked (with the load and periodic flags of
        ``Grid.step_args``); SlipPY raises its own errors (see ``Grid.step_args`` for its limits
        and their source lines).
    span_x_min : float
        Limit of ``margin_ok`` [-]: the domain must reach ``span_x_min`` half-extents of the Hertz
        ellipse on each side along grid x (rolling when ``grid.angle = 0``; the minor axis on a
        principal grid), because the frequency-domain kernel's image loads change p0 even where the
        pressure is zero (see ``grid.SPAN_X_0``). Grid x only: the image error along grid y is
        not bounded by a margin (it is not monotonic in the domain size, R-509). Conservative with
        the spatial kernel, which has no images.
    min_nodes : float
        Limit of ``resolution_ok`` [-]: nodes across the minor semi-axis ``b``; fewer cannot
        resolve the Hertz profile near its edge.
    rtol_reference : float
        Limit of ``within_reference`` [-]: relative error of p0, a, b and the approach against
        Hertz.

    Returns
    -------
    StaticResult
        Fields, measured values, Hertz reference, errors, checks, provenance, the load control
        and its inputs. The measured load is the library's own ``sum p h^2``, independent of
        SlipPY's bookkeeping (it equals SlipPY ``total_normal_load``, recorded as
        ``load_found``). The checks:

        * ``converged`` - SlipPY's own flag;
        * ``load_ok`` - the pressure integrates to the applied load within 1e-3: a consistency
          check of the solve (what tolerance a study needs is open, R-057). Under
          ``interference`` or ``mean_gap`` no load is applied (``load_applied`` and ``err_load``
          nan) and ``load_ok`` is True: not a check there (OPEN SB-57);
        * ``edge_clear`` - the pressure on the domain boundary is at most 1e-6 p0 (the threshold
          of the measured edge); a line: only the two ends along grid x (y is periodic).
          Necessary, not sufficient;
        * ``margin_ok``, ``resolution_ok``, ``within_reference`` - see the parameters;
        * ``hertz_valid`` - Hertz validity of the reference (``ContactHertz.valid``).

    Raises
    ------
    ValueError
        From ``Grid.step_args`` (``normal_load`` given, a non-periodic or turned line),
        :func:`surface_pair` and SlipPY (its options); if SlipPY returns a pressure field not of
        the grid's shape (an offset on a non-periodic geometry); from :class:`Contact` if the
        load found under ``interference`` is not positive (no Hertz reference).
    TypeError
        From SlipPY, when ``interference`` leaves no node in contact (``interference <= 0``):
        its results are never set (``_step_utils.py:190``; OPEN SB-62).
    """
    geometry = contact.geometry
    name = f"{contact.label or contact.kind or 'contact'}_{next(_ids)}"
    s1, s2 = surface_pair(contact, grid, name=name, use_frequency_domain=use_frequency_domain)
    args = grid.step_args(contact, **step_kwargs)
    control = next((k for k in ("interference", "mean_gap") if args.get(k) is not None), "normal_load")
    load_applied = args.get("normal_load", math.nan)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = slippy.OUTPUT_DIR              # ContactModel(output_dir=) sets SlipPY's global (R-088, R-511)
    try:
        model = c.ContactModel(name, s1, s2, output_dir=str(out_dir))
        model.add_step(c.StaticStep("static", method=method, tolerance=tolerance, **args))
        t0 = time.perf_counter()
        sol = model.solve()
        solve_time = time.perf_counter() - t0
    finally:
        slippy.OUTPUT_DIR = saved

    p = np.asarray(sol["loads_z"], dtype=float)                  # a pressure [Pa]
    if p.shape != grid.X.shape:
        raise ValueError(f"SlipPY returned a pressure field of shape {p.shape}, the grid is {grid.X.shape}")
    load_found = float(sol["total_normal_load"])                 # [N], the step's total (_step_utils.py:226)
    if control == "normal_load":
        hz = hertz_result
        if hz is None:
            hz = hertz(geometry, contact.load, contact.materials)
    else:
        # OPEN SB-56: the Hertz reference at the found load; the contact keeps its nominal load
        found = load_found / grid.length_y_m if geometry.line else load_found      # [N/m] (line) or [N]
        hz = hertz(geometry, found, contact.materials)
    h = grid.h
    # psi is from contact x; the cuts are on the grid, at psi - gamma from grid x (a, b stay intrinsic)
    p0, b, a, apex_offset = _measure(p, h, geometry.psi - grid.angle, geometry.line)
    load = float(p.sum() * h**2)
    # SlipPY interference: the approach of the bodies; not defined locally for a line (Johnson 4.2(c))
    delta = math.nan if geometry.line else float(sol["interference"])
    z1, z2 = np.asarray(s1.profile), np.asarray(s2.profile)
    gap0 = np.asarray(sol["just_touching_gap"], dtype=float)
    displacements = {k: np.asarray(sol[k], dtype=float)
                     for k in ("total_displacement_z", "surface_1_displacement_z", "surface_2_displacement_z")}

    err = {"err_p0": _rel_err(p0, hz.p0_Pa), "err_a": _rel_err(a, hz.a_m), "err_b": _rel_err(b, hz.b_m),
           "err_delta": _rel_err(delta, hz.delta_m), "err_load": _rel_err(load, load_applied)}
    refs = {"err_p0": hz.p0_Pa, "err_a": hz.a_m, "err_b": hz.b_m, "err_delta": hz.delta_m}
    edge = np.concatenate([p[0, :], p[-1, :]] + ([] if geometry.line else [p[:, 0], p[:, -1]]))
    span_x, _ = grid.spans(hz)
    checks = {
        # OPEN SB-57: no applied load under interference / mean_gap control: nothing to balance
        "load_ok": control != "normal_load" or abs(err["err_load"]) <= 1e-3,
        "edge_clear": bool(edge.max(initial=0.0) <= _EDGE * p0),
        "margin_ok": bool(span_x >= span_x_min),
        "resolution_ok": bool(hz.b_m / h >= min_nodes),
        # a missing measurement fails a finite reference; an infinite or nan reference is skipped
        "within_reference": all(math.isfinite(err[k]) and abs(err[k]) <= rtol_reference
                                                   for k, ref in refs.items() if math.isfinite(ref)),
    }
    return StaticResult(contact=contact, grid=grid, z1=z1, z2=z2,
                        gap0=gap0,
                        load_applied=load_applied, period=grid.length_y_m if geometry.line else math.nan,
                        load_control=control, load_found=load_found,
                        **{k: math.nan if args.get(k) is None else float(args[k])     # nan: not given
                           for k in ("interference", "mean_gap", "off_set_x", "off_set_y")},
                        use_frequency_domain=use_frequency_domain, method=method, tolerance=tolerance,
                        converged=bool(sol.get("converged", False)), solve_time=solve_time,
                        p=p, delta=delta, **displacements, p0=p0, a=a, b=b, load=load,
                        apex_offset_nodes=apex_offset, hertz=hz, **err, **checks, commits=dict(commits()))


def _measure(p: np.ndarray, h: float, psi: float, line: bool) -> tuple[float, float, float, float]:
    """Peak pressure [Pa], semi-axes ``b`` along ``psi`` and ``a`` across it [m] (``a = inf`` for a
    line), and the distance of the peak from the grid centre node [nodes].

    ``psi`` is the direction of ``b`` from the grid x axis (array axis 0) [rad]: ``geometry.psi -
    grid.angle``, which is ``geometry.psi`` on a grid on the contact axes and 0 on a principal grid.
    Each semi-axis is measured on the cut through the peak: for ``psi = 0`` the grid lines through
    it (b along axis 0, a along axis 1); otherwise the line through the peak sampled every ``h``
    by bilinear interpolation of ``p**2`` (``scipy.ndimage.map_coordinates``, order 1), keeping
    only samples whose four surrounding nodes are all loaded. A sample interpolated between a
    loaded and an unloaded node would push the edge outward by up to one node (+6.5 % in b at
    b/h = 13); ``p**2``, nearly linear near a Hertz edge, interpolates better than ``p``.
    """
    i0, j0 = np.unravel_index(int(np.argmax(p)), p.shape)
    p0 = float(p[i0, j0])
    thr = _EDGE * p0
    if psi == 0.0:                                    # principal axes on the grid lines
        b = _semi_axis(p[:, j0], h, i0, thr)
        a = math.inf if line else _semi_axis(p[i0, :], h, j0, thr)
    else:
        n = p.shape[0] + p.shape[1]                   # samples per side: longer than any cut through the grid
        t = np.arange(-n, n + 1, dtype=float)

        loaded = (p > thr).astype(float)

        def cut(direction: float) -> np.ndarray:
            # node coordinates (axis 0 = grid x, axis 1 = grid y) of the samples, one node apart
            coords = [i0 + t * math.cos(direction), j0 + t * math.sin(direction)]
            inside = map_coordinates(loaded, coords, order=1, mode="constant", cval=0.0) >= 1.0 - 1e-12
            p2 = map_coordinates(p**2, coords, order=1, mode="constant", cval=0.0)
            return np.where(inside, np.sqrt(np.clip(p2, 0.0, None)), 0.0)

        # the last fully supported sample can lie up to about sqrt(2) nodes inside the edge
        b = _semi_axis(cut(psi), h, n, thr, reach=2.0)
        a = math.inf if line else _semi_axis(cut(psi + math.pi / 2), h, n, thr, reach=2.0)
    c0, c1 = p.shape[0] // 2, p.shape[1] // 2         # grid centre node (Grid.around)
    offset = abs(i0 - c0) if line else math.hypot(i0 - c0, j0 - c1)
    return p0, float(b), float(a), float(offset)


def _semi_axis(p_cut: np.ndarray, h: float, i0: int, thr: float, reach: float = 1.0) -> float:
    """Semi-axis of the loaded region on one cut ``p_cut`` through the maximum ``i0`` [m].

    It is half the length of the connected loaded segment through the maximum: the Hertz semi-axis
    of a smooth contact, but only one contact patch of a rough one.

    Each edge is placed where ``p**2``, linear in position near a Hertz-like edge, reaches zero,
    extrapolated from the last two loaded nodes; this resolves the edge below one node, unlike a
    count of loaded nodes. ``reach`` bounds the extrapolation beyond the last loaded sample [samples]:
    1 on a grid line (the next node is unloaded), 2 on an interpolated cut.
    """
    edges = []
    for step in (1, -1):
        k = i0
        while 0 <= k + step < p_cut.size and p_cut[k + step] > thr:
            k += step
        p2_k, p2_in = p_cut[k] ** 2, p_cut[k - step] ** 2 if k != i0 else p_cut[k] ** 2
        frac = p2_k / (p2_in - p2_k) if p2_in > p2_k else 0.5
        edges.append((k - i0) * h + step * min(frac, reach) * h)
    return (edges[0] - edges[1]) / 2.0


def _rel_err(num: float, ref: float) -> float:
    """``(num - ref) / ref``; ``nan`` when the reference is missing, infinite or zero."""
    return math.nan if ref is None or not math.isfinite(ref) or ref == 0 else (num - ref) / ref


@functools.cache
def commits() -> dict:
    """HEAD commit of the axisforge, slippy and design-studies repositories, with ``"+dirty"``
    when tracked files other than ``.pyc`` differ from it (R-099); ``"unknown"`` when not
    readable (not a git checkout, git missing). Each repository is found from its imported package
    (design-studies: ``studies``). Read once per process: a study run starts from a
    committed state; in a long interactive kernel the value may be stale."""
    import axisforge

    import studies

    out = {}
    for key, module in (("axisforge", axisforge), ("slippy", slippy), ("design_studies", studies)):
        try:
            git = ["git", "-C", str(Path(module.__file__).resolve().parent)]     # TypeError: no __file__
            head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
            status = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                    text=True, timeout=10, check=True).stdout.splitlines()
            # tracked .pyc files (AxisForge tracks some) change on every import: not a change of the code
            dirty = [line for line in status if not line.rstrip().endswith(".pyc")]
            out[key] = (head + ("+dirty" if dirty else "")) if head else "unknown"
        except (OSError, subprocess.SubprocessError, TypeError):
            out[key] = "unknown"
    return out
