"""Hertz contact of two bodies as given, computed by SlipPY ``hertz_full`` (r02).

r02 runs Hertz with SlipPY ``hertz_full`` (``slippy/contact/hertz.py``, branch ``local-fixes``), the one
library function an r case may import (D-0036 amendment rule 13: analytical formulas José verified against
Johnson and Hamrock-Brewe, 2026-10-27). :func:`hertz` passes each body's own principal radii, the materials,
the load and the angle between the bodies to ``hertz_full`` as given and maps its outputs to
:class:`HertzResult`; the own exact solution (Carlson ``R_D``) is the check of ``hertz_full`` and lives in
``tests/test_r02.py``. Sources: Johnson, Contact Mechanics (1985), ch. 4; Hamrock and Brewe (1983); Deeg
(1996) inside ``hertz_full``. README sections 2-4. On the stress closures: first yield (Johnson ch. 6) and
rolling shakedown of a line contact (Johnson Sec. 9.2(b)).

Conventions (``hertz_full``'s, README section 4): each body has its own principal axes ``x``, ``y``; a radius
is positive for a convex surface, negative for a concave one, ``math.inf`` for a flat. ``angle_rad`` is the
angle between the ``x`` axes of the two bodies. ``a >= b`` (Johnson). SI units throughout.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from slippy.contact.hertz import hertz_full

__all__ = ["Validity", "HertzResult", "hertz", "hertz_point", "hamrock_brewe_fit", "SIZE_RATIO_MAX",
           "ALPHA_FIT_MAX", "line_stresses", "sphere_axis_stresses", "sphere_surface_stresses", "first_yield",
           "load_at_first_yield", "shakedown_limit"]

SIZE_RATIO_MAX = 0.1    # soft range: semi-axis / radius (P-02 policy; Johnson 1985 Sec. 4.2 only says 'much
                        # smaller than')
ALPHA_FIT_MAX = 100.0   # upper end of the Hamrock-Brewe fits, alpha = R_y / R_x (Tables 1-2)
# OPEN RC-01: relative tolerance of the root for b/a in hertz_full (SlipPY default 1e-6 leaves up to 6.5e-8 on
# a, b, p0, delta against the exact solution; 1e-12 leaves 6e-12 up to k_max/k_min = 1e4, above it brentq's fixed
# xtol 2e-12 on b/a governs, ~6e-11). integration_error keeps the SlipPY default 1e-6: hertz_full uses it in the
# root function only (its integrals for a, b and delta keep 1e-6 whatever is passed, OPEN RD-09), and quad does
# far better than asked (measured, not guaranteed).
ROOT_ERROR = 1e-12


@dataclass(frozen=True)
class Validity:
    """Soft validity range of a result (P-02 class ii; class iii clamps do not occur in r02).

    Attributes
    ----------
    in_range : bool
        ``ratio`` lies inside the range the formula is valid in.
    governing : str
        The quantity that sets ``ratio``, e.g. ``"a/r2"`` (largest semi-axis over the smallest finite
        ``|radius|`` of body 2).
    ratio : float
        Its value [-].
    clamp_acted : bool
        A clamp printed in a standard changed the result (always False here).
    """

    in_range: bool
    governing: str
    ratio: float
    clamp_acted: bool = False


@dataclass(frozen=True)
class HertzResult:
    """Hertz contact of two bodies (``hertz_full`` outputs, README section 4).

    Attributes
    ----------
    shape : {"sphere", "elliptical", "line"}
        ``hertz_full``'s ``contact_shape``.
    a_m, b_m : float
        Major and minor semi-axis of the contact, ``a_m >= b_m`` [m]. Line: ``a_m = inf``, ``b_m`` the
        half-width.
    p0_Pa, pm_Pa : float
        Maximum and mean contact pressure [Pa] (point: ``pm = F / (pi a b) = 2 p0 / 3``; line:
        ``pm = w / (2 b)``).
    delta_m : float or None
        Approach of distant points of the two bodies (sum of both deformations) [m]; None for a line
        (not defined by the half-space solution, Johnson 1985 Sec. 4.2(c); ``hertz_full`` gives none).
    area_m2 : float or None
        Contact area ``pi a b`` [m^2]; None for a line.
    E_star_Pa : float
        Contact modulus ``1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2`` [Pa] (Johnson's E*, not E' = 2 E*).
    Rx_rel_m, Ry_rel_m : float
        Principal relative radii of the gap (``relative_radii``) [m]. ``hertz_full`` puts first the smaller
        one, along the minor semi-axis ``b`` (its ``alpha`` is the direction of the largest summed curvature),
        so ``Rx_rel_m <= Ry_rel_m`` and ``Ry_rel_m`` lies along ``a``; the names are ``hertz_full``'s, not
        the ``x`` axis of a body.
    R_e_m : float
        Equivalent radius ``sqrt(Rx_rel Ry_rel)`` [m] (``r_e``).
    alpha_rad, beta_rad : float
        Orientation of the major semi-axis ``a``: it lies at ``alpha_rad`` from the ``x`` axis of body 1
        and at ``-beta_rad`` from the ``x`` axis of body 2, angles in the sense of ``angle_rad``
        (``alpha_rad + beta_rad = angle_rad`` modulo ``pi``; Johnson 1985 Sec. 4.1). Established in
        ``tests/test_r02.py`` against the eigenvectors of the curvature sum. Sphere: no orientation
        (``hertz_full``'s value kept). Line: ``a`` lies along the line. A body given with its axes swapped
        (the RD-03 workaround, no longer needed) moves the reference axis of its angle with it.
    k_n_N_per_m : float or None
        Tangent normal stiffness ``dF / d delta = 3 F / (2 delta)`` [N/m]; None for a line.
    validity : Validity
        Largest semi-axis over the smallest finite ``|radius|`` of each body, against ``SIZE_RATIO_MAX``.
    raw : dict
        The ``hertz_full`` dict, for its pressure and stress closures. Its ``alpha``, ``beta`` point along
        ``b`` (before its own ``pi/2`` turn). OPEN RD-04: ``raw["pressure_f"](x, y, transform=1)`` and
        ``raw["surface_displacement_b_f"][i](x, y, transform=1)`` are the mirror image (``y -> -y``) of the
        body-1 field the eigenvectors give; ``transform=2`` and ``transform=0`` (contact axes, ``a`` along
        x) agree with them.
    """

    shape: str
    a_m: float
    b_m: float
    p0_Pa: float
    pm_Pa: float
    delta_m: float | None
    area_m2: float | None
    E_star_Pa: float
    Rx_rel_m: float
    Ry_rel_m: float
    R_e_m: float
    alpha_rad: float
    beta_rad: float
    k_n_N_per_m: float | None
    validity: Validity
    raw: dict


def _pair(value, name: str) -> tuple[float, float]:
    """``value`` as (body 1, body 2) or (x, y): a number is used twice. Refuses anything else."""
    def real(v):
        return isinstance(v, numbers.Real) and not isinstance(v, bool)

    if real(value):
        return float(value), float(value)
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(real(v) for v in value):
        return float(value[0]), float(value[1])
    raise TypeError(f"{name} must be a number or a pair of numbers, got {value!r}")


def _size_validity(a: float, b: float, bodies) -> Validity:
    """Largest finite semi-axis over the smallest finite ``|radius|`` of each body (P-02 class ii).

    Johnson's condition (iii) of Sec. 4.2 (each body small against the contact) only; (i) and (ii), against
    the relative radii, are not checked (OPEN RD-07, with MG-08: José). A concave radius counts but never
    sets the ratio: a positive relative curvature along it needs a tighter convex radius on the other body.
    """
    s, axis = (b, "b") if math.isinf(a) else (a, "a")      # a line: the half-width
    candidates = [(s / min(abs(r) for r in radii if math.isfinite(r)), f"{axis}/{name}")
                  for name, radii in bodies if any(math.isfinite(r) for r in radii)]
    ratio, governing = max(candidates)
    return Validity(ratio <= SIZE_RATIO_MAX, governing, ratio)


def hertz(r1_m, r2_m, E_Pa, nu, load, *, angle_rad: float = 0.0, line: bool = False,
          integration_error: float = 1e-6, root_error: float = ROOT_ERROR) -> HertzResult:
    """Hertz contact of two smooth elastic bodies, each given in its own principal axes.

    Near the point of first contact each surface is a paraboloid with its own principal radii. The gap
    between them is the sum of the two curvature tensors, its principal relative radii set the contact
    ellipse ``p = p0 sqrt(1 - (s/a)^2 - (t/b)^2)`` (Johnson 1985 Sec. 4.1, Eq. (4.4); Sec. 4.2). A line
    contact (``line=True``) is the plane-strain strip ``p = p0 sqrt(1 - (x/b)^2)``.

    Parameters
    ----------
    r1_m, r2_m : float or (float, float)
        Principal radii ``(R_x, R_y)`` of body 1 and body 2, each in its OWN principal axes [m]; a number
        is a body of revolution ``(R, R)``. Convex > 0, concave < 0, flat ``math.inf``.
    E_Pa : float or (float, float)
        Young's modulus of both bodies, or (body 1, body 2) [Pa].
    nu : float or (float, float)
        Poisson's ratio of both bodies, or (body 1, body 2) [-].
    load : float
        Normal load [N]; with ``line=True`` the load per unit length of the line [N/m].
    angle_rad : float, optional
        Angle between the ``x`` axis of body 1 and the ``x`` axis of body 2 [rad]; 0 when the axes
        coincide. Only ``angle_rad`` modulo ``pi`` matters.
    line : bool, optional
        True for a line contact (``hertz_full`` refuses to guess: one relative radius over 1e5 times the
        other is a line and must be flagged).
    integration_error, root_error : float, optional
        ``hertz_full``'s relative tolerances of the integrals inside its root function (only there,
        OPEN RD-09) and of the root ``b/a``; defaults 1e-6 (SlipPY's) and ``ROOT_ERROR = 1e-12`` (OPEN
        RC-01; SlipPY's default 1e-6 leaves up to 6.5e-8 relative on a, b, p0, delta).

    Returns
    -------
    HertzResult

    Raises
    ------
    TypeError
        A radius, modulus or Poisson's ratio that is not a real number (bool refused) or a pair of them.
    ValueError
        From r02: ``E <= 0`` or not finite, ``nu`` outside (-1, 0.5), a load that is not finite
        (``hertz_full`` checks none of them; its zero-modulus check never runs, OPEN RD-08).
        From ``hertz_full``, passed through: a zero radius, ``load <= 0``, a negative relative radius
        (a concave body tighter than the convex one), a conformal pair, a line contact without
        ``line=True`` and ``line=True`` on a point contact, and a curvature ratio above about 7.9e4 (its
        root search for ``b/a`` in [1e-5, 1] fails, OPEN RC-02). The "There is a bug in this program"
        error of two bodies both more curved along ``y`` (RD-03) is gone with SlipPY ``review-fixes-sr1``
        70790ac. A negative
        relative radius also warns (RuntimeWarning, ``r_e`` is computed before the check).

    Notes
    -----
    Assumptions (Hertz): smooth frictionless surfaces, linear elastic isotropic bodies, each treated as a
    half-space, normal load only, no adhesion. The half-space needs contact dimensions small against the
    radii: the ratio is returned in ``validity`` (soft range ``<= SIZE_RATIO_MAX``, P-02 class ii), not
    refused. Give the bodies as they are, not an equivalent body against a flat: the validity is judged
    per body.

    Mapping of the ``hertz_full`` outputs::

        hertz_full          HertzResult
        contact_shape       shape
        contact_radii       sorted -> a_m >= b_m      (line: a_m = inf, b_m = the smaller entry)
        max_pressure        p0_Pa
        mean_pressure       pm_Pa
        total_deflection    delta_m                   (line: none -> None)
        contact_area        area_m2                   (line: inf -> None)
        e_star              E_star_Pa
        relative_radii      Rx_rel_m, Ry_rel_m
        r_e                 R_e_m
        alpha, beta         alpha_rad, beta_rad       (+ pi/2 when Rx_rel < Ry_rel: on the major axis,
                                                       OPEN RD-05)
        -                   k_n_N_per_m = 3 F / (2 delta)
        (the dict)          raw

    Examples
    --------
    A 12.7 mm steel ball on a steel flat, 500 N; two steel cylinders R 10 mm crossed at 45 deg, 100 N:

    >>> r = hertz(6.35e-3, math.inf, 210e9, 0.3, 500.0)
    >>> r.shape, round(r.p0_Pa / 1e9, 3), round(r.a_m * 1e3, 4)
    ('sphere', 3.173, 0.2743)
    >>> r = hertz((10e-3, math.inf), (10e-3, math.inf), 210e9, 0.3, 100.0, angle_rad=math.pi / 4)
    >>> r.shape, round(r.p0_Pa / 1e6, 3), round(r.b_m * 1e3, 6)
    ('elliptical', 1178.488, 0.11269)
    """
    r1, r2 = _pair(r1_m, "r1_m"), _pair(r2_m, "r2_m")
    E, v = _pair(E_Pa, "E_Pa"), _pair(nu, "nu")
    if not all(0.0 < e < math.inf for e in E):
        raise ValueError(f"E_Pa must be positive and finite, got {E_Pa}")
    if not all(-1.0 < n < 0.5 for n in v):
        raise ValueError(f"nu must lie in (-1, 0.5), got {nu}")
    if not math.isfinite(load):                             # hertz_full lets a NaN load through
        raise ValueError(f"load must be finite, got {load}")

    sol = hertz_full(r1=r1, r2=r2, moduli=E, v=v, load=load, angle=angle_rad, line=line,
                     integration_error=integration_error, root_error=root_error)
    point = sol["contact_shape"] != "line"
    b, a = sorted(float(r) for r in sol["contact_radii"])
    if not point:   # hertz_full puts inf only where a relative radius is exactly inf, not above its 1e5 ratio
        a = math.inf
    Rx_rel, Ry_rel = (float(r) for r in sol["relative_radii"])
    # hertz_full's alpha, beta: the direction of the largest summed curvature (b); turned onto a (OPEN RD-05)
    turn = math.pi / 2 if Rx_rel < Ry_rel else 0.0
    delta = float(sol["total_deflection"]) if point else None
    return HertzResult(shape=sol["contact_shape"], a_m=a, b_m=b, p0_Pa=float(sol["max_pressure"]),
                       pm_Pa=float(sol["mean_pressure"]), delta_m=delta,
                       area_m2=float(sol["contact_area"]) if point else None, E_star_Pa=float(sol["e_star"]),
                       Rx_rel_m=Rx_rel, Ry_rel_m=Ry_rel, R_e_m=float(sol["r_e"]),
                       alpha_rad=float(sol["alpha"]) + turn, beta_rad=float(sol["beta"]) + turn,
                       k_n_N_per_m=1.5 * load / delta if point else None,
                       validity=_size_validity(a, b, (("r1", r1), ("r2", r2))), raw=sol)


def hertz_point(R1x_m, R1y_m, R2x_m, R2y_m, E1_Pa, nu1, E2_Pa, nu2, F_N) -> HertzResult:
    """Pre-R1d call kept for ``tests/test_slippy_bridge.py`` (RC-03): :func:`hertz` at ``angle_rad = 0``.

    Note ``a_m >= b_m`` now (before R1d ``b`` lay along ``x``).
    """
    return hertz((R1x_m, R1y_m), (R2x_m, R2y_m), (E1_Pa, E2_Pa), (nu1, nu2), F_N)


def hamrock_brewe_fit(alpha: float) -> dict:   # OPEN MG-04: dict as classes_and_workflow H.1, not a dataclass
    """Hamrock-Brewe curve fits of the ellipticity and the elliptic integrals, ``alpha >= 1``.

    Parameters
    ----------
    alpha : float
        Radius ratio ``R_y / R_x`` of the equivalent body (Hamrock-Brewe Eq. (6)) [-].

    Returns
    -------
    dict
        ``k``: ellipticity ``D_y / D_x`` (Eq. (29)); ``E``: second-kind integral (Eq. (30));
        ``F``: first-kind integral (Eq. (32)), with ``q = pi/2 - 1`` (Eq. (31)); ``validity``:
        ``alpha`` against the fitted range (soft, ``alpha <= 100``, Tables 1-2).

    Raises
    ------
    ValueError
        ``alpha < 1``: the branch ``0.01 <= alpha < 1`` (Table 4) is not implemented.
    """
    if not alpha >= 1.0:
        raise ValueError(f"alpha must be >= 1 (the alpha < 1 branch is not implemented), got {alpha}")
    q = math.pi / 2.0 - 1.0                                             # Eq. (31)
    return {"k": alpha ** (2.0 / math.pi),                              # Eq. (29)
            "E": 1.0 + q / alpha,                                       # Eq. (30)
            "F": math.pi / 2.0 + q * math.log(alpha),                   # Eq. (32)
            "validity": Validity(alpha <= ALPHA_FIT_MAX, "alpha", alpha)}


# ---- subsurface stresses: hertz_full's closures (R_VERIFIED: stress closures verified by José 2026-11-29) ----

def _principal_plane(s_xx, s_zz, t_xz, s_yy):
    """Principal stresses of a plane field with ``s_yy`` principal: (s1, s2, s3), s1 >= s2 >= s3 [Pa]."""
    c, r = (s_xx + s_zz) / 2.0, np.sqrt(((s_xx - s_zz) / 2.0) ** 2 + t_xz ** 2)
    s = np.sort(np.stack(np.broadcast_arrays(c + r, c - r, s_yy)), axis=0)
    return s[2], s[1], s[0]


def _derived(s1, s2, s3):
    """tau_max = (s1 - s3)/2 (the 3-D maximum shear) and von Mises from the principal stresses [Pa]."""
    vm = np.sqrt(((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2) / 2.0)
    return {"s1": s1, "s2": s2, "s3": s3, "tau_max": (s1 - s3) / 2.0, "vm": vm}


def line_stresses(result: HertzResult, x_m, z_m, nu: float) -> dict:
    """Plane-strain stress field under a Hertz line contact (``hertz_full``'s ``stress_f`` closure).

    McEwen's closed form of the field under ``p = p0 sqrt(1 - (x/b)^2)`` (Johnson 1985 Eqs (4.48a, b), (4.49a-c),
    PDF p. 112-114; ``m`` has the sign of ``z``, ``n`` the sign of ``x``, Johnson p. 103: the SR1a-12 fix of SlipPY
    70790ac), with ``s_yy = nu (s_xx + s_zz)`` along the line (plane strain).

    Parameters
    ----------
    result : HertzResult
        A line contact (``shape == "line"``); ``b_m`` is the half-width, ``p0_Pa`` the peak.
    x_m, z_m : array_like
        Position across the line (rolling direction) and depth below the surface (``z > 0``) [m].
    nu : float
        Poisson's ratio of the body whose field is wanted [-] (it enters ``s_yy`` only).

    Returns
    -------
    dict
        ``s_xx``, ``s_yy``, ``s_zz``, ``tau_xz`` (tension positive), the principal stresses ``s1 >= s2 >= s3``,
        ``tau_max = (s1 - s3)/2`` and von Mises ``vm`` [Pa], arrays of the broadcast shape.
    """
    if result.shape != "line":
        raise ValueError(f"line_stresses takes a line contact, got {result.shape!r}")
    st = result.raw["stress_f"](np.asarray(x_m, dtype=float), np.asarray(z_m, dtype=float))
    s_xx, s_zz, t_xz = st["sigma_x"], st["sigma_z"], st["tau_xz"]
    s_yy = nu * (s_xx + s_zz)
    return {"s_xx": s_xx, "s_yy": s_yy, "s_zz": s_zz, "tau_xz": t_xz,
            **_derived(*_principal_plane(s_xx, s_zz, t_xz, s_yy))}


def _body(result: HertzResult, body: int, shape: str) -> int:
    if result.shape != shape:
        raise ValueError(f"takes a {shape} contact, got {result.shape!r}")
    if body not in (1, 2):
        raise ValueError(f"body must be 1 or 2, got {body!r}")
    return body - 1


def sphere_axis_stresses(result: HertzResult, z_m, body: int = 1) -> dict:
    """Stresses on the axis of a Hertz circular contact (``hertz_full``'s ``stress_z_axis_b_f`` closure).

    Johnson 1985 Eq. (3.45a, b) (via ``hertz_full``): ``s_r = s_theta`` and ``s_z`` are principal on the
    axis; ``tau_max = |s_z - s_r| / 2`` and ``vm = |s_z - s_r|``.

    Parameters
    ----------
    result : HertzResult
        A circular contact (``shape == "sphere"``).
    z_m : array_like
        Depth below the surface on the axis [m], > 0.
    body : {1, 2}
        The body whose Poisson's ratio is used (as given to :func:`hertz`).

    Returns
    -------
    dict
        ``s_r``, ``s_theta``, ``s_z``, ``tau_max``, ``vm`` [Pa] (tension positive).
    """
    k = _body(result, body, "sphere")
    st = result.raw["stress_z_axis_b_f"][k](np.asarray(z_m, dtype=float))
    s_r, s_t, s_z = st["sigma_r"], st["sigma_theta"], st["sigma_z"]
    return {"s_r": s_r, "s_theta": s_t, "s_z": s_z, "tau_max": np.abs(s_z - s_r) / 2.0, "vm": np.abs(s_z - s_r)}


def sphere_surface_stresses(result: HertzResult, r_m, body: int = 1) -> dict:
    """Stresses on the surface of a Hertz circular contact (``hertz_full``'s ``stress_surface_axis_b_f``).

    Johnson 1985 Eq. (3.43a-c), PDF p. 62 (via ``hertz_full``; the centre limit ``s_r = s_theta = -(1 + 2 nu) p0/2``,
    Johnson p. 94, SR1a-21). Inside ``r <= a`` only; outside the closure returns 0 (Johnson's (3.44) is not coded).

    Returns
    -------
    dict
        ``s_r``, ``s_theta``, ``s_z`` [Pa] (tension positive) at the radii ``r_m`` [m].
    """
    k = _body(result, body, "sphere")
    st = result.raw["stress_surface_axis_b_f"][k](np.asarray(r_m, dtype=float))
    return {"s_r": st["sigma_r"], "s_theta": st["sigma_theta"], "s_z": st["sigma_z"]}


# ---- first yield and shakedown (Johnson 1985 Sec. 6.1, 9.2(b)): built on the closures above ----

# Tensile yield stress over shear yield stress, Y / k, of each criterion (Johnson 1985 (6.1)-(6.3), PDF p. 163):
# von Mises J2 = k^2 = Y^2/3; Tresca max abs(s_i - s_j) = 2k = Y; reduced stress max abs(s_i - s_mean) = k = 2Y/3.
_Y_OVER_K = {"tresca": 2.0, "von_mises": math.sqrt(3.0), "reduced": 1.5}


def first_yield(result: HertzResult, criterion: str, *, nu: float | None = None, body: int = 1) -> dict:
    """Contact pressure at first yield of a Hertz line or circular contact, and the depth where yield begins.

    Under a frictionless Hertz contact the stresses are compressive everywhere near the surface, so the material
    first yields below it, on the axis of symmetry (Johnson 1985 Sec. 6.1(a), (b), PDF p. 164-165). Each criterion
    is written as an equivalent shear stress ``tau_eq`` that reaches the shear yield stress ``k`` at yield:

    - ``"tresca"`` (6.2): ``tau_eq = (s1 - s3)/2``, the maximum shear stress (``tau_max`` of the closures);
    - ``"von_mises"`` (6.1): ``tau_eq = sqrt(J2) = vm / sqrt(3)``;
    - ``"reduced"`` (6.3): ``tau_eq = max abs(s_i - s_mean)``, ``s_mean = (s1 + s2 + s3)/3``.

    Elastic stresses scale with ``p0``, so ``tau_eq / p0`` is a fixed function of ``z/a`` (and ``nu``); its maximum
    on the axis gives ``(p0)_Y = k / max(tau_eq / p0)``. The stresses are those of :func:`line_stresses` (McEwen,
    plane strain, ``s_yy = nu (s_xx + s_zz)``) and :func:`sphere_axis_stresses` (Eq. (3.45); ``s_r = s_theta``
    and ``s_z`` principal on the axis), i.e. ``hertz_full``'s closures; nothing is re-derived here.

    Parameters
    ----------
    result : HertzResult
        A line (``shape == "line"``) or circular (``"sphere"``) contact. Only the ratios matter: any load gives
        the same dimensionless answer.
    criterion : {"tresca", "von_mises", "reduced"}
        Yield criterion, Johnson (6.2), (6.1), (6.3).
    nu : float, optional
        Poisson's ratio [-] of the body that yields; required for a line (it enters ``s_yy``), refused for a
        circle (the closure carries the body's own ``nu``: choose it with ``body``).
    body : {1, 2}
        Circle only: the body whose stresses are used (its ``nu`` as given to :func:`hertz`).

    Returns
    -------
    dict
        ``criterion``; ``peak_over_p0``: ``max tau_eq / p0`` on the axis [-] (Tresca: ``(tau1)max / p0``; von
        Mises: ``sqrt(J2max) / p0``; reduced: ``max abs(s_i - s_mean) / p0``); ``p0_Y_over_k``, ``p0_Y_over_Y``:
        the maximum contact pressure at first yield over the shear and the tensile yield stress [-];
        ``z_Y_over_a``: depth of first yield over Johnson's ``a`` (the half-width ``b_m`` of a line, the radius
        ``a_m`` of a circle) [-].

    Raises
    ------
    ValueError
        An unknown criterion; an elliptical contact (``hertz_full`` has no stress closure for it: Johnson
        Sec. 6.1(c), DC-006, text only); ``nu`` missing for a line or given for a circle; ``body`` not 1 or 2.

    Notes
    -----
    Assumptions: smooth frictionless normal contact (no traction), linear elastic isotropic half-spaces,
    elastic-perfectly plastic onset (first yield only: no hardening, no residual stress). The maximum is sought
    on the axis only, as Johnson states for these criteria and shapes; the surface values are lower (line, x = 0:
    Tresca 0.2 p0, von Mises sqrt(J2) 0.23 p0 at nu = 0.3).
    """
    if criterion not in _Y_OVER_K:
        raise ValueError(f"criterion must be one of {sorted(_Y_OVER_K)}, got {criterion!r}")
    if result.shape == "line":
        if nu is None:
            raise ValueError("a line contact needs nu (plane strain: s_yy = nu (s_xx + s_zz))")
        a = result.b_m                                          # Johnson's a of a line is the half-width

        def stresses(z_m):
            return line_stresses(result, 0.0, z_m, nu)          # x = 0: the axis of symmetry
    elif result.shape == "sphere":
        if nu is not None:
            raise ValueError("a circle takes nu from the body given to hertz: pass body=, not nu=")
        a = result.a_m

        def stresses(z_m):
            return sphere_axis_stresses(result, z_m, body)
    else:
        raise ValueError(f"first_yield takes a line or circular contact, got {result.shape!r} "
                         "(no stress closure of an elliptical contact in hertz_full)")

    def tau_eq_over_p0(z_over_a):
        st = stresses(np.asarray(z_over_a, dtype=float) * a)
        if criterion == "tresca":
            # 3-D (s1 - s3)/2; Johnson (6.4) uses the in-plane tau1 with s_y intermediate: same at the maximum (0.30 p0)
            tau = st["tau_max"]
        elif criterion == "von_mises":
            tau = st["vm"] / math.sqrt(3.0)                     # sqrt(J2), J2 = vm^2 / 3
        else:
            # principal stresses: s1 >= s2 >= s3 of the line; s_r = s_theta and s_z on the circle's axis
            s = np.stack([st["s1"], st["s2"], st["s3"]] if "s1" in st else [st["s_r"], st["s_theta"], st["s_z"]])
            tau = np.max(np.abs(s - s.mean(axis=0)), axis=0)
        return tau / result.p0_Pa

    # coarse search on the axis, then a bounded Brent refinement around the best node. 0.001a steps from 0.01a
    # (the closures are exact at z -> 0 but the surface is not the maximum) to 3a (the maxima lie at 0.4-0.8a)
    grid = np.linspace(0.01, 3.0, 2991)
    k = int(np.argmax(tau_eq_over_p0(grid)))
    if not 0 < k < grid.size - 1:
        raise RuntimeError(f"maximum of tau_eq at the edge of the search, z/a = {grid[k]}")
    best = minimize_scalar(lambda s: -float(tau_eq_over_p0(s)), bounds=(grid[k - 1], grid[k + 1]),
                           method="bounded", options={"xatol": 1e-10})   # depth to 1e-10 a, far below 0.005a
    peak = -float(best.fun)
    return {"criterion": criterion, "peak_over_p0": peak, "p0_Y_over_k": 1.0 / peak,
            "p0_Y_over_Y": 1.0 / (peak * _Y_OVER_K[criterion]),   # (p0)_Y = k / peak and k = Y / (Y/k)
            "z_Y_over_a": float(best.x)}


def load_at_first_yield(p0_Y_Pa: float, R_m: float, E_star_Pa: float, *, line: bool) -> float:
    """Load at which a Hertz line or circular contact reaches the pressure of first yield.

    The Hertz pressure, inverted for the load: line (4.45) ``p0 = (P E* / (pi R))^(1/2)`` gives Johnson (6.7)
    ``P_Y = pi R (p0)_Y^2 / E*``, PDF p. 164; circle (4.24) ``p0 = (6 P E*^2 / (pi^3 R^2))^(1/3)`` gives (6.10)
    ``P_Y = pi^3 R^2 (p0)_Y^3 / (6 E*^2)``, PDF p. 165.

    Parameters
    ----------
    p0_Y_Pa : float
        Maximum contact pressure at first yield [Pa], e.g. ``first_yield(...)["p0_Y_over_Y"] * Y``.
    R_m : float
        Relative radius ``1/R = 1/R1 + 1/R2`` [m] (``HertzResult.Rx_rel_m`` of a line; ``R_e_m`` of a circle).
    E_star_Pa : float
        Contact modulus ``E*`` [Pa] (Johnson's, not ``E' = 2 E*``).
    line : bool
        True: line contact, load per unit length [N/m]; False: circular contact, load [N].

    Returns
    -------
    float
        ``P_Y`` [N/m] for a line, [N] for a circle.

    Raises
    ------
    ValueError
        A value that is not positive and finite.

    Notes
    -----
    Same assumptions as :func:`hertz` (smooth, frictionless, elastic half-spaces). The yield stress grows the
    load as ``(p0)_Y^2 / E*`` (line) or ``(p0)_Y^3 / E*^2`` (circle): hard and compliant surfaces carry more.
    """
    for name, value in (("p0_Y_Pa", p0_Y_Pa), ("R_m", R_m), ("E_star_Pa", E_star_Pa)):
        if not 0.0 < value < math.inf:
            raise ValueError(f"{name} must be positive and finite, got {value}")
    if line:
        return math.pi * R_m * p0_Y_Pa ** 2 / E_star_Pa                               # (6.7)
    return math.pi ** 3 * R_m ** 2 * p0_Y_Pa ** 3 / (6.0 * E_star_Pa ** 2)            # (6.10)


def shakedown_limit(result: HertzResult) -> dict:
    """Shakedown limit of a frictionless rolling line contact (Melan's theorem, Johnson 1985 (9.6)-(9.8)).

    In repeated rolling the elastic field of :func:`line_stresses` passes every point at a fixed depth. Residual
    stresses left by early plastic flow can only be ``(s_x)_r(z)``, ``(s_y)_r(z)`` (uniform in x, no residual
    ``s_z`` or shear: steady rolling, free surface). With ``(s_y)_r`` chosen to keep ``s_y`` the intermediate
    principal stress, Tresca in the x-z plane reads (9.6) ``((s_x + (s_x)_r - s_z)/2)^2 + tau_zx^2 <= k^2``. The
    best residual ``(s_x)_r = s_z - s_x`` cancels the first term at the point of maximum ``tau_zx``, so the
    contact shakes down while ``max abs(tau_zx) <= k``: ``(p0)_S = k / max(abs(tau_zx) / p0)`` (9.7), PDF p. 299
    (von Mises gives the same, Johnson).

    Parameters
    ----------
    result : HertzResult
        A line contact (``shape == "line"``); any load (the answer is dimensionless).

    Returns
    -------
    dict
        ``tau_zx_max_over_p0``: ``max abs(tau_zx) / p0`` [-]; ``p0_S_over_k``: shakedown pressure over the shear
        yield stress [-]; ``x_over_a``, ``z_over_a``: the point of the maximum on the side ``x > 0`` (where
        ``tau_xz < 0``; its mirror at ``-x`` has the opposite sign), over the half-width ``b_m`` [-];
        ``sx_r_over_p0``: ``(s_x)_r / p0 = (s_z - s_x) / p0`` at that point, the residual of (9.6) [-].
        ``(s_y)_r`` of (9.8) is not returned: Johnson only requires it to keep ``s_y`` intermediate (no formula).

    Raises
    ------
    ValueError
        Not a line contact.

    Notes
    -----
    Assumptions: frictionless pure rolling, plane strain, elastic-perfectly plastic material, elastic
    half-space field, a steady state of residual stress (Melan). Free rolling only: traction moves the maximum
    toward the surface (Johnson Fig. 9.4, not covered).
    """
    if result.shape != "line":
        raise ValueError(f"shakedown_limit takes a line contact, got {result.shape!r}")
    b, p0 = result.b_m, result.p0_Pa

    def field(x_over_a, z_over_a):
        # nu enters s_yy only, which (9.6) does not use: any value gives the same s_xx, s_zz, tau_xz
        return line_stresses(result, np.asarray(x_over_a) * b, np.asarray(z_over_a) * b, 0.0)

    # coarse grid on x >= 0 (tau_xz is odd in x), step 0.01a, then Nelder-Mead from the best node
    x, z = np.meshgrid(np.linspace(0.0, 2.0, 201), np.linspace(0.01, 2.0, 200), indexing="ij")
    i, j = np.unravel_index(int(np.argmax(np.abs(field(x, z)["tau_xz"]))), x.shape)
    best = minimize(lambda v: -abs(float(field(v[0], v[1])["tau_xz"])) / p0, x0=(x[i, j], z[i, j]),
                    method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15})
    xs, zs = (float(v) for v in best.x)
    st = field(xs, zs)
    tau = abs(float(st["tau_xz"])) / p0
    return {"tau_zx_max_over_p0": tau, "p0_S_over_k": 1.0 / tau, "x_over_a": xs, "z_over_a": zs,
            "sx_r_over_p0": float(st["s_zz"] - st["s_xx"]) / p0}   # (9.6): (s_x)_r = s_z - s_x
