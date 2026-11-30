"""Stress field under a uniform normal pressure on a rectangle of an elastic half-space (r102).

The analytical brick of the subsurface superposition (v108): a pressure ``p`` uniform on ``|x| <= a``,
``|y| <= b`` of the surface ``z = 0`` of a linear elastic isotropic half-space ``z > 0`` (Love 1929, sec. 2.5,
journal p. 383-388). Written here from the Boussinesq potentials, independently of SlipPY's kernels (D-0036
amendment rule 13: an r is an independent judge).

Method. With ``rho^2 = (x - xi)^2 + (y - eta)^2 + z^2`` and the two potentials of the loaded area

    psi1 = p * iint ln(rho + z) dxi deta,      psi = d(psi1)/dz = p * iint 1/rho dxi deta,

the stresses of a normal surface pressure are (Love 1929 sec. 1; Johnson 1985 sec. 3.2, the Boussinesq potentials
with the tangential tractions zero; compressive pressure positive, tension positive in the stresses)

    2 pi s_xx = 2 nu psi_z - z psi_xx - (1 - 2 nu) psi1_xx
    2 pi s_yy = 2 nu psi_z - z psi_yy - (1 - 2 nu) psi1_yy
    2 pi s_zz = psi_z - z psi_zz
    2 pi s_xy = -z psi_xy - (1 - 2 nu) psi1_xy
    2 pi s_xz = -z psi_xz,     2 pi s_yz = -z psi_yz.

Each derivative is a double integral over the rectangle of a kernel ``k(u, v, z)``, ``u = x - xi``, ``v = y - eta``;
with a corner function ``F`` such that ``d2F/(du dv) = k`` it is the corner sum

    S[F] = F(x + a, y + b) - F(x - a, y + b) - F(x + a, y - b) + F(x - a, y - b).

The corner functions used (each checked symbolically: ``d2F/(du dv) - k = 0``; evidence of the code run
2026-11-29, ``derive3.py``):

    psi_z  : -atan(u v / (z rho))                 psi_xy : 1/rho
    psi_xx : u / (rho (rho + v))                  psi_yy : v / (rho (rho + u))
    psi_zz : -(psi_xx + psi_yy) corner (Laplace)   psi_xz : z / (rho (rho + v)),  psi_yz : z / (rho (rho + u))
    psi1_xx: atan(u v (rho - z) / (u^2 rho + v^2 z))
    psi1_yy: atan(u v (rho - z) / (v^2 rho + u^2 z))
    psi1_xy: ln(rho + z)

The two ``psi1`` arctangents are ``atan(v/u) - atan(v z/(u rho))`` (and the same with u, v swapped) combined into
one argument, which has no branch jump (its denominator is positive) and is finite on ``u = 0``.
Checks (tests): the long strip limit (Love 1929 sec. 2.6), the surface value ``s_zz -> -p`` inside the patch as
``z -> 0+``, a direct quadrature of the Boussinesq point-load field over the rectangle, symmetry.

The other pressure patches on a half-space (added 2026-11-30, plan item 10; Johnson 1985 sec. 2.5 and 3.4, read on
the rendered pages): the uniform pressure on a circle (surface displacements (3.29)-(3.30), axis stresses (3.32)-
(3.33)), the rigid flat circular punch ((3.34)-(3.38)) and the uniform pressure on a strip in plane strain
((2.27)). They are judged in ``tests/test_r102_patches.py`` (README section 6, P1-P5).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk

__all__ = ["patch_stresses", "COMPONENTS", "circle_displacements", "circle_axis_stresses", "flat_punch",
           "strip_stresses"]

COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")


def _corners(f, x, y, z, a, b):
    """Corner sum ``S[f]`` over the rectangle ``|xi| <= a``, ``|eta| <= b`` at the points ``x, y, z``."""
    return f(x + a, y + b, z) - f(x - a, y + b, z) - f(x + a, y - b, z) + f(x - a, y - b, z)


def _rho(u, v, z):
    return np.sqrt(u * u + v * v + z * z)


def _psi_z(u, v, z):
    return -np.arctan(u * v / (z * _rho(u, v, z)))


def _psi_xx(u, v, z):
    r = _rho(u, v, z)
    return u / (r * (r + v))


def _psi_yy(u, v, z):
    r = _rho(u, v, z)
    return v / (r * (r + u))


def _psi_xy(u, v, z):
    return 1.0 / _rho(u, v, z)


def _psi_xz(u, v, z):
    r = _rho(u, v, z)
    return z / (r * (r + v))


def _psi_yz(u, v, z):
    r = _rho(u, v, z)
    return z / (r * (r + u))


def _ratio_atan(num, den):
    """``atan(num/den)`` with ``den >= 0``; 0 where both vanish (the point is on the vertical through a corner,
    ``u = v = 0``, where the limit of the argument is 0)."""
    safe = np.where(den > 0, den, 1.0)
    return np.where(den > 0, np.arctan(num / safe), 0.0)


def _psi1_xx(u, v, z):
    r = _rho(u, v, z)
    return _ratio_atan(u * v * (r - z), u * u * r + v * v * z)


def _psi1_yy(u, v, z):
    r = _rho(u, v, z)
    return _ratio_atan(u * v * (r - z), v * v * r + u * u * z)


def _psi1_xy(u, v, z):
    return np.log(_rho(u, v, z) + z)


def patch_stresses(x, y, z, a: float, b: float, nu: float, p: float = 1.0) -> dict[str, np.ndarray]:
    """Six stress components under a uniform normal pressure ``p`` on the rectangle ``|x| <= a``, ``|y| <= b``.

    Parameters
    ----------
    x, y, z : array_like
        Field points (broadcast together) [m]; ``z > 0`` is the depth below the loaded surface.
    a, b : float
        Half-sides of the loaded rectangle along x and y [m], > 0.
    nu : float
        Poisson's ratio of the half-space [-], in (-1, 0.5).
    p : float, optional
        Pressure on the rectangle [Pa], positive in compression (default 1: stresses per unit pressure).

    Returns
    -------
    dict
        ``"xx", "yy", "zz", "xy", "xz", "yz"`` -> stress [Pa] (tension positive; ``zz = -p`` just under the
        loaded patch), arrays of the broadcast shape. The field does not depend on Young's modulus.

    Raises
    ------
    ValueError
        ``z <= 0`` anywhere (the closed forms hold inside the solid; use a small positive depth for the surface),
        ``a`` or ``b`` not positive, ``nu`` outside (-1, 0.5).

    Notes
    -----
    Points on a vertical through an edge or a corner of the patch (``|x| = a`` or ``|y| = b``) are regular for
    ``z > 0``. Far from the patch the field tends to Boussinesq's point load ``P = 4 a b p``; there the corner sum
    subtracts nearly equal numbers and loses relative accuracy (absolute accuracy stays near machine precision
    times p). The same round-off limits very elongated patches: for ``b/a`` above about 1e5 terms such as
    ``rho + v`` with ``|v| ~ b`` cancel near the patch (at ``(a, 0.5 a)``, ``s_xz`` against the strip: -1.3e-6 p at
    ``b = 1e5 a``, +7.6e-5 p at ``1e6 a``, +1.3e-2 p at ``1e7 a``); use ``b <= 1e5 a`` for a long strip.
    """
    x, y, z = (np.asarray(t, dtype=float) for t in (x, y, z))
    if np.any(z <= 0):
        raise ValueError("patch_stresses: z must be > 0 (inside the solid)")
    if not (a > 0 and b > 0):
        raise ValueError(f"patch_stresses: half-sides must be positive, got a={a}, b={b}")
    if not -1.0 < nu < 0.5:
        raise ValueError(f"patch_stresses: nu must lie in (-1, 0.5), got {nu}")
    S = lambda f: _corners(f, x, y, z, a, b)  # noqa: E731
    psi_z, psi_xx, psi_yy = S(_psi_z), S(_psi_xx), S(_psi_yy)
    psi_zz = -(psi_xx + psi_yy)                       # psi is harmonic
    c = p / (2.0 * np.pi)
    return {"xx": c * (2 * nu * psi_z - z * psi_xx - (1 - 2 * nu) * S(_psi1_xx)),
            "yy": c * (2 * nu * psi_z - z * psi_yy - (1 - 2 * nu) * S(_psi1_yy)),
            "zz": c * (psi_z - z * psi_zz),
            "xy": c * (-z * S(_psi_xy) - (1 - 2 * nu) * S(_psi1_xy)),
            "xz": c * (-z * S(_psi_xz)),
            "yz": c * (-z * S(_psi_yz))}


# ---- Other pressure patches: circle, rigid flat punch, strip (Johnson 1985) ----------------------------------------

def _check_patch(name, a, nu, E=None):
    """Common guards: half-width ``a`` > 0, ``nu`` in (-1, 0.5] (0.5 allowed: the closed forms below hold for an
    incompressible solid, ``1 - 2 nu = 0``), Young's modulus > 0 when the result depends on it."""
    if not a > 0:
        raise ValueError(f"{name}: the radius / half-width a must be positive, got {a}")
    if not -1.0 < nu <= 0.5:
        raise ValueError(f"{name}: nu must lie in (-1, 0.5], got {nu}")
    if E is not None and not E > 0:
        raise ValueError(f"{name}: Young's modulus must be positive, got {E}")


def circle_displacements(r, a: float, E: float, nu: float, p: float = 1.0) -> dict[str, np.ndarray]:
    """Surface displacements of a half-space under a pressure ``p`` uniform on the circle ``r <= a``.

    Parameters
    ----------
    r : array_like
        Radial distance of the surface point from the centre of the circle [m], >= 0.
    a : float
        Radius of the loaded circle [m], > 0.
    E, nu : float
        Young's modulus [Pa] and Poisson's ratio [-] of the half-space. For two elastic bodies pressed by the same
        pressure, each displaces by its own ``(1 - nu^2)/E`` share (the sum is the ``1/E*`` of Hertz theory).
    p : float, optional
        Pressure [Pa], positive in compression (default 1).

    Returns
    -------
    dict
        ``"uz"``: normal displacement [m], positive into the solid (the direction of the pressure);
        ``"ur"``: radial displacement [m], positive away from the centre (negative: the surface is pulled
        towards the load). Arrays of the shape of ``r``.

    Notes
    -----
    Johnson 1985 sec. 3.4(a), p. 56-58 (PDF 66-68), the Boussinesq point-load surface displacements (normal
    (3.23), tangential (3.22a)) integrated over the circle (linear elastic isotropic half-space, small strains, frictionless surface):

    * inside, ``r <= a``: ``uz = 4 (1 - nu^2) p a E(r/a) / (pi E)`` (3.29a), ``ur = -(1 - 2 nu)(1 + nu) p r / (2E)``
      (3.29b); centre ``2 (1 - nu^2) p a / E``, edge ``4 (1 - nu^2) p a / (pi E)``, mean over the circle
      ``16 (1 - nu^2) p a / (3 pi E)``;
    * outside, ``r > a``: ``uz = 4 (1 - nu^2) p r {E(a/r) - (1 - a^2/r^2) K(a/r)} / (pi E)`` (3.30a),
      ``ur = -(1 - 2 nu)(1 + nu) p a^2 / (2E r)`` (3.30b), the radial displacement of the whole load
      ``P = pi a^2 p`` concentrated at the centre.

    ``E(k)``, ``K(k)``: complete elliptic integrals of the second and first kind with modulus ``k``; SciPy takes
    the parameter ``m = k^2``. The edge ``r = a`` uses the inside branch (``K(1)`` is infinite but multiplied by 0
    in (3.30a); both branches give ``4/pi``). ``uz`` is the displacement relative to a datum at infinity, which is
    finite here because the surface integral of the point-load ``1/s`` field over a bounded area converges.
    """
    _check_patch("circle_displacements", a, nu, E)
    r = np.asarray(r, dtype=float)
    if np.any(r < 0):
        raise ValueError("circle_displacements: r must be >= 0")
    inside = r <= a
    r_out = np.where(inside, 2.0 * a, r)                 # placeholder outside value keeps K finite on the inside
    m_out = (a / r_out) ** 2                             # SciPy parameter m = k^2, k = a/r
    m_in = np.where(inside, r / a, 0.0) ** 2             # k = r/a
    c = 4.0 * (1.0 - nu * nu) * p / (np.pi * E)
    uz = np.where(inside, c * a * ellipe(m_in), c * r_out * (ellipe(m_out) - (1.0 - m_out) * ellipk(m_out)))
    cr = -(1.0 - 2.0 * nu) * (1.0 + nu) * p / (2.0 * E)  # compressibility term: zero for nu = 0.5
    ur = np.where(inside, cr * r, cr * a * a / r_out)
    return {"uz": uz, "ur": ur}


def circle_axis_stresses(z, a: float, nu: float, p: float = 1.0) -> dict[str, np.ndarray]:
    """Stresses on the axis of a pressure ``p`` uniform on the circle ``r <= a`` of a half-space surface.

    Parameters
    ----------
    z : array_like
        Depth below the centre of the circle [m], >= 0 (``z = 0`` gives the surface value inside the circle).
    a : float
        Radius of the loaded circle [m], > 0.
    nu : float
        Poisson's ratio [-], in (-1, 0.5].
    p : float, optional
        Pressure [Pa], positive in compression (default 1).

    Returns
    -------
    dict
        ``"rr"``, ``"tt"`` (radial and hoop, equal on the axis by symmetry, so also ``s_xx = s_yy``) and ``"zz"``
        [Pa], tension positive; no shear on the axis. Arrays of the shape of ``z``.

    Notes
    -----
    Johnson 1985 sec. 3.4(a), p. 59 (PDF 69): the point-load field (3.20) integrated over annuli,
    ``s_zz = -p {1 - z^3/(a^2 + z^2)^(3/2)}`` (3.33a) and
    ``s_rr = s_tt = -p {(1 + 2 nu)/2 - (1 + nu) z/(a^2 + z^2)^(1/2) + z^3/(2 (a^2 + z^2)^(3/2))}`` (3.33b).
    At ``z = 0`` they reduce to the surface stresses inside the circle (3.32), ``s_rr = s_tt = -(1 + 2 nu) p/2``,
    ``s_zz = -p``. The field does not depend on Young's modulus.
    """
    _check_patch("circle_axis_stresses", a, nu)
    z = np.asarray(z, dtype=float)
    if np.any(z < 0):
        raise ValueError("circle_axis_stresses: z must be >= 0 (inside the solid)")
    q = z / np.sqrt(a * a + z * z)                       # z / (a^2 + z^2)^(1/2): 0 at the surface, -> 1 far below
    s_zz = -p * (1.0 - q ** 3)
    s_rr = -p * ((1.0 + 2.0 * nu) / 2.0 - (1.0 + nu) * q + q ** 3 / 2.0)
    return {"rr": s_rr, "tt": s_rr.copy(), "zz": s_zz}


def flat_punch(r, a: float, P: float, E: float, nu: float) -> dict[str, np.ndarray | float]:
    """Rigid flat-ended frictionless circular punch of radius ``a`` pressed by a force ``P`` on a half-space.

    Parameters
    ----------
    r : array_like
        Radial distance of the surface point from the punch axis [m], >= 0.
    a : float
        Punch radius [m], > 0 (the contact radius: it does not grow with the load).
    P : float
        Normal force [N], positive in compression.
    E, nu : float
        Young's modulus [Pa] and Poisson's ratio [-] of the half-space (the punch is rigid; for an elastic punch
        replace ``(1 - nu^2)/E`` by ``1/E*``).

    Returns
    -------
    dict
        ``"p0"`` [Pa]: the pressure scale ``P / (2 pi a^2)`` (the pressure at the centre, half the mean pressure);
        ``"p"`` [Pa]: the contact pressure at ``r`` (``inf`` at the edge ``r = a``, 0 outside);
        ``"uz"`` [m]: the surface normal displacement at ``r``, positive into the solid (the punch approach inside);
        ``"k_n"`` [N/m]: the normal stiffness ``P / uz = 2 a E / (1 - nu^2)``, independent of the load.

    Notes
    -----
    Johnson 1985 sec. 3.4(b), p. 59-60 (PDF 69-70): the pressure ``p = p0 (1 - r^2/a^2)^(-1/2)`` (3.34) gives a
    uniform displacement ``uz = pi (1 - nu^2) p0 a / E`` inside the circle (3.36); the total force is
    ``P = 2 pi a^2 p0`` (3.37); outside, ``uz = 2 (1 - nu^2) p0 a asin(a/r) / E`` (3.38), continuous at ``r = a``.
    The pressure is singular at the edge (inverse square root, integrable); the surface has an infinite slope just
    outside it. Linear elastic isotropic half-space, small strains, frictionless contact.
    """
    _check_patch("flat_punch", a, nu, E)
    r = np.asarray(r, dtype=float)
    if np.any(r < 0):
        raise ValueError("flat_punch: r must be >= 0")
    p0 = P / (2.0 * np.pi * a * a)                       # (3.37) inverted
    compliance = (1.0 - nu * nu) / E                     # half-space compliance of a rigid indenter
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(r < a, p0 / np.sqrt(1.0 - (r / a) ** 2), np.where(r == a, np.inf, 0.0))
        uz = np.where(r <= a, np.pi * compliance * p0 * a,
                      2.0 * compliance * p0 * a * np.arcsin(np.minimum(a / r, 1.0)))
    return {"p0": p0, "p": p, "uz": uz, "k_n": 2.0 * a / compliance}


def strip_stresses(x, z, a: float, nu: float, p: float = 1.0) -> dict[str, np.ndarray]:
    """Plane-strain stresses under a pressure ``p`` uniform on the strip ``|x| <= a`` of a half-space surface.

    Parameters
    ----------
    x, z : array_like
        Field points (broadcast together) [m]: ``x`` across the strip, ``z >= 0`` the depth.
    a : float
        Half-width of the strip [m], > 0.
    nu : float
        Poisson's ratio [-], in (-1, 0.5]; enters only the out-of-plane stress.
    p : float, optional
        Pressure [Pa], positive in compression (default 1).

    Returns
    -------
    dict
        ``"xx"``, ``"zz"``, ``"xz"`` (in-plane, tension positive) and ``"yy"`` = ``nu (s_xx + s_zz)`` (the stress
        along the strip that keeps the plane-strain condition ``e_yy = 0``) [Pa], arrays of the broadcast shape.

    Notes
    -----
    Johnson 1985 sec. 2.5(a), p. 21 (PDF 31), (2.27a-c):
    ``s_xx = -(p / 2 pi) {2 (t1 - t2) + (sin 2 t1 - sin 2 t2)}``,
    ``s_zz = -(p / 2 pi) {2 (t1 - t2) - (sin 2 t1 - sin 2 t2)}``,
    ``s_xz = (p / 2 pi) (cos 2 t1 - cos 2 t2)``, with ``tan t1,2 = z / (x -/+ a)``: ``t1`` and ``t2`` are the angles
    seen from the edges ``x = +a`` and ``x = -a``, taken in ``[0, pi]`` (``z >= 0``), so that their difference
    ``alpha = t1 - t2`` is the angle the strip subtends at the point. The principal stresses are
    ``-(p/pi)(alpha -/+ sin alpha)`` (2.28) and the principal shear ``(p/pi) sin alpha`` (2.29), largest
    (``p/pi``) on the semicircle ``alpha = pi/2`` (p. 22). The in-plane field does not depend on the elastic
    constants. At ``z = 0`` the field is the boundary value (``s_zz = -p`` inside, 0 outside), undefined at the edges.
    """
    _check_patch("strip_stresses", a, nu)
    x, z = (np.asarray(t, dtype=float) for t in (x, z))
    if np.any(z < 0):
        raise ValueError("strip_stresses: z must be >= 0 (inside the solid)")
    t1 = np.arctan2(z, x - a)                            # angle at the edge x = +a, in [0, pi] for z >= 0
    t2 = np.arctan2(z, x + a)                            # angle at the edge x = -a
    two_alpha = 2.0 * (t1 - t2)
    d_sin = np.sin(2.0 * t1) - np.sin(2.0 * t2)
    c = p / (2.0 * np.pi)
    s_xx = -c * (two_alpha + d_sin)
    s_zz = -c * (two_alpha - d_sin)
    return {"xx": s_xx, "zz": s_zz, "xz": c * (np.cos(2.0 * t1) - np.cos(2.0 * t2)), "yy": nu * (s_xx + s_zz)}
