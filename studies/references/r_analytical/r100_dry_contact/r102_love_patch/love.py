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
"""
from __future__ import annotations

import numpy as np

__all__ = ["patch_stresses", "COMPONENTS"]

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
    times p).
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
