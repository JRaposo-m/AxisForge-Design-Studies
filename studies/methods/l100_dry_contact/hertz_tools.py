"""Hertz of a contact on the grid axes: the one wrapper over r101 ``hertz`` and what the grid and the record read.

:func:`hertz` gives the r101 result of a contact (SlipPY ``hertz_full`` through r101, the one library function an
r case may use) and adds what the cases read and r101 does not hold: the direction ``psi`` of the minor semi-axis,
the size of the contact against the relative radii, the ends of the bodies in half-widths and the validity that
follows. :func:`half_extents` and :func:`pressure_field` put the contact ellipse and its pressure on a frame turned
in the contact plane (the grid).

This module is the only place where the library imports a case (D6, ``tests/test_imports.py``): v and s cases get
Hertz from here, not from r101 directly.

References
----------
Johnson, K. L. (1985). *Contact Mechanics*. Cambridge University Press. Section 4.2(b), p. 95 (elliptical pressure,
the unnumbered line after Eq. (3.58)), Eqs. (4.27)-(4.28), p. 95; section 4.2(c), Eqs. (4.43)-(4.45), p. 101 (line
contact; the approach is not defined locally, text after Eq. (4.37), p. 100); section 4.2, list (i)-(iv), p. 91-92
(assumptions).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import HertzResult
from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import hertz as r101_hertz

__all__ = ["hertz", "ContactHertz", "half_extents", "pressure_field", "SIZE_RATIO_MAX", "ROOT_ERROR"]

# OPEN SB-07: 0.1 is a convention (Johnson says a << R, no number); the per-body condition a << R1,2 is not
# checked here (r101 gives it only when it is called with the bodies as they are)
SIZE_RATIO_MAX = 0.1           # [-] largest b kappa_max (or a kappa_min) of a valid Hertz reference
# [-] relative tolerance of the root b/a given to r101 (SlipPY's default, the value the bridge used): r101's own
# 1e-12 moves a, b, p0, delta by up to 6.5e-8 (RC-01) and is a later one-line change with its own run (José
# 2026-12-01, Q11)
ROOT_ERROR = 1e-6


@dataclass(frozen=True)
class ContactHertz(HertzResult):
    """The r101 Hertz result of a contact, with its orientation and validity on the contact's axes.

    Every field of r101 ``HertzResult`` (``a_m >= b_m``, ``p0_Pa``, ``delta_m``, ``E_star_Pa``, ...; SI) and the
    six below. r101 is given the equivalent body against a flat (:func:`hertz`), so its fields that describe
    the bodies describe that pair, not the two bodies of the contact: ``validity`` (its ratio is
    ``a kappa_max``, not the per-body condition), ``alpha_rad``, ``beta_rad`` (0: use ``psi``), ``Rx_rel_m``,
    ``Ry_rel_m``. ``k_n_N_per_m`` stays None for a line. No case reads them.

    Attributes
    ----------
    delta_m : float
        As r101, but ``nan`` instead of None for a line (the approach is not defined by the local solution;
        a record column stays numeric).
    psi : float
        Direction of the minor semi-axis ``b_m`` from the contact's x axis (rolling) [rad], positive toward y:
        the direction of the larger relative curvature ``kappa_max`` (``contact.psi``).
    line : bool
        True for a line contact (load per unit length; ``a_m = inf``, ``b_m`` the half-width).
    size_ratio : float
        Size of the contact against the relative radii, ``max(b kappa_max, a kappa_min)`` [-] (``a kappa_min =
        0`` for a line): Hertz assumes it small (Johnson 4.2 (i)-(ii)). Not the per-body condition (iii), the
        semi-axis over the smallest radius of each body: a ball in a conformal groove is small against the
        relative radii and not against the groove (v105 records both).
    valid : bool
        ``size_ratio <= SIZE_RATIO_MAX`` and no end of a body within the half-width (``ends_over_b`` all >= 1).
    reason : str
        Why ``valid`` is False ("" when valid).
    ends_over_b : dict
        Distances to the ends of the bodies in half-widths ``b`` [-], by name (``d_end_<...>_over_b``, from
        ``contact.end_distances()``); empty for bodies without ends.
    """

    psi: float
    line: bool
    size_ratio: float
    valid: bool
    reason: str
    ends_over_b: dict


def hertz(contact, load: float, materials) -> ContactHertz:
    """Hertz pressure, contact ellipse and approach of ``contact`` under ``load``.

    The contact gives the geometry only: its principal relative curvatures and their direction. r101 ``hertz`` is
    given the equivalent body against a flat, ``r1 = (1/kappa_max, 1/kappa_min)``, ``r2 = inf``, at angle 0: the
    gap is the same and the rotation is held once, in ``contact.psi``.

    Parameters
    ----------
    contact : object
        Read for ``kappa_max``, ``kappa_min`` [1/m] (``kappa_min = 0``: a line), ``psi`` [rad], ``line`` and
        ``end_distances()`` [m].
    load : float
        Normal load [N]; for a line contact the load per unit length [N/m].
    materials : (material 1, material 2)
        The two bodies' elastic constants: objects with ``E`` [Pa] and ``nu`` [-] (today the two bodies of the
        contact).

    Returns
    -------
    ContactHertz
        ``valid`` is False, with the reason, when the contact is not small against the relative radii
        (``size_ratio > SIZE_RATIO_MAX``) or reaches the end of a body (an end closer than the half-width,
        ``d_end / b < 1``); the values are returned all the same.

    Raises
    ------
    ValueError, TypeError
        From r101 ``hertz`` and SlipPY ``hertz_full`` (elastic constants out of range, a load that is not
        positive and finite, a curvature ratio ``hertz_full`` cannot solve).

    Notes
    -----
    SlipPY's own ``pressure_f`` is not used (its frame at ``transform=1`` was mirrored before SlipPY fix O2,
    RD-04 / R-827): :func:`pressure_field` is the field of the library.
    """
    m1, m2 = materials
    r_across = math.inf if contact.kappa_min == 0 else 1.0 / contact.kappa_min    # a line: flat along y
    r = r101_hertz((1.0 / contact.kappa_max, r_across), math.inf, (m1.E, m2.E), (m1.nu, m2.nu), load,
                   line=contact.line, root_error=ROOT_ERROR)
    a, b = r.a_m, r.b_m
    size_ratio = b * contact.kappa_max if contact.line else max(b * contact.kappa_max, a * contact.kappa_min)
    # the ends of the bodies in half-widths: below 1 the Hertz strip itself reaches an end (necessary, not
    # sufficient: Johnson 1985 4.1 (iii) wants the bodies large against the contact, several b below the surface)
    # OPEN SB-71: only d_end/b < 1 invalidates; a near-end margin (e.g. d_end/b < 3) is not flagged
    ends = {key.removesuffix("_m") + "_over_b": d / b for key, d in contact.end_distances().items()}
    reasons = ([f"size_ratio = {size_ratio:.3g} > {SIZE_RATIO_MAX}"] if size_ratio > SIZE_RATIO_MAX else []) + [
        f"{key} = {value:.3g} < 1 (the contact reaches the end of a body)" for key, value in ends.items() if value < 1.0]
    values = {f.name: getattr(r, f.name) for f in dataclasses.fields(r)}
    values["delta_m"] = math.nan if r.delta_m is None else r.delta_m
    return ContactHertz(**values, psi=contact.psi, line=contact.line, size_ratio=size_ratio, valid=not reasons,
                        reason="; ".join(reasons), ends_over_b=ends)


def half_extents(result, psi: float, frame_angle: float = 0.0) -> tuple[float, float]:
    """Half-extents of the contact ellipse along the axes of a frame, ``(X_half, Y_half)`` [m].

    The bounding box of the ellipse (``b_m`` along ``psi``, ``a_m`` across it) seen from a frame whose x axis is
    at ``frame_angle`` from the contact's x axis (0: the contact's axes; ``grid.angle``: the grid axes). With
    ``t = psi - frame_angle``: ``X_half = hypot(b cos t, a sin t)``, ``Y_half = hypot(b sin t, a cos t)``
    (``b``, ``a`` when ``t = 0``). A line along y (``a_m = inf``): ``(b, inf)`` (the formula would give
    ``inf * 0``); a line exists only with ``t = 0`` (``Grid`` refuses another angle).

    Parameters
    ----------
    result : object with ``a_m``, ``b_m``
        A Hertz result (r101 ``HertzResult`` or :class:`ContactHertz`).
    psi : float
        Direction of ``b_m`` from the contact's x axis [rad].
    frame_angle : float, optional
        Angle of the frame x axis from the contact's x axis [rad], positive toward y.
    """
    if math.isinf(result.a_m):
        return result.b_m, math.inf
    c, s = math.cos(psi - frame_angle), math.sin(psi - frame_angle)
    return math.hypot(result.b_m * c, result.a_m * s), math.hypot(result.b_m * s, result.a_m * c)


def pressure_field(result, psi: float, X: np.ndarray, Y: np.ndarray, frame_angle: float = 0.0) -> np.ndarray:
    """Hertz pressure on the coordinates of a frame [Pa], zero outside the contact.

    ``p0 sqrt(1 - (xi/b)^2 - (eta/a)^2)`` with ``xi`` along ``psi`` and ``eta`` across it (Johnson 1985 p. 95,
    the unnumbered line from Eq. (3.58)); a line has ``a = inf``, so the strip ``p0 sqrt(1 - (x/b)^2)``
    (Eq. (4.44), p. 101). In the frame the ellipse is turned by ``psi - frame_angle``.

    Parameters
    ----------
    result : object with ``p0_Pa``, ``a_m``, ``b_m``
        A Hertz result.
    psi : float
        Direction of ``b_m`` from the contact's x axis [rad].
    X, Y : ndarray
        Coordinates [m] along the frame axes, same shape: the contact's axes (x rolling, y across) for
        ``frame_angle = 0``, grid coordinates for ``frame_angle = grid.angle``.
    frame_angle : float, optional
        Angle of the frame x axis from the contact's x axis [rad], positive toward y. Default 0.

    Returns
    -------
    ndarray
        Pressure [Pa], same shape as ``X``.
    """
    t = psi - frame_angle
    c, s = math.cos(t), math.sin(t)
    xi = X * c + Y * s                                   # along psi: minor semi-axis b
    eta = -X * s + Y * c                                 # across psi: major semi-axis a (inf: 0)
    return result.p0_Pa * np.sqrt(np.clip(1.0 - (xi / result.b_m) ** 2 - (eta / result.a_m) ** 2, 0.0, None))
