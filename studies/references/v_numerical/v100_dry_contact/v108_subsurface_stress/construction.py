"""The systems of v108: a surface pressure prescribed on a grid, returned NOT evaluated (README section 3).

The pressure is given, not solved by the BEM (v101-v104 test the contact solve): v108 tests the superposition
of the subsurface stress only. Four kinds:

* ``one_cell``: p = 1 on the centre cell of a small grid (K1, K2: the kernels against r102);
* ``hertz_circle``: the exact Hertz pressure ``p0 sqrt(1 - r^2/a^2)`` of a 12.7 mm steel ball on a steel flat,
  500 N (r101 ``BALL`` of its tests), on nodes, with a node on the axis (H1, S1, G1);
* ``hertz_line``: the exact pressure ``p0 sqrt(1 - x^2/b^2)`` of the r101 rollers (10 and 20 mm, 1e5 N/m) on a
  strip of length ``L = 400 b`` along axis 1, coarse along the line (H2; also ``d0 != d1``);
* ``uniform_circle``: p = 1 on the nodes with ``r <= a`` (a staircase circle, U1; nu = 1/4 as Love's Table VI).

SI units (m, Pa). Bridge axes: array axis 0 = x (rolling), axis 1 = y; nodes at ``(i - c0) d0``, ``(j - c1) d1``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import HertzResult, hertz

__all__ = ["PressureGrid", "one_cell", "hertz_circle", "hertz_line", "uniform_circle", "E_STEEL", "NU_STEEL",
           "R_BALL", "LOAD_BALL", "R_ROLLERS", "LOAD_LINE", "LENGTH_OVER_B"]

E_STEEL, NU_STEEL = 210e9, 0.3       # [Pa], [-]
R_BALL, LOAD_BALL = 6.35e-3, 500.0   # [m], [N]: r101's ball on a flat
R_ROLLERS, LOAD_LINE = (10e-3, 20e-3), 1e5   # [m], [N/m]: r101's line case (C7)
LENGTH_OVER_B = 400.0                # [-] strip length / half-width (finite-length bias ~0.4 p0 b/L = 0.001 p0)


@dataclass(frozen=True)
class PressureGrid:
    """A surface pressure on a grid, not evaluated.

    Attributes
    ----------
    kind : str
        ``one_cell``, ``hertz_circle``, ``hertz_line`` or ``uniform_circle``.
    p : ndarray (N0, N1)
        Pressure [Pa] on the nodes (constant on each ``d0 x d1`` cell).
    d0, d1 : float
        Spacing along axis 0 (x) and axis 1 (y) [m].
    c0, c1 : int
        Index of the centre node (x = y = 0).
    a : float
        Length scale [m]: contact radius (circle), half-width (line), half-side of the cell (one cell).
    p0 : float
        Pressure scale [Pa]: Hertz peak, or 1 for a uniform pressure.
    nu : float
        Poisson's ratio of the body whose field is wanted [-].
    hertz : HertzResult or None
        The r101 Hertz solution of a Hertz kind.
    """

    kind: str
    p: np.ndarray
    d0: float
    d1: float
    c0: int
    c1: int
    a: float
    p0: float
    nu: float
    hertz: HertzResult | None = None

    def x(self) -> np.ndarray:
        return (np.arange(self.p.shape[0]) - self.c0) * self.d0

    def y(self) -> np.ndarray:
        return (np.arange(self.p.shape[1]) - self.c1) * self.d1


def _nodes(half_extent: float, d: float) -> tuple[np.ndarray, int]:
    n = int(math.ceil(half_extent / d - 1e-12)) + 1
    return np.arange(-n, n + 1) * d, n


def one_cell(d0: float, d1: float, *, n: int = 4, nu: float = NU_STEEL) -> PressureGrid:
    """p = 1 Pa on the centre cell of a ``(2n + 1)`` square grid of nodes, spacings ``d0``, ``d1`` [m]."""
    p = np.zeros((2 * n + 1, 2 * n + 1))
    p[n, n] = 1.0
    return PressureGrid("one_cell", p, d0, d1, n, n, d0 / 2.0, 1.0, nu)


def hertz_circle(a_over_d: float, *, d0_over_d1: float = 1.0, nu: float = NU_STEEL) -> PressureGrid:
    """Exact Hertz pressure of the ball on a flat on nodes, ``a / max(d0, d1) = a_over_d`` (a node on the axis)."""
    hz = hertz(R_BALL, math.inf, E_STEEL, nu, LOAD_BALL)
    d0 = hz.a_m / a_over_d if d0_over_d1 >= 1.0 else hz.a_m / a_over_d * d0_over_d1
    d1 = d0 / d0_over_d1
    x, c0 = _nodes(hz.a_m, d0)
    y, c1 = _nodes(hz.a_m, d1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    p = hz.p0_Pa * np.sqrt(np.clip(1.0 - (X**2 + Y**2) / hz.a_m**2, 0.0, None))
    return PressureGrid("hertz_circle", p, d0, d1, c0, c1, hz.a_m, hz.p0_Pa, nu, hz)


def hertz_line(b_over_d: float, *, length_over_b: float = LENGTH_OVER_B, n_y: int = 41, x_extent_over_b: float = 2.0,
               nu: float = NU_STEEL) -> PressureGrid:
    """Exact Hertz line pressure on a strip: ``d0 = b / b_over_d`` across, ``n_y`` cells of ``L / n_y`` along it.

    The pressure is uniform along the line, so the coarse ``d1`` is exact for the strip of length ``L`` (the
    patch solution is exact for a uniform pressure on each cell); the grid reaches ``+-x_extent_over_b b``."""
    r1, r2 = R_ROLLERS
    hz = hertz((r1, math.inf), (r2, math.inf), E_STEEL, nu, LOAD_LINE, line=True)
    b = hz.b_m
    d0 = b / b_over_d
    x, c0 = _nodes(x_extent_over_b * b, d0)
    d1 = length_over_b * b / n_y
    p = np.repeat((hz.p0_Pa * np.sqrt(np.clip(1.0 - (x / b) ** 2, 0.0, None)))[:, None], n_y, axis=1)
    return PressureGrid("hertz_line", p, d0, d1, c0, n_y // 2, b, hz.p0_Pa, nu, hz)


def uniform_circle(a_over_d: float, *, nu: float = 0.25, a: float = 1e-3) -> PressureGrid:
    """p = 1 Pa on the nodes with ``r <= a`` (staircase circle), square cells ``d = a / a_over_d``; nu 1/4 as
    Love's Table VI."""
    d = a / a_over_d
    x, c = _nodes(a, d)
    X, Y = np.meshgrid(x, x, indexing="ij")
    p = (X**2 + Y**2 <= a**2 * (1 + 1e-12)).astype(float)
    return PressureGrid("uniform_circle", p, d, d, c, c, a, 1.0, nu)
