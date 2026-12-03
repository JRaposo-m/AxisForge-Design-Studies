"""The grid on which both bodies of a contact are sampled, and the SlipPY step arguments it implies.

Conventions fixed here, because SlipPY does not check them:

* **Grid x = array axis 0.** :class:`Grid` holds ``X`` (along grid x) varying along axis 0 and
  ``Y`` (along grid y) along axis 1. Grid x is at ``Grid.angle`` from contact x (the rolling
  direction); ``angle = 0``, the default, puts the grid on the contact axes. The SlipPY Reynolds
  solver differences the gap along axis 0 (``slippy/contact/unified_reynolds_solver.py``);
  SlipPY's internal y is array axis 0.
* **One spacing, dyadic.** SlipPY has one grid spacing for both axes; ``h = 2**k`` m so that its
  ``np.arange(0, n*h, h)`` gives exactly ``n`` points (``slippy/contact/_model_utils.py``, R-049).
* **The one place of the load given to the step** (:meth:`Grid.step_args`). A line contact is
  periodic along y (the roller axis): one period of an infinitely long strip, whose load per
  unit length [N/m] becomes the load on the period [N] here. The other options of the step
  (``interference``, ``mean_gap``, offsets, method) are SlipPY's and passed through.

Imports nothing from SlipPY; the Hertz ellipse that sizes the grid is given by the caller
(``hertz_tools.hertz``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .hertz_tools import half_extents

if TYPE_CHECKING:
    from axisforge.core.machine_elements import Contact

    from .elements import ElementContact

__all__ = ["Grid", "SPAN_X_0"]

# [-] domain half-length along grid x (rolling when Grid.angle = 0), in half-extents of the
# contact. SlipPY's default frequency-domain kernel (Elastic(use_frequency_domain=True)) repeats the
# loads every 2 n h on each non-periodic axis (both axes for a point contact), so p0 depends on the
# domain even where the pressure is zero. The image error is not monotonic in the domain size
# (R-509); on the 6210 (psi = 0, grid on the contact axes) the binding direction is across rolling,
# where span_y = 1.3 sits near a zero of the error (R-046). That tuning does not carry over to a
# turned grid (crossed cylinders at 45 deg: approach -0.98 % on the contact-axes grid, -1.60 % on the
# principal grid, C9 review).
SPAN_X_0 = 4.0


@dataclass(frozen=True, eq=False, kw_only=True)
class Grid:
    """Rectangular, uniform grid on which both surfaces of a contact are sampled.

    The grid may be turned in the contact plane: its x axis is at ``angle`` (gamma) from contact x.
    A node of grid coordinates ``(X, Y)`` lies at the contact coordinates
    ``x_b = X cos(gamma) - Y sin(gamma)``, ``y_b = X sin(gamma) + Y cos(gamma)``.
    ``gamma = geometry.psi`` (``around(..., angle="principal")``) puts the axes of the contact
    ellipse on the grid lines. The contact keeps its quantities on the contact axes
    (``Contact.psi``, the ``psi`` of its Hertz result); only the node coordinates are in the grid frame. A line
    contact needs its line along grid y, the periodic axis: ``gamma = psi = 0`` (refused otherwise
    by :meth:`step_args`). The dry static solve has no in-plane direction, so a turned grid changes
    it only through discretisation and through where the domain and the images of the frequency
    kernel lie (R-509). Any later step or sub-model with a direction in array axes must refuse
    ``gamma != 0`` (or turn its vector): lubrication needs the entrainment along grid x (SlipPY's
    Reynolds solver differences along axis 0); SlipPY sub-models take ``'x'`` = array axis 1 (R-156:
    ``RigidBodyDisplacement``, ``ContactTime``, tangential load, slip, wear).

    Any mesh is allowed (:meth:`around` takes ``h``, the spans, ``n_y_line`` and ``angle``; a grid
    may be built by hand). Two conditions are SlipPY's, not the library's, and are checked here
    because SlipPY does not check them: ``h`` a power of two (its node count, R-049) and grid x on
    array axis 0 (its Reynolds solver differences along axis 0).

    The contact centre (apex of the bodies) is the origin and lies on a node. A grid built by hand
    is checked for its axes and spacing (see Raises). :meth:`around` puts the origin on node
    ``(n_x//2, n_y//2)``, or along x on node ``ceil(inlet X_half / h)`` with a pair ``span_x`` (the
    EHL step); the dry solve measures from node ``n_x//2`` and :meth:`step_args` refuses a grid
    whose origin along x is elsewhere.

    Parameters
    ----------
    X, Y : ndarray, shape (n_x, n_y)
        Node coordinates along the grid axes [m]. ``X`` (grid x; the rolling direction when
        ``angle = 0``) varies along array axis 0, ``Y`` (grid y; the roller axis of a line
        contact) along axis 1. float64; single-precision coordinates fail the step check.
    h : float
        Grid spacing [m], a power of two.
    angle : float, optional
        Angle gamma of the grid x axis from the contact x axis [rad], positive from x toward y, in
        (-pi/2, pi/2]. Default 0 (grid on the contact axes).

    Raises
    ------
    ValueError
        If ``X`` and ``Y`` are not 2-D with the same shape; if ``h`` is not a positive power of
        two; if ``X`` does not vary only along axis 0 with step ``h``; if ``Y`` does not vary only
        along axis 1 with step ``h``; if ``angle`` is outside (-pi/2, pi/2].
    """

    X: np.ndarray
    Y: np.ndarray
    h: float
    angle: float = 0.0

    def __post_init__(self) -> None:
        if np.ndim(self.X) != 2 or np.shape(self.X) != np.shape(self.Y):
            raise ValueError(f"Grid: X and Y must be 2-D with the same shape, got {np.shape(self.X)} "
                             f"and {np.shape(self.Y)}")
        # a negative h would pass the step check on a reversed grid and reach SlipPY as a negative
        # grid_spacing with the rolling direction reversed
        if not (self.h > 0 and math.isfinite(self.h)):
            raise ValueError(f"Grid: h must be positive and finite, got {self.h}")
        # SlipPY's np.arange(0, n*h, h) can give n + 1 points for another h: a shape error (R-049)
        # OPEN SB-17: hand-built grids must have a dyadic h
        if not math.log2(self.h).is_integer():
            raise ValueError(f"Grid: h must be a power of two [m] (SlipPY node count), got {self.h}")
        # SlipPY differences the gap along axis 0 (Reynolds direction) and has one spacing for
        # both axes; a swapped or differently spaced grid would be solved without any warning.
        for name, a, axis in (("X", self.X, 0), ("Y", self.Y, 1)):
            if np.any(np.diff(a, axis=1 - axis) != 0.0):
                raise ValueError(f"Grid: {name} must vary only along axis {axis} (grid x = axis 0)")
            # relative tolerance, not equality: coordinates built as i*h or by cumulative sums
            if not np.allclose(np.diff(a, axis=axis), self.h, rtol=1e-9, atol=0.0):
                raise ValueError(f"Grid: the step of {name} along axis {axis} is not h = {self.h}")
        # the range of Contact.angle and Contact.psi: each orientation of the grid lines once
        if not -math.pi / 2 < self.angle <= math.pi / 2:
            raise ValueError(f"Grid: angle must be in (-pi/2, pi/2] rad, got {self.angle}")

    # OPEN SB-05: Grid.around takes the HertzResult as an argument (mesh cannot call solvers)
    @classmethod
    def around(cls, geometry: Contact, hertz, *, h: float | None = None,
               span_x: float | tuple[float, float] = SPAN_X_0, span_y: float = 1.3, n_y_line: int = 16,
               angle: float | str = 0.0) -> Grid:
        """Grid around the contact centre, sized on the Hertz contact ellipse.

        The domain covers the bounding box of the Hertz ellipse on the grid axes, half-extents
        ``(X_half, Y_half) = half_extents(hertz, hertz.psi, angle)``, the ellipse turned by ``psi - angle``
        (``b`` along x and ``a`` along y when ``psi - angle = 0``: the bearing case at
        ``angle = 0``, any point contact at ``angle="principal"``). A line contact (its line along
        y) has ``X_half = b`` and ``n_y_line`` nodes along its periodic axis.

        Parameters
        ----------
        geometry : axisforge.core.machine_elements.Contact
            Read for ``line`` and ``psi``.
        hertz : object with ``a_m``, ``b_m`` and ``psi``
            The Hertz ellipse of the contact (``hertz_tools.hertz`` of it, a ``ContactHertz``, whose
            ``psi`` is ``geometry.psi`` by construction): minor semi-axis ``b_m`` [m].
        h : float, optional
            Grid spacing [m]; rounded down to a power of two (never coarser). Default ``b / 10``.
        span_x : float or (float, float)
            Domain half-length along grid x, in units of ``X_half`` [-] (not SlipPY's ``span``,
            the size of the influence matrix in nodes). Default ``SPAN_X_0``; check the domain in
            every study. A pair ``(inlet, outlet)`` gives the two sides separately, the inlet on the
            negative x side (rolling toward +x), as a lubricated contact needs
            (``l300_lubrication.SPAN_EHL``): the nodes then run from ``-ceil(inlet X_half / h)`` to
            ``+ceil(outlet X_half / h)`` and the origin is on node ``ceil(inlet X_half / h)``, not on
            ``n_x // 2``; such a grid is for the EHL step, the dry solve refuses it
            (:meth:`step_args`).
        span_y : float
            Domain half-width along grid y, in units of ``Y_half`` [-] (point contacts).
        n_y_line : int
            Nodes along grid y for a line contact (periodic axis).
        angle : float or "principal"
            Grid angle gamma from contact x [rad] (see :class:`Grid`); ``"principal"`` takes
            ``geometry.psi``, the ellipse axes on the grid axes. Default 0 (contact axes).

        Returns
        -------
        Grid
            Centre on node ``(n_x//2, n_y//2)`` (a scalar ``span_x``) or ``(ceil(inlet X_half / h), n_y//2)``
            (a pair).

        Raises
        ------
        ValueError
            If ``span_x`` is a pair with a side not positive; if ``b`` or a given ``h`` is not positive and finite; if a point contact has
            ``a = inf``; if ``angle`` is a string other than ``"principal"``. A line contact on a
            turned grid is refused by :meth:`step_args`.
        """
        if isinstance(angle, str):
            if angle != "principal":
                raise ValueError(f"Grid.around: angle must be a number [rad] or 'principal', got {angle!r}")
            angle = geometry.psi
        b = hertz.b_m
        if not (b > 0 and math.isfinite(b)):
            raise ValueError(f"Grid.around: the minor semi-axis b must be positive and finite, got {b}")
        if h is not None and not (h > 0 and math.isfinite(h)):
            raise ValueError(f"Grid.around: h must be positive and finite, got {h}")
        X_half, Y_half = half_extents(hertz, hertz.psi, angle)
        if not geometry.line and not math.isfinite(Y_half):
            raise ValueError(f"Grid.around: a point contact needs a finite major semi-axis a, got {hertz.a_m}")
        h = 2.0 ** math.floor(math.log2(b / 10.0 if h is None else h))   # dyadic, never coarser than asked

        # Node count: the contact centre is the origin and sits on node n//2, because
        # x = (i - n//2) * h is zero there. With k = ceil(span * s / h) intervals per side:
        #   n = 2k + 2 (always even) -> nodes -(k+1) ... +k
        #   the +x side is the short one and still reaches k*h >= span*s; the -x side has one
        #   node more. With n = 2k the +x side would stop at (k-1)*h < span*s.
        # Example: k = 3 -> n = 8 -> nodes -4h ... +3h.
        if np.ndim(span_x) == 0:
            n_x = 2 * math.ceil(span_x * X_half / h) + 2
            i_0 = n_x // 2                               # origin on node n_x//2
        else:
            inlet, outlet = span_x
            if not (inlet > 0 and outlet > 0):
                raise ValueError(f"Grid.around: span_x = (inlet, outlet) must be positive, got {span_x}")
            # ceil with a tolerance of 1e-9 interval: an EHL domain chosen as a whole number of intervals (n h, to
            # match a published grid) must not gain a node from round-off
            i_0 = math.ceil(inlet * X_half / h - 1e-9)   # nodes -i_0 ... +k_out, origin on node i_0
            n_x = i_0 + math.ceil(outlet * X_half / h - 1e-9) + 1
        n_y = n_y_line if geometry.line else 2 * math.ceil(span_y * Y_half / h) + 2
        x = (np.arange(n_x) - i_0) * h
        y = (np.arange(n_y) - n_y // 2) * h              # origin on node n_y//2
        X, Y = np.meshgrid(x, y, indexing="ij")
        return cls(X=X, Y=Y, h=h, angle=angle)

    def spans(self, hertz, per_side: bool = False) -> tuple:
        """Sides of the domain from the contact centre, in half-extents of the Hertz ellipse on the grid axes
        (``half_extents(hertz, hertz.psi, self.angle)``).

        Default: ``(span_x, span_y)`` [-] with the shorter side along each axis, the ``span_x``, ``span_y`` that
        :meth:`around` was given (at least). ``span_y`` is nan for a line (``hertz.line``; y is periodic).
        ``per_side=True``: ``((inlet, outlet), span_y)``, the two sides along grid x (the negative x side first),
        measured from the node at the origin.
        """
        X_half, Y_half = half_extents(hertz, hertz.psi, self.angle)
        x, y = self.X[:, 0], self.Y[0, :]
        span_y = math.nan if hertz.line else min(-y.min(), y.max()) / Y_half
        if per_side:
            return (-x.min() / X_half, x.max() / X_half), span_y
        return min(-x.min(), x.max()) / X_half, span_y

    @property
    def length_y_m(self) -> float:
        """Length of the domain across rolling, ``n_y h`` [m]: the period of a line contact."""
        return self.Y.shape[1] * self.h

    # OPEN SB-06: no normal_load override; under load control the load is always contact.load (x period for a line)
    def step_args(self, contact: ElementContact, **step_kwargs) -> dict:
        """Keyword arguments of the SlipPY step (``StaticStep``) for ``contact`` on this grid.

        The SlipPY options are passed through unchecked; SlipPY raises its own errors. Load
        control, one of three:

        * nothing given: ``normal_load = contact.load`` [N] (point) or ``contact.load`` [N/m] times
          the period :attr:`length_y_m` [m] (line), the load on one period;
        * ``interference`` [m] (rigid approach) or ``mean_gap`` [m] given: passed through and no
          ``normal_load`` set; the load is then an output of the step.

        Offsets ``off_set_x``, ``off_set_y`` [m] are passed through as well. A point contact keeps
        any periodic flags the caller gives (and the full load). A line contact is an infinitely
        long cylinder, modelled by SlipPY as one period of a strip periodic along the roller axis
        (array axis 1): it gets ``periodic_geometry=True`` and ``periodic_axes=(False, True)``.

        SlipPY's own limits (``slippy/contact/static_step.py``, ``_step_utils.py``, branch
        ``local-fixes``): ``mean_gap`` only with ``method`` ``"rey"`` or ``"auto"`` (``StaticStep``,
        static_step.py:143-147); ``interference`` not with ``"rey"`` (static_step.py:148-149) and
        solved by BCCG at the given approach (``HeightOptimisationFunction.__call__``,
        _step_utils.py:437); ``"rey"`` needs both axes periodic and a zero zero-frequency term of
        the influence matrix (``HeightOptimisationFunction.rey``, _step_utils.py:352-355). The
        library's ``Elastic`` materials (:func:`.surfaces.surface_pair`) leave that term at
        SlipPY's default, the sum of the kernel, so ``"rey"``, and with it ``mean_gap``, raises for
        every contact (OPEN SB-61). In a single-step solve ``relative_loading`` fails
        (no earlier state), ``unloading`` and the step's ``adhesion`` have no effect, and the
        ``*_outer`` options act on ``"double"`` only.

        Parameters
        ----------
        contact : ElementContact
            ``contact.load`` [N] (point) or [N/m] (line); ``contact.geometry.line`` says which.
        **step_kwargs
            Other keywords of the step, passed through.

        Returns
        -------
        dict
            ``normal_load`` [N] (load control only), the periodic flags of a line contact and
            ``step_kwargs``.

        Raises
        ------
        ValueError
            If ``step_kwargs`` sets ``normal_load`` (the load is ``contact.load``, one
            source); for a line contact given ``periodic_geometry`` other than True or
            ``periodic_axes`` other than ``(False, True)``: the contact would be that of one period
            of an infinite cylinder while the solve is not periodic; for a line contact on a turned
            grid (``angle != 0``): its line must lie along grid y, the periodic axis; if the origin is not on
            node ``n_x // 2`` along grid x (a grid with a pair ``span_x``, built for the EHL step: the measures of the
            dry solve count from that node).
        """
        if "normal_load" in step_kwargs:
            raise ValueError("step_args: normal_load not accepted; the load is contact.load")
        if self.X[self.X.shape[0] // 2, 0] != 0.0:
            raise ValueError("step_args: the origin is not on node n_x//2 along grid x (a pair span_x is for the EHL "
                             "step); the dry solve measures from that node")
        if contact.geometry.line:
            # the strip is periodic along grid y only; Contact keeps a line along contact y (psi = 0)
            if self.angle != 0.0:
                raise ValueError(f"a line contact needs its line along grid y (grid angle 0), got grid angle "
                                 f"{self.angle} rad")
            geometry = step_kwargs.setdefault("periodic_geometry", True)
            if geometry is not True:
                raise ValueError(f"a line contact needs periodic_geometry=True (periodic along the roller axis), "
                                 f"got {geometry!r}")
            axes = step_kwargs.setdefault("periodic_axes", (False, True))
            if not (isinstance(axes, (tuple, list)) and tuple(axes) == (False, True)):
                raise ValueError(f"a line contact needs periodic_axes=(False, True) (periodic along the roller "
                                 f"axis), got {axes!r}")
        # displacement control: the load is the step's output (SlipPY refuses both set, static_step.py:140-142)
        if step_kwargs.get("interference") is not None or step_kwargs.get("mean_gap") is not None:
            return step_kwargs
        load = contact.load * self.length_y_m if contact.geometry.line else contact.load      # [N/m] * [m] = [N]
        return {"normal_load": load, **step_kwargs}
