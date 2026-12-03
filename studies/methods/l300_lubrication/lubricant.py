"""The SlipPY lubricant of an EHL contact, built from dimensional laws with one reference set.

SlipPY's Reynolds solver reads the lubricant as two non-dimensional closures, ``nd_viscosity`` (``eta / eta_ref``) and
``nd_density`` (``rho / rho_ref``). Its own ``nd_roelands`` / ``nd_dowson_higginson`` carry a second Hertz pressure and
a second ``eta_0`` besides the ones the solver is given (SlipPY review SR1a-03): two numbers that must agree and are
never compared. :func:`slippy_lubricant` takes the laws in dimensional form instead, as functions of the pressure in Pa
(SlipPY ``roelands``, ``dowson_higginson``, or a closure over an AxisForge ``Oil``), and divides by one reference each,
the same ``eta_ref`` that :func:`.ehl.solve_ehl` gives the solver.

References
----------
Venner, C. H. and Lubrecht, A. A. (2000). *Multilevel Methods in Lubrication*. Elsevier. Eq. (6.3), p. 180 (Roelands),
Eq. (6.4) (Dowson-Higginson).
"""
from __future__ import annotations

import math

import numpy as np
import slippy.contact as c

__all__ = ["slippy_lubricant"]


def slippy_lubricant(viscosity, density, eta_ref: float, rho_ref: float, *, name: str):
    """SlipPY ``Lubricant`` with ``nd_viscosity = viscosity / eta_ref`` and ``nd_density = density / rho_ref``.

    Both laws are called as ``law(pressure=p)`` with ``p`` the dimensional gauge pressure in Pa and return the
    dimensional property (Pa s, kg/m^3). The pressure is clipped at zero before the laws see it: the pressure
    iterates of the Reynolds solve can be slightly negative, where Roelands' ``(1 + p/p_0)^z`` is not defined
    (pitfall E11). The reference of each property is its value at ambient pressure, which SlipPY uses to scale the
    Reynolds equation; a reference that is not the law's value at ``p = 0`` is refused, which also refuses a SlipPY
    ``nd_*`` closure given in place of a dimensional law (pitfalls E2, E12: the closure returns about 1, not Pa s).

    Parameters
    ----------
    viscosity : callable
        ``viscosity(pressure=...)`` [Pa s] of the dimensional pressure [Pa].
    density : callable
        ``density(pressure=...)`` [kg/m^3] of the dimensional pressure [Pa].
    eta_ref : float
        Reference viscosity [Pa s]: the value of ``viscosity`` at ``p = 0``, positive and finite.
    rho_ref : float
        Reference density [kg/m^3]: the value of ``density`` at ``p = 0``, positive and finite.
    name : str
        Unique in the process (SlipPY lubricant names are process-wide).

    Returns
    -------
    slippy.contact.Lubricant
        With the two sub-models ``nd_viscosity`` and ``nd_density``.

    Raises
    ------
    ValueError
        If a reference is not positive and finite; if a law cannot be called as ``law(pressure=...)`` (a SlipPY
        ``nd_*`` closure takes ``nd_pressure``); if a law at ``p = 0`` differs from its reference by more than 1e-6
        (relative); if a law is not positive and finite at 1 GPa (a unit error: SlipPY's constants are in Pa, pitfall
        E12).
    """
    laws = {"viscosity": (viscosity, eta_ref), "density": (density, rho_ref)}
    for label, (law, ref) in laws.items():
        if not (ref > 0 and math.isfinite(ref)):
            raise ValueError(f"slippy_lubricant: the {label} reference must be positive and finite, got {ref}")
        try:
            at_0, at_1GPa = (float(np.asarray(law(pressure=np.array([p])))[0]) for p in (0.0, 1e9))
        except TypeError as error:      # SlipPY's nd_* closures take ``nd_pressure``, not the dimensional ``pressure``
            raise ValueError(f"slippy_lubricant (E2, E11): the {label} law cannot be called as law(pressure=...) "
                             f"[Pa]: {error}") from error
        if not math.isclose(at_0, ref, rel_tol=1e-6):
            raise ValueError(f"slippy_lubricant (E2, E11): the {label} law gives {at_0} at p = 0, not its reference "
                             f"{ref}; a law of the dimensional pressure [Pa] is expected, not a SlipPY nd_* closure")
        if not (at_1GPa > 0 and math.isfinite(at_1GPa)):
            raise ValueError(f"slippy_lubricant (E12): the {label} law gives {at_1GPa} at 1 GPa (SI units expected)")

    def non_negative(law):
        return lambda pressure, **kwargs: law(pressure=np.clip(pressure, 0.0, None))

    oil = c.Lubricant(name)
    oil.add_sub_model("nd_viscosity", c.lubricant_models.nd_from_dimensional(non_negative(viscosity), eta_ref))
    oil.add_sub_model("nd_density", c.lubricant_models.nd_from_dimensional(non_negative(density), rho_ref))
    return oil
