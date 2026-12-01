"""Dry normal contact of two elastic bodies: the contact problem, no SlipPY (D-0034):

    core       the problem, no SlipPY: Body (abstract), SweptCircleBody, Contact (checks, relative curvatures, psi, E*),
               Kinematics (sub-model data); machine_elements: bearings and gears (InvoluteFlank) from AxisForge

The grid, the SlipPY surfaces and the static solve with its record are in ``studies/methods/l100_dry_contact``
(``Grid``, ``surface_pair``, ``solve``, ``StaticResult``; G1 of the no-bridge change, José 2026-12-01). The
subsurface stress of a given pressure is ``slippy.jose.stresses.subsurface_stress`` (G2); Hertz of a contact
is the library wrapper over r101, ``studies.methods.l100_dry_contact.hertz`` (G3).

Rough surfaces: no bridge code; SlipPY's surface classes are used as they are (``studies/methods/README.md``
section 3, José 2026-11-29).

Each conversion is made in one place: mm -> m,
MPa -> Pa and N/mm -> N/m in ``core.machine_elements`` (the AxisForge boundary); a line load
N/m -> N on the period in the library's ``Grid.step_args``. Rolling direction = bridge x; array axis 0 =
grid x, which is bridge x when ``Grid.angle = 0`` (the default).
"""
from .core.contact import Body, Contact, SweptCircleBody
from .core.machine_elements.bearings import (AngularContactBallContact, BearingContact, CylindricalRollerContact,
                                             DeepGrooveBallContact)
from .core.machine_elements.gears import CylindricalGearContact, GearContact, InvoluteFlank
from .core.submodels import Kinematics

__all__ = ["Body", "SweptCircleBody", "Contact", "Kinematics",
           "BearingContact", "DeepGrooveBallContact", "AngularContactBallContact", "CylindricalRollerContact",
           "InvoluteFlank", "GearContact", "CylindricalGearContact"]
