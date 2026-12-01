"""Contacts, builders and fixtures shared by ``tests/test_slippy_bridge.py`` and ``studies/methods/tests``.

Moved unchanged from ``tests/test_slippy_bridge.py`` (G1 of the no-bridge change), so the bridge tests and the
library tests import the same code (a test module cannot import a ``conftest.py`` under ``--import-mode=importlib``;
``tests/`` is on the pytest ``pythonpath``). The helpers keep their leading underscore and are imported by name;
the fixtures are imported by ``studies/methods/tests/conftest.py`` and by the bridge test module.
"""
import math

import axisforge.core as af_c
import pytest
from slippy_bridge.contact.core.contact import Contact, SweptCircleBody
from slippy_bridge.contact.core.machine_elements.bearings import DeepGrooveBallContact
from slippy_bridge.contact.core.machine_elements.gears import CylindricalGearContact

from cases import ball_6210 as case_6210, fzg_gears
from studies.methods.l100_dry_contact import Grid, hertz, solve
from studies.methods.l100_dry_contact.hertz_tools import ContactHertz

STEEL = dict(E=210e9, nu=0.3)                      # [Pa], [-]
MM = 1e-3                                          # [m/mm]


class _Point(Contact):
    line = False


class _Line(Contact):
    line = True


_T1, _T2, _ANGLE = (5 * MM, 20 * MM), (8 * MM, 30 * MM), 0.3


_BALL, _FLAT = dict(r=5 * MM, **STEEL), dict(r=math.inf, **STEEL)
_INNER, _OUTER = (28.65 * MM, -6.604 * MM), (-41.35 * MM, -6.604 * MM)       # 6210 raceways (BR1 section 5)
# pairs of body radii and the angle between them: the gap curvature cases
_GAP_CASES = [((_T1, _T2), _ANGLE), ((_T1, _T2), -1.2), ((6.35 * MM, _INNER), 0.0),
              (((10 * MM, math.inf), (10 * MM, math.inf)), math.pi / 4),
              (((10 * MM, math.inf), (12 * MM, math.inf)), 0.3)]


CONTACT = dict(e1=210000.0, e2=210000.0, nu1=0.3, nu2=0.3)          # AxisForge steel [MPa], [-]


def _bearing(family, arrangement, contact: bool = True, catalog=dict(d=20.0, D=42.0, b=12.0), **geometry):
    """Assembled AxisForge bearing; ``contact`` adds the ISO/TS 16281 contact constants (steel)."""
    catalog = af_c.BearingCatalog(**catalog, designation="test", position=0.0, arrangement=arrangement, label="b")
    if contact:
        geometry = {**geometry, "contact": af_c.ContactAnalysis.ISO16281, **CONTACT}
    return af_c.Bearing.assemble(family=family, catalog=catalog, geometry=geometry)


@pytest.fixture(scope="module")
def roller_10():
    """Cylindrical roller 10 x 10 mm on Dpw 70 mm (BR1 section 5)."""
    return _bearing(af_c.CylindricalRollerFamily(), "non-locating", catalog=dict(d=50.0, D=90.0, b=20.0),
                    Dwe=10.0, Lwe=10.0, Dpw=70.0, Z=14, n_s=50, s=0.010)


def _6210_contacts(**kw):
    """Contacts of the 6210 of ``tests/cases/ball_6210`` at s = 0 (alpha_0 = 0), Q 1000 N given by hand."""
    return DeepGrooveBallContact.from_bearing(case_6210.build_bearing(0.0), load=1000.0, **kw)


def _angular(alpha_0_deg=25.0, **kw):
    """Angular contact ball bearing Dw 12.7, Dpw 70 mm (grooves 0.52 Dw, as the true-raceway checks), Z 15."""
    return _bearing(af_c.AngularContactFamily(), "locating", catalog=dict(d=50.0, D=90.0, b=20.0), Dw=12.7, Dpw=70.0,
                    Z=15, alpha_0_deg=alpha_0_deg, **kw)


def _hertz(a, b, psi=0.0, line=False, p0=1e9):
    """A ContactHertz filled by hand: the ellipse (``a``, ``b`` [m], ``psi``), ``p0`` [Pa] and the validity are set;
    the other r101 fields are placeholders that the grid, the record and the field functions do not read."""
    return ContactHertz(shape="line" if line else "elliptical", a_m=a, b_m=b, p0_Pa=p0, pm_Pa=math.nan,
                        delta_m=math.nan if line else 1e-6, area_m2=None, E_star_Pa=115e9, Rx_rel_m=math.nan,
                        Ry_rel_m=math.nan, R_e_m=math.nan, alpha_rad=0.0, beta_rad=0.0, k_n_N_per_m=None,
                        validity=None, raw={}, psi=psi, line=line, size_ratio=0.05, valid=True, reason="",
                        ends_over_b={})


def _ellipse(a_mm, b_mm, psi=0.0):
    """The ellipse that sizes a grid, in mm (a = inf for a line): :func:`_hertz` with p0 = 1 Pa."""
    return _hertz(a_mm * MM, b_mm * MM, psi, line=math.isinf(a_mm), p0=1.0)


def _bem(contact, tmp_path, *, use_frequency_domain=True, solve_kwargs=None, **around):
    """Hertz once, the grid around it, and the static BEM solve with that Hertz (SlipPY files to tmp_path)."""
    pytest.importorskip("pyfftw", reason="SlipPY plan_convolve needs pyfftw (R-128)")
    hz = hertz(contact, contact.load, (contact.body1, contact.body2))
    return solve(contact, Grid.around(contact, hz, **around), tmp_path, hertz_result=hz,
                 use_frequency_domain=use_frequency_domain, **(solve_kwargs or {}))


def _all_checks(res):
    return all((res.converged, res.load_ok, res.edge_clear, res.margin_ok, res.resolution_ok, res.within_reference,
                res.hertz_valid))


@pytest.fixture
def inner_6210():
    """Ball on the 6210 inner raceway, Q 1000 N (BR1 section 5)."""
    return _6210_contacts(races=("inner",))[0]


def _tori():
    """Two convex tori at 0.3 rad (psi = 0.113 rad), 100 N."""
    return _Point(body1=SweptCircleBody(r=_T1, **STEEL),
                  body2=SweptCircleBody(r=_T2, **STEEL), load=100.0, angle=_ANGLE, label="tori")


_R_CYL = 10 * MM                                   # [m] crossed cylinders, Johnson 1985 p. 86


def _crossed(angle):
    """Two equal steel cylinders R = 10 mm (axes along y), body 2 at ``angle``, 100 N: b/h = 14.8 on the default
    grid, size_ratio 0.019."""
    cyl = SweptCircleBody(r=(_R_CYL, math.inf), **STEEL)
    return _Point(body1=cyl, body2=cyl, load=100.0, angle=angle, label="crossed")


_TEST_STEEL = "test_steel_206GPa"     # an AxisForge material registered for the gear tests


def _register_test_steel():
    """Register ``_TEST_STEEL`` (E 206 000 MPa, nu 0.3) once per process (AxisForge has no unregister)."""
    from axisforge.core.materials import IsotropicElastic, Material, available_materials, register
    if _TEST_STEEL not in available_materials():
        register(Material(material_id=_TEST_STEEL, density=7.85e3,
                          elastic=IsotropicElastic(E=206000.0, poisson_ratio=0.3)))


def _gear_pair(material_id=_TEST_STEEL, z2=40):
    """A 20/z2 spur pair, module 2 mm, face width 20 mm (z2 < 0: an internal ring); ``_TEST_STEEL`` is
    registered, other ids are not."""
    _register_test_steel()
    from axisforge.core.machine_elements.gears import CylindricalFamily, CylindricalGearData, Gear, GearPair
    family = CylindricalFamily()
    z1 = 20 if z2 > 0 else 24
    return GearPair.assemble(
        family, gear1=Gear.assemble(family, CylindricalGearData(2.0, z1, b=20.0, material_id=material_id)),
        gear2=Gear.assemble(family, CylindricalGearData(2.0, z2, b=20.0, material_id=material_id)),
        label="internal" if z2 < 0 else "")


def _point(contacts, label):
    (c,) = [c for c in contacts if c.point == label]
    return c


@pytest.fixture
def fzg_h501():
    """FZG H501 pair of ``tests/cases/fzg_gears``, T1 60.75 N m: (case, pair, F_bn [N])."""
    cc = fzg_gears
    pair = cc.build_pair("H501")
    return cc, pair, cc.FAMILY.mesh_forces(pair, 60.75, rot1=+1).F_bn_N


@pytest.fixture
def h501_C(fzg_h501):
    """The H501 contact at the pitch point C, gear 1 driving, E 206 000 MPa, nu 0.3 (the case's)."""
    cc, pair, F_bn_N = fzg_h501
    return _point(CylindricalGearContact.from_pair(pair, driver="gear1", F_bn_N=F_bn_N, E=cc.GEAR_E_MPA,
                                                   nu=cc.GEAR_NU), "C")


@pytest.fixture
def c40_k9(fzg_c40):
    """C40 at K9 (wheel torque 323.27 N m, T1 = 215.51 N m, R-124), the case's driver (gear 1): (case, pair,
    F_bn [N], the contacts A..E)."""
    cc, pair = fzg_c40
    F_bn_N = cc.FAMILY.mesh_forces(pair, cc.WHEEL_TORQUE_NM["K9"] * pair.gear1.z / pair.gear2.z, rot1=+1).F_bn_N
    return cc, pair, F_bn_N, CylindricalGearContact.from_pair(pair, driver=cc.DRIVER, F_bn_N=F_bn_N,
                                                               E=cc.GEAR_E_MPA, nu=cc.GEAR_NU)


@pytest.fixture
def fzg_c40():
    """The FZG C40 pair of the case; E 206 000 MPa and nu 0.3 are the case's assumption (``GEAR_E_MPA``,
    ``GEAR_NU``: ISO 6336-2:2006 Table 1 generic steel, R-118 open), given to the bridge."""
    cc = fzg_gears
    return cc, cc.build_pair("C40")
