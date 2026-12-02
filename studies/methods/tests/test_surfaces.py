"""The SlipPY surfaces of a contact (``l100_dry_contact/surfaces.py``).

Moved from ``tests/test_slippy_bridge.py`` (G1 of the no-bridge change) and ported to AxisForge contact geometry (G5):
``surface_pair`` is the one place where the AxisForge bodies (mm) become the SlipPY surfaces (m), with the material
check (``Solid``, pitfall G14) beside it; the contacts and builders are those of ``tests/cases/contacts.py``.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cases.contacts import _bem, _contact, _crossed, _GAP_CASES, MM
from studies.methods.l100_dry_contact import Grid, Solid, bearing_contacts, hertz, surface_pair


def test_offset_of_the_surfaces_reaches_slippy(tmp_path):
    """An offset is SlipPY's (C11): with periodic_geometry=True the field keeps the grid, the record carries the
    offset and the peak leaves the centre node (to the minimum of the shifted gap: crossed cylinders at 45 deg on the
    principal grid, off_set_x = s = 4 h along kappa_max: x* = (K1 + K2)^-1 K2 s = (4.83, 2.00) h, |x*| = 5.23 h, the
    nearest node at 5.39, physics-reviewer C11a). Without periodic geometry SlipPY keeps only the overlap of the
    surfaces (slippy/contact/_model_utils.py:137-150) and the smaller field is refused by solve."""
    c = _crossed(math.pi / 4)
    hz = hertz(c.geometry, c.load, c.materials)
    grid = Grid.around(c.geometry, hz, angle="principal")
    res = _bem(c, tmp_path, angle="principal", solve_kwargs={"off_set_x": 4 * grid.h, "periodic_geometry": True})
    rec = res.record()
    assert rec["off_set_x_m"] == 4 * grid.h and math.isnan(rec["off_set_y_m"]) and rec["load_control"] == "normal_load"
    assert abs(res.apex_offset_nodes - 5.23) <= 1.0 and res.load_ok and res.converged
    with pytest.raises(ValueError, match="pressure field of shape"):
        _bem(c, tmp_path, angle="principal", solve_kwargs={"off_set_x": 4 * grid.h})


@pytest.mark.parametrize("flag", [True, False])
def test_kernel_flag_reaches_both_materials(inner_6210, flag):
    hz = hertz(inner_6210.geometry, inner_6210.load, inner_6210.materials)
    s1, s2 = surface_pair(inner_6210, Grid.around(inner_6210.geometry, hz), name=f"kernel_{flag}",
                          use_frequency_domain=flag)
    assert s1.material.use_frequency is flag and s2.material.use_frequency is flag
    assert s1.profile.shape == s2.profile.shape and s1.grid_spacing == 2.0**-16


def test_line_contact_refuses_the_spatial_kernel(roller_10):
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    hz = hertz(c.geometry, c.load, c.materials)
    with pytest.raises(ValueError, match="finite strip"):
        surface_pair(c, Grid.around(c.geometry, hz), name="line_spatial", use_frequency_domain=False)


@pytest.mark.parametrize("radii, angle", _GAP_CASES)
def test_surfaces_give_the_gap_curvatures(radii, angle):
    """The gap -(z1 + z2) of the exact profiles is kappa t^2 / 2 at a small distance t along psi (kappa_max) and
    across it (kappa_min): ``surface_pair`` and the curvature tensor describe the same two bodies."""
    c = _contact(radii[0], radii[1], 1.0, angle=angle)
    g = c.geometry
    t = 1e-5                                                                      # [m], (t / r)^2 <= 1e-5
    cp, sp = math.cos(g.psi), math.sin(g.psi)
    grid = SimpleNamespace(X=np.array([[t * cp, -t * sp]]), Y=np.array([[t * sp, t * cp]]), angle=0.0, h=2.0**-20,
                           length_y_m=None)
    s1, s2 = surface_pair(c, grid, name=f"gap_{abs(hash((radii, angle)))}")
    gap = -(s1.profile + s2.profile)[0]
    assert gap[0] == pytest.approx(g.kappa_max / MM * t**2 / 2, rel=1e-4)             # kappa in 1/mm: 1/m = /MM
    assert gap[1] == pytest.approx(g.kappa_min / MM * t**2 / 2, rel=1e-4)


def test_surfaces_turn_body_2_only():
    c = _contact((10 * MM, math.inf), (10 * MM, math.inf), 1.0, angle=0.4)
    X, Y = np.meshgrid(np.linspace(-1e-3, 1e-3, 5), np.linspace(-2e-3, 2e-3, 7), indexing="ij")
    grid = SimpleNamespace(X=X, Y=Y, angle=0.0, h=2.0**-20, length_y_m=None)
    s1, s2 = surface_pair(c, grid, name="turn_body_2")
    g = c.geometry
    np.testing.assert_array_equal(s1.profile, g.body1.profile(X / MM, Y / MM) * MM)
    np.testing.assert_array_equal(s2.profile, g.body2.profile(X / MM, Y / MM, 0.4) * MM)


@pytest.mark.parametrize("E, nu, match", [
    (0.0, 0.3, "E must be positive"), (-1.0, 0.3, "E must be positive"), (math.inf, 0.3, "E must be positive"),
    (210e9, 0.0, r"nu must be in \(0, 0.5\)"), (210e9, 0.5, r"nu must be in \(0, 0.5\)"),
])
def test_bad_material_raises(E, nu, match):
    """Pitfall G14: SlipPY ``Elastic`` does not check nu (0.5 is incompressible); the library refuses it."""
    with pytest.raises(ValueError, match=match):
        Solid(E=E, nu=nu)
