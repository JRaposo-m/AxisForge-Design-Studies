"""The SlipPY surfaces of a contact (``l100_dry_contact/surfaces.py``).

Moved unchanged from ``tests/test_slippy_bridge.py`` (G1 of the no-bridge change); the contacts and builders are
those of ``tests/cases/contacts.py``.
"""
import math

import pytest

from cases.contacts import _bem, _crossed
from slippy_bridge.contact.core.machine_elements.bearings import CylindricalRollerContact
from studies.methods.l100_dry_contact import Grid, hertz, surface_pair


def test_offset_of_the_surfaces_reaches_slippy(tmp_path):
    """An offset is SlipPY's (C11): with periodic_geometry=True the field keeps the grid, the record carries the
    offset and the peak leaves the centre node (to the minimum of the shifted gap: crossed cylinders at 45 deg on the
    principal grid, off_set_x = s = 4 h along kappa_max: x* = (K1 + K2)^-1 K2 s = (4.83, 2.00) h, |x*| = 5.23 h, the
    nearest node at 5.39, physics-reviewer C11a). Without periodic geometry SlipPY keeps only the overlap of the
    surfaces (slippy/contact/_model_utils.py:137-150) and the smaller field is refused by solve."""
    c = _crossed(math.pi / 4)
    hz = hertz(c, c.load, (c.body1, c.body2))
    grid = Grid.around(c, hz, angle="principal")
    res = _bem(c, tmp_path, angle="principal", solve_kwargs={"off_set_x": 4 * grid.h, "periodic_geometry": True})
    rec = res.record()
    assert rec["off_set_x_m"] == 4 * grid.h and math.isnan(rec["off_set_y_m"]) and rec["load_control"] == "normal_load"
    assert abs(res.apex_offset_nodes - 5.23) <= 1.0 and res.load_ok and res.converged
    with pytest.raises(ValueError, match="pressure field of shape"):
        _bem(c, tmp_path, angle="principal", solve_kwargs={"off_set_x": 4 * grid.h})


@pytest.mark.parametrize("flag", [True, False])
def test_kernel_flag_reaches_both_materials(inner_6210, flag):
    s1, s2 = surface_pair(inner_6210, Grid.around(inner_6210, hertz(inner_6210, inner_6210.load, (inner_6210.body1, inner_6210.body2))), name=f"kernel_{flag}",
                          use_frequency_domain=flag)
    assert s1.material.use_frequency is flag and s2.material.use_frequency is flag
    assert s1.profile.shape == s2.profile.shape and s1.grid_spacing == 2.0**-16


def test_line_contact_refuses_the_spatial_kernel(roller_10):
    (c,) = CylindricalRollerContact.from_bearing(roller_10, load=1000.0, races=("inner",))
    with pytest.raises(ValueError, match="finite strip"):
        surface_pair(c, Grid.around(c, hertz(c, c.load, (c.body1, c.body2))), name="line_spatial", use_frequency_domain=False)
