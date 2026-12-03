"""The SlipPY lubricant built from dimensional laws (``l300_lubrication/lubricant.py``)."""
import numpy as np
import pytest
import slippy.contact as c

from studies.methods.l300_lubrication import slippy_lubricant

ETA0, P0, Z, RHO0 = 0.096, 1 / 5.1e-9, 0.68, 872.0       # the SlipPY mixed-lubrication example (Roelands, D-H)
VISCOSITY = c.lubricant_models.roelands(ETA0, P0, Z)
DENSITY = c.lubricant_models.dowson_higginson(RHO0)


def _oil(name, **kw):
    return slippy_lubricant(kw.get("viscosity", VISCOSITY), kw.get("density", DENSITY), kw.get("eta_ref", ETA0),
                            kw.get("rho_ref", RHO0), name=name)


def test_closures_are_the_laws_over_their_one_reference():
    """nd_viscosity = eta(p) / eta_ref and nd_density = rho(p) / rho_ref at a dimensional pressure."""
    oil = _oil("l300_lub_a")
    p = np.array([0.0, 1e8, 1e9, 3e9])
    nd_eta = oil.sub_models["nd_viscosity"](pressure=p)
    nd_rho = oil.sub_models["nd_density"](pressure=p)
    np.testing.assert_allclose(nd_eta, VISCOSITY(pressure=p) / ETA0, rtol=1e-14)
    np.testing.assert_allclose(nd_rho, DENSITY(pressure=p) / RHO0, rtol=1e-14)
    assert nd_eta[0] == pytest.approx(1.0) and nd_eta[-1] > 1e3 and 1.0 < nd_rho[-1] < 1.34


def test_negative_pressure_is_clipped_to_zero():
    """A negative iterate of the pressure gives the ambient value: Roelands alone is below it and, past -p_0, NaN (E11)."""
    oil = _oil("l300_lub_b")
    p = np.array([-1e6, -1e8, -3e8])
    law = VISCOSITY(pressure=p)
    assert (law[:2] < ETA0).all() and np.isnan(law[2])               # what the law alone does
    np.testing.assert_array_equal(oil.sub_models["nd_viscosity"](pressure=p), [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(oil.sub_models["nd_density"](pressure=p), [1.0, 1.0, 1.0])


def test_a_slippy_nd_closure_is_refused():
    """SlipPY's nd_roelands returns about 1 at p = 0, not eta_0 in Pa s: refused (E2, E12)."""
    nd = c.lubricant_models.nd_roelands(ETA0, P0, 1.0e9, Z)
    with pytest.raises(ValueError, match="E2"):
        _oil("l300_lub_c", viscosity=nd)


def test_reference_must_be_the_value_at_ambient_pressure():
    with pytest.raises(ValueError, match="E2"):
        _oil("l300_lub_d", eta_ref=2 * ETA0)
    with pytest.raises(ValueError, match="E2"):
        _oil("l300_lub_e", rho_ref=0.5 * RHO0)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_reference_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="reference"):
        _oil("l300_lub_f", eta_ref=bad)


def test_a_law_in_the_wrong_units_is_refused():
    """A law that is not finite at 1 GPa (a pressure given in MPa to constants in Pa, E12)."""
    def broken(pressure, **kwargs):
        return ETA0 * np.where(pressure > 5e8, np.nan, 1.0)
    with pytest.raises(ValueError, match="E12"):
        _oil("l300_lub_g", viscosity=broken)
