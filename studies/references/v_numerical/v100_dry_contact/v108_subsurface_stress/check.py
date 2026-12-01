"""Comparator of v108: the numerical subsurface field of a given pressure against r101, r102 and Love (README 6).

The numerical field is ``slippy.jose.stresses.subsurface_stress`` (SlipPY's Love kernels, one convolution per
depth), read through :func:`numerical_field`. The references: r102 ``patch_stresses`` (one cell, K1, K2), r101 ``sphere_axis_stresses`` (circle axis,
H1, G1) and ``line_stresses`` (line section, H2), Love 1929 printed values (uniform circle, U1). Errors are
absolute, divided by the pressure scale ``p0`` of the system. All components on the axes of v108 and of r101 /
r102 (x rolling = array axis 0; ``xz`` the rolling-plane shear); SlipPY names array axis 0 ``y``
(:data:`SLIPPY_COMPONENT`, the one place of that map).
"""
from __future__ import annotations

import math

import numpy as np

from slippy.jose.stresses import subsurface_stress

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import line_stresses, sphere_axis_stresses
from studies.references.r_analytical.r100_dry_contact.r102_love_patch import COMPONENTS, patch_stresses

from . import literature

__all__ = ["check", "numerical_field", "SLIPPY_COMPONENT", "TOL_KERNEL", "TOL_FIELD", "TOL_SYMMETRY",
           "A_OVER_D_JUDGED", "SIGN_FLOOR", "Z_OVER_A"]

TOL_KERNEL = 1e-10       # [-] |numerical - r102| / p, one cell (K1, K2)
TOL_FIELD = 0.01         # [-] max |numerical - closed form| / p0 (H1, H2, G1, U1)
TOL_SYMMETRY = 1e-12     # [-] max |f(x) -/+ f(-x)| / max |f| (S1)
A_OVER_D_JUDGED = 32.0   # [-] a / max(d0, d1) (b / d0 for the line) from which H1, H2, G1, U1 are judged
SIGN_FLOOR = 0.01        # [-] |tau_xz| / p0 above which the sign of the rolling shear is compared (H2)
Z_OVER_A = np.linspace(0.02, 3.0, 150)   # [-] depths of the axis and section comparisons
# v108 component (x = array axis 0, the axes of r101 and r102) -> SlipPY component (array axis 0 is SlipPY y);
# s1, s2, s3, tau_max and vm have the same name on both
SLIPPY_COMPONENT = {"xx": "yy", "yy": "xx", "zz": "zz", "xy": "xy", "xz": "yz", "yz": "xz"}


def numerical_field(system, z, components, section=None) -> dict:
    """``slippy.jose.stresses.subsurface_stress`` of the pressure of ``system`` at the depths ``z`` [m], the
    components asked and returned under v108's names (``xz`` = SlipPY ``yz``, the rolling-plane shear).

    ``section`` is ``(array axis, index)`` as SlipPY takes it; the stresses are in Pa (the pressure is).
    """
    f = subsurface_stress(system.p, (system.d0, system.d1), z, system.nu,
                          components=[SLIPPY_COMPONENT.get(k, k) for k in components], section=section)
    return {k: f[SLIPPY_COMPONENT.get(k, k)] for k in components}


def _row(system, cid, quantity, measured, reference, tol, judged, source, unit="-"):
    err = abs(measured - reference)
    verdict = "RECORD" if (tol is None or not judged) else ("PASS" if err <= tol else "MISS")
    return {"case": "v108", "kind": system.kind, "id": cid, "quantity": quantity, "unit": unit,
            # the resolution judged: a / max(d0, d1); for the line strip b / d0 (d1 is the coarse length cell, RR-15)
            "a_over_d": system.a / (system.d0 if system.kind == "hertz_line" else max(system.d0, system.d1)),
            "d0_over_d1": system.d0 / system.d1, "nu": system.nu,
            "n0": system.p.shape[0], "n1": system.p.shape[1], "measured": measured, "reference": reference,
            "rel_err": err, "tol": math.nan if tol is None else tol, "verdict": verdict, "source": source}


def _one_cell(s):
    z = np.array([0.25, 0.5, 1.0, 2.0, 4.0]) * min(s.d0, s.d1)
    f = numerical_field(s, z, COMPONENTS)
    X, Y = np.meshgrid(s.x(), s.y(), indexing="ij")
    cid = "K1" if s.d0 == s.d1 else "K2"
    out = []
    for k in COMPONENTS:
        err = max(float(np.abs(f[k][i] - patch_stresses(X, Y, zi, s.d0 / 2, s.d1 / 2, s.nu)[k]).max())
                  for i, zi in enumerate(z))
        out.append(_row(s, cid, f"s_{k}, max over lags and depths", err, 0.0, TOL_KERNEL, True,
                        "r102 patch_stresses (Love 1929 sec. 2.5)"))
    return out


def _circle(s):
    z = Z_OVER_A * s.a
    f = numerical_field(s, z, ("xx", "yy", "zz", "tau_max", "vm"), section=(0, s.c0))
    axis = {k: f[k][:, s.c1] for k in ("xx", "yy", "zz", "tau_max", "vm")}
    ref = sphere_axis_stresses(s.hertz, z)
    judged = s.a / max(s.d0, s.d1) >= A_OVER_D_JUDGED - 1e-9
    cid = "H1" if s.d0 == s.d1 else "G1"
    src = "r101 sphere_axis_stresses (Johnson 1985 (3.45))"
    out = [_row(s, cid, f"{name} on the axis, max |error| / p0", float(np.abs(axis[k] - ref[r]).max()) / s.p0, 0.0,
                TOL_FIELD, judged, src)
           for name, k, r in (("s_xx = s_r", "xx", "s_r"), ("s_yy = s_theta", "yy", "s_theta"), ("s_zz", "zz", "s_z"),
                              ("tau_max", "tau_max", "tau_max"), ("von Mises", "vm", "vm"))]
    k = int(np.argmax(axis["tau_max"]))
    kr = int(np.argmax(ref["tau_max"]))
    out.append(_row(s, cid, "max tau_max on the axis / p0", float(axis["tau_max"][k]) / s.p0,
                    float(ref["tau_max"][kr]) / s.p0, None, judged, src))
    out.append(_row(s, cid, "depth of max tau_max / a", float(z[k]) / s.a, float(z[kr]) / s.a, None, judged, src))
    if cid == "H1":
        out.append(_symmetry(s))
    return out


def _symmetry(s):
    """S1: the full field of a pressure even in x and y at three depths."""
    f = numerical_field(s, np.array([0.25, 0.5, 1.0]) * s.a, COMPONENTS)
    parity = {"xx": (1, 1), "yy": (1, 1), "zz": (1, 1), "xy": (-1, -1), "xz": (-1, 1), "yz": (1, -1)}
    worst = 0.0
    for k, (sx, sy) in parity.items():
        g, scale = f[k], float(np.abs(f[k]).max())
        worst = max(worst, float(np.abs(g[:, ::-1, :] - sx * g).max()) / scale,
                    float(np.abs(g[:, :, ::-1] - sy * g).max()) / scale)
    return _row(s, "S1", "parity of the six components, max |f(-x) -/+ f(x)| / max |f|", worst, 0.0, TOL_SYMMETRY,
                True, "p even in x and y: xx, yy, zz even; xz odd in x; yz odd in y; xy odd in both")


def _line(s):
    z = Z_OVER_A * s.a
    x = s.x()
    f = numerical_field(s, z, ("xx", "yy", "zz", "xz", "tau_max"), section=(1, s.c1))
    Xg, Zg = np.meshgrid(x, z)                                         # (nz, n0) like the section
    ref = line_stresses(s.hertz, Xg, Zg, s.nu)
    judged = s.a / s.d0 >= A_OVER_D_JUDGED - 1e-9
    src = "r101 line_stresses (Johnson 1985 (4.48)-(4.49), McEwen)"
    out = [_row(s, "H2", f"{name} on the mid-length section, max |error| / p0",
                float(np.abs(f[k] - ref[r]).max()) / s.p0, 0.0, TOL_FIELD, judged, src)
           for name, k, r in (("s_xx", "xx", "s_xx"), ("s_zz", "zz", "s_zz"), ("s_yy (axial)", "yy", "s_yy"),
                              ("tau_xz (rolling shear)", "xz", "tau_xz"), ("tau_max", "tau_max", "tau_max"))]
    big = np.abs(ref["tau_xz"]) > SIGN_FLOOR * s.p0
    agree = float(np.mean(np.sign(f["xz"][big]) == np.sign(ref["tau_xz"][big])))
    out.append(_row(s, "H2", "sign of tau_xz where |tau_xz| > 0.01 p0, fraction agreeing", agree, 1.0, 0.0, judged,
                    src + "; SR1a-12 sign of n"))
    return out


def _uniform(s):
    z = Z_OVER_A * s.a
    f = numerical_field(s, z, ("xx", "zz", "s1", "s3"), section=(0, s.c0))
    S = (f["s1"] - f["s3"])[:, s.c1] / s.p0
    k = int(np.argmax(S))
    pub = {r["quantity"]: r for r in literature.love_circle_axis()}
    judged = s.a / s.d0 >= A_OVER_D_JUDGED - 1e-9
    src = "Love1929 p. 418 (sigma = 1/4)"
    s_rr = f["xx"][:, s.c1] / s.p0
    change = [float(z[i]) / s.a for i in range(1, len(z)) if s_rr[i - 1] < 0 <= s_rr[i]]
    return [_row(s, "U1", "max stress difference S on the axis / p", float(S[k]),
                 float(pub["max S/p"]["value"]), TOL_FIELD, judged, src),
            _row(s, "U1", "depth of max S / a", float(z[k]) / s.a, 0.620, None, judged, src + ", z/a 0.620"),
            _row(s, "U1", "depth where s_rr turns tensile / a", change[0] if change else math.nan,
                 float(pub["z/a where sigma_rr changes sign"]["value"]), None, judged, "Love1929 p. 415")]


def check(system) -> list[dict]:
    """Comparison records of one prescribed pressure (``construction``): K1/K2, H1 + S1, G1, H2 or U1."""
    if system.kind == "uniform_circle" and system.nu != 0.25:
        raise ValueError("U1 compares with Love's Table VI, printed for sigma = 1/4: give nu = 0.25")
    return {"one_cell": _one_cell, "hertz_circle": _circle, "hertz_line": _line,
            "uniform_circle": _uniform}[system.kind](system)
