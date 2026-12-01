"""Subsurface stress of a given surface pressure, from SlipPY's Love kernels (v108).

The static solve and its record moved to ``studies/methods/l100_dry_contact/static.py`` (G1 of the no-bridge
change); this function leaves for ``slippy/jose/stresses`` in G2.
"""
from __future__ import annotations

import numpy as np
from slippy.core._elastic_sub_surface_stresses import normal_conv_kernels

__all__ = ["subsurface_stress", "STRESS_COMPONENTS"]


# ---- subsurface stress of a given surface pressure (v108; José 2026-11-29, decision 8 of the plan) -----------------

STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz", "s1", "s2", "s3", "tau_max", "vm")
# bridge component <- SlipPY kernel key: SlipPY 'x' is array axis 1, the bridge x (rolling) is array axis 0
# (SR1a-13); the one named place of this axis map
_SLIPPY_KEY = {"xx": "yy", "yy": "xx", "zz": "zz", "xy": "xy", "xz": "yz", "yz": "xz"}
_Z0_REL = 1e-6     # [-] a depth z = 0 is evaluated at _Z0_REL min(d0, d1): the kernels hold inside the solid only


def subsurface_stress(p, d0: float, d1: float, z, nu: float, *, components=STRESS_COMPONENTS,
                      section: tuple[int, int] | None = None) -> dict:
    """Stress field in an elastic half-space under a surface pressure given on a grid (normal load only).

    Superposition of Love's closed form for a uniform pressure on one rectangular cell (Love 1929 sec. 2.5, through
    SlipPY ``normal_conv_kernels``, ``slippy/core/_elastic_sub_surface_stresses.py``): the pressure is constant on
    each ``d0 x d1`` cell centred on its node, and the stress at node ``i`` and depth ``z_k`` is
    ``sigma[i] = sum_j K_k[i - j] p[j]``, a linear (zero-padded, not periodic) convolution. Per depth: the kernels
    over the lags ``-(N - 1) .. N`` of each axis (``span = 2 N``; lag 0 at index ``N - 1``, rolled to index 0), one
    ``rfft2`` of them, the product with ``rfft2(p)`` (computed once for every depth and component) and the first
    ``N0 x N1`` outputs. The kernels of one depth only are held at a time (``6 x 2 N0 x 2 N1`` floats). Not SlipPY's
    ``SubsurfaceStress`` sub-model (R-727, Q-03; it also forces ``dx = dy`` and holds every depth).

    Parameters
    ----------
    p : array_like, shape (N0, N1)
        Surface pressure [Pa] on the bridge axes: array axis 0 = bridge x (rolling), axis 1 = bridge y.
    d0, d1 : float
        Grid spacing along axis 0 and axis 1 [m] (may differ).
    z : array_like, shape (nz,)
        Depths below the surface [m], >= 0; a depth 0 is evaluated at ``1e-6 min(d0, d1)``.
    nu : float
        Poisson's ratio of the body whose field is wanted [-]. The stress per unit pressure does not depend on
        Young's modulus (SlipPY's kernels get ``young = 1``).
    components : sequence of str, optional
        Any of ``xx, yy, zz, xy, xz, yz`` (bridge axes, tension positive), ``s1 >= s2 >= s3`` (principal,
        ``numpy.linalg.eigvalsh``), ``tau_max = (s1 - s3)/2`` (3-D maximum shear) and ``vm`` (von Mises).
    section : (axis, index), optional
        Return only the section through node ``index`` normal to array ``axis`` (0 or 1): shape (nz, N) instead
        of (nz, N0, N1).

    Returns
    -------
    dict
        Each asked component -> array [Pa], shape (nz, N0, N1) or (nz, N) for a section; ``"z"`` -> the depths
        used [m].

    Notes
    -----
    Bridge axes: ``xz`` is the shear in the rolling plane (SlipPY ``yz``), ``yz`` the transverse one (SlipPY
    ``xz``). SI units; an AxisForge caller converts mm / MPa at the bridge boundary. No iteration: no solver
    tolerance. Principal stresses from the full tensor by ``eigvalsh`` (exact at the double root of an axis of
    symmetry, where SlipPY's ``get_derived_stresses`` cubic is not checked).
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"subsurface_stress: p must be 2-D (N0, N1), got shape {p.shape}")
    if not (d0 > 0 and d1 > 0):
        raise ValueError(f"subsurface_stress: spacings must be positive, got {d0}, {d1}")
    z = np.atleast_1d(np.asarray(z, dtype=float))
    if np.any(z < 0):
        raise ValueError("subsurface_stress: depths must be >= 0")
    z = np.where(z == 0.0, _Z0_REL * min(d0, d1), z)
    unknown = set(components) - set(STRESS_COMPONENTS)
    if unknown:
        raise ValueError(f"subsurface_stress: unknown components {sorted(unknown)}; allowed {STRESS_COMPONENTS}")
    if section is not None and (section[0] not in (0, 1) or not 0 <= section[1] < p.shape[section[0]]):
        raise ValueError(f"subsurface_stress: section must be (axis 0 or 1, index on that axis), got {section}")
    n0, n1 = p.shape
    span = (2 * n0, 2 * n1)
    P = np.fft.rfft2(p, s=span)                                   # once
    derived = {"s1", "s2", "s3", "tau_max", "vm"} & set(components)
    tensor = list(_SLIPPY_KEY) if derived else [k for k in _SLIPPY_KEY if k in components]
    out = {k: [] for k in components}
    for zk in z:
        kern = normal_conv_kernels(span, [zk], (d0, d1), 1.0, nu)
        layer = {}
        for k in tensor:
            K = np.roll(kern[_SLIPPY_KEY[k]][0], (-(n0 - 1), -(n1 - 1)), axis=(0, 1))   # lag 0 to index 0
            f = np.fft.irfft2(np.fft.rfft2(K) * P, s=span)[:n0, :n1]
            layer[k] = f if section is None else np.take(f, section[1], axis=section[0])
        if derived:
            t = np.stack([np.stack([layer["xx"], layer["xy"], layer["xz"]], -1),
                          np.stack([layer["xy"], layer["yy"], layer["yz"]], -1),
                          np.stack([layer["xz"], layer["yz"], layer["zz"]], -1)], -2)
            s3, s2, s1 = np.moveaxis(np.linalg.eigvalsh(t), -1, 0)
            layer.update(s1=s1, s2=s2, s3=s3, tau_max=(s1 - s3) / 2.0,
                         vm=np.sqrt(((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2) / 2.0))
        for k in components:
            out[k].append(layer[k])
    return {**{k: np.stack(v) for k, v in out.items()}, "z": z}
