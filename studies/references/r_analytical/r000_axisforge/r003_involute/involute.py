"""Involute geometry of an external or internal cylindrical gear pair, its path of contact, mesh forces,
the gear loss factor H_V and the interference limits of the pinion of an internal gear.

Independent judge of v107 (rule 13: own formulas, NumPy / SciPy only). Ideal involutes, no flank
modifications, rigid teeth. Units: mm, N, N.m (torque), angles in degrees at the interface and radians
inside and in the results (``_rad``). Equation numbers of ISO 21771:2007 as read from the page images
(README section 2). Internal pairs: signed tooth numbers (ring z2 < 0) with positive diameters and centre
distance (ISO 21771 4.1.5, D-0010 items 7-8).

References
----------
ISO 21771:2007, Gears - Cylindrical involute gears and gear pairs - Concepts and geometry, clauses 4-5.
Fernandes et al. (2015b), Tables 1-2 (PDF p. 4); Martins et al. (2015), Tables 3-4 (PDF p. 4): the tests.
Michaelis et al. (2011), Eq. (5) (p. 51); ISO/TR 14179-2:2001, Eq. (14): H_V.
SDP-SI (2026), Elements of Metric Gear Technology, section 5 (Tables 5-1, 5-4, Eqs (5-2)-(5-10)); KHK (2025)
catalogue p. 208: internal pairs and their interference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

__all__ = ["inv", "inv_inverse", "PairGeometry", "pair_geometry", "PathPoint", "path_point", "MeshForces",
           "mesh_forces", "tip_diameter", "gear_loss_factor", "internal_interference_limits"]


def inv(alpha: float) -> float:
    """Involute function ``inv(alpha) = tan(alpha) - alpha`` [rad]."""
    return math.tan(alpha) - alpha


def inv_inverse(value: float) -> float:
    """The angle ``alpha`` in [0, pi/2) [rad] with ``inv(alpha) = value`` (``value >= 0``), to 1e-15 rad."""
    if value < 0.0:
        raise ValueError(f"inv_inverse: the involute function is >= 0, got {value}")
    if value == 0.0:
        return 0.0
    # inv is increasing on [0, pi/2) and inv(alpha) ~ alpha^3/3 near 0: bracket from above
    return brentq(lambda a: inv(a) - value, 0.0, min(math.pi / 2 - 1e-9, (3.0 * value) ** (1 / 3) + 1.0),
                  xtol=1e-15, rtol=1e-15)


def tip_diameter(z: int, m_n: float, beta_deg: float, x: float, h_a_star: float = 1.0) -> float:
    """Tip diameter ``d + 2 (z/|z|) m_n (h_a* + x)`` [mm] from the basic rack (ISO 21771 Eq. (33), k = 0).

    ``z`` is signed (ring z < 0, ISO 21771 4.1.5): ``d = |z| m_n / cos(beta)`` is positive and the addendum
    of a ring points inward, so an internal tip is ``d - 2 m_n (h_a* + x)`` with the ISO shift x (= -x of
    KHK / SDP-SI). Two uses of the same equation, by argument: a tip alteration k [-] enters as ``x + k``
    (Eq. (33) has ``x m_n + h_aP + k m_n``), and the root diameter, ISO 21771 Eq. (34)
    ``d + 2 (z/|z|)(x m_n - h_fP)``, is this function with ``h_a_star = -h_fP / m_n`` (e.g. -1.25).
    """
    # abs(z) and copysign(2.0, z) leave an external gear (z > 0) bit for bit as before
    return abs(z) * m_n / math.cos(math.radians(beta_deg)) + math.copysign(2.0, z) * m_n * (h_a_star + x)


@dataclass(frozen=True)
class PairGeometry:
    """Geometry of a pair (pinion 1, wheel 2) [mm, rad]; ``T1*`` along the line of action from T1.

    Internal pair (``z2 < 0``, ISO ``x2``): diameters, ``a`` and ``a_w`` positive; ``T1T2`` negative (the
    ring's tangent point T2 lies behind T1 seen from C), so ``T1A`` may be negative too (D-0010 item 8).
    """

    z1: int
    z2: int
    m_n: float
    alpha_n_rad: float
    beta_rad: float
    x1: float
    x2: float
    b: float
    alpha_t_rad: float
    beta_b_rad: float
    d1: float
    d2: float
    d_b1: float
    d_b2: float
    d_a1: float
    d_a2: float
    alpha_wt_rad: float
    a: float           # reference centre distance
    a_w: float         # working centre distance, from x1 + x2
    d_w1: float
    d_w2: float
    beta_w_rad: float  # helix angle at the working pitch cylinder
    p_bt: float
    T1T2: float
    T1A: float
    T1B: float
    T1C: float
    T1D: float
    T1E: float
    g_alpha: float
    eps_alpha: float
    eps_beta: float


def pair_geometry(z1: int, z2: int, m_n: float, alpha_n_deg: float, beta_deg: float, x1: float, x2: float,
                  b: float, *, d_a1: float | None = None, d_a2: float | None = None) -> PairGeometry:
    """Geometry of an external or internal involute pair from its basic data; tips from ``x`` when not given.

    The working pressure angle comes from the sum of the profile shifts (zero backlash),
    ``inv(alpha_wt) = inv(alpha_t) + 2 (x1 + x2) tan(alpha_n) / (z1 + z2)`` (ISO 21771 Eq. (55)), and the
    working centre distance ``a_w = a cos(alpha_t) / cos(alpha_wt)``. Points on the line of action T1-T2
    (T1, T2 the tangent points on the base circles), from T1: ``E`` (pinion tip), ``A`` (wheel tip), ``C``
    (pitch point), ``B = E - p_bt``, ``D = A + p_bt``. ``g_alpha = T1E - T1A``, ``eps_alpha = g_alpha / p_bt``,
    ``eps_beta = b sin(beta) / (pi m_n)``.

    Internal pair: ``z2 < 0`` (the ring), ``x2`` with the ISO sign (KHK / SDP-SI print -x2), ``0 < z1 < |z2|``.
    Eq. (55) holds with the signed z; ``d2 = |z2| m_n / cos(beta)``, ``a = (d2 - d1)/2`` and ``a_w`` stay
    positive (ISO 21771 Eqs (1), (58); D-0010 item 7); ``T1T2 = -a_w sin(alpha_wt)`` and the ring's tip point
    A lies on the C side of T2, ``T1A = T1T2 + sqrt(r_a2^2 - r_b2^2)`` (Eqs (77), (87) with the sign of z2,
    D-0010 item 8; the vault note of 2026-10-15 reproduced SDP-SI Tables 5-1, 5-4 this way). Units mm, deg in,
    rad out. Raises ``ValueError`` for z1 <= 0, z2 = 0, or an internal pair with |z2| <= z1.
    """
    if z1 <= 0 or z2 == 0:
        raise ValueError(f"pair_geometry: needs z1 > 0 and z2 != 0 (z2 < 0 a ring), got z1={z1}, z2={z2}")
    if z2 < 0 and -z2 <= z1:
        raise ValueError(f"pair_geometry: an internal pair needs |z2| > z1 (gear 1 the pinion), got {z1}, {z2}")
    s2 = math.copysign(1.0, z2)     # +1 external, -1 internal (ISO 21771 4.1.5): the side of the wheel's centre
    alpha_n, beta = math.radians(alpha_n_deg), math.radians(beta_deg)
    alpha_t = math.atan(math.tan(alpha_n) / math.cos(beta))
    beta_b = math.atan(math.tan(beta) * math.cos(alpha_t))
    d1, d2 = z1 * m_n / math.cos(beta), abs(z2) * m_n / math.cos(beta)     # diameters positive (Eq. (1))
    d_b1, d_b2 = d1 * math.cos(alpha_t), d2 * math.cos(alpha_t)
    d_a1 = tip_diameter(z1, m_n, beta_deg, x1) if d_a1 is None else d_a1
    d_a2 = tip_diameter(z2, m_n, beta_deg, x2) if d_a2 is None else d_a2
    alpha_wt = inv_inverse(inv(alpha_t) + 2.0 * (x1 + x2) * math.tan(alpha_n) / (z1 + z2))
    a = abs(d1 + s2 * d2) / 2.0     # (d1 + d2)/2 external, (d2 - d1)/2 internal: the centres' distance
    a_w = a * math.cos(alpha_t) / math.cos(alpha_wt)
    d_w1, d_w2 = d_b1 / math.cos(alpha_wt), d_b2 / math.cos(alpha_wt)
    beta_w = math.atan(math.tan(beta) * d_w1 / d1)
    p_bt = math.pi * m_n * math.cos(alpha_t) / math.cos(beta)
    T1T2 = s2 * a_w * math.sin(alpha_wt)    # signed (Eq. (87)): negative for a ring, T2 behind T1
    T1E = math.sqrt((d_a1 / 2) ** 2 - (d_b1 / 2) ** 2)
    # the wheel's tip point A is sqrt(r_a2^2 - r_b2^2) from T2 toward C: backward for a gear, forward for a ring
    T1A = T1T2 - s2 * math.sqrt((d_a2 / 2) ** 2 - (d_b2 / 2) ** 2)
    T1C = d_b1 / 2 * math.tan(alpha_wt)
    g_alpha = T1E - T1A
    return PairGeometry(z1=z1, z2=z2, m_n=m_n, alpha_n_rad=alpha_n, beta_rad=beta, x1=x1, x2=x2, b=b,
                        alpha_t_rad=alpha_t, beta_b_rad=beta_b, d1=d1, d2=d2, d_b1=d_b1, d_b2=d_b2, d_a1=d_a1,
                        d_a2=d_a2, alpha_wt_rad=alpha_wt, a=a, a_w=a_w, d_w1=d_w1, d_w2=d_w2, beta_w_rad=beta_w,
                        p_bt=p_bt, T1T2=T1T2, T1A=T1A, T1B=T1E - p_bt, T1C=T1C, T1D=T1A + p_bt, T1E=T1E,
                        g_alpha=g_alpha, eps_alpha=g_alpha / p_bt, eps_beta=b * math.sin(beta) / (math.pi * m_n))


@dataclass(frozen=True)
class PathPoint:
    """Flank curvatures and specific sliding at a point Y of the line of action [mm, -]."""

    T1Y: float
    on_path: bool      # T1A <= T1Y <= T1E (pinion driving)
    single_pair: bool  # T1B <= T1Y <= T1D: one pair in contact (a spur pair; a helical pair shares by L)
    rho1_t: float      # pinion flank radius of curvature, transverse plane = T1Y
    rho2_t: float      # wheel flank, = T1T2 - T1Y
    rho1_n: float      # normal plane, rho_t / cos(beta_b)
    rho2_n: float
    rho_red_n: float   # reduced radius rho1_n rho2_n / (rho1_n + rho2_n)
    zeta1: float       # specific sliding of the pinion, 1 - (rho2 z1) / (rho1 z2)
    zeta2: float       # of the wheel, 1 - (rho1 z2) / (rho2 z1)


def path_point(g: PairGeometry, T1Y: float) -> PathPoint:
    """Curvatures and specific sliding at ``T1Y`` [mm] from T1, anywhere on T1-T2 (``on_path`` flags A..E).

    Pinion driving: contact runs from A to E; with the wheel driving the points are the same on the
    line of action, the traversal is reversed and the other flank is loaded. ``zeta`` is the specific
    sliding of ISO 21771, not the slide-to-roll ratio of the EHL studies (no speeds here).

    ``rho1 = T1Y``, ``rho2 = T1T2 - T1Y`` (rho_y = r_b tan(alpha_y)); the rolling speeds are
    ``omega_k rho_k`` with ``omega1 / omega2 = z2 / z1``, so the specific sliding
    ``zeta1 = (v1 - v2) / v1 = 1 - rho2 z1 / (rho1 z2)`` and ``zeta2 = 1 - rho1 z2 / (rho2 z1)``.
    """
    if not 0.0 < T1Y < g.T1T2:
        raise ValueError(f"path_point: T1Y = {T1Y} mm lies outside the line of action (0, {g.T1T2})")
    rho1, rho2 = T1Y, g.T1T2 - T1Y
    cb = math.cos(g.beta_b_rad)
    tol = 1e-9 * g.p_bt
    return PathPoint(T1Y=T1Y, on_path=g.T1A - tol <= T1Y <= g.T1E + tol,
                     single_pair=g.T1B - tol <= T1Y <= g.T1D + tol, rho1_t=rho1, rho2_t=rho2, rho1_n=rho1 / cb, rho2_n=rho2 / cb,
                     rho_red_n=rho1 * rho2 / (rho1 + rho2) / cb,
                     zeta1=1.0 - rho2 * g.z1 / (rho1 * g.z2), zeta2=1.0 - rho1 * g.z2 / (rho2 * g.z1))


@dataclass(frozen=True)
class MeshForces:
    """Mesh forces of the pair [N] and the moment of the axial force on each gear [N.m].

    ``F_a`` is parallel to the gear axis, so it has no moment about that axis: ``F_a r_w`` is the tilting
    (bending) moment about the axis perpendicular to the gear axis in the plane of the forces (the couple
    a shaft model receives; its sign is the caller's, D-0010 / CW-01).
    """

    F_t: float          # tangential at the working pitch circle
    F_r: float          # radial, F_t tan(alpha_wt)
    F_a: float          # axial, F_t tan(beta_w)
    F_bn: float         # normal, in the plane of action, F_t / (cos(alpha_wt) cos(beta_b))
    couple_1: float     # F_a r_w1 [N.m], tilting moment of the axial force on the pinion
    couple_2: float     # F_a r_w2 [N.m] on the wheel


def mesh_forces(g: PairGeometry, torque_Nm: float, *, on: int = 2) -> MeshForces:
    """Mesh forces from the torque [N.m] on gear ``on`` (1 pinion, 2 wheel), at the working pitch circle.

    ``F_t = 2000 T / d_w`` [N] (T in N.m, d_w in mm), ``F_r = F_t tan(alpha_wt)``, ``F_a = F_t tan(beta_w)``,
    ``F_bn = F_t / (cos(alpha_wt) cos(beta_b))``; magnitudes (directions are the caller's, D-0010).
    ``F_t`` is at the WORKING pitch circle (as Martins 2015 Table 4 confirms through F_r); the ISO 6336
    nominal tangential load is at the reference circle (C40: d_w/d = 1.0167): do not feed this ``F_t`` to an
    ISO 6336-2 formula. ``F_bn`` and ``F_a`` are the same either way.
    """
    if on not in (1, 2):
        raise ValueError(f"mesh_forces: on must be 1 (pinion) or 2 (wheel), got {on!r}")
    d_w = g.d_w1 if on == 1 else g.d_w2
    F_t = 2000.0 * abs(torque_Nm) / d_w
    F_a = F_t * math.tan(g.beta_w_rad)
    return MeshForces(F_t=F_t, F_r=F_t * math.tan(g.alpha_wt_rad), F_a=F_a,
                      F_bn=F_t / (math.cos(g.alpha_wt_rad) * math.cos(g.beta_b_rad)),
                      couple_1=F_a * g.d_w1 / 2000.0, couple_2=F_a * g.d_w2 / 2000.0)


def gear_loss_factor(*, z1: float, u: float, beta_b_rad: float, eps_1: float, eps_2: float) -> float:
    """Gear loss factor H_V [-] of Ohlendorf: the mesh's sliding power loss per unit friction coefficient and
    unit input power, ``P_VZP = mu_mz H_V P``.

    ``H_V = pi (u + 1) / (z1 u cos(beta_b)) (1 - eps_alpha + eps_1^2 + eps_2^2)``, ``eps_alpha = eps_1 + eps_2``
    (Michaelis 2011 Eq. (5), ISO/TR 14179-2:2001 Eq. (14); Fernandes 2015b Eq. (2) prints it without the u of
    the denominator, a misprint, F-GR-08). It is the integral over A..E of
    ``share(y) |v_1 - v_2| / (omega_1 r_b1) dy`` divided by ``p_bt cos(beta_b)`` (the time average over one
    mesh period of the loss of all pairs in contact, per unit mu and input power):
    the sliding speed is ``omega_1 |1 + 1/u| |CY|``, and the share is the spur load sharing (whole load in the
    single-pair zone B..D, half in A..B and D..E). Assumptions: rigid teeth, constant mu along the path, that
    load sharing (exact for a spur pair with 1 <= eps_alpha <= 2 and eps_1, eps_2 <= 1; the formula is applied
    as printed outside it), the helical pair through cos(beta_b) only (normal force F_bt / cos(beta_b)).

    Parameters
    ----------
    z1 : pinion tooth number [-] (a float: the virtual number of an equivalent spur gear of a bevel stage).
    u : gear ratio z2 / z1 [-], signed: negative for an internal pair (ISO 21771 Eq. (52)), which gives the
        smaller relative speed ``|1 + 1/u|`` of a ring.
    beta_b_rad : base helix angle [rad].
    eps_1, eps_2 : addendum contact ratios [-] of pinion and wheel, ``CE / p_bt`` and ``AC / p_bt``; from a
        ``PairGeometry``: ``(T1E - T1C) / p_bt`` and ``(T1C - T1A) / p_bt``.

    Returns
    -------
    float
        H_V [-].
    """
    if z1 <= 0 or u == 0 or eps_1 < 0 or eps_2 < 0:
        raise ValueError(f"gear_loss_factor: needs z1 > 0, u != 0, eps_1, eps_2 >= 0; got {z1}, {u}, {eps_1}, {eps_2}")
    return (math.pi * (u + 1.0) / (z1 * u * math.cos(beta_b_rad))
            * (1.0 - (eps_1 + eps_2) + eps_1 ** 2 + eps_2 ** 2))


def internal_interference_limits(z2: int, *, alpha_deg: float = 20.0, x1: float = 0.0, x2: float = 0.0) -> dict:
    """Which spur pinions mesh with a ring of ``z2`` teeth without involute, trochoid or trimming interference.

    For every pinion ``z1 = 1 .. |z2| - 1`` the three conditions of SDP-SI 5.2 are evaluated as printed
    (module 1: every condition is a ratio of lengths, the module drops out):

    * involute (the ring's tip digs into the pinion's dedendum), Eq. (5-2):
      ``z1/z2 >= 1 - tan(alpha_a2) / tan(alpha_w)``, ``alpha_a2 = acos(d_b2 / d_a2)`` (5-3);
    * trochoid (the leaving pinion tip touches the ring tooth), Eqs (5-6)-(5-8):
      ``theta_1 z1/z2 + inv(alpha_w) - inv(alpha_a2) >= theta_2`` with
      ``theta_1 = acos((r_a2^2 - r_a1^2 - a^2) / (2 a r_a1)) + inv(alpha_a1) - inv(alpha_w)``,
      ``theta_2 = acos((a^2 + r_a2^2 - r_a1^2) / (2 a r_a2))``;
    * trimming (the pinion cannot be moved in radially), Eqs (5-9)-(5-10):
      ``theta_1 + inv(alpha_a1) - inv(alpha_w) >= z2/z1 (theta_2 + inv(alpha_a2) - inv(alpha_w))`` with
      ``theta_1 = asin(sqrt((1 - (cos(alpha_a1)/cos(alpha_a2))^2) / (1 - (z1/z2)^2)))``,
      ``theta_2 = asin(sqrt(((cos(alpha_a2)/cos(alpha_a1))^2 - 1) / ((z2/z1)^2 - 1)))``.

    Here z2 is the magnitude, as SDP-SI prints it; ``alpha_w`` from ISO 21771 Eq. (55) with signed z (equal to
    SDP-SI (5-1)); ``a`` the working centre distance; tips from the rack (``tip_diameter``, k = 0, SDP-SI
    Table 5-1). Where an ``acos`` / ``asin`` argument leaves its domain the two circles of the construction do
    not cut each other: the condition is counted as not met (as the 2026-10-15 script, which reproduced the KHK
    table, did with NaN). The KHK catalogue table (p. 208) is these limits for x = 0, 20 deg (assumed there).

    Parameters
    ----------
    z2 : ring tooth number, negative (ISO 21771 4.1.5).
    alpha_deg : pressure angle of the rack [deg] (spur).
    x1, x2 : profile shift coefficients [-], ISO sign (a KHK ring shift +0.5 is x2 = -0.5).

    Returns
    -------
    dict
        ``z1``, ``involute_ok``, ``trochoid_ok``, ``trimming_ok`` (lists over z1), and ``z1_min_involute``
        (smallest pinion free of involute interference), ``z1_max_trochoid``, ``z1_max_trimming`` (largest
        pinion free of that interference); None where no pinion qualifies.
    """
    if z2 >= 0:
        raise ValueError(f"internal_interference_limits: the ring has z2 < 0 (ISO 21771 4.1.5), got {z2}")
    alpha = math.radians(alpha_deg)
    n2 = -z2                                                  # magnitude, the z2 of the SDP-SI formulas
    r_b2 = n2 * math.cos(alpha) / 2.0
    r_a2 = tip_diameter(z2, 1.0, 0.0, x2) / 2.0
    if r_a2 < r_b2:                                           # (5-5): alpha_a2 undefined (x = 0, 20 deg: |z2| <= 34)
        raise ValueError(f"internal_interference_limits: ring tip inside its base circle (Eq. (5-5)), z2={z2}")
    alpha_a2 = math.acos(r_b2 / r_a2)
    out = {"z1": [], "involute_ok": [], "trochoid_ok": [], "trimming_ok": []}
    for z1 in range(1, n2):
        # the pair at module 1, spur: alpha_w (Eq. (55) = SDP-SI (5-1)), a_w (5-4) and the pinion's circles
        g = pair_geometry(z1, z2, 1.0, alpha_deg, 0.0, x1, x2, 1.0)
        alpha_w, a = g.alpha_wt_rad, g.a_w
        r_b1, r_a1 = g.d_b1 / 2.0, g.d_a1 / 2.0
        alpha_a1 = math.acos(r_b1 / r_a1)                                 # (5-8)
        involute = z1 / n2 >= 1.0 - math.tan(alpha_a2) / math.tan(alpha_w)
        c1 = (r_a2 ** 2 - r_a1 ** 2 - a ** 2) / (2.0 * a * r_a1)
        c2 = (a ** 2 + r_a2 ** 2 - r_a1 ** 2) / (2.0 * a * r_a2)
        trochoid = abs(c1) <= 1.0 and abs(c2) <= 1.0 and (
            (math.acos(c1) + inv(alpha_a1) - inv(alpha_w)) * z1 / n2 + inv(alpha_w) - inv(alpha_a2) >= math.acos(c2))
        q1 = (1.0 - (math.cos(alpha_a1) / math.cos(alpha_a2)) ** 2) / (1.0 - (z1 / n2) ** 2)
        q2 = ((math.cos(alpha_a2) / math.cos(alpha_a1)) ** 2 - 1.0) / ((n2 / z1) ** 2 - 1.0)
        trimming = 0.0 <= q1 <= 1.0 and 0.0 <= q2 <= 1.0 and (
            math.asin(math.sqrt(q1)) + inv(alpha_a1) - inv(alpha_w)
            >= n2 / z1 * (math.asin(math.sqrt(q2)) + inv(alpha_a2) - inv(alpha_w)))
        for key, ok in (("z1", z1), ("involute_ok", involute), ("trochoid_ok", trochoid), ("trimming_ok", trimming)):
            out[key].append(ok)
    ok_z = lambda key: [z for z, ok in zip(out["z1"], out[key]) if ok]     # noqa: E731
    out["z1_min_involute"] = min(ok_z("involute_ok"), default=None)
    out["z1_max_trochoid"] = max(ok_z("trochoid_ok"), default=None)
    out["z1_max_trimming"] = max(ok_z("trimming_ok"), default=None)
    return out
