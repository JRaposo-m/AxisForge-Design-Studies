"""The levels of s001, written once for every family: N0 one bearing, N1 the family, N2 the limits (README section 1).

A level builds its cases from the family's hooks and inputs and never tests the family; ``Level.run``
(``_base``) solves, judges and checks them. N2 adds the r03 analyses (N2a phase of the element set, N2b band of
the continuous integral, B1, the St / 5 table of N2c) through the family's N2 hooks and the shared steps below
(dimensionless rings: r03 with ``K_n = 1``). A level only one family has is a class of that family
(``deep_groove.study.ConformityN3``).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, root

from studies.references.r_analytical.r000_axisforge.r002_load_zone import ring_load_distribution, solve_ring_displacement

from ._base import Level
from .evaluation import TOL_B1, criterion


class N0(Level):
    """N0: one bearing (``study.n0_geometry()``) over the clearance grid ``inputs.s_um`` and the loads
    ``inputs.n0_Fr_N``."""
    name = "N0"

    def cases(self, study) -> list[dict]:
        g = study.n0_geometry()
        return [{"bearing": study.bearing(g, 1e-3 * s), "Fr_N": Fr, "tags": study.case_tags(self.name, g, float(s), Fr)}
                for Fr in study.inputs.n0_Fr_N for s in study.inputs.s_um]


class N1(Level):
    """N1: the geometries of the family (``study.geometries()``) x their clearances (``study.clearances``) x the
    load classes ``inputs.k_classes``, ``F_r = k C0`` with C0 of the declared source (once per geometry, passed in
    the case as ``C0_declared_N`` so the load and the record read one value).

    DISTINCT cases: the physical key ``(envelope, D_w, Z, s, k)`` is kept once (clearance limits repeat between
    groups, review F4.1) and its origins are joined in the tag ``clearance`` (``"CN max;C3 min"``); the case order
    is the order of first occurrence (case ids ``<family>/N1/0000``...). Validated by N0 (the same solver on
    one bearing, judged element by element)."""
    name = "N1"
    validated_by = ("N0",)

    def cases(self, study) -> list[dict]:
        keys: dict[tuple, dict] = {}
        for g in study.geometries():
            C0 = study.ratings.declared("C0", study.bearing(g, 0.0), g["label"])
            for clearance, s in study.clearances(g):
                for k in study.inputs.k_classes:
                    key = (g["envelope"], g["Dw"], g["Z"], float(s), k)
                    if key in keys:
                        tags = keys[key]["tags"]
                        if clearance not in tags["clearance"].split(";"):
                            tags["clearance"] += f";{clearance}"
                        continue
                    Fr = k * C0
                    keys[key] = {"bearing": study.bearing(g, 1e-3 * s), "Fr_N": Fr, "C0_declared_N": C0,
                                 "tags": study.case_tags(self.name, g, float(s), Fr, clearance=clearance, k=k)}
        return list(keys.values())


class N2(Level):
    """N2: where the continuous integral (phase of the element set, ``N_zone``) and the rating approximation
    Eq. 7.24 stop holding.

    N2c cases: one ASSUMED geometry per envelope (``study.n2_geometries()``), every clearance group at both limits,
    ``F_r = (P/C) C`` with C of the declared source (once per geometry, ``C_declared_N``). Analyses: the family's
    N2a sweep, N2b band and limits (hooks), criterion B1 on the N1 points (``needs = ("N1",)``), the family rows,
    and R6 on the St / 5 table of N2c.
    """
    name = "N2"
    needs = ("N1",)
    validated_by = ("N0",)

    def cases(self, study) -> list[dict]:
        out = []
        for g in study.n2_geometries():
            C = study.ratings.declared("C", study.bearing(g, 0.0), g["label"])
            cat_c, cat_c0 = study.catalogue[g["envelope"]]
            for group, lim in study.clearance_groups(g["d"]).items():
                for bound, s in zip(("min", "max"), lim):
                    for p in study.inputs.n2_P_over_C:
                        out.append({"bearing": study.bearing(g, 1e-3 * s), "Fr_N": p * C, "C_declared_N": C,
                                    "tags": study.case_tags(self.name, g, float(s), p * C, clearance_group=group,
                                                            clearance_bound=bound, P_over_C=p, C_catalogue_kN=cat_c,
                                                            C0_catalogue_kN=cat_c0)})
        return out

    def analyses(self, study, run, data) -> tuple[dict, list]:
        """B1 every AxisForge N1 point inside its r03 band (``TOL_B1``) and equal to its phase-0 member; the
        family's tables and rows (R3, R4, R5, ...); R6 where ``St <= 5`` holds (N2c)."""
        sweep = study.n2_phase_sweep()
        band = study.n2_band(sweep)
        limits = study.n2_limits(band, sweep)
        af = study.n2_axisforge_band(data["N1"])
        table = self.st5_table(run.cases)
        outside, p0 = max(a["outside"] for a in af), max(a["phase0_err"] for a in af)
        rows = [criterion(study, self.name, "B1", study.B1_WHAT, outside <= TOL_B1 and p0 <= TOL_B1,
                          study.B1_DETAIL.format(n=len(af), outside=outside, p0=p0)),
                self.coverage(study, data["N1"])]
        tables, more = study.n2_records(sweep, band, limits, af)
        inside = [t for t in table if t["St5_max"] <= 1.0]
        rows += more + [criterion(study, self.name, "R6", "N2c: St <= 5 (St/5 <= 1 at both group limits)", None,
                                  f"{len(inside)}/{len(table)} cells (envelope x group x P/C)")]
        return {**tables, "s001_N2c_St5_table": table}, rows

    def coverage(self, study, n1) -> dict:
        """R14 (RECORD): the range of the N1 points of B1 (judged, ``s > 0``) against the N2 grids
        (``study.N2_COVERAGE``: record key, inputs field), so that the N2 limits are read inside their grid. The
        grids are inputs chosen to cover N1, not derived from it (dependencies.md 1)."""
        pts = [k for k in n1.judge if k["judged"] and k["s_um"] > 0.0]
        parts = []
        for key, grid in study.N2_COVERAGE:
            lo, hi = min(k[key] for k in pts), max(k[key] for k in pts)
            g = getattr(study.inputs, grid)
            parts.append(f"{key} {lo:.3g}-{hi:.3g} in {grid} {min(g):.3g}-{max(g):.3g}: "
                         + ("inside" if min(g) <= lo and hi <= max(g) else "NOT inside"))
        return criterion(study, self.name, "R14", "coverage: the N1 points of B1 against the N2 grids", None,
                         f"{len(pts)} points; " + "; ".join(parts))

    # ------------------------------------------------------------------- shared steps (r03, dimensionless)
    @staticmethod
    def azimuths(Z: int, frac: float) -> np.ndarray:
        """Element azimuths from the load line, the set rotated by ``psi_0 = frac pi / Z``."""
        return frac * math.pi / Z + 2.0 * math.pi * np.arange(Z) / Z

    @staticmethod
    def forces(Q, psi) -> tuple[float, float]:
        """Force of the elements on the ring along the load line and across it (Harris Eq. 7.16 and its
        transverse part)."""
        return float(np.sum(Q * np.cos(psi))), float(np.sum(Q * np.sin(psi)))

    @staticmethod
    def solve_2dof(Fr: float, psi, *, n: float, clearance: float, guess: float, law=None, energy=None) -> dict:
        """Two-degree-of-freedom ring: the displacement ``(d_x, d_y)`` whose element loads give ``(F_r, 0)``.

        Element compression ``delta_j = d_x cos psi_j + d_y sin psi_j - s/2`` (D1 Eq. 7.10 with the displacement
        turned by ``theta``): r03 ``ring_load_distribution`` at ``delta_r = |d|`` and azimuths ``psi_j - theta``. The
        balance is the stationary point of the potential ``Pi = sum K_n/(n+1) max(delta_j, 0)^(n+1) - F_r d_x``
        (gradient: the element forces minus the load), convex in ``(d_x, d_y)``: minimised with BFGS from the
        1-DOF solution ``(guess, 0)``, then polished with ``scipy.optimize.root`` (hybr) on the force balance.

        ``law``, ``energy``: an element law that is not a power (r03 ``law=``, e.g. the profiled roller of D5) and
        its elastic energy ``energy(delta) = int_0^delta law`` (array in, array out), which replaces
        ``K_n delta^(n+1)/(n+1)`` in the potential (still convex: the law is increasing). Without ``energy`` the
        force balance is solved with ``root`` from the 1-DOF solution directly (``converged`` reports it).
        """
        psi = np.asarray(psi)

        def state(x):
            d, th = math.hypot(*x), math.atan2(x[1], x[0])
            return ring_load_distribution(d, psi_rad=psi - th, K_n=1.0, n=n, clearance_m=clearance, law=law), d

        def grad(x):                                    # x in units of guess; gradient of Pi / (F_r guess)
            fx, fy = N2.forces(state(guess * np.asarray(x))[0]["Q_N"], psi)
            return np.array([fx / Fr - 1.0, fy / Fr])

        def pot(x):
            ring = state(guess * np.asarray(x))[0]
            d = np.clip(ring["delta_psi_m"], 0.0, None)
            e = float(np.sum(energy(d))) if law is not None else float(np.sum(d ** (n + 1.0))) / (n + 1.0)
            return e / (Fr * guess) - x[0], grad(x)
        x = np.array([1.0, 0.0])
        if law is None or energy is not None:
            x = minimize(pot, x, jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 500}).x
        sol = root(grad, x, method="hybr", tol=1e-15)
        x = sol.x if np.max(np.abs(grad(sol.x))) <= np.max(np.abs(grad(x))) else x
        ring, d = state(guess * x)
        res = float(np.max(np.abs(grad(x))))
        return {"Q_N": ring["Q_N"], "d": d, "theta_deg": math.degrees(math.atan2(x[1], x[0])),
                "eps": 0.5 * (1.0 - clearance / (2.0 * d)), "residual": res, "converged": res <= 1e-9}

    @staticmethod
    def ring_1dof(Z: int, frac: float, s_hat: float, F_hat: float, law, n: float = 10.0 / 9.0) -> dict:
        """1-DOF ring (r03 ``solve_ring_displacement``) at one phase in the units of D5 (``F_r = Z F_hat``,
        ``s = 2 s_hat``; ``n`` only brackets the first guess when ``law`` is given): ``St`` (actual ``Q_max``),
        ``eps``, transverse force, displacement ``u_r`` and the azimuths ``psi``."""
        psi = N2.azimuths(Z, frac)
        r = solve_ring_displacement(Z * F_hat, psi_rad=psi, K_n=1.0, n=n, clearance_m=2.0 * s_hat, law=law)
        return {"St": float(np.max(r["Q_N"])) / F_hat, "eps": r["epsilon"], "u_r": r["delta_r_m"],
                "transverse_over_Fr": N2.forces(r["Q_N"], psi)[1] / (Z * F_hat), "psi": psi}

    @staticmethod
    def n_zone_limits(records: list[dict], n_key: str, dev_key: str, tolerances) -> dict:
        """``{tol: N}``: the smallest ``N_zone`` such that every record with ``N_zone >= N`` has ``|dev| <= tol``;
        ``inf`` if none. ``dev_key`` holds ``|dev|`` or a signed deviation. Records with equal ``N_zone`` keep their
        order (issue SRP-07)."""
        recs = sorted(records, key=lambda r: r[n_key])
        out = {}
        for tol in tolerances:
            limit = math.inf
            for r in reversed(recs):                   # walk down from the largest N_zone while the tail stays inside
                if not abs(r[dev_key]) <= tol:
                    break
                limit = r[n_key]
            out[tol] = limit
        return out

    @staticmethod
    def band_table(records: list[dict], edges=tuple(range(0, 17))) -> list[dict]:
        """Band half-width and largest ``|dev|`` against ``N_zone`` (bins ``[e_k, e_k+1)``), over all ``Z`` and
        phases."""
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            rows = [r for r in records if lo <= r["N_zone"] < hi]
            if rows:
                out.append({"N_zone_from": lo, "N_zone_to": hi, "n": len(rows),
                            "half_width_max": max(r["half_width"] for r in rows),
                            "dev_abs_max": max(r["dev_abs_max"] for r in rows)})
        return out

    @staticmethod
    def st5_table(cases: list[dict]) -> list[dict]:
        """N2c: ``St / 5`` per envelope, clearance group and ``P / C`` (min..max over the group limits), from the
        solved AxisForge cases of the level (phase 0)."""
        out = {}
        for c in cases:
            if "St_over_5" not in c:
                continue
            key = (c["envelope"], c["clearance_group"], c["P_over_C"])
            r = out.setdefault(key, {"envelope": c["envelope"], "Z": c["Z"], "Dw_mm": c["Dw_mm"],
                                     "clearance_group": c["clearance_group"], "P_over_C": c["P_over_C"],
                                     "s_um_min": c["s_um"], "s_um_max": c["s_um"], "St5_min": c["St_over_5"],
                                     "St5_max": c["St_over_5"], "C_kN": c["C_N"] / 1e3, "C0_kN": c["C0_N"] / 1e3,
                                     "C_catalogue_kN": c["C_catalogue_kN"], "C0_catalogue_kN": c["C0_catalogue_kN"]})
            r.update(s_um_min=min(r["s_um_min"], c["s_um"]), s_um_max=max(r["s_um_max"], c["s_um"]),
                     St5_min=min(r["St5_min"], c["St_over_5"]), St5_max=max(r["St5_max"], c["St_over_5"]))
        return list(out.values())
