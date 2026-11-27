"""Figures of a bearing load distribution against its judge: element loads around the ring, load-zone sweeps.

Every function takes records (``list[dict]``, units in the keys), draws with the paper style
(``common.style.PAPER``) and writes one PNG to ``results_dir`` named
``<case>_bearing_loads_<function>[_<variant>].png`` (D-0036 amendment item 10); it returns that path.
Semantics of the style sheet: a computed result (AxisForge) is a filled marker, a formula (r03) a line, a
published value an open marker. An optional ``caption`` (inputs, convention tags such as R-003) is written
under the axes. ``load_field`` and ``ring_displacement`` (Harris Fig. 7.3 / 7.1 type drawings, s001) use the
grey style ``common.style.THESIS`` instead.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch

from ...common.figures import MARKERS, figure_path, save
from ...common.style import PAPER, THESIS

__all__ = ["element_loads", "load_zone_sweep", "lamina_map", "load_field", "ring_displacement",
           "sequential_colours", "categorical_colours"]

_COMPUTED = "AxisForge"     # the source drawn as filled markers
_PUBLISHED = "published"    # the source drawn as open markers


def _style(source: str, k: int, refs: int, colour, open_sources=(), filled_sources=(), markersize=4.0) -> dict:
    """Marker / line style of one (series, source): computed (or ``filled_sources``) filled, published (or
    ``open_sources``) open, formulas lines."""
    if source == _COMPUTED or source in filled_sources:
        return dict(linestyle="none", marker=MARKERS[k % len(MARKERS)], markersize=markersize, color=colour)
    if source == _PUBLISHED or source in open_sources:
        return dict(linestyle="none", marker=MARKERS[k % len(MARKERS)], markersize=6, markerfacecolor="none",
                    color=colour)
    return dict(linestyle=("-" if k == 0 else "--") if refs == 0 else ":", linewidth=0.8, color=colour)


def element_loads(records: list[dict], results_dir, case: str, *, polar: bool = False, marks_deg=(),
                  connect: bool | None = None, theta_zero: str = "N", variant: str = "",
                  caption: str = "", name: str = "") -> Path:
    """Rolling-element loads around the bearing: computed elements on the judge's continuous load zone.

    Shows: the normal load ``Q`` [N] of each element against its azimuth ``phi`` [deg]; per ``series`` (a
    bearing, a clearance, a load) one colour. Records whose ``source`` is "AxisForge" are filled markers at the
    elements, "published" open markers, any other source (r03 at the same ring displacement, the zero-clearance
    shape ``Q_max cos^n(phi)``) a line: the first solid (dashed from the second series on), further sources of
    the same series dotted. Cartesian (default): ``phi`` in [-180, 180] deg, ``Q = 0`` drawn thin, so the
    load-zone edge ``psi_l`` shows where the line meets 0. Polar: ``Q`` as the radius at the angle ``phi``
    (0 at the top, counter-clockwise: the frame named in ``caption``); ``marks_deg`` (a load direction) are
    drawn as dash-dotted radial lines. With ``connect`` (default in polar) the markers of each series are joined
    by a thin line of their colour, closed around the ring in polar.

    Parameters
    ----------
    records : list of dict
        Fields: ``series`` (str), ``source`` ("AxisForge", "published" or the judge's name), ``phi_deg``,
        ``Q_N``. The azimuth frame (local, 0 on the load line; or global, D-0010) is the caller's: name it in
        ``caption`` with its convention tag (R-003 for the global frame).
    results_dir : path
        Folder of the figure (the case's git-ignored ``results/``).
    case : str
        Case id, first part of the file name.
    polar : bool, optional
        Polar axes instead of Cartesian.
    marks_deg : sequence of float, optional
        Azimuths [deg] to mark (applied load direction, expected Q_max).
    connect : bool or None, optional
        Join the computed (and published) markers of each series with a thin line of the same colour, closed
        around the ring in polar axes (as the Romax GRC GB3 figures). None: True in polar, False in Cartesian.
    theta_zero : str, optional
        Polar only: where ``phi = 0`` points, a matplotlib compass location ("N" top, default; "S" bottom, the load
        line drawn downwards as in ``load_field``). The angle runs counter-clockwise in both.
    variant, caption : str, optional
        Last part of the file name; caption line under the axes.
    name : str, optional
        A short file name ``<name>.png`` instead of the default (``common.figures.figure_path``).

    Returns
    -------
    Path
        ``<case>_bearing_loads_element_loads[_<variant>].png`` (or ``<name>.png``). Called by v003, s001, s002,
        s102, s003.
    """
    file_name = name                  # the local loops below reuse `name`
    series = list(dict.fromkeys(r["series"] for r in records))
    connect = polar if connect is None else connect
    with plt.style.context(PAPER):
        if polar:
            fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={"projection": "polar"})
            ax.set_theta_zero_location(theta_zero)
            ax.set_theta_direction(1)
        else:
            fig, ax = plt.subplots(figsize=(5.9, 3.2))
        colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for k, s in enumerate(series):
            colour, refs = colours[k % len(colours)], 0
            for source in dict.fromkeys(r["source"] for r in records if r["series"] == s):
                rows = [r for r in records if r["series"] == s and r["source"] == source]
                phi = np.array([r["phi_deg"] for r in rows], dtype=float)
                if not polar:
                    phi = (phi + 180.0) % 360.0 - 180.0            # [-180, 180): the load line in the middle
                order = np.argsort(phi)
                phi, Q = phi[order], np.array([r["Q_N"] for r in rows], dtype=float)[order]
                style = _style(source, k, refs, colour)
                if source not in (_COMPUTED, _PUBLISHED):
                    refs += 1
                elif connect:                                       # thin line through the elements
                    style = dict(style, linestyle="-", linewidth=0.7)
                    if polar and len(phi) > 1:                      # close the ring
                        phi, Q = np.r_[phi, phi[0] + 360.0], np.r_[Q, Q[0]]
                ax.plot(np.radians(phi) if polar else phi, Q, label=f"{s}, {source}", **style)
        for m in marks_deg:
            if polar:
                ax.plot([np.radians(m)] * 2, [0.0, ax.get_ylim()[1]], color="k", linestyle="-.", linewidth=0.7)
            else:
                ax.axvline((m + 180.0) % 360.0 - 180.0, color="k", linestyle="-.", linewidth=0.7)
        if not polar:
            ax.axhline(0.0, color="0.6", linewidth=0.4)
            ax.set_xlim(-180.0, 180.0)
            ax.set_xticks(range(-180, 181, 45))
            ax.set_xlabel(r"azimuth $\varphi$ [deg]")
            ax.set_ylabel(r"element load $Q$ [N]")
        if polar:
            ax.set_rlabel_position(157.5)                           # radial labels in the unloaded half
            ax.text(np.radians(157.5), ax.get_ylim()[1] * 1.12, r"$Q$ [N]", fontsize=7, ha="center", va="center")
            ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=min(3, len(series)),
                      frameon=False)
        else:
            ax.legend(fontsize=6, loc="upper right")
        return save(fig, figure_path(results_dir, case, "bearing_loads", "element_loads", variant, file_name), caption)


def load_zone_sweep(records: list[dict], results_dir, case: str, *, x: str, x_label: str, panels: dict,
                    limits: dict | None = None, log_x: bool = False, x_marks: dict | None = None,
                    x_spans: dict | None = None, open_sources: tuple = (), filled_sources: tuple = (),
                    x_lim: tuple | None = None, y_lim: dict | None = None, log_y: tuple = (),
                    y_spans: dict | None = None, colours: dict | None = None, markersize: float = 4.0,
                    variant: str = "", caption: str = "", name: str = "") -> Path:
    """Load-zone quantities along a sweep: computed points on the judge's curves, with their limit values.

    Shows: one panel per ``quantity`` (e.g. the load distribution factor ``eps`` and Stribeck's
    ``Z Q_max / F_r``), the value ``y`` against the swept ``x``; per ``series`` one colour; "AxisForge" =
    filled markers, "published" = open markers, any other source (r03) = a line. ``limits`` (a quantity's
    known value at a limit of the sweep: ``eps = 0.5`` and 4.37 at zero clearance) are thin dotted
    horizontal lines with their value written at the right edge.

    Parameters
    ----------
    records : list of dict
        Fields: the key named by ``x``, ``quantity`` (str), ``y``, ``series`` (str), ``source`` (str).
    x, x_label : str
        Record key of the swept parameter and its axis label.
    panels : dict
        ``quantity -> y axis label``, in panel order.
    limits : dict, optional
        ``quantity -> limit value``.
    log_x : bool, optional
        Logarithmic x axis.
    x_marks : dict, optional
        ``label -> x``: dash-dotted vertical lines in every panel (a validity limit of the sweep, e.g. the
        ISO/TS 16281 4' tilt), the label at the top of the first panel (staggered in three rows).
    x_spans : dict, optional
        ``label -> (x_start, x_end)``: grey hatched bands in every panel (a part of the sweep outside a validity
        range whose points are kept, e.g. gears a rack cutter does not make, s103), the label inside the band at
        the bottom of the last panel.
    open_sources : tuple of str, optional
        Further sources drawn as open markers, like "published" (a point of another case, e.g. s001 at psi = 0).
    filled_sources : tuple of str, optional
        Further computed sources drawn as filled markers, like "AxisForge" (e.g. "BEM" of a SlipPY solve, s104).
    x_lim : tuple, optional
        ``(x_min, x_max)``: fixed x limits (several figures on the same axes, e.g. s001 F4a / F4b).
    y_lim : dict, optional
        ``quantity -> (y_min, y_max)``: fixed y limits of that panel.
    log_y : tuple of str, optional
        Quantities whose panel has a logarithmic y axis.
    y_spans : dict, optional
        ``quantity -> {label: (y_start, y_end)}``: horizontal grey bands in that panel, darker one after the other
        (bands of a value, e.g. s001 St / 5), the label at the left inside the band.
    colours : dict, optional
        ``series -> colour``: fixed colours (e.g. :func:`sequential_colours` over a parameter, s001 F5); series not
        named keep the style cycle.
    markersize : float, optional
        Size of the filled markers (default 4; smaller for dense scatters).
    results_dir, case, variant, caption, name
        As :func:`element_loads`.

    Returns
    -------
    Path
        ``<case>_bearing_loads_load_zone_sweep[_<variant>].png`` (or ``<name>.png``). Called by v003, s001, s002, v105, s104, s102, s005.
    """
    file_name = name                  # the local loops below reuse `name`
    series = list(dict.fromkeys(r["series"] for r in records))
    limits, colours_fixed = limits or {}, colours
    with plt.style.context(PAPER):
        fig, axes = plt.subplots(len(panels), 1, sharex=True, squeeze=False, figsize=(5.0, 1.0 + 2.0 * len(panels)))
        colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for ax, (quantity, y_label) in zip(axes[:, 0], panels.items()):
            for k, s in enumerate(series):
                colour, refs = (colours_fixed or {}).get(s, colours[k % len(colours)]), 0
                for source in dict.fromkeys(r["source"] for r in records if r["series"] == s):
                    rows = sorted((r for r in records if r["series"] == s and r["source"] == source
                                   and r["quantity"] == quantity), key=lambda r: r[x])
                    if not rows:
                        continue
                    style = _style(source, k, refs, colour, open_sources, filled_sources, markersize)
                    if source not in (_COMPUTED, _PUBLISHED, *open_sources, *filled_sources):
                        refs += 1
                    ax.plot([r[x] for r in rows], [r["y"] for r in rows], label=f"{s}, {source}", **style)
            for i, (name, xm) in enumerate((x_marks or {}).items()):
                ax.axvline(xm, color="k", linestyle="-.", linewidth=0.6)
                if ax is axes[0, 0]:
                    ax.annotate(name, (xm, 1.0 + 0.07 * (i % 3)), xycoords=("data", "axes fraction"), fontsize=6,
                                ha="center", va="bottom")
            for name, (x0, x1) in (x_spans or {}).items():
                ax.axvspan(x0, x1, facecolor="0.85", edgecolor="0.6", hatch="//", linewidth=0.0, zorder=0)
                if ax is axes[-1, 0]:
                    ax.annotate(name, (0.5 * (x0 + x1), 0.02), xycoords=("data", "axes fraction"), fontsize=5,
                                ha="center", va="bottom", rotation=90)
            for i, (name, (y0, y1)) in enumerate((y_spans or {}).get(quantity, {}).items()):
                ax.axhspan(y0, y1, facecolor=str(0.93 - 0.06 * i), edgecolor="none", zorder=0)
                ax.annotate(name, (0.01, 0.5 * (y0 + y1)), xycoords=("axes fraction", "data"), fontsize=5,
                            ha="left", va="center", color="0.3")
            if quantity in limits:
                ax.axhline(limits[quantity], color="k", linestyle=":", linewidth=0.6)
                ax.annotate(f"{limits[quantity]:g}", (1.0, limits[quantity]), xycoords=("axes fraction", "data"),
                            fontsize=6, ha="left", va="center")
            ax.set_ylabel(y_label)
            if log_x:
                ax.set_xscale("log")
            if quantity in log_y:
                ax.set_yscale("log")
            if quantity in (y_lim or {}):
                ax.set_ylim(*y_lim[quantity])
        if x_lim:
            axes[-1, 0].set_xlim(*x_lim)
        axes[-1, 0].set_xlabel(x_label)
        axes[0, 0].legend(fontsize=6, ncol=2, loc="best")
        return save(fig, figure_path(results_dir, case, "bearing_loads", "load_zone_sweep", variant, file_name), caption)


def lamina_map(records: list[dict], results_dir, case: str, *, panel: str, panel_label: str = "",
               variant: str = "", caption: str = "") -> Path:
    """Lamina loads of a roller bearing as a colour map: rolling elements around the ring by lamina along the roller.

    Shows: one panel per value of ``panel`` (e.g. the tilt psi), the lamina load ``q`` [N] in colour (one scale
    for all panels, white = 0) against the element azimuth ``phi`` [deg] (x, wrapped to [-180, 180)) and the
    lamina centre ``x_k`` [mm] along the roller (y). An untilted roller shows a band symmetric about
    ``x_k = 0`` (the profile relieves the ends); a tilt moves the load to one end on one side of the ring and to
    the other end on the other side. The sign of ``x_k`` is that of ISO/TS 16281 Fig. 3 / Eq. (41) as given by
    AxisForge ``lamina_records`` (it ties the map to the sign of psi). Lamina loads are independent nonlinear
    springs (Eq. (36), Winkler-type, no shear coupling), not edge pressures.

    Parameters
    ----------
    records : list of dict
        Fields: the key named by ``panel``, ``phi_deg`` (the roller's azimuth; local or global, name it in
        ``caption`` with its convention tag), ``x_mm`` (lamina centre), ``q_N``.
    panel : str
        Record key whose values make the panels, in order of appearance.
    panel_label : str, optional
        Text before the panel value in each panel title.
    results_dir, case, variant, caption
        As :func:`element_loads`.

    Returns
    -------
    Path
        ``<case>_bearing_loads_lamina_map[_<variant>].png``. Called by s002.
    """
    values = list(dict.fromkeys(r[panel] for r in records))
    q_max = max(r["q_N"] for r in records) or 1.0
    with plt.style.context(PAPER):
        fig, axes = plt.subplots(1, len(values), sharey=True, squeeze=False, figsize=(1.0 + 1.6 * len(values), 3.0))
        for ax, v in zip(axes[0], values):
            rows = [r for r in records if r[panel] == v]
            phi = np.array([(r["phi_deg"] + 180.0) % 360.0 - 180.0 for r in rows])
            ph, xs = np.unique(phi), np.unique([r["x_mm"] for r in rows])
            Q = np.zeros((len(xs), len(ph)))
            for f, r in zip(phi, rows):
                Q[np.searchsorted(xs, r["x_mm"]), np.searchsorted(ph, f)] = r["q_N"]
            mesh = ax.pcolormesh(ph, xs, np.ma.masked_equal(Q, 0.0), shading="nearest", cmap="viridis", vmin=0.0,
                                 vmax=q_max)
            ax.set_title(f"{panel_label}{v:g}", fontsize=7)
            ax.set_xlim(-180.0, 180.0)
            ax.set_xticks((-180, -90, 0, 90, 180))
            ax.set_xlabel(r"$\varphi$ [deg]")
        axes[0, 0].set_ylabel(r"lamina $x_k$ [mm]")
        fig.colorbar(mesh, ax=axes[0].tolist(), label=r"$q_{jk}$ [N]")
        return save(fig, figure_path(results_dir, case, "bearing_loads", "lamina_map", variant), caption)

def _pt(r, psi):
    """Point at radius ``r`` and azimuth ``psi`` [rad] from the load line (pointing down), counter-clockwise."""
    return np.array([r * math.sin(psi), -r * math.cos(psi)])


def _arrow(ax, a, b, lw, color="k", ms=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0))


def load_field(records: list[dict], results_dir, case: str, *, variant: str = "", caption: str = "",
               name: str = "") -> Path:
    """Load field on the inner ring, one panel per ``panel`` (Harris Fig. 7.3 type).

    Shows: the inner ring, the radial load ``F_r`` on the load line, and the ball loads as arrows pointing at
    the ring, length proportional to ``Q`` (one force scale for all panels): records with ``source``
    "AxisForge" (or any computed source) are thick arrows at the balls; a source starting with "r03" is the
    continuous field (thin arrows and the envelope line); a ``source`` "meta" record per panel carries
    ``epsilon``, ``psi_l_deg``, ``Q_max_N``, ``s_um`` for the angle mark and the panel note.

    Record fields: ``panel``, ``source``, ``phi_deg`` (local, 0 on the load line), ``Q_N``; meta: see above.
    """
    with plt.style.context(THESIS):
        return _load_field(records, results_dir, case, variant=variant, caption=caption, name=name)


def _load_field(records, results_dir, case, *, variant, caption, name=""):
    file_name = name                  # the local loops below reuse `name`
    panels = list(dict.fromkeys(r["panel"] for r in records))
    qmax = max(r["Q_N"] for r in records if r["source"] != "meta")
    R, L = 1.0, 0.95 / qmax
    fig, axs = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 4.4), squeeze=False)
    for k, (ax, name) in enumerate(zip(axs[0], panels)):
        rec = [r for r in records if r["panel"] == name]
        meta = next((r for r in rec if r["source"] == "meta"), {})
        ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Circle((0, 0), R, fc="0.93", ec="k", lw=1.0))
        ax.plot([-1.25, 1.25], [0, 0], "k-.", lw=0.5); ax.plot([0, 0], [-0.2, 1.2], "k-.", lw=0.5)
        field = sorted((r for r in rec if str(r["source"]).startswith("r03")), key=lambda r: r["phi_deg"])
        if field:
            env = np.array([_pt(R + L * r["Q_N"], math.radians(r["phi_deg"])) for r in field])
            ax.plot(env[:, 0], env[:, 1], "k-", lw=0.8)
            for r in field[::4]:
                if r["Q_N"] > 0.02 * qmax:
                    p = math.radians(r["phi_deg"]); _arrow(ax, _pt(R + L * r["Q_N"], p), _pt(R, p), 0.5, "0.45", 6)
        for r in rec:
            if r["source"] in ("meta",) or str(r["source"]).startswith("r03"):
                continue
            p = math.radians(r["phi_deg"])
            if r["Q_N"] > 0:
                _arrow(ax, _pt(R + L * r["Q_N"], p), _pt(R, p), 1.6, "k", 10)
            ax.plot(*_pt(R, p), "o", ms=3, color="k")
        _arrow(ax, (0, 0.55), (0, -0.35), 1.6); ax.text(-0.28, 0.25, "$F_r$", fontsize=11)
        if meta and meta.get("psi_l_deg", 180) < 180:
            pl = math.radians(meta["psi_l_deg"])
            ax.plot(*np.array([[0, 0], _pt(R, pl)]).T, "k-", lw=0.6)
            ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=-90, theta2=-90 + meta["psi_l_deg"], lw=0.7))
            m = _pt(0.58, pl / 2); ax.text(m[0], m[1], r"$\psi_l$", fontsize=10, ha="center", va="center")
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.35, 1.35)
        ax.set_title(f"({chr(97 + k)}) {name}", fontsize=10, loc="left")
        if meta:
            ax.text(0, -2.3, rf"$\varepsilon$ = {meta['epsilon']:.3f},  $\psi_l$ = {meta['psi_l_deg']:.0f}°,  "
                    rf"$Q_{{max}}$ = {meta['Q_max_N']:.0f} N", ha="center", fontsize=8.5)
    fig.tight_layout()
    return save(fig, figure_path(results_dir, case, "bearing_loads", "load_field", variant, file_name), caption)


def ring_displacement(record: dict, results_dir, case: str, *, variant: str = "", caption: str = "",
                      name: str = "") -> Path:
    """Inner ring before and after the radial displacement (Harris Fig. 7.1 type), deflections exaggerated.

    Shows: (a) the fixed outer raceway and the circle "inner raceway + ball diameter" at ``P_d / 2``;
    (b) the same after ``delta_r``: the overlap (grey) is the ball compression
    ``delta_psi = delta_r cos(psi) - P_d / 2`` (Harris Eq. 7.10), ``delta_max`` and ``delta_psi`` marked, the
    ends of the loaded zone ticked (``cos psi_l = P_d / (2 delta_r)``, Eq. 7.13). The drawing keeps the true
    ratio ``delta_r / (P_d / 2)``; absolute sizes are exaggerated.

    Record fields: ``s_um`` (> 0), ``delta_r_um``, ``psi_l_deg``.
    """
    with plt.style.context(THESIS):
        return _ring_displacement(record, results_dir, case, variant=variant, caption=caption, name=name)


def _ring_displacement(record, results_dir, case, *, variant, caption, name=""):
    file_name = name                  # the local loops below reuse `name`
    Ro, g = 1.0, 0.10
    dr = g * record["delta_r_um"] / (record["s_um"] / 2.0)
    rd = Ro - g
    psi_l = math.acos(g / dr)

    def rad_dashed(p):
        return dr * math.cos(p) + math.sqrt(rd ** 2 - (dr * math.sin(p)) ** 2)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5.6))
    for k, ax in enumerate(axs):
        ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.45, 1.75); ax.set_ylim(-1.75, 1.25)
        ax.add_patch(Circle((0, 0), Ro, fc="none", ec="k", lw=1.2))
        cy = 0 if k == 0 else -dr
        ax.add_patch(Circle((0, cy), rd, fc="none", ec="0.35", lw=1.0, ls="--"))
        ax.plot([-0.1, 0.1], [0, 0], "k-", lw=0.6); ax.plot([0, 0], [-0.1, 0.1], "k-", lw=0.6)
        if k == 0:
            ax.set_title("(a) before displacement", fontsize=10, loc="left")
            ax.plot([0, 1.25], [-Ro, -Ro], "k-", lw=0.4); ax.plot([0, 1.25], [-rd, -rd], "k-", lw=0.4)
            ax.annotate("", (1.2, -Ro), (1.2, -Ro - 0.18), arrowprops=dict(arrowstyle="->", lw=0.8))
            ax.annotate("", (1.2, -rd), (1.2, -rd + 0.18), arrowprops=dict(arrowstyle="->", lw=0.8))
            ax.text(1.28, -(Ro + rd) / 2, r"$\frac{1}{2}P_d$", fontsize=11, va="center")
            ax.text(-1.4, -1.45, "solid: outer raceway (fixed)\ndashed: inner raceway + ball diameter",
                    fontsize=8.5, va="top")
            continue
        ax.set_title(r"(b) after radial displacement $\delta_r$", fontsize=10, loc="left")
        ax.plot([-0.1, 0.1], [cy, cy], "k-", lw=0.6); ax.plot([0, 0], [cy - 0.1, cy + 0.1], "k-", lw=0.6)
        ax.annotate("", (-0.25, cy), (-0.25, 0), arrowprops=dict(arrowstyle="->", lw=0.9))
        ax.plot([-0.32, -0.05], [0, 0], "k-", lw=0.4); ax.plot([-0.32, -0.05], [cy, cy], "k-", lw=0.4)
        ax.text(-0.36, cy / 2, r"$\delta_r$", fontsize=11, ha="right", va="center")
        ps = np.linspace(-psi_l, psi_l, 200)
        outer = np.array([_pt(Ro, p) for p in ps]); inner = np.array([_pt(rad_dashed(p), p) for p in ps[::-1]])
        ax.fill(np.r_[outer[:, 0], inner[:, 0]], np.r_[outer[:, 1], inner[:, 1]], color="0.7", lw=0)
        for p, lab, dx in [(0.0, r"$\delta_{max}$", 0.0), (math.radians(40), r"$\delta_\psi$", 0.05)]:
            ax.plot(*np.array([[0, 0], _pt(Ro, p)]).T, "k-", lw=0.4)
            ax.plot(*np.array([_pt(Ro, p), _pt(rad_dashed(p), p)]).T, "k-", lw=2.4)
            q = _pt(rad_dashed(p) + 0.12, p); ax.text(q[0] + dx, q[1], lab, fontsize=11, ha="center", va="center")
        ax.add_patch(Arc((0, 0), 0.7, 0.7, theta1=-90, theta2=-50, lw=0.7))
        m = _pt(0.48, math.radians(20)); ax.text(*m, r"$\psi$", fontsize=10, ha="center", va="center")
        for sgn in (1, -1):
            ax.plot(*np.array([_pt(Ro - 0.06, sgn * psi_l), _pt(Ro + 0.08, sgn * psi_l)]).T, "k-", lw=1)
        e = _pt(Ro + 0.2, psi_l); ax.text(*e, r"$\psi_l$", fontsize=10, ha="center", va="center")
        ax.text(-1.4, -1.45, r"grey: overlap = ball compression, $\delta_\psi = \delta_r\cos\psi - \frac{1}{2}P_d$"
                "\n" r"ticks: ends of the loaded zone, $\cos\psi_l = P_d/(2\delta_r)$", fontsize=8.5, va="top")
    note = (f"deflections exaggerated, true ratios: s = {record['s_um']:.0f} um, delta_r = {record['delta_r_um']:.1f} um, "
            f"psi_l = {record['psi_l_deg']:.0f} deg")
    fig.tight_layout()
    return save(fig, figure_path(results_dir, case, "bearing_loads", "ring_displacement", variant, file_name),
                caption + ("; " if caption else "") + note)


def sequential_colours(values, cmap: str = "viridis", fmt=str) -> dict:
    """``fmt(value) -> colour``: a sequential colour map over the sorted distinct ``values`` (e.g. series by
    ``Z`` or by load class ``k``), from the start to 0.9 of ``cmap``; for the ``colours`` argument. Called by s001."""
    vals = sorted(set(values))
    cm = matplotlib.colormaps[cmap]
    return {fmt(v): cm(0.9 * i / max(len(vals) - 1, 1)) for i, v in enumerate(vals)}


def categorical_colours(names, cmap: str = "tab10") -> dict:
    """``name -> colour``: the distinct ``names`` in their order on a categorical map (cycled after its 10
    colours), e.g. the combinations of fired rules; for the ``colours`` argument. Called by s001."""
    cm = matplotlib.colormaps[cmap]
    return {n: cm(i % 10) for i, n in enumerate(dict.fromkeys(names))}
