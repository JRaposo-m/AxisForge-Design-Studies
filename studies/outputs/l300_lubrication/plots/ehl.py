"""Figures of the smooth EHL cases (v301-v304), in the formal style of the sources (Venner and Lubrecht 2000 ch. 6, Venner and Bos
1994, Nijenbanning 1994): monochrome, variables of the source, closed box, two y axes when P and H share X.

Every function draws from stored results, never from the solver: a field is the dict ``studies.methods.l300_lubrication.read_field``
returns (``X = x / a``, ``Y = y / a``, ``P = p / p_h``, ``H = h R_x / a^2``, shaped as the grid, rolling along axis 0), a record is a
row of the case CSVs. Each function writes ``<case>_ehl_<function>[_<variant>].png`` (300 dpi) and a ``.pdf`` beside it into
``results_dir`` (``common.figures``) and returns the PNG path. The figure carries no title: the caption is the notebook text and the
line of README section 9 (``study.figures`` writes it into ``figures.csv``).

Variants of one figure are told apart by line style (solid, dashed, dotted), never by colour; grey only shades tolerance bands and
the pseudo-interferometry.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from scipy.ndimage import zoom

from ...common.figures import figure_path, save
from ...common.style import PAPER

__all__ = ["profiles", "line_profile", "film_map", "surfaces", "against_reference", "grid_convergence", "settings"]

# the paper style with its colour cycle replaced by black: line style carries identity (E-style rule 1)
_MONO = {"axes.prop_cycle": cycler(color=["black"] * 4) + cycler(linestyle=["-", "--", ":", "-."]), "image.cmap": "Greys"}
ONE, TWO = 3.35, 6.7        # [in] one column (8.5 cm) and two columns (17 cm)
_STYLES = ("-", "--", ":", "-.")


def _style():
    return plt.style.context([PAPER, _MONO])


def _write(fig, results_dir, case: str, function: str, variant: str) -> Path:
    """PNG (via ``common.figures.save``) and PDF of ``fig``; the PNG path."""
    path = figure_path(results_dir, case, "ehl", function, variant)
    fig.savefig(path.with_suffix(".pdf"), format="pdf")
    return save(fig, path)


def _centre(f: dict) -> tuple[int, int]:
    """Indices of the node ``X = Y = 0`` of a stored field."""
    return int(np.argmin(np.abs(f["X"][:, 0]))), int(np.argmin(np.abs(f["Y"][0, :])))


def _hertz_p(s: np.ndarray) -> np.ndarray:
    """Hertz pressure ``sqrt(1 - s^2)`` over a coordinate in contact half-widths (0 outside)."""
    return np.sqrt(np.clip(1.0 - s**2, 0.0, None))


def _pair(ax, s, P, H, style, hertz=None, label=None):
    """P (left axis, ``ax``) and H (right axis, returned) of one variant along ``s``."""
    ax2 = ax.get_shared_x_axes().get_siblings(ax)
    twin = next((a for a in ax2 if a is not ax), None) or ax.twinx()
    (hp,) = ax.plot(s, P, style, label=label)
    twin.plot(s, H, style)
    if hertz is not None:
        ax.plot(s, hertz, ":", linewidth=0.6, color="black")
    return twin, hp


def _h_top(s: np.ndarray, H: np.ndarray, lo: float, hi: float, half: float) -> float:
    """Upper H limit of a panel: the largest film on the plotted range ``lo..hi``, capped at 2.5 times the largest film inside the
    Hertz contact ``|s| <= half`` (the film grows fast outside the contact and would flatten the curve)."""
    return float(min(H[(s >= lo) & (s <= hi)].max(), 2.5 * H[np.abs(s) <= half].max()))


def profiles(fields: dict[str, dict], results_dir, case: str, *, variant: str = "", x_range=(-2.5, 1.5), y_range=1.5) -> Path:
    """E1: P and H along X at ``Y = 0`` (left panel) and along Y at ``X = 0`` (right panel), P on the left axis, H on the right.

    After Venner and Lubrecht 2000 Fig. 6.17. One curve pair per entry of ``fields`` (label -> field), told apart by line style;
    the Hertz pressure is the thin black dotted line. The H axis spans the film on the plotted range, capped at 2.5 times the
    largest film inside the Hertz contact. ``y_range`` is in half-widths along grid x and is widened to the Hertz
    half-width across for an ellipse. The pressure scale is P = p / p_h, the film H = h R_x / a^2.

    Parameters
    ----------
    fields : dict
        ``{label: field}`` from ``read_field`` (point or elliptical contacts).
    results_dir, case, variant
        Where and under which name the figure is written.
    x_range : (float, float)
        Plotted X range [half-widths].
    y_range : float
        Plotted half-range of Y [half-widths of grid x].

    Returns
    -------
    Path
        ``<case>_ehl_profiles[_<variant>].png``. Called by v301, v302.
    """
    with _style():
        fig, (ax_x, ax_y) = plt.subplots(1, 2, figsize=(TWO, 2.5))
        handles, top_x, top_y = [], [], []
        ayr = max(f["a_y_over_a_x"] for f in fields.values())
        yr = y_range * max(1.0, ayr)
        for k, (label, f) in enumerate(fields.items()):
            i0, j0 = _centre(f)
            ayr = f["a_y_over_a_x"]
            style = _STYLES[k % len(_STYLES)]
            X, Y = f["X"][:, 0], f["Y"][0, :]
            tw_x, hp = _pair(ax_x, X, f["P"][:, j0], f["H"][:, j0], style, _hertz_p(X) if k == 0 else None, label)
            tw_y, _ = _pair(ax_y, Y, f["P"][i0, :], f["H"][i0, :], style, _hertz_p(Y / ayr) if k == 0 else None)
            handles.append(hp)
            top_x.append(_h_top(X, f["H"][:, j0], *x_range, 1.0))
            top_y.append(_h_top(Y, f["H"][i0, :], -yr, yr, f["a_y_over_a_x"]))
            if k == 0:                                  # P and H share the black line: name each curve
                for ax, tw, s_, f_P, f_H in ((ax_x, tw_x, X, f["P"][:, j0], f["H"][:, j0]), (ax_y, tw_y, Y, f["P"][i0, :], f["H"][i0, :])):
                    m = int(np.argmax(f_P))
                    ax.annotate("$P$", (s_[m], f_P[m]), xytext=(-9, 3), textcoords="offset points", fontsize=8)
                    edge = int(np.argmin(np.abs(np.abs(s_) - 1.4)))
                    tw.annotate("$H$", (s_[edge], f_H[edge]), xytext=(-3, 6), textcoords="offset points", fontsize=8)
        ax_x.set_xlim(*x_range)
        ax_y.set_xlim(-yr, yr)
        ax_x.set_xlabel("$X$"), ax_y.set_xlabel("$Y$")
        for ax, tw in ((ax_x, tw_x), (ax_y, tw_y)):
            ax.set_ylabel("$P$"), tw.set_ylabel("$H$")
            ax.set_ylim(0, None)
        tw_x.set_ylim(0, 1.05 * max(top_x)), tw_y.set_ylim(0, 1.05 * max(top_y))
        ax_x.text(0.98, 0.92, "(a)  $Y = 0$", transform=ax_x.transAxes, fontsize=8, ha="right")
        ax_y.text(0.98, 0.92, "(b)  $X = 0$", transform=ax_y.transAxes, fontsize=8, ha="right")
        if len(handles) > 1:
            ax_x.legend(handles, list(fields), loc="upper left", fontsize=7)
        return _write(fig, results_dir, case, "profiles", variant)


def line_profile(field: dict, results_dir, case: str, *, variant: str = "", x_range=(-2.5, 1.5), zoom_range=(-1.0, 1.4)) -> Path:
    """E1L: a line contact, (a) P (left axis) and H (right axis) against X and (b) H zoomed on the central region and the exit constriction.

    After Venner and Bos 1994 Figs 3-4. A line has no variation along its axis: the profile is read at ``Y = 0``. The H axis of (a)
    spans the film on the plotted range, capped at 2.5 times the largest film inside the Hertz contact.

    Parameters
    ----------
    field : dict
        From ``read_field`` (a line contact).
    results_dir, case, variant
        Where and under which name the figure is written.
    x_range, zoom_range : (float, float)
        Plotted X range of panel (a) and of the zoom (b) [half-widths].

    Returns
    -------
    Path
        ``<case>_ehl_line_profile[_<variant>].png``. Called by v303.
    """
    with _style():
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(TWO, 2.5))
        i0, j0 = _centre(field)
        X, P, H = field["X"][:, 0], field["P"][:, j0], field["H"][:, j0]
        tw, _ = _pair(ax, X, P, H, "-", _hertz_p(X))
        ax.set_xlim(*x_range)
        ax.set_ylim(0, None), tw.set_ylim(0, 1.05 * _h_top(X, H, *x_range, 1.0))
        ax.set_xlabel("$X$"), ax.set_ylabel("$P$"), tw.set_ylabel("$H$")
        ax.text(0.98, 0.92, "(a)", transform=ax.transAxes, fontsize=8, ha="right")
        sel = (X >= zoom_range[0]) & (X <= zoom_range[1])
        bx.plot(X[sel], H[sel], "-")
        bx.set_xlim(*zoom_range)
        bx.set_xlabel("$X$"), bx.set_ylabel("$H$")
        bx.text(0.98, 0.92, "(b)", transform=bx.transAxes, fontsize=8, ha="right")
        return _write(fig, results_dir, case, "line_profile", variant)


def film_map(field: dict, results_dir, case: str, *, delta_H: float, variant: str = "", fringe: float | None = None,
             x_range=(-2.5, 1.5), y_range=1.5) -> Path:
    """E2: contour of H with the Hertz outline, ``h_c`` (+) and ``h_min`` (x) marked (left), and the pseudo-interferometry picture (right).

    After Venner and Lubrecht 2000 Figs 6.14 and 6.16. The contours are spaced ``delta_H``; the interferogram is
    ``I = I_0 + I_0 cos(2 pi H / fringe)`` (Eq. 6.55, ``I_0 = 1/2``) on the film interpolated (cubic) to four times the nodes, drawn
    in grey where H is below the contour limit (further out the fringes are finer than the grid). The outline is the Hertz ellipse ``X^2 + (Y a / a_y)^2 = 1``.

    Parameters
    ----------
    field : dict
        From ``read_field`` (point or ellipse).
    results_dir, case, variant
        Where and under which name the figure is written.
    delta_H : float
        Contour spacing of H [-] (stated in the caption by the caller); the contours are drawn up to 1.25 times the largest film
        inside the contact.
    fringe : float, optional
        Fringe period of H [-]; default ``delta_H``.
    x_range : (float, float)
        Plotted X range [half-widths].
    y_range : float
        Plotted half-range of Y [half-widths of grid x], widened to the Hertz half-width across.

    Returns
    -------
    Path
        ``<case>_ehl_film_map[_<variant>].png``. Called by v301, v302.
    """
    ayr = field["a_y_over_a_x"]
    yr = y_range * max(1.0, ayr)
    X, Y, H = field["X"], field["Y"], field["H"]
    xs, ys = X[:, 0], Y[0, :]
    inside = H[X**2 + (Y / ayr) ** 2 <= 1.2**2]         # the contact region: the contours stop above it
    fringe = fringe or delta_H
    with _style():
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(TWO, 2.8), sharey=True)
        levels = np.arange(math.floor(H.min() / delta_H) * delta_H, 1.25 * inside.max() + delta_H, delta_H)
        ax.contour(X, Y, H, levels=levels, colors="black", linewidths=0.4)
        t = np.linspace(0.0, 2.0 * math.pi, 200)
        ax.plot(np.cos(t), ayr * np.sin(t), ":", color="black", linewidth=0.6)
        ax.plot([0.0], [0.0], "+", color="black", markersize=6)
        ax.plot([field["x_min"]], [field["y_min"]], "x", color="black", markersize=5)
        fine = 4
        Hf = zoom(H, fine, order=3)
        Xf, Yf = np.linspace(xs[0], xs[-1], Hf.shape[0]), np.linspace(ys[0], ys[-1], Hf.shape[1])
        cap = 1.25 * inside.max()                       # beyond it the fringes are finer than the grid: left white
        bx.pcolormesh(Xf, Yf, np.where(Hf <= cap, 0.5 + 0.5 * np.cos(2.0 * math.pi * Hf / fringe), np.nan).T, cmap="Greys", vmin=0, vmax=1,
                      shading="auto", rasterized=True)
        for a in (ax, bx):
            a.set_xlim(*x_range), a.set_ylim(-yr, yr)
            a.set_xlabel("$X$")
            a.set_aspect("equal")
        ax.set_ylabel("$Y$")
        return _write(fig, results_dir, case, "film_map", variant)


def surfaces(field: dict, results_dir, case: str, *, variant: str = "", x_range=(-2.5, 1.5), y_range=1.5, stride: int = 2) -> Path:
    """E3: P and H over (X, Y) as grey shaded surfaces (notebooks only; the report keeps 2D figures).

    After Venner and Lubrecht 2000 Figs 6.12-6.13 and Nijenbanning 1994 Figs 1-3. The surface is drawn with every ``stride``-th node
    inside the plotted range.

    Parameters
    ----------
    field : dict
        From ``read_field`` (point or ellipse).
    results_dir, case, variant
        Where and under which name the figure is written.
    x_range : (float, float)
        Plotted X range [half-widths].
    y_range : float
        Plotted half-range of Y [half-widths of grid x], widened to the Hertz half-width across.
    stride : int
        Node step of the drawn mesh.

    Returns
    -------
    Path
        ``<case>_ehl_surfaces[_<variant>].png``. Called by v301, v302.
    """
    yr = y_range * max(1.0, field["a_y_over_a_x"])
    xs, ys = field["X"][:, 0], field["Y"][0, :]
    ix, jy = np.where((xs >= x_range[0]) & (xs <= x_range[1]))[0][::stride], np.where(np.abs(ys) <= yr)[0][::stride]
    X, Y = field["X"][np.ix_(ix, jy)], field["Y"][np.ix_(ix, jy)]
    with _style():
        fig = plt.figure(figsize=(TWO, 2.8))
        for k, (key, zlabel) in enumerate((("P", "$P$"), ("H", "$H$"))):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            ax.plot_surface(X, Y, field[key][np.ix_(ix, jy)], cmap="Greys", edgecolor="0.25", linewidth=0.15, rstride=1, cstride=1,
                            antialiased=True, vmin=-0.3 * field[key].max() if key == "P" else None)
            ax.set_xlabel("$X$"), ax.set_ylabel("$Y$"), ax.set_zlabel(zlabel)
            ax.grid(False)                                  # no grid lines, no coloured panes (style rule 3)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.view_init(elev=28, azim=-60)
        return _write(fig, results_dir, case, "surfaces", variant)


def against_reference(records: list[dict], results_dir, case: str, *, variant: str = "", ids: tuple[str, ...] | None = None) -> Path:
    """E4: the relative error of each compared quantity as a dot, its tolerance band shaded, PASS / MISS written beside it.

    One row per judged record (``verdict`` PASS or MISS) and per RECORD row with a finite ``rel_err``: judged rows are filled dots
    with the band ``+-tol`` shaded grey and the verdict written to the right (a judged row without a finite error, such as a G2 with
    no limit, keeps its band and reads "MISS (no value)"); RECORD rows are open markers. The
    error axis is a symmetric-log axis in percent (linear within 1 %), so that a 0.1 % tolerance and a 10 % fit both read.
    ``ids`` keeps only those check ids (default: every row but C0, whose scale is the load balance). The row label is the record's
    ``label`` when it has one, else its system, id and quantity.

    Parameters
    ----------
    records : list of dict
        Check rows with ``id``, ``quantity``, ``rel_err`` [-], ``tol`` [-] (NaN for RECORD), ``verdict``; optional ``system``, ``label``.
    results_dir, case, variant
        Where and under which name the figure is written.
    ids : tuple of str, optional
        Check ids to show.

    Returns
    -------
    Path
        ``<case>_ehl_against_reference[_<variant>].png``. Called by v301, v302, v303, v304.
    """
    rows = [r for r in records if (math.isfinite(r["rel_err"]) or r["verdict"] in ("PASS", "MISS"))
            and (r["id"] in ids if ids else r["id"] != "C0")]
    if not rows:
        raise ValueError("against_reference: no judged record and no record with a finite relative error")
    labels = [r.get("label") or " ".join(str(r[k]) for k in ("system", "id", "quantity") if r.get(k)) for r in rows]
    with _style():
        fig, ax = plt.subplots(figsize=(TWO, 0.9 + 0.22 * len(rows)))
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xticks([-10, -1, 0, 1, 10], ["$-10$", "$-1$", "0", "1", "10"])
        for k, r in enumerate(rows):
            y = len(rows) - 1 - k
            err = 100.0 * r["rel_err"]
            judged = r["verdict"] in ("PASS", "MISS") and math.isfinite(r["tol"])
            if judged:
                ax.fill_betweenx([y - 0.4, y + 0.4], -100.0 * r["tol"], 100.0 * r["tol"], color="0.85", linewidth=0)
            if math.isfinite(err):
                ax.plot([err], [y], "o", markerfacecolor="black" if judged else "white", color="black", markersize=4)
            ax.annotate(r["verdict"] if math.isfinite(err) else f"{r['verdict']} (no value)", (1.0, y), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7)
        ax.axvline(0.0, color="black", linewidth=0.5)
        ax.set_yticks(range(len(rows)), labels[::-1], fontsize=7)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("relative error against the reference [%]")
        return _write(fig, results_dir, case, "against_reference", variant)


def grid_convergence(series: dict[str, list[dict]], results_dir, case: str, *, variant: str = "", tol: float | None = None) -> Path:
    """E5: |H(level) - H(finest)| / H(finest) against the spacing dX on log-log axes, slope-1 and slope-2 guides, and the level table.

    After Venner and Bos 1994 Table 1 and Nijenbanning 1994 Table 2. One panel per series (e.g. point, line); within a panel
    ``H_c`` (solid, filled circles) and ``H_m`` (dashed, open squares) of every level but the finest, joined in order of ``dX``, with
    the thin guide lines ``dX^1`` and ``dX^2`` through the first ``H_c`` point; ``tol`` shades the differences below ``tol`` for
    scale (G2 judges the Richardson limit against the book, not this difference). Beside the panel, the table of levels (``n_x``, ``H_c``, ``H_m``).

    Parameters
    ----------
    series : dict
        ``{label: rows}``; a row has ``n_x``, ``dX`` [half-widths], ``H_c``, ``H_m`` (the ``record()`` columns); at least 2 rows.
    results_dir, case, variant
        Where and under which name the figure is written.
    tol : float, optional
        Relative level of the shaded band (the G2 tolerance, for scale).

    Returns
    -------
    Path
        ``<case>_ehl_grid_convergence[_<variant>].png``. Called by v304.
    """
    with _style():
        fig, axes = plt.subplots(len(series), 2, figsize=(TWO, 2.4 * len(series)), squeeze=False,
                                 gridspec_kw={"width_ratios": [1.5, 1.0]})
        for (label, rows), (ax, tab) in zip(series.items(), axes):
            rows = sorted(rows, key=lambda r: r["dX"])
            finest = rows[0]
            coarse = rows[1:]
            dx = np.array([r["dX"] for r in coarse])
            errs = []
            for q, style, marker, fill in (("H_c", "-", "o", "black"), ("H_m", "--", "s", "white")):
                err = np.maximum([abs(r[q] / finest[q] - 1.0) for r in coarse], 1e-12)
                errs.append(err)
                ax.loglog(dx, err, style, marker=marker, markerfacecolor=fill, markersize=4)
            ref = abs(coarse[0]["H_c"] / finest["H_c"] - 1.0)
            span = np.array([dx.min(), dx.max()])
            for p, ls in ((1, ":"), (2, "-.")):
                ax.loglog(span, max(ref, 1e-12) * (span / dx[0]) ** p, ls, color="black", linewidth=0.6)
                ax.annotate(f"$\\mathrm{{d}}X^{p}$", (span[1], max(ref, 1e-12) * (span[1] / dx[0]) ** p), fontsize=7,
                            xytext=(2, 0), textcoords="offset points")
            low, high = 0.3 * min(e.min() for e in errs), 3.0 * max(max(e.max() for e in errs), tol or 0.0)
            if tol is not None:
                ax.axhspan(low, tol, color="0.9", linewidth=0)
            ax.set_ylim(low, high)
            ax.set_xlabel("$\\mathrm{d}X$"), ax.set_ylabel("$|H - H_{\\mathrm{finest}}| / H_{\\mathrm{finest}}$")
            ax.text(0.03, 0.9, f"({chr(97 + list(series).index(label))})  {label}", transform=ax.transAxes, fontsize=8)
            tab.axis("off")
            lines = ["$n_x$      $H_c$       $H_m$"] + [f"{r['n_x']:.0f}   {r['H_c']:.5f}   {r['H_m']:.5f}" for r in reversed(rows)]
            tab.text(0.0, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=7, transform=tab.transAxes)
        return _write(fig, results_dir, case, "grid_convergence", variant)


def settings(by_rtol: dict[str, list[dict]], by_inlet: list[dict], results_dir, case: str, *, judged_rtol: float,
             judged_inlet: float, variant: str = "") -> Path:
    """E6: H_c and H_m against the solver tolerance (left) and the inlet length (right), relative to the judged setting.

    Each curve is ``100 (H / H_judged - 1)`` [%], zero at the judged setting by construction; ``H_c`` filled circles, ``H_m`` open
    squares. (a) one line style per entry of ``by_rtol`` (a grid: solid, dashed, dotted, dash-dotted), the same for its ``H_c`` and
    ``H_m``; (b) ``H_c`` solid, ``H_m`` dashed.

    Parameters
    ----------
    by_rtol : dict
        ``{label: rows}``, a row has ``rtol``, ``H_c``, ``H_m``.
    by_inlet : list of dict
        Rows with ``inlet`` [half-widths], ``H_c``, ``H_m`` (may be empty: the panel is then left out).
    judged_rtol : float
        The judged tolerance; every entry of ``by_rtol`` has a row at it.
    judged_inlet : float
        The judged inlet length [half-widths]; the row of ``by_inlet`` nearest to it is the base.
    results_dir, case, variant
        Where and under which name the figure is written.

    Returns
    -------
    Path
        ``<case>_ehl_settings[_<variant>].png``. Called by v304.
    """
    panels = 2 if by_inlet else 1
    with _style():
        fig, axes = plt.subplots(1, panels, figsize=(TWO if panels == 2 else ONE, 2.4), squeeze=False)
        ax = axes[0, 0]
        handles = []
        for k, (label, rows) in enumerate(by_rtol.items()):
            rows = sorted(rows, key=lambda r: r["rtol"])
            base = next(r for r in rows if r["rtol"] == judged_rtol)
            for q, marker, fill, ls in (("H_c", "o", "black", _STYLES[k % 4]), ("H_m", "s", "white", _STYLES[k % 4])):
                (h,) = ax.semilogx([r["rtol"] for r in rows], [100.0 * (r[q] / base[q] - 1.0) for r in rows], ls, marker=marker,
                                   markerfacecolor=fill, markersize=4, label=label)
            handles.append(h)
        ax.legend(handles=handles, loc="upper right" if len(handles) > 1 else "best", fontsize=7)
        ax.set_xlabel("rtol"), ax.set_ylabel("$100\\,(H / H_{\\mathrm{judged}} - 1)$ [%]")
        ax.text(0.03, 0.06, "(a)", transform=ax.transAxes, fontsize=8)
        if by_inlet:
            bx = axes[0, 1]
            rows = sorted(by_inlet, key=lambda r: r["inlet"])
            base = min(rows, key=lambda r: abs(r["inlet"] - judged_inlet))
            for q, marker, fill in (("H_c", "o", "black"), ("H_m", "s", "white")):
                bx.plot([r["inlet"] for r in rows], [100.0 * (r[q] / base[q] - 1.0) for r in rows], "-" if q == "H_c" else "--",
                        marker=marker, markerfacecolor=fill, markersize=4)
            bx.set_xlabel("inlet length [half-widths]"), bx.set_ylabel("$100\\,(H / H_{\\mathrm{judged}} - 1)$ [%]")
            bx.text(0.03, 0.06, "(b)", transform=bx.transAxes, fontsize=8)
        return _write(fig, results_dir, case, "settings", variant)
