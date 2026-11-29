"""Static visualizations of equations, searches and analyses (matplotlib).

Every function returns the matplotlib ``Axes`` (or the ``Figure`` of a
multi-panel plot) and accepts ``ax=`` to draw into an existing axes. Colors
follow the house style of the ComplexSystemsIntelligence toolboxes: the
Okabe--Ito palette for data and node classes, Pannon blue for structure, gray for
context.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .equation import Equation
from .expr import FUNC, VAR

__all__ = [
    "BRAND",
    "OKABE_ITO",
    "PALETTE",
    "plot_tree",
    "plot_pareto",
    "plot_convergence",
    "plot_parity",
    "plot_residuals",
    "plot_partial_dependence",
    "plot_sensitivity",
    "plot_sobol",
    "plot_terms",
    "plot_err_path",
    "plot_building_blocks",
    "plot_variable_interactions",
    "plot_families",
    "plot_simulation",
    "plot_phase_portrait",
    "plot_equation",
    "plot_prediction_band",
    "plot_interaction_matrix",
    "plot_posterior",
    "plot_benchmark",
    "plot_compare_convergence",
    "plot_drift",
    "plot_dashboard",
]

BRAND = "#285780"
"""Pannon blue, used for structure (edges, lines of the model)."""
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
"""The color-blind-safe palette of Okabe and Ito."""
PALETTE = {"function": "#0072B2", "variable": "#009E73", "constant": "#E69F00", "data": "#6B7785", "model": BRAND, "accent": "#D55E00"}
"""Fixed colors of node kinds and plot elements."""
GRAY = "#6B7785"


def _ax(ax, figsize=(5.5, 3.8)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#E3E7EB", lw=0.6)
    ax.set_axisbelow(True)
    return ax


def _expr(m):
    if isinstance(m, Equation):
        return m.expr, m.feature_names
    return m, m.feature_names


# ---------------------------------------------------------------------------
# trees and equations
# ---------------------------------------------------------------------------
_SYMBOL = {"add": "+", "sub": "−", "mul": "×", "div": "÷", "neg": "−", "square": "x²", "cube": "x³", "pow": "^", "aq": "aq"}


def plot_tree(model, ax=None, digits: int = 3, fontsize: float = 9, feature_names=None):
    """Draw an expression tree: functions blue, variables green, parameters orange."""
    expr, names = _expr(model)
    names = feature_names or names
    n = expr.size
    xs = np.zeros(n)
    depth = expr.depths()
    counter = [0]

    def place(i):
        kids = expr.children(i)
        if not kids:
            xs[i] = counter[0]
            counter[0] += 1
            return
        for k in kids:
            place(k)
        xs[i] = float(np.mean([xs[k] for k in kids]))

    place(0)
    width = max(counter[0], 1)
    H = max(depth) + 1
    ax = _ax(ax, figsize=(max(3.0, 0.62 * width + 1), max(2.2, 0.75 * H + 0.6)))
    for i in range(n):
        for k in expr.children(i):
            ax.plot([xs[i], xs[k]], [-depth[i], -depth[k]], color=GRAY, lw=1.1, zorder=1)
    for i, nd in enumerate(expr.nodes):
        if nd.kind == FUNC:
            label, col = _SYMBOL.get(nd.value.name, nd.value.name), PALETTE["function"]
        elif nd.kind == VAR:
            label, col = (names[nd.value] if names else f"x{nd.value}"), PALETTE["variable"]
        else:
            v = nd.value
            label = str(int(v)) if float(v).is_integer() and abs(v) < 1e6 else f"{v:.{digits}g}"
            col = GRAY if nd.fixed else PALETTE["constant"]
        ax.text(
            xs[i],
            -depth[i],
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color="white",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "fc": col, "ec": "white", "lw": 0.8},
            zorder=3,
        )
    ax.set_xlim(-0.7, width - 0.3)
    ax.set_ylim(-H + 0.4, 0.6)
    ax.axis("off")
    return ax


def _mathtext(s: str) -> str:
    for a, b in (("\\operatorname{", "\\mathrm{"), ("\\left|", "|"), ("\\right|", "|")):
        s = s.replace(a, b)
    return s


def plot_equation(model, ax=None, lhs: str = "y", digits: int = 4, fontsize: float = 14):
    """Typeset an equation with matplotlib mathtext (falls back to plain text)."""
    ax = _ax(ax, figsize=(6, 1.0))
    eq = model if isinstance(model, Equation) else Equation(model)
    try:
        s = f"${lhs} = {_mathtext(eq.latex(digits))}$"
        t = ax.text(0.5, 0.5, s, ha="center", va="center", fontsize=fontsize)
        ax.figure.canvas.draw()
    except Exception:
        t.remove()
        ax.text(0.5, 0.5, f"{lhs} = {eq.to_string(digits)}", ha="center", va="center", fontsize=fontsize * 0.8)
    ax.axis("off")
    return ax


# ---------------------------------------------------------------------------
# searches
# ---------------------------------------------------------------------------
def _front_of(models):
    if hasattr(models, "pareto_front_"):
        sel = getattr(models, "equation_", None)
        return list(models.pareto_front_), sel
    return list(models), None


def plot_pareto(
    models,
    X=None,
    y=None,
    ax=None,
    selected=None,
    metric: str = "mse",
    annotate: bool = True,
    logy: bool = True,
    max_labels: int = 6,
    label: str | None = None,
    color=None,
):
    """Error--complexity front; the selected model is highlighted.

    ``models`` is a list of equations or a fitted estimator with ``pareto_front_``.
    The error is recomputed on ``(X, y)`` when given (e.g. test data).
    """
    from .fitness import get_loss

    eqs, sel = _front_of(models)
    sel = selected or sel
    ax = _style(_ax(ax))
    if X is not None:
        err = np.array([get_loss(metric)(y, e.predict(X)) for e in eqs])
    else:
        err = np.array([e.metrics.get(metric, np.nan) for e in eqs])
    cpx = np.array([e.complexity for e in eqs])
    o = np.argsort(cpx)
    col = color or BRAND
    ax.step(cpx[o], err[o], where="post", color=col, lw=1.2, alpha=0.6)
    ax.scatter(cpx, err, s=28, color=col, zorder=3, label=label)
    if sel is not None:
        k = next((i for i, e in enumerate(eqs) if e is sel or str(e) == str(sel)), None)
        if k is not None:
            ax.scatter([cpx[k]], [err[k]], s=110, facecolor="none", edgecolor=PALETTE["accent"], lw=2, zorder=4, label="selected")
    if annotate:
        step = max(1, len(eqs) // max_labels)
        for i in list(o[::step]):
            txt = eqs[i].to_string(3)
            txt = txt if len(txt) <= 34 else txt[:31] + "..."
            ax.annotate(txt, (cpx[i], err[i]), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=GRAY)
    if logy and np.all(err[np.isfinite(err)] > 0):
        ax.set_yscale("log")
    ax.set_xlabel("complexity (nodes)")
    ax.set_ylabel(metric.upper() + (" (test)" if X is not None else ""))
    if sel is not None or label:
        ax.legend(frameon=False, fontsize=8)
    return ax


def plot_convergence(history, ax=None, loss: str = "best_loss", size: bool = True, label: str | None = None):
    """Best (and median) loss per generation; mean program size on a second axis."""
    import pandas as pd

    h = history.history_ if hasattr(history, "history_") else pd.DataFrame(history)
    ax = _style(_ax(ax))
    x = h["generation"] if "generation" in h else h.index
    ax.plot(x, h[loss], color=BRAND, lw=1.8, label=label or "best")
    if "median_loss" in h:
        ax.plot(x, h["median_loss"], color=BRAND, lw=1, ls="--", alpha=0.6, label="median")
    if np.all(h[loss] > 0):
        ax.set_yscale("log")
    ax.set_xlabel("generation")
    ax.set_ylabel("loss")
    if size and "mean_size" in h:
        ax2 = ax.twinx()
        ax2.plot(x, h["mean_size"], color=PALETTE["accent"], lw=1.2, alpha=0.8, label="mean size")
        ax2.set_ylabel("mean size (nodes)", color=PALETTE["accent"])
        ax2.spines["top"].set_visible(False)
        ax2.tick_params(axis="y", colors=PALETTE["accent"])
    ax.legend(frameon=False, fontsize=8, loc="upper right" if not size else "center right")
    return ax


def plot_compare_convergence(histories: dict, ax=None, column: str = "best_loss", x: str = "n_evaluations"):
    """Convergence of several runs or methods on common axes (``{name: history}``)."""
    ax = _style(_ax(ax))
    for k, (name, h) in enumerate(histories.items()):
        hh = h.history_ if hasattr(h, "history_") else h
        xx = hh[x] if x in hh else np.arange(len(hh))
        ax.plot(xx, hh[column], color=OKABE_ITO[k % len(OKABE_ITO)], lw=1.6, label=name)
    ax.set_yscale("log")
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(column.replace("_", " "))
    ax.legend(frameon=False, fontsize=8)
    return ax


def plot_parity(y, yhat, ax=None, label: str | None = None, color=None, s: float = 14):
    """Predicted against measured values with the identity line and :math:`R^2`."""
    from .fitness import r2

    ax = _style(_ax(ax, figsize=(4, 4)))
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    lo, hi = np.nanmin([y.min(), yhat.min()]), np.nanmax([y.max(), yhat.max()])
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
    ax.scatter(y, yhat, s=s, alpha=0.7, color=color or PALETTE["function"], edgecolor="none", label=(label or "") + f"  $R^2$={r2(y, yhat):.4f}")
    ax.set_xlabel("measured")
    ax.set_ylabel("predicted")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_aspect("equal", adjustable="datalim")
    return ax


def plot_residuals(y, yhat, order=None):
    """Two panels: residuals against fitted values, and a normal Q--Q plot."""
    from scipy import stats

    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    e = y - yhat
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    a = _style(axs[0])
    a.axhline(0, color=GRAY, lw=1)
    a.scatter(yhat, e, s=12, alpha=0.7, color=PALETTE["function"], edgecolor="none")
    a.set_xlabel("fitted")
    a.set_ylabel("residual")
    b = _style(axs[1])
    (osm, osr), (slope, inter, _) = stats.probplot(e, dist="norm")
    b.scatter(osm, osr, s=12, color=PALETTE["function"], edgecolor="none")
    b.plot(osm, slope * np.asarray(osm) + inter, color=PALETTE["accent"], lw=1.2)
    b.set_xlabel("normal quantile")
    b.set_ylabel("ordered residual")
    fig.tight_layout()
    return fig


def plot_partial_dependence(model, X, features: Sequence | None = None, ncols: int = 3, n_points: int = 100, ice: int = 20, random_state=0):
    """Response curves of the model along each variable (others at sampled values).

    Thin lines are individual conditional expectation curves of ``ice`` samples,
    the thick line their mean (partial dependence).
    """
    eq = model if isinstance(model, Equation) else model.equation_
    X = np.asarray(X, float)
    names = eq.feature_names
    feats = [names.index(f) if isinstance(f, str) else int(f) for f in (features or [names.index(v) for v in eq.variables] or range(len(names)))]
    nr = int(math.ceil(len(feats) / ncols))
    fig, axs = plt.subplots(nr, min(ncols, len(feats)), figsize=(3.2 * min(ncols, len(feats)), 2.6 * nr), squeeze=False)
    rng = np.random.default_rng(random_state)
    base = X[rng.choice(len(X), min(ice, len(X)), replace=False)]
    for k, j in enumerate(feats):
        a = _style(axs[k // ncols][k % ncols])
        g = np.linspace(X[:, j].min(), X[:, j].max(), n_points)
        curves = []
        for row in base:
            Z = np.tile(row, (n_points, 1))
            Z[:, j] = g
            c = eq.predict(Z)
            curves.append(c)
            a.plot(g, c, color=PALETTE["function"], lw=0.5, alpha=0.3)
        a.plot(g, np.mean(curves, 0), color=BRAND, lw=2)
        a.plot(X[:, j], np.full(len(X), np.min(curves)), "|", color=GRAY, ms=5, alpha=0.4)
        a.set_xlabel(names[j])
    for k in range(len(feats), nr * min(ncols, len(feats))):
        axs[k // ncols][k % ncols].axis("off")
    axs[0][0].set_ylabel("model output")
    fig.tight_layout()
    return fig


def plot_sensitivity(table, ax=None, column: str = "scaled"):
    """Horizontal bars of a sensitivity table (:func:`eqdisco.analysis.local_sensitivity`)."""
    ax = _style(_ax(ax, figsize=(4.5, 0.4 * len(table) + 1)))
    t = table.sort_values(column)
    ax.barh(t["variable"], t[column], color=BRAND)
    ax.set_xlabel(column.replace("_", " "))
    return ax


def plot_sobol(table, ax=None):
    """First-order and total Sobol indices side by side."""
    ax = _style(_ax(ax, figsize=(4.8, 0.45 * len(table) + 1.2)))
    t = table.reset_index(drop=True)
    yy = np.arange(len(t))
    ax.barh(yy + 0.2, t["S1"], height=0.38, color=PALETTE["function"], label="first order $S_j$")
    ax.barh(yy - 0.2, t["ST"], height=0.38, color=PALETTE["accent"], label="total $S_{Tj}$")
    ax.set_yticks(yy)
    ax.set_yticklabels(t["variable"])
    ax.set_xlim(0, max(1.0, float(t[["S1", "ST"]].max().max()) * 1.05))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return ax


def plot_terms(table, ax=None, value: str = "err", max_label: int = 40):
    """Bars of the error reduction ratios (or unique contributions) of the additive terms."""
    ax = _style(_ax(ax, figsize=(5.5, 0.42 * len(table) + 1)))
    t = table.iloc[::-1]
    labels = [s if len(s) <= max_label else s[: max_label - 3] + "..." for s in t["term"]]
    ax.barh(labels, t[value], color=BRAND)
    if "unique" in t and value == "err":
        ax.scatter(t["unique"], labels, color=PALETTE["accent"], zorder=3, s=22, label="unique contribution")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlabel("error reduction ratio" if value == "err" else value)
    return ax


def plot_err_path(result, ax=None, labels: Sequence[str] | None = None):
    """Cumulative ERR along a forward OLS selection (:func:`eqdisco.ols.forward_ols`)."""
    ax = _style(_ax(ax))
    h = np.asarray(result.history)
    k = np.arange(1, len(h) + 1)
    ax.plot(k, h, "-o", color=BRAND, ms=4)
    if labels is not None:
        for i, j in enumerate(result.order[: len(h)]):
            ax.annotate(labels[j], (k[i], h[i]), xytext=(4, -10), textcoords="offset points", fontsize=7, color=GRAY)
    ax.set_xlabel("number of terms")
    ax.set_ylabel("cumulative ERR")
    ax.set_ylim(0, 1.02)
    return ax


# ---------------------------------------------------------------------------
# structure networks and families
# ---------------------------------------------------------------------------
def plot_building_blocks(G, ax=None, max_label: int = 22, seed: int = 0):
    """Co-occurrence network of building blocks: node area ~ support, edge width ~ lift."""
    import networkx as nx

    ax = _ax(ax, figsize=(6, 5))
    if G.number_of_nodes() == 0:
        ax.axis("off")
        return ax
    pos = nx.spring_layout(G, seed=seed, k=1.2 / math.sqrt(G.number_of_nodes()))
    lifts = [d.get("lift", 1.0) for _, _, d in G.edges(data=True)]
    if lifts:
        mx = max(lifts)
        nx.draw_networkx_edges(G, pos, ax=ax, width=[0.5 + 2.5 * l_ / mx for l_ in lifts], edge_color=GRAY, alpha=0.5)
    sup = np.array([G.nodes[v]["support"] for v in G])
    sizes = [G.nodes[v]["size"] for v in G]
    cols = [OKABE_ITO[min(s, 9) % 5] for s in sizes]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=200 + 1600 * sup / sup.max(), node_color=cols, alpha=0.9, edgecolors="white")
    lab = {v: (v if len(v) <= max_label else v[: max_label - 3] + "...") for v in G}
    nx.draw_networkx_labels(G, pos, lab, ax=ax, font_size=7)
    ax.axis("off")
    return ax


def plot_variable_interactions(G, ax=None):
    """Variable interaction network: node area ~ usage, edge width ~ interaction frequency."""
    import networkx as nx

    ax = _ax(ax, figsize=(4.5, 4.5))
    if G.number_of_nodes() == 0:
        ax.axis("off")
        return ax
    pos = nx.circular_layout(G)
    w = [d["weight"] for _, _, d in G.edges(data=True)]
    if w:
        nx.draw_networkx_edges(G, pos, ax=ax, width=[0.5 + 6 * x for x in w], edge_color=BRAND, alpha=0.7)
    f = np.array([G.nodes[v]["frequency"] for v in G])
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=300 + 1500 * f, node_color=PALETTE["variable"], edgecolors="white")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_color="white", font_weight="bold")
    ax.axis("off")
    ax.margins(0.15)
    return ax


def plot_families(equations, X, y=None, threshold: float = 0.05, metric: str = "nrmse"):
    """Dendrogram of the semantic distances and the map of the model families."""
    from scipy.cluster.hierarchy import dendrogram

    from .analysis.families import family_map, model_families

    lab, table, Z = model_families(equations, X, y, threshold, metric=metric)
    P = family_map(equations, X, metric)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    if len(Z):
        dendrogram(Z, ax=axs[0], color_threshold=threshold, above_threshold_color=GRAY, no_labels=True)
    axs[0].axhline(threshold, color=PALETTE["accent"], lw=1, ls="--")
    axs[0].set_ylabel("semantic distance")
    axs[0].set_title("dendrogram of candidate models", fontsize=9)
    a = _style(axs[1])
    cpx = np.array([e.complexity for e in equations])
    for k in range(lab.max() + 1):
        m = lab == k
        a.scatter(
            P[m, 0], P[m, 1], s=15 + 6 * cpx[m], color=OKABE_ITO[k % len(OKABE_ITO)], alpha=0.8, edgecolor="white", label=f"family {k}" if k < 6 else None
        )
    for _, r in table.head(4).iterrows():
        i = r["rep_index"]
        txt = r["representative"]
        a.annotate(txt if len(txt) < 30 else txt[:27] + "...", P[i], xytext=(5, 5), textcoords="offset points", fontsize=6.5)
    a.set_title("map of models (MDS)", fontsize=9)
    a.set_xticks([])
    a.set_yticks([])
    a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def plot_interaction_matrix(M, names, ax=None, cmap: str = "Blues"):
    """Heat map of a pairwise interaction or separability matrix."""
    ax = _ax(ax, figsize=(4, 3.6))
    im = ax.imshow(M, cmap=cmap, vmin=0)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.6 * M.max() else "black")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    return ax


# ---------------------------------------------------------------------------
# dynamics
# ---------------------------------------------------------------------------
def plot_simulation(t, y, y_model, ax=None, labels=("measured", "simulated"), title: str | None = None):
    """Measured and simulated (or predicted) trajectories."""
    ax = _style(_ax(ax, figsize=(7, 2.8)))
    ax.plot(t, y, color=GRAY, lw=1.4, label=labels[0])
    ax.plot(t, y_model, color=PALETTE["accent"], lw=1.2, ls="--", label=labels[1])
    ax.set_xlabel("time")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_phase_portrait(Z, Z_model=None, ax=None, dims=(0, 1), names=None):
    """Phase portrait of measured and model trajectories."""
    ax = _style(_ax(ax, figsize=(4, 4)))
    Z = np.asarray(Z)
    i, j = dims
    ax.plot(Z[:, i], Z[:, j], color=GRAY, lw=1.2, label="data")
    if Z_model is not None:
        Zm = np.asarray(Z_model)
        ax.plot(Zm[:, i], Zm[:, j], color=PALETTE["accent"], lw=1, ls="--", label="model")
    if names:
        ax.set_xlabel(names[i])
        ax.set_ylabel(names[j])
    ax.legend(frameon=False, fontsize=8)
    return ax


def plot_prediction_band(x, y, yhat, lower, upper, ax=None, label: str = "95 % band"):
    """Model curve with an uncertainty band over one input variable."""
    ax = _style(_ax(ax))
    o = np.argsort(np.asarray(x))
    x = np.asarray(x)[o]
    ax.fill_between(x, np.asarray(lower)[o], np.asarray(upper)[o], color=PALETTE["function"], alpha=0.2, label=label)
    ax.plot(x, np.asarray(yhat)[o], color=BRAND, lw=1.8, label="model")
    if y is not None:
        ax.scatter(x, np.asarray(y)[o], s=10, color=GRAY, alpha=0.7, label="data")
    ax.legend(frameon=False, fontsize=8)
    return ax


# ---------------------------------------------------------------------------
# Bayesian posterior, benchmarks, monitoring, dashboard
# ---------------------------------------------------------------------------
def plot_posterior(posterior, top: int = 10, ax=None, max_label: int = 40, column: str = "posterior"):
    """Posterior probabilities (or sample shares, ``column="share"``) of the most probable structures."""
    t = posterior.sort_values(column, ascending=False).head(top).iloc[::-1]
    ax = _style(_ax(ax, figsize=(6, 0.35 * len(t) + 1)))
    lab = [s if len(s) <= max_label else s[: max_label - 3] + "..." for s in t["equation"]]
    ax.barh(lab, t[column], color=BRAND)
    ax.set_xlabel("posterior probability" if column == "posterior" else "share of the T = 1 sample")
    ax.tick_params(axis="y", labelsize=7)
    return ax


def plot_benchmark(results, metric: str = "r2_test", ax=None, by: str = "method"):
    """Box plots of a benchmark metric per method (:func:`eqdisco.benchmarks.run_benchmark`)."""
    ax = _style(_ax(ax, figsize=(6, 3.5)))
    groups = list(dict.fromkeys(results[by]))
    data = [results.loc[results[by] == g, metric].dropna().to_numpy() for g in groups]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for k, box in enumerate(bp["boxes"]):
        box.set_facecolor(OKABE_ITO[k % len(OKABE_ITO)])
        box.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel(metric.replace("_", " "))
    return ax


def plot_drift(report, ax=None):
    """Population stability index per variable and the share of samples outside the training box."""
    ax = _style(_ax(ax, figsize=(5.5, 3)))
    feats = report["features"]
    names = list(feats)
    psi = [feats[n]["psi"] for n in names]
    tw, tr = report.get("psi_thresholds", (0.1, 0.25))
    cols = [PALETTE["accent"] if p > tr else (PALETTE["constant"] if p > tw else PALETTE["variable"]) for p in psi]
    ax.bar(names, psi, color=cols)
    thr_w, thr_r = report.get("psi_thresholds", (0.1, 0.25))
    ax.axhline(thr_w, color=GRAY, lw=0.8, ls="--")
    ax.axhline(thr_r, color=PALETTE["accent"], lw=0.8, ls="--")
    ax.set_ylabel("PSI")
    ax.set_title(f"outside training box: {100 * report['outside_domain']:.1f} %  ·  status: {report['status']}", fontsize=9)
    return ax


def plot_dashboard(estimator, X, y, X_test=None, y_test=None):
    """One-page report of a fitted search: equation, tree, Pareto front, parity and convergence."""
    eq = estimator.equation_
    fig = plt.figure(figsize=(11, 7.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.35, 1, 1])
    plot_equation(eq, fig.add_subplot(gs[0, :]))
    plot_tree(eq, fig.add_subplot(gs[1, 0]), fontsize=7)
    if hasattr(estimator, "pareto_front_"):
        plot_pareto(estimator, X_test, y_test, ax=fig.add_subplot(gs[1, 1:]), annotate=True)
    a = fig.add_subplot(gs[2, 0])
    plot_parity(y if y_test is None else y_test, eq.predict(X if X_test is None else X_test), a, label="test" if X_test is not None else "train")
    if hasattr(estimator, "history_") and "best_loss" in estimator.history_:
        plot_convergence(estimator, fig.add_subplot(gs[2, 1:]))
    fig.tight_layout()
    return fig
