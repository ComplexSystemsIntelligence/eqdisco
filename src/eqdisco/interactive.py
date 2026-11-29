"""Interactive figures (plotly, optional dependency).

* :func:`pareto_figure` -- error--complexity front with the equations on hover;
* :func:`response_surface` -- the model over two variables with the data;
* :func:`convergence_figure` -- the run history.

Install the extra with ``pip install "eqdisco[interactive]"``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["pareto_figure", "response_surface", "convergence_figure"]


def _go():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotly is required: pip install 'eqdisco[interactive]'") from exc
    return go


def pareto_figure(models, X=None, y=None, metric: str = "mse"):
    """Plotly scatter of the Pareto front; hover shows the equation."""
    from .fitness import get_loss

    go = _go()
    eqs = list(models.pareto_front_) if hasattr(models, "pareto_front_") else list(models)
    err = [get_loss(metric)(y, e.predict(X)) if X is not None else e.metrics.get(metric) for e in eqs]
    cpx = [e.complexity for e in eqs]
    fig = go.Figure(
        go.Scatter(
            x=cpx,
            y=err,
            mode="lines+markers",
            line={"shape": "hv", "color": "#285780"},
            text=[str(e) for e in eqs],
            hovertemplate="size %{x}<br>error %{y:.4g}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="complexity (nodes)", yaxis_title=metric.upper(), yaxis_type="log", template="simple_white")
    return fig


def response_surface(equation, X, y=None, i: int = 0, j: int = 1, n: int = 40):
    """3-D surface of the equation over variables ``i`` and ``j`` (others at their medians)."""
    go = _go()
    X = np.asarray(X, float)
    gi = np.linspace(X[:, i].min(), X[:, i].max(), n)
    gj = np.linspace(X[:, j].min(), X[:, j].max(), n)
    A, B = np.meshgrid(gi, gj)
    Z = np.tile(np.median(X, 0), (n * n, 1))
    Z[:, i], Z[:, j] = A.ravel(), B.ravel()
    F = equation.predict(Z).reshape(n, n)
    fig = go.Figure(go.Surface(x=A, y=B, z=F, colorscale="Blues", opacity=0.85, showscale=False))
    if y is not None:
        fig.add_trace(go.Scatter3d(x=X[:, i], y=X[:, j], z=y, mode="markers", marker={"size": 2.5, "color": "#D55E00"}))
    names = equation.feature_names
    fig.update_layout(scene={"xaxis_title": names[i], "yaxis_title": names[j], "zaxis_title": "y"}, title=str(equation), template="simple_white")
    return fig


def convergence_figure(history):
    """Best and median loss per generation."""
    go = _go()
    h = history.history_ if hasattr(history, "history_") else history
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["generation"], y=h["best_loss"], name="best", line={"color": "#285780"}))
    if "median_loss" in h:
        fig.add_trace(go.Scatter(x=h["generation"], y=h["median_loss"], name="median", line={"color": "#285780", "dash": "dash"}))
    fig.update_layout(xaxis_title="generation", yaxis_title="loss", yaxis_type="log", template="simple_white")
    return fig
