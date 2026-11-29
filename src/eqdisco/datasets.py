"""Benchmark problems, dynamic systems and everyday data for equation discovery.

Ground-truth benchmark functions from the genetic-programming literature (the
formulas as listed by McDermott et al., 2012; the sampling of eqdisco is uniform
on the stated ranges and seeded, so that every problem is reproducible):

* Nguyen-1..12 (Uy et al., 2011), Koza-1 (Koza, 1992), Koza-2, 3 (Koza, 1994), Keijzer-4, 11..15
  (Keijzer, 2003), Vladislavleva-1, 4, 6, 7, 8 (Vladislavleva, Smits and den
  Hertog, 2009), Pagie-1 (Pagie and Hogeweg, 1997), Friedman-1..3 (Friedman, 1991,
  via scikit-learn);
* a subset of physics equations of the Feynman lectures with units, as used by
  AI Feynman (Udrescu and Tegmark, 2020) -- sampled on :math:`[1, 5]` unless noted.

Data with a known law: the orbital periods of the planets (Kepler's third law)
and the Semenov criterion of thermal runaway for symbolic classification.

Dynamic systems: Lorenz, van der Pol, Lotka--Volterra, Duffing and pendulum ODEs;
the NARX benchmark of Narendra and Parthasarathy (1990).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "Problem",
    "get_problem",
    "list_problems",
    "PROBLEMS",
    "FEYNMAN",
    "load_kepler",
    "make_runaway",
    "make_regression_problem",
    "lorenz",
    "van_der_pol",
    "lotka_volterra",
    "duffing",
    "pendulum",
    "narendra_parthasarathy",
]


@dataclass
class Problem:
    """A benchmark problem with training and test data and its ground truth.

    Attributes
    ----------
    name : str
    X_train, y_train, X_test, y_test : ndarray
    truth : str
        The generating formula in the variable names of ``feature_names``.
    feature_names : list of str
    units : dict
        Units of the variables and of the target (key ``"__target__"``); empty if unknown.
    source : str
    """

    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    truth: str
    feature_names: list[str]
    units: dict = field(default_factory=dict)
    source: str = ""

    def truth_sympy(self):
        import sympy as sp

        loc = {n: sp.Symbol(n, real=True) for n in self.feature_names}
        loc.update({"pi": sp.pi, "e": sp.E})
        return sp.sympify(self.truth.replace("^", "**"), locals=loc)

    def __repr__(self):
        return f"Problem({self.name!r}, n_train={len(self.y_train)}, n_test={len(self.y_test)}, truth={self.truth!r})"


def _f(expr, names):
    import sympy as sp

    loc = {n: sp.Symbol(n, real=True) for n in names}
    loc.update({"pi": sp.pi, "e": sp.E})
    e = sp.sympify(expr.replace("^", "**"), locals=loc)
    return sp.lambdify([loc[n] for n in names], e, "numpy")


# name: (formula, variables, (lo, hi), n_train, n_test, source)
_SPECS = {
    "nguyen-1": ("x^3 + x^2 + x", ["x"], (-1, 1), 20, 200, "Uy et al. (2011)"),
    "nguyen-2": ("x^4 + x^3 + x^2 + x", ["x"], (-1, 1), 20, 200, "Uy et al. (2011)"),
    "nguyen-3": ("x^5 + x^4 + x^3 + x^2 + x", ["x"], (-1, 1), 20, 200, "Uy et al. (2011)"),
    "nguyen-4": ("x^6 + x^5 + x^4 + x^3 + x^2 + x", ["x"], (-1, 1), 20, 200, "Uy et al. (2011)"),
    "nguyen-5": ("sin(x^2)*cos(x) - 1", ["x"], (-1, 1), 20, 200, "Uy et al. (2011)"),
    "nguyen-6": ("sin(x) + sin(x + x^2)", ["x"], (-1, 1), 20, 200, "Uy et al. (2011)"),
    "nguyen-7": ("log(x + 1) + log(x^2 + 1)", ["x"], (0, 2), 20, 200, "Uy et al. (2011)"),
    "nguyen-8": ("sqrt(x)", ["x"], (0, 4), 20, 200, "Uy et al. (2011)"),
    "nguyen-9": ("sin(x) + sin(y^2)", ["x", "y"], (-1, 1), 100, 400, "Uy et al. (2011)"),
    "nguyen-10": ("2*sin(x)*cos(y)", ["x", "y"], (-1, 1), 100, 400, "Uy et al. (2011)"),
    "nguyen-11": ("x^y", ["x", "y"], (0, 1), 100, 400, "Uy et al. (2011)"),
    "nguyen-12": ("x^4 - x^3 + y^2/2 - y", ["x", "y"], (-1, 1), 100, 400, "Uy et al. (2011)"),
    "koza-1": ("x^4 + x^3 + x^2 + x", ["x"], (-1, 1), 20, 200, "Koza (1992)"),
    "koza-2": ("x^5 - 2*x^3 + x", ["x"], (-1, 1), 20, 200, "Koza (1994)"),
    "koza-3": ("x^6 - 2*x^4 + x^2", ["x"], (-1, 1), 20, 200, "Koza (1994)"),
    "keijzer-4": ("x^3*exp(-x)*cos(x)*sin(x)*(sin(x)^2*cos(x) - 1)", ["x"], (0, 10), 200, 400, "Keijzer (2003)"),
    "keijzer-11": ("x*y + sin((x - 1)*(y - 1))", ["x", "y"], (-3, 3), 100, 400, "Keijzer (2003)"),
    "keijzer-12": ("x^4 - x^3 + y^2/2 - y", ["x", "y"], (-3, 3), 100, 400, "Keijzer (2003)"),
    "keijzer-13": ("6*sin(x)*cos(y)", ["x", "y"], (-3, 3), 100, 400, "Keijzer (2003)"),
    "keijzer-14": ("8/(2 + x^2 + y^2)", ["x", "y"], (-3, 3), 100, 400, "Keijzer (2003)"),
    "keijzer-15": ("x^3/5 + y^3/2 - y - x", ["x", "y"], (-3, 3), 100, 400, "Keijzer (2003)"),
    "vladislavleva-1": ("exp(-(x - 1)^2)/(1.2 + (y - 2.5)^2)", ["x", "y"], (0.3, 4), 100, 400, "Vladislavleva et al. (2009)"),
    "vladislavleva-4": (
        "10/(5 + (x1 - 3)^2 + (x2 - 3)^2 + (x3 - 3)^2 + (x4 - 3)^2 + (x5 - 3)^2)",
        ["x1", "x2", "x3", "x4", "x5"],
        (0.05, 6.05),
        500,
        1000,
        "Vladislavleva et al. (2009)",
    ),
    "vladislavleva-6": ("6*sin(x)*cos(y)", ["x", "y"], (0.1, 5.9), 100, 400, "Vladislavleva et al. (2009)"),
    "vladislavleva-7": ("(x - 3)*(y - 3) + 2*sin((x - 4)*(y - 4))", ["x", "y"], (0.05, 6.05), 300, 1000, "Vladislavleva et al. (2009)"),
    "vladislavleva-8": ("((x - 3)^4 + (y - 3)^3 - (y - 3))/((y - 2)^4 + 10)", ["x", "y"], (0.05, 6.05), 50, 400, "Vladislavleva et al. (2009)"),
    "pagie-1": ("1/(1 + x^(-4)) + 1/(1 + y^(-4))", ["x", "y"], (-5, 5), 676, 1000, "Pagie and Hogeweg (1997)"),
}

# Feynman equations: (formula, variables, units, target unit, range)
FEYNMAN = {
    "feynman-I.6.20a": ("exp(-theta^2/2)/sqrt(2*pi)", ["theta"], {"theta": "1"}, "1", (1, 3)),
    "feynman-I.12.1": ("mu*Nn", ["mu", "Nn"], {"mu": "1", "Nn": "kg*m/s^2"}, "kg*m/s^2", (1, 5)),
    "feynman-I.12.2": (
        "q1*q2/(4*pi*epsilon*r^2)",
        ["q1", "q2", "epsilon", "r"],
        {"q1": "A*s", "q2": "A*s", "epsilon": "A^2*s^4/(kg*m^3)", "r": "m"},
        "kg*m/s^2",
        (1, 5),
    ),
    "feynman-I.14.3": ("m*g*z", ["m", "g", "z"], {"m": "kg", "g": "m/s^2", "z": "m"}, "kg*m^2/s^2", (1, 5)),
    "feynman-I.14.4": ("k_spring*x^2/2", ["k_spring", "x"], {"k_spring": "kg/s^2", "x": "m"}, "kg*m^2/s^2", (1, 5)),
    "feynman-I.18.4": ("(m1*r1 + m2*r2)/(m1 + m2)", ["m1", "m2", "r1", "r2"], {"m1": "kg", "m2": "kg", "r1": "m", "r2": "m"}, "m", (1, 5)),
    "feynman-I.25.13": ("q/C", ["q", "C"], {"q": "A*s", "C": "A^2*s^4/(kg*m^2)"}, "kg*m^2/(A*s^3)", (1, 5)),
    "feynman-I.29.4": ("omega/c", ["omega", "c"], {"omega": "1/s", "c": "m/s"}, "1/m", (1, 10)),
    "feynman-I.34.27": ("h/(2*pi)*omega", ["h", "omega"], {"h": "kg*m^2/s", "omega": "1/s"}, "kg*m^2/s^2", (1, 5)),
    "feynman-I.39.1": ("3/2*pr*V", ["pr", "V"], {"pr": "kg/(m*s^2)", "V": "m^3"}, "kg*m^2/s^2", (1, 5)),
    "feynman-I.43.31": ("mob*kb*T", ["mob", "kb", "T"], {"mob": "s/kg", "kb": "kg*m^2/(s^2*K)", "T": "K"}, "m^2/s", (1, 5)),
    "feynman-II.3.24": ("Pwr/(4*pi*r^2)", ["Pwr", "r"], {"Pwr": "kg*m^2/s^3", "r": "m"}, "kg/s^3", (1, 5)),
    "feynman-II.8.31": ("epsilon*Ef^2/2", ["epsilon", "Ef"], {"epsilon": "A^2*s^4/(kg*m^3)", "Ef": "kg*m/(A*s^3)"}, "kg/(m*s^2)", (1, 5)),
    "feynman-I.10.7": ("m0/sqrt(1 - v^2/c^2)", ["m0", "v", "c"], {"m0": "kg", "v": "m/s", "c": "m/s"}, "kg", (1, 5)),
    "feynman-I.27.6": ("1/(1/d1 + n/d2)", ["d1", "d2", "n"], {"d1": "m", "d2": "m", "n": "1"}, "m", (1, 5)),
}

PROBLEMS = sorted(list(_SPECS) + list(FEYNMAN) + ["friedman-1", "friedman-2", "friedman-3"])
"""Names accepted by :func:`get_problem`."""


def list_problems(kind: str | None = None) -> list[str]:
    """Names of the problems; ``kind`` filters by prefix (``"nguyen"``, ``"feynman"``, ...)."""
    return [p for p in PROBLEMS if kind is None or p.startswith(kind)]


def get_problem(name: str, noise: float = 0.0, random_state: int | None = 0, n_train: int | None = None) -> Problem:
    """A benchmark problem by name.

    Parameters
    ----------
    noise : float, default=0.0
        Gaussian noise added to the *training* target, with standard deviation
        ``noise`` times the standard deviation of the noise-free target (the noise
        convention of SRBench, La Cava et al., 2021).
    n_train : int, optional
        Override the default number of training samples.
    """
    rng = np.random.default_rng(random_state)
    canon = {k.lower(): k for k in list(_SPECS) + list(FEYNMAN)}
    name = canon.get(name.lower(), name.lower())
    if name.startswith("friedman"):
        from sklearn.datasets import make_friedman1, make_friedman2, make_friedman3

        k = int(name[-1])
        gen = {1: make_friedman1, 2: make_friedman2, 3: make_friedman3}[k]
        n = n_train or 200
        kw = {"n_features": 10} if k == 1 else {}
        Xtr, ytr = gen(n_samples=n, noise=0.0, random_state=random_state, **kw)
        Xte, yte = gen(n_samples=1000, noise=0.0, random_state=None if random_state is None else random_state + 1, **kw)
        truths = {
            1: "10*sin(pi*x0*x1) + 20*(x2 - 0.5)^2 + 10*x3 + 5*x4",
            2: "sqrt(x0^2 + (x1*x2 - 1/(x1*x3))^2)",
            3: "atan((x1*x2 - 1/(x1*x3))/x0)",
        }
        names = [f"x{j}" for j in range(Xtr.shape[1])]
        if noise:
            ytr = ytr + noise * ytr.std() * rng.normal(size=len(ytr))
        return Problem(name, Xtr, ytr, Xte, yte, truths[k], names, {}, "Friedman (1991)")
    if name in FEYNMAN:
        formula, names, units, tunit, (lo, hi) = FEYNMAN[name]
        f = _f(formula, names)
        n = n_train or 500
        Xtr = rng.uniform(lo, hi, size=(n, len(names)))
        Xte = rng.uniform(lo, hi, size=(1000, len(names)))
        if name == "feynman-I.10.7":  # v < c
            for X in (Xtr, Xte):
                X[:, 1] = X[:, 2] * rng.uniform(0.05, 0.9, size=len(X))
        ytr = np.asarray(f(*Xtr.T), float) * np.ones(len(Xtr))
        yte = np.asarray(f(*Xte.T), float) * np.ones(len(Xte))
        if noise:
            ytr = ytr + noise * ytr.std() * rng.normal(size=len(ytr))
        u = dict(units)
        u["__target__"] = tunit
        return Problem(name, Xtr, ytr, Xte, yte, formula, names, u, "Feynman lectures, AI Feynman (Udrescu and Tegmark, 2020)")
    if name not in _SPECS:
        raise ValueError(f"unknown problem {name!r}; see list_problems()")
    formula, names, (lo, hi), ntr, nte, src = _SPECS[name]
    ntr = n_train or ntr
    f = _f(formula, names)
    if name == "pagie-1":
        g = np.linspace(lo, hi, 26)
        G = np.array(np.meshgrid(g, g)).reshape(2, -1).T
        Xtr = G[np.all(G != 0, axis=1)]
    else:
        Xtr = rng.uniform(lo, hi, size=(ntr, len(names)))
    Xte = rng.uniform(lo, hi, size=(nte, len(names)))
    if name == "pagie-1":
        Xte = Xte[np.all(np.abs(Xte) > 0.05, axis=1)]
    with np.errstate(all="ignore"):
        ytr = np.asarray(f(*Xtr.T), float) * np.ones(len(Xtr))
        yte = np.asarray(f(*Xte.T), float) * np.ones(len(Xte))
    if noise:
        ytr = ytr + noise * ytr.std() * rng.normal(size=len(ytr))
    return Problem(name, Xtr, ytr, Xte, yte, formula, names, {}, src)


def make_regression_problem(formula: str, feature_names, ranges=(-1, 1), n_train: int = 200, n_test: int = 500, noise: float = 0.0, random_state=0) -> Problem:
    """A problem from any formula (string over ``feature_names``), sampled uniformly."""
    rng = np.random.default_rng(random_state)
    names = list(feature_names)
    f = _f(formula, names)
    lo, hi = (np.asarray([r[0] for r in ranges]), np.asarray([r[1] for r in ranges])) if np.ndim(ranges) == 2 else ranges
    Xtr = rng.uniform(lo, hi, size=(n_train, len(names)))
    Xte = rng.uniform(lo, hi, size=(n_test, len(names)))
    ytr = np.asarray(f(*Xtr.T), float) * np.ones(n_train)
    yte = np.asarray(f(*Xte.T), float) * np.ones(n_test)
    if noise:
        ytr = ytr + noise * ytr.std() * rng.normal(size=n_train)
    return Problem("custom", Xtr, ytr, Xte, yte, formula, names)


def load_kepler() -> pd.DataFrame:
    """Semi-major axis (AU) and sidereal orbital period (years) of the eight planets.

    Rounded values of the NASA planetary fact sheet; Kepler's third law states
    :math:`T^2\\propto a^3`, i.e. :math:`T = a^{1.5}` in these units.
    """
    data = [
        ("Mercury", 0.387, 0.241),
        ("Venus", 0.723, 0.615),
        ("Earth", 1.000, 1.000),
        ("Mars", 1.524, 1.881),
        ("Jupiter", 5.203, 11.86),
        ("Saturn", 9.537, 29.46),
        ("Uranus", 19.19, 84.01),
        ("Neptune", 30.07, 164.8),
    ]
    return pd.DataFrame(data, columns=["planet", "a", "T"]).set_index("planet")


def make_runaway(n: int = 600, random_state=0, label_noise: float = 0.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Synthetic thermal-runaway data labeled by the Semenov criterion.

    A first-order exothermic reaction in a cooled vessel runs away when the
    Semenov number exceeds :math:`1/e`,

    .. math:: \\Psi = \\frac{\\Delta H\\,k_0\\,c_0\\,V\\,E}{U A\\,R\\,T_0^2}\\,e^{-E/(R T_0)} > e^{-1},

    a classical critical equation of process safety (Semenov, 1928). The
    variables are the coolant temperature ``T0`` (K), the initial concentration
    ``c0`` (mol/m3) and the heat-transfer capacity ``UA`` (W/K); the other
    constants are fixed. Returns the features and labels (1 = runaway).
    """
    rng = np.random.default_rng(random_state)
    T0 = rng.uniform(290, 350, n)
    c0 = rng.uniform(500, 3000, n)
    UA = rng.uniform(50, 500, n)
    dH, k0, V, E, R = 8.0e4, 1.0e9, 0.1, 8.0e4, 8.314
    psi = dH * k0 * c0 * V * E / (UA * R * T0**2) * np.exp(-E / (R * T0))
    y = (psi > math.exp(-1)).astype(int)
    if label_noise:
        flip = rng.random(n) < label_noise
        y[flip] = 1 - y[flip]
    return pd.DataFrame({"T0": T0, "c0": c0, "UA": UA}), y


# ---------------------------------------------------------------------------
# dynamic systems
# ---------------------------------------------------------------------------
def _integrate(f, z0, t):
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda tau, z: f(z), (t[0], t[-1]), z0, t_eval=t, rtol=1e-10, atol=1e-12, method="LSODA")
    return sol.y.T


def lorenz(T: float = 10.0, dt: float = 0.002, sigma=10.0, rho=28.0, beta=8.0 / 3.0, z0=(-8.0, 7.0, 27.0), noise: float = 0.0, random_state=0):
    """Lorenz system :math:`\\dot x=\\sigma(y-x),\\ \\dot y=x(\\rho-z)-y,\\ \\dot z=xy-\\beta z`. Returns ``(t, Z)``."""
    t = np.arange(0, T, dt)
    Z = _integrate(lambda z: [sigma * (z[1] - z[0]), z[0] * (rho - z[2]) - z[1], z[0] * z[1] - beta * z[2]], list(z0), t)
    return t, _noisy(Z, noise, random_state)


def van_der_pol(T: float = 20.0, dt: float = 0.01, mu=1.5, z0=(2.0, 0.0), noise: float = 0.0, random_state=0):
    """Van der Pol oscillator :math:`\\dot x=y,\\ \\dot y=\\mu(1-x^2)y-x`. Returns ``(t, Z)``."""
    t = np.arange(0, T, dt)
    Z = _integrate(lambda z: [z[1], mu * (1 - z[0] ** 2) * z[1] - z[0]], list(z0), t)
    return t, _noisy(Z, noise, random_state)


def lotka_volterra(T: float = 30.0, dt: float = 0.02, a=1.0, b=0.4, c=0.4, d=0.1, z0=(10.0, 5.0), noise: float = 0.0, random_state=0):
    """Predator--prey model :math:`\\dot x=ax-bxy,\\ \\dot y=dxy-cy`. Returns ``(t, Z)``."""
    t = np.arange(0, T, dt)
    Z = _integrate(lambda z: [a * z[0] - b * z[0] * z[1], d * z[0] * z[1] - c * z[1]], list(z0), t)
    return t, _noisy(Z, noise, random_state)


def duffing(T: float = 30.0, dt: float = 0.01, delta=0.2, alpha=-1.0, beta=1.0, z0=(1.0, 0.0), noise: float = 0.0, random_state=0):
    """Unforced Duffing oscillator :math:`\\dot x=y,\\ \\dot y=-\\delta y-\\alpha x-\\beta x^3`. Returns ``(t, Z)``."""
    t = np.arange(0, T, dt)
    Z = _integrate(lambda z: [z[1], -delta * z[1] - alpha * z[0] - beta * z[0] ** 3], list(z0), t)
    return t, _noisy(Z, noise, random_state)


def pendulum(T: float = 20.0, dt: float = 0.01, g_over_l=9.81, damping=0.1, z0=(2.5, 0.0), noise: float = 0.0, random_state=0):
    """Damped pendulum :math:`\\dot\\varphi=\\omega,\\ \\dot\\omega=-(g/l)\\sin\\varphi-c\\,\\omega`. Returns ``(t, Z)``."""
    t = np.arange(0, T, dt)
    Z = _integrate(lambda z: [z[1], -g_over_l * np.sin(z[0]) - damping * z[1]], list(z0), t)
    return t, _noisy(Z, noise, random_state)


def _noisy(Z, noise, random_state):
    if not noise:
        return Z
    rng = np.random.default_rng(random_state)
    return Z + noise * Z.std(0) * rng.normal(size=Z.shape)


def narendra_parthasarathy(T: int = 600, random_state=0, noise: float = 0.0, u=None):
    """NARX benchmark :math:`y(k+1)=\\dfrac{y(k)}{1+y(k)^2}+u(k)^3` (Narendra and Parthasarathy, 1990).

    The input is uniform on :math:`[-1, 1]` unless given. Returns ``(u, y)``.
    """
    rng = np.random.default_rng(random_state)
    u = rng.uniform(-1, 1, T) if u is None else np.asarray(u, float)
    y = np.zeros(len(u))
    for k in range(len(u) - 1):
        y[k + 1] = y[k] / (1 + y[k] ** 2) + u[k] ** 3
    if noise:
        y = y + noise * y.std() * rng.normal(size=len(y))
    return u, y
