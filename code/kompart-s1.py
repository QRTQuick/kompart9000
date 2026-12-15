#!/usr/bin/env python3
"""Calculus Suite (Calc 1 - Calc 3) - kompart-s1 - classic tkinter GUI.

Tabs: Limits | Derivatives | Analysis | Integrals | Integral Applications |
      Series | Differential Equations | Graphs & Newton | Multivariable | Simulations

SymPy      : limits, derivatives, integrals, series, ODEs, exact answers
NumPy      : all numeric work
Matplotlib : 2-D graphs, slope fields, Riemann sums, rotatable 3-D surfaces
             (embedded in tkinter through Figure + TkAgg; pyplot is never used)
"""

import datetime
import re
import time
import traceback
from fractions import Fraction
from math import gcd

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import sympy as sp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

SETTINGS = {"dec": 4, "font": 1.0}
SOFTWARE = "kompart-s1"

# Symbols ---------------------------------------------------------------------
X = sp.Symbol("x", real=True)
Y = sp.Symbol("y", real=True)
N = sp.Symbol("n", integer=True, positive=True)
T = sp.Symbol("t", real=True)
U, V = sp.symbols("u v", real=True)
C1 = sp.Symbol("C1")


def fmt(v, dec=None):
    d = SETTINGS["dec"] if dec is None else dec
    try:
        return f"{float(v):.{d}f}"
    except Exception:
        return str(v)


def fs(size):
    return size * SETTINGS["font"]


def tx(expr):
    return str(expr).replace("**", "^").replace("pi", "π").replace("oo", "∞")


def pi_label(v, _pos=None):
    fr = Fraction(float(v) / np.pi).limit_denominator(12)
    if fr == 0:
        return "0"
    n, d = fr.numerator, fr.denominator
    core = "π" if abs(n) == 1 else f"{abs(n)}π"
    if d != 1:
        core += f"/{d}"
    return ("-" if n < 0 else "") + core


def pick_step(span, steps, max_ticks=14):
    for s in steps:
        if span / s <= max_ticks:
            return s
    return steps[-1]


# =============================================================================
# PARSING / EVALUATION
# =============================================================================
TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)
LOCALS = {
    "x": X, "y": Y, "n": N, "t": T, "u": U, "v": V, "pi": sp.pi, "e": sp.E,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos,
    "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt, "Abs": sp.Abs,
    "abs": sp.Abs, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "oo": sp.oo, "inf": sp.oo, "Infinity": sp.oo,
}


def parse_math(text, var=X, extra=None):
    text = (text or "").strip()
    if not text:
        raise ValueError("Type an expression in x, for example  x^2 - 3x + 2  or  sin(x)*exp(x)")
    local = dict(LOCALS)
    local[var.name] = var
    if extra:
        local.update(extra)
    try:
        return parse_expr(text, local_dict=local, transformations=TRANSFORMS)
    except Exception:
        raise ValueError(f"I couldn't read '{text}'.\nUse x as the variable, e.g.  sin(2x)  or  x^3 - 2x + 1")


def evaluate(expr, xs, var=X):
    xs = np.asarray(xs, dtype=float)
    fn = sp.lambdify(var, expr, "numpy")
    with np.errstate(all="ignore"):
        try:
            ys = np.asarray(fn(xs), dtype=float)
        except Exception:
            raise ValueError("That expression can't be evaluated for real numbers.")
    return np.broadcast_to(ys, xs.shape).copy()


def safe_eval(expr, val, var=X):
    try:
        return float(expr.subs(var, val).evalf())
    except Exception:
        return float("nan")


def numeric_roots(expr, lo, hi, n=4000, var=X):
    xs = np.linspace(lo, hi, n)
    ys = evaluate(expr, xs, var)
    roots = []
    fn = sp.lambdify(var, expr, "numpy")
    for i in range(n - 1):
        y0, y1 = ys[i], ys[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if y0 == 0:
            roots.append(xs[i])
        elif y0 * y1 < 0:
            a, b = xs[i], xs[i + 1]
            for _ in range(60):
                m = (a + b) / 2
                with np.errstate(all="ignore"):
                    ym = float(fn(m))
                if (ym < 0) == (y0 < 0):
                    a = m
                else:
                    b = m
            r = (a + b) / 2
            with np.errstate(all="ignore"):
                if abs(float(fn(r))) < 1e-6:
                    roots.append(r)
    out = []
    for r in roots:
        if not out or abs(r - out[-1]) > 1e-6:
            out.append(r)
    return out


def intervals_from_points(pts, lo, hi):
    pts = sorted([p for p in pts if lo < p < hi])
    edges = [lo] + pts + [hi]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def sign_at(expr, a, b, var=X):
    m = (a + b) / 2
    v = safe_eval(expr, m, var)
    if not np.isfinite(v):
        return "?"
    return "+" if v > 1e-9 else ("-" if v < -1e-9 else "0")


# =============================================================================
# 1. LIMITS & CONTINUITY
# =============================================================================
def compute_limit(expr, a, direction="both"):
    """direction: both | left | right"""
    if direction == "left":
        return sp.limit(expr, X, a, dir="-")
    if direction == "right":
        return sp.limit(expr, X, a, dir="+")
    return sp.limit(expr, X, a)


def limit_table(expr, a, deltas=(0.1, 0.01, 0.001, 0.0001)):
    rows = []
    for d in deltas:
        for sgn, side in ((-1, "left"), (1, "right")):
            v = safe_eval(expr, a + sgn * d)
            rows.append((a + sgn * d, v, side))
    return rows


def continuity_report(expr, a):
    lim = compute_limit(expr, a)
    fa = expr.subs(X, a)
    try:
        fa_s = sp.simplify(fa)
    except Exception:
        fa_s = fa
    lines = [f"f(x) = {tx(expr)}", f"Point: x = {a:g}", "",
             f"lim (x->{a:g}) f(x) = {tx(lim)}"]
    try:
        ll = sp.limit(expr, X, a, dir="-")
        lr = sp.limit(expr, X, a, dir="+")
        lines += [f"  left-hand limit  = {tx(ll)}", f"  right-hand limit = {tx(lr)}"]
    except Exception:
        pass
    lines += [f"f({a:g}) = {tx(fa_s)}"]
    # classification
    def is_finite(v):
        return v is not None and not v.has(sp.oo, -sp.oo, sp.zoo, sp.nan, sp.S.Infinity) if hasattr(v, "has") else False
    lim_fin = False
    try:
        lim_fin = lim.is_finite is True or (lim.is_number and lim != sp.zoo)
    except Exception:
        lim_fin = False
    if lim in (sp.oo, -sp.oo, sp.zoo):
        lines += ["", "Classification: infinite discontinuity (vertical asymptote)."]
    elif lim_fin and fa_s == lim:
        lines += ["", "Classification: CONTINUOUS at this point. (limit = f(a))"]
    elif lim_fin and (fa_s in (sp.zoo, sp.nan) or not _is_number(fa_s)):
        lines += ["", "Classification: removable discontinuity (hole) - limit exists but f(a) is undefined/different."]
    elif lim_fin:
        try:
            if sp.simplify(fa_s - lim) != 0:
                lines += ["", "Classification: removable discontinuity (hole) - limit exists but f(a) differs."]
            else:
                lines += ["", "Classification: CONTINUOUS at this point."]
        except Exception:
            lines += ["", "Classification: check limit vs f(a) above."]
    else:
        lines += ["", "Classification: non-removable discontinuity (jump or essential)."]
    lines += ["", "Definition: f is continuous at a iff lim(x->a) f(x) = f(a) (and both exist)."]
    return lines, lim, fa_s


def _is_number(v):
    try:
        return v.is_number is True
    except Exception:
        return False


# =============================================================================
# 2. DERIVATIVES
# =============================================================================
def derivative_report(expr, x0=None, order=1):
    order = max(1, min(int(order), 6))
    ders = [expr]
    for _ in range(order):
        ders.append(sp.diff(ders[-1], X))
    lines = [f"f(x) = {tx(expr)}"]
    for i, d in enumerate(ders[1:], 1):
        lines.append(f"f{'′' * i} (x) = {tx(sp.simplify(d))}")
    if x0 is not None:
        lines += ["", f"At x = {x0:g}:"]
        for i, d in enumerate(ders):
            v = safe_eval(d, x0)
            lines.append(f"  f{'′' * i}({x0:g}) = {fmt(v)}" if np.isfinite(v) else f"  f{'′' * i}({x0:g}) = undefined")
        m = safe_eval(ders[1], x0)
        if np.isfinite(m):
            b = safe_eval(expr, x0) - m * x0
            lines += ["", f"Tangent line:  y = {fmt(m)}x + {fmt(b)}",
                      f"             i.e. y - {fmt(safe_eval(expr, x0))} = {fmt(m)}(x - {x0:g})",
                      f"Normal line slope = -1/m = {fmt(-1/m) if m != 0 else 'vertical (m=0)'}"]
            lines += ["", f"Linearization: L(x) = f({x0:g}) + f'({x0:g})(x - {x0:g})",
                      f"             = {fmt(safe_eval(expr, x0))} + {fmt(m)}(x - {x0:g})",
                      f"Differential: dy = f'({x0:g}) dx = {fmt(m)} dx"]
    return lines, ders


def implicit_derivative(F):
    """F(x,y)=0 -> dy/dx = -Fx/Fy"""
    Fx = sp.diff(F, X)
    Fy = sp.diff(F, Y)
    if Fy == 0:
        raise ValueError("Fy = 0, so dy/dx cannot be written this way (vertical tangent).")
    dydx = sp.simplify(-Fx / Fy)
    return dydx, Fx, Fy


def logarithmic_derivative(expr):
    """For y = expr, y'/y = (ln|y|)' ; return y' via exp(log) trick simplified."""
    # Use diff of log(abs(expr)) then multiply
    try:
        dlog = sp.diff(sp.log(sp.Abs(expr)), X)
        yp = sp.simplify(expr * dlog)
        return yp, sp.simplify(dlog)
    except Exception:
        return sp.diff(expr, X), None


# =============================================================================
# 3. ANALYSIS (applications of derivatives)
# =============================================================================
def analyze_function(expr, a, b):
    if not a < b:
        raise ValueError("Interval must satisfy a < b.")
    fp = sp.diff(expr, X)
    fpp = sp.diff(fp, X)
    lines = [f"f(x) = {tx(expr)}", f"Interval: [{a:g}, {b:g}]", "",
             f"f'(x) = {tx(sp.simplify(fp))}", f"f''(x) = {tx(sp.simplify(fpp))}", ""]
    # critical points: f'=0 inside (a,b)
    crit = []
    try:
        sols = sp.solve(sp.Eq(fp, 0), X)
        for s in sols:
            try:
                v = float(s.evalf())
                if a < v < b and np.isfinite(v):
                    crit.append(v)
            except Exception:
                pass
    except Exception:
        pass
    if not crit:
        crit = numeric_roots(fp, a, b)
    crit = sorted(set([round(c, 10) for c in crit]))
    lines.append(f"Critical points (f'=0): {', '.join(fmt(c, 4) for c in crit) if crit else 'none inside interval'}")
    # monotonic intervals
    lines.append("")
    lines.append("Monotonicity (sign of f'):")
    for lo, hi in intervals_from_points(crit, a, b):
        s = sign_at(fp, lo, hi)
        word = {"+": "increasing", "-": "decreasing", "0": "constant", "?": "unknown"}[s]
        lines.append(f"  ({fmt(lo, 3)}, {fmt(hi, 3)}): {word}  (f' {s})")
    # classify critical via f'' and sign change
    lines.append("")
    lines.append("Classification of critical points:")
    crit_info = []
    for c in crit:
        fpp_v = safe_eval(fpp, c)
        fv = safe_eval(expr, c)
        if np.isfinite(fpp_v) and fpp_v > 1e-9:
            kind = "local minimum"
        elif np.isfinite(fpp_v) and fpp_v < -1e-9:
            kind = "local maximum"
        else:
            # sign change test
            left = sign_at(fp, max(a, c - 0.01), c) if c > a else "?"
            right = sign_at(fp, c, min(b, c + 0.01)) if c < b else "?"
            if left == "-" and right == "+":
                kind = "local minimum (sign change)"
            elif left == "+" and right == "-":
                kind = "local maximum (sign change)"
            else:
                kind = "saddle / inflection (no extremum)"
        crit_info.append((c, fv, kind))
        lines.append(f"  x = {fmt(c, 4)}: f = {fmt(fv)}  -> {kind}  (f'' = {fmt(fpp_v) if np.isfinite(fpp_v) else 'undef'})")
    # concavity / inflection: f''=0
    infl = []
    try:
        sols2 = sp.solve(sp.Eq(fpp, 0), X)
        for s in sols2:
            try:
                v = float(s.evalf())
                if a < v < b:
                    infl.append(v)
            except Exception:
                pass
    except Exception:
        pass
    if not infl:
        infl = numeric_roots(fpp, a, b)
    infl = sorted(set([round(c, 10) for c in infl]))
    lines.append("")
    lines.append(f"Inflection candidates (f''=0): {', '.join(fmt(c, 4) for c in infl) if infl else 'none'}")
    lines.append("Concavity (sign of f''):")
    for lo, hi in intervals_from_points(infl, a, b):
        s = sign_at(fpp, lo, hi)
        word = {"+": "concave up", "-": "concave down", "0": "linear", "?": "unknown"}[s]
        lines.append(f"  ({fmt(lo, 3)}, {fmt(hi, 3)}): {word}")
    # endpoints + global max/min
    cand = [(a, safe_eval(expr, a)), (b, safe_eval(expr, b))] + [(c, fv) for c, fv, _ in crit_info]
    cand = [(x, y) for x, y in cand if np.isfinite(y)]
    if cand:
        xmax, ymax = max(cand, key=lambda p: p[1])
        xmin, ymin = min(cand, key=lambda p: p[1])
        lines += ["", f"Global maximum on [{a:g},{b:g}]: f({fmt(xmax, 4)}) = {fmt(ymax)}",
                  f"Global minimum on [{a:g},{b:g}]: f({fmt(xmin, 4)}) = {fmt(ymin)}"]
    # asymptotes: vertical where f undefined / denominator zero - numeric scan + sympy poles
    lines.append("")
    lines.append("Asymptotes / singularities (scan):")
    xs = np.linspace(a, b, 2000)
    ys = evaluate(expr, xs)
    poles = []
    for i in range(len(xs) - 1):
        if np.isfinite(ys[i]) and np.isfinite(ys[i + 1]) and abs(ys[i]) < 20 and abs(ys[i + 1]) < 20 and abs(ys[i + 1] - ys[i]) > 5:
            poles.append((xs[i] + xs[i + 1]) / 2)
    # dedupe
    poles_d = []
    for p in poles:
        if not poles_d or abs(p - poles_d[-1]) > 0.05:
            poles_d.append(p)
    if poles_d:
        lines.append(f"  Possible vertical asymptotes near x = {', '.join(fmt(p, 3) for p in poles_d)}")
    else:
        lines.append("  No vertical asymptotes detected in interval.")
    # horizontal asymptote via limits at ends (if interval large, also symbolic)
    try:
        lh = sp.limit(expr, X, sp.oo)
        rh = sp.limit(expr, X, -sp.oo)
        lines.append(f"  lim(x->+oo) f = {tx(lh)},  lim(x->-oo) f = {tx(rh)}")
    except Exception:
        pass
    # roots / intercepts
    roots = numeric_roots(expr, a, b)
    lines.append(f"Roots (x-intercepts) in interval: {', '.join(fmt(r, 4) for r in roots) if roots else 'none'}")
    lines.append(f"y-intercept f(0) = {fmt(safe_eval(expr, 0)) if a <= 0 <= b else 'outside interval'}")
    return lines, {"fp": fp, "fpp": fpp, "crit": crit_info, "infl": infl, "roots": roots, "poles": poles_d}


def newtons_method(expr, x0, lo, hi, tol=1e-10, max_iter=20):
    fp = sp.diff(expr, X)
    x = float(x0)
    rows = []
    for i in range(max_iter):
        fx = safe_eval(expr, x)
        fpx = safe_eval(fp, x)
        rows.append((i, x, fx, fpx))
        if not np.isfinite(fx) or not np.isfinite(fpx) or fpx == 0:
            break
        x_new = x - fx / fpx
        if abs(x_new - x) < tol:
            x = x_new
            rows.append((i + 1, x, safe_eval(expr, x), safe_eval(fp, x)))
            break
        x = x_new
        if not (lo - 5 <= x <= hi + 5):
            break
    return rows, x


# =============================================================================
# 4. INTEGRALS
# =============================================================================
def indefinite_integral(expr):
    F = sp.integrate(expr, X)
    check = sp.simplify(sp.diff(F, X) - expr)
    lines = [f"∫ f(x) dx,  f(x) = {tx(expr)}", "",
             f"Antiderivative: F(x) = {tx(F)} + C",
             f"Check: F'(x) = {tx(sp.simplify(sp.diff(F, X)))}  (difference from f: {tx(check)})"]
    return lines, F


def definite_integral(expr, a, b):
    F = sp.integrate(expr, X)
    val = sp.integrate(expr, (X, a, b))
    try:
        val_s = sp.simplify(val)
    except Exception:
        val_s = val
    try:
        num = float(val.evalf())
    except Exception:
        num = float("nan")
    lines = [f"∫[{a:g} to {b:g}] f(x) dx,  f(x) = {tx(expr)}", "",
             f"Antiderivative: F(x) = {tx(F)}",
             f"F({b:g}) - F({a:g}) = {tx(val_s)}",
             f"Numeric value = {fmt(num, 6)}"]
    if np.isfinite(num) and num < 0:
        lines.append("Note: negative value means area is below the x-axis (signed area).")
    # average value
    if b != a:
        avg = val / (b - a)
        lines += ["", f"Average value = 1/(b-a) * integral = {tx(sp.simplify(avg))} = {fmt(float(avg.evalf()) if avg.is_number else float('nan'), 6)}"]
    return lines, F, val_s


def improper_integral(expr, a, b):
    """b may be oo symbol string handling in caller; here numeric a,b or sp.oo"""
    val = sp.integrate(expr, (X, a, b))
    try:
        val_s = sp.simplify(val)
    except Exception:
        val_s = val
    conv = val_s not in (sp.oo, -sp.oo, sp.zoo, sp.nan) and not (hasattr(val_s, "has") and val_s.has(sp.oo, sp.zoo))
    lines = [f"Improper integral of {tx(expr)} from {a} to {b}", f"Value = {tx(val_s)}",
             "Convergent" if conv else "Divergent (does not exist as a finite number)"]
    return lines, val_s


# =============================================================================
# 5. INTEGRAL APPLICATIONS
# =============================================================================
def area_between(f, g, a, b):
    diff = sp.simplify(f - g)
    # find crossings to report
    crossings = numeric_roots(diff, a, b) if diff != 0 else []
    val = sp.integrate(sp.Abs(diff), (X, a, b)) if False else None
    # integrate piecewise between crossings
    pts = [a] + crossings + [b]
    total = sp.Integer(0)
    parts = []
    for lo, hi in zip(pts[:-1], pts[1:]):
        seg = sp.integrate(diff, (X, lo, hi))
        parts.append((lo, hi, seg))
        total += sp.Abs(seg) if seg.is_number else seg
    # Simpler: numeric total if symbolic messy
    try:
        total_s = sp.simplify(total)
        total_num = float(total_s.evalf())
    except Exception:
        total_s, total_num = total, float("nan")
    lines = [f"Area between f(x) = {tx(f)} and g(x) = {tx(g)} on [{a:g}, {b:g}]", "",
             f"f - g = {tx(diff)}",
             f"Crossings inside: {', '.join(fmt(c, 4) for c in crossings) if crossings else 'none'}",
             f"Area = ∫ |f-g| dx = {tx(total_s)} = {fmt(total_num, 6)}"]
    for lo, hi, seg in parts:
        lines.append(f"  ∫[{fmt(lo,3)} to {fmt(hi,3)}] (f-g) dx = {tx(sp.simplify(seg))}")
    return lines, total_s, crossings


def volume_revolution(f, a, b, method="disk", g=None):
    """disk/washer around x-axis (g=0 or inner radius), shell around y-axis."""
    if method in ("disk", "washer"):
        inner = g if g is not None else sp.Integer(0)
        integrand = sp.pi * (f**2 - inner**2)
        vol = sp.integrate(integrand, (X, a, b))
        lines = [f"Volume ({method}) rotating y=f(x) about x-axis, [{a:g},{b:g}]",
                 f"f(x) = {tx(f)}" + (f", inner g(x) = {tx(g)}" if g is not None else ""),
                 f"V = π ∫ (R^2 - r^2) dx = π ∫ ({tx(f)}^2 - {tx(inner)}^2) dx",
                 f"V = {tx(sp.simplify(vol))} = {fmt(float(vol.evalf()) if vol.is_number else float('nan'), 6)} cubic units"]
        return lines, vol
    if method == "shell":
        # shells around y-axis: 2pi * integral x*f(x) dx from a to b (assumes a>=0)
        integrand = 2 * sp.pi * X * f
        vol = sp.integrate(integrand, (X, a, b))
        lines = [f"Volume (shells) rotating y=f(x) about y-axis, [{a:g},{b:g}]",
                 f"f(x) = {tx(f)}",
                 f"V = 2π ∫ x·f(x) dx = {tx(sp.simplify(vol))} = {fmt(float(vol.evalf()) if vol.is_number else float('nan'), 6)} cubic units",
                 "Note: shell method needs x >= 0 on the interval (radius = x)."]
        return lines, vol
    raise ValueError("Method must be disk, washer or shell.")


def arc_length(f, a, b):
    fp = sp.diff(f, X)
    integrand = sp.sqrt(1 + fp**2)
    L = sp.integrate(integrand, (X, a, b))
    try:
        Ls = sp.simplify(L)
        num = float(L.evalf())
    except Exception:
        Ls, num = L, float("nan")
    lines = [f"Arc length of y=f(x) on [{a:g},{b:g}]", f"f'(x) = {tx(sp.simplify(fp))}",
             f"L = ∫ sqrt(1+(f')^2) dx = {tx(Ls)} = {fmt(num, 6)}"]
    return lines, Ls


def surface_area(f, a, b):
    fp = sp.diff(f, X)
    integrand = 2 * sp.pi * X * sp.sqrt(1 + fp**2)
    S = sp.integrate(integrand, (X, a, b))
    try:
        Ss = sp.simplify(S)
        num = float(S.evalf())
    except Exception:
        Ss, num = S, float("nan")
    lines = [f"Surface area rotating y=f(x) about x-axis, [{a:g},{b:g}]",
             f"S = 2π ∫ x·sqrt(1+(f')^2) dx = {tx(Ss)} = {fmt(num, 6)} square units"]
    return lines, Ss


def centroid_under(f, a, b):
    A = sp.integrate(f, (X, a, b))
    Mx = sp.integrate(X * f, (X, a, b))  # My? naming: xbar uses integral x f / A
    My = sp.integrate(f**2 / 2, (X, a, b))  # moment about x-axis
    try:
        xbar = sp.simplify(Mx / A)
        ybar = sp.simplify(My / A)
        lines = [f"Centroid of region under f(x)={tx(f)} on [{a:g},{b:g}]",
                 f"Area A = {tx(sp.simplify(A))} = {fmt(float(A.evalf()), 6)}",
                 f"x-bar = (1/A)∫ x f(x) dx = {tx(xbar)} = {fmt(float(xbar.evalf()), 6)}",
                 f"y-bar = (1/A)∫ f(x)^2/2 dx = {tx(ybar)} = {fmt(float(ybar.evalf()), 6)}",
                 f"Centroid = ({fmt(float(xbar.evalf()), 4)}, {fmt(float(ybar.evalf()), 4)})"]
    except Exception as e:
        lines = [f"Centroid calculation failed: {e}"]
    return lines


# =============================================================================
# 6. SERIES & SEQUENCES
# =============================================================================
def sequence_report(an_expr):
    terms = []
    for n in range(1, 11):
        v = an_expr.subs(N, n)
        try:
            terms.append(float(v.evalf()))
        except Exception:
            terms.append(float("nan"))
    lim = sp.limit(an_expr, N, sp.oo)
    lines = [f"a_n = {tx(an_expr)}", "", "First terms:"]
    lines += [f"  a_{i} = {fmt(v, 6)}" for i, v in enumerate(terms, 1)]
    lines += ["", f"lim(n->oo) a_n = {tx(lim)}"]
    if lim == 0:
        lines.append("Sequence converges to 0.")
    elif lim in (sp.oo, -sp.oo):
        lines.append("Sequence diverges (unbounded).")
    elif lim.is_number:
        lines.append("Sequence converges to a non-zero limit.")
    else:
        lines.append("Limit does not exist / oscillates.")
    return lines, terms, lim


def series_report(an_expr, upto=10):
    upto = max(1, min(int(upto), 100))
    terms = []
    for n in range(1, upto + 1):
        try:
            terms.append(float(an_expr.subs(N, n).evalf()))
        except Exception:
            terms.append(float("nan"))
    partials = np.cumsum(terms)
    total = sp.summation(an_expr, (N, 1, sp.oo))
    try:
        total_s = sp.simplify(total)
    except Exception:
        total_s = total
    conv = total_s not in (sp.oo, -sp.oo, sp.zoo) and not (hasattr(total_s, "has") and total_s.has(sp.oo, sp.zoo))
    lines = [f"Series: sum(n=1 to oo) a_n,  a_n = {tx(an_expr)}", "",
             f"First {min(upto, 8)} terms: {', '.join(fmt(v, 4) for v in terms[:8])}",
             f"Partial sum S_{upto} = {fmt(partials[-1], 6)}",
             f"SymPy sum to infinity = {tx(total_s)}",
             "Verdict: " + ("CONVERGES" if conv else "DIVERGES / unknown")]
    # Tests
    lines.append("")
    lines.append("Convergence tests:")
    try:
        lim_an = sp.limit(an_expr, N, sp.oo)
        lines.append(f"  Divergence test: lim a_n = {tx(lim_an)}" + (" -> terms do not go to 0, so DIVERGES" if lim_an != 0 else " -> test inconclusive"))
    except Exception:
        pass
    try:
        ratio = sp.limit(sp.Abs(an_expr.subs(N, N + 1) / an_expr), N, sp.oo)
        lines.append(f"  Ratio test: lim |a_(n+1)/a_n| = {tx(ratio)}")
    except Exception:
        pass
    try:
        root = sp.limit(sp.Abs(an_expr)**(1 / N), N, sp.oo)
        lines.append(f"  Root test: lim |a_n|^(1/n) = {tx(root)}")
    except Exception:
        pass
    # p-series / geometric recognition hints
    if an_expr == 1 / N**sp.Symbol("p", positive=True) if False else False:
        pass
    lines.append("  Remember: p-series sum 1/n^p converges iff p>1; geometric sum r^n converges iff |r|<1.")
    return lines, terms, partials, total_s


def taylor_report(expr, center, degree, x_eval=None):
    degree = max(1, min(int(degree), 12))
    poly = sp.series(expr, X, center, degree + 1).removeO()
    poly = sp.expand(poly)
    lines = [f"Taylor polynomial of f(x) = {tx(expr)} about x = {center:g}, degree {degree}", "",
             f"P_{degree}(x) = {tx(poly)}"]
    if x_eval is not None:
        fv = safe_eval(expr, x_eval)
        pv = safe_eval(poly, x_eval)
        lines += ["", f"At x = {x_eval:g}: f = {fmt(fv, 6)},  P = {fmt(pv, 6)},  error = {fmt(abs(fv - pv), 6)}"]
    # derivatives used
    lines.append("")
    lines.append("Derivatives at center:")
    d = expr
    for i in range(degree + 1):
        if i == 0:
            v = safe_eval(expr, center)
            lines.append(f"  f({center:g}) = {fmt(v)}")
        else:
            d = sp.diff(d, X)
            lines.append(f"  f{'′'*i}({center:g}) = {fmt(safe_eval(d, center))}")
    return lines, poly


def radius_of_convergence(an_expr):
    """For sum a_n (x-c)^n : R = 1 / lim |a_(n+1)/a_n|"""
    try:
        ratio = sp.limit(sp.Abs(an_expr.subs(N, N + 1) / an_expr), N, sp.oo)
        R = sp.simplify(1 / ratio) if ratio != 0 else sp.oo
        return ratio, R
    except Exception:
        return None, None


# =============================================================================
# 7. DIFFERENTIAL EQUATIONS
# =============================================================================
def solve_ode(f_xy, x0=None, y0=None):
    """f_xy is expr in X,Y meaning dy/dx = f(x,y). Returns (lines, sol_expr_or_None, yfunc)"""
    yfun = sp.Function("y")
    yx = yfun(X)
    ode = sp.Eq(sp.Derivative(yx, X), f_xy.subs({X: X, Y: yx}))
    lines = [f"dy/dx = {tx(f_xy)}", f"ODE: {tx(ode)}", ""]
    sol = None
    try:
        sols = sp.dsolve(ode, yx)
        sol = sols
        lines.append(f"General solution: {tx(sols)}")
        if x0 is not None and y0 is not None:
            try:
                sol_ivp = sp.dsolve(ode, yx, ics={yx.subs(X, x0): y0})
                sol = sol_ivp
                lines.append(f"With y({x0:g}) = {y0:g}: {tx(sol_ivp)}")
            except Exception as e:
                lines.append(f"Could not apply initial condition: {e}")
    except Exception as e:
        lines.append(f"SymPy could not solve this ODE in closed form: {e}")
        lines.append("Try separable / linear forms, or use Euler / slope field numerically.")
    # separable check: f = g(x)*h(y) ?
    lines.append("")
    lines.append("Separable check: dy/dx = f(x,y). If f = g(x)·h(y), then ∫ dy/h(y) = ∫ g(x) dx.")
    return lines, sol


def euler_method(f_xy, x0, y0, x_end, h):
    if h == 0:
        raise ValueError("Step h cannot be 0.")
    fn = sp.lambdify((X, Y), f_xy, "numpy")
    xs, ys = [float(x0)], [float(y0)]
    x, y = float(x0), float(y0)
    steps = int(abs(x_end - x0) / abs(h)) + 1
    for _ in range(min(steps, 10000)):
        if (h > 0 and x >= x_end) or (h < 0 and x <= x_end):
            break
        with np.errstate(all="ignore"):
            dydx = float(fn(x, y))
        if not np.isfinite(dydx):
            break
        y = y + h * dydx
        x = x + h
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def logistic_solution(r, K, y0, t):
    # y = K / (1 + A e^{-rt}), A=(K-y0)/y0
    if y0 == 0:
        return np.zeros_like(np.asarray(t, float))
    A = (K - y0) / y0
    return K / (1 + A * np.exp(-r * np.asarray(t, float)))


# =============================================================================
# 8. MULTIVARIABLE
# =============================================================================
def multivariable_report(f_xy, x0=None, y0=None):
    fx = sp.diff(f_xy, X)
    fy = sp.diff(f_xy, Y)
    lines = [f"f(x,y) = {tx(f_xy)}", "",
             f"fx = {tx(sp.simplify(fx))}", f"fy = {tx(sp.simplify(fy))}"]
    if x0 is not None and y0 is not None:
        fxv, fyv, fv = safe_eval(fx, x0), safe_eval(fy, x0, Y) if False else None, None
        # evaluate both at point properly
        fxv = float(fx.subs({X: x0, Y: y0}).evalf())
        fyv = float(fy.subs({X: x0, Y: y0}).evalf())
        fv = float(f_xy.subs({X: x0, Y: y0}).evalf())
        grad_norm = np.hypot(fxv, fyv)
        lines += ["", f"At ({x0:g}, {y0:g}): f = {fmt(fv)},  fx = {fmt(fxv)},  fy = {fmt(fyv)}",
                  f"Gradient ∇f = ({fmt(fxv)}, {fmt(fyv)}),  |∇f| = {fmt(grad_norm)}",
                  f"Direction of steepest ascent: ({fmt(fxv/grad_norm) if grad_norm else 0}, {fmt(fyv/grad_norm) if grad_norm else 0})",
                  f"Tangent plane: z = {fmt(fv)} + {fmt(fxv)}(x - {x0:g}) + {fmt(fyv)}(y - {y0:g})",
                  f"             = {fmt(fxv)}x + {fmt(fyv)}y + {fmt(fv - fxv*x0 - fyv*y0)}",
                  f"Directional derivative in direction (1,0): {fmt(fxv)},  (0,1): {fmt(fyv)}"]
    return lines, fx, fy


def critical_points_2d(f_xy):
    fx = sp.diff(f_xy, X)
    fy = sp.diff(f_xy, Y)
    try:
        sols = sp.solve([sp.Eq(fx, 0), sp.Eq(fy, 0)], (X, Y), dict=True)
    except Exception:
        sols = []
    fxx = sp.diff(fx, X)
    fyy = sp.diff(fy, Y)
    fxy = sp.diff(fx, Y)
    lines = [f"f(x,y) = {tx(f_xy)}", f"fx = {tx(sp.simplify(fx))}", f"fy = {tx(sp.simplify(fy))}", "",
             f"fxx = {tx(sp.simplify(fxx))},  fyy = {tx(sp.simplify(fyy))},  fxy = {tx(sp.simplify(fxy))}", "",
             f"Critical points (fx=fy=0): {len(sols)} found"]
    for s in sols:
        try:
            xv, yv = float(s[X].evalf()), float(s[Y].evalf())
            fv = float(f_xy.subs({X: xv, Y: yv}).evalf())
            D = float((fxx * fyy - fxy**2).subs({X: xv, Y: yv}).evalf())
            fxxv = float(fxx.subs({X: xv, Y: yv}).evalf())
            if D > 0 and fxxv > 0:
                kind = "local minimum"
            elif D > 0 and fxxv < 0:
                kind = "local maximum"
            elif D < 0:
                kind = "saddle point"
            else:
                kind = "inconclusive (D=0)"
            lines.append(f"  ({fmt(xv, 4)}, {fmt(yv, 4)}): f = {fmt(fv)},  D = fxx·fyy - fxy^2 = {fmt(D)} -> {kind}")
        except Exception:
            lines.append(f"  {s}")
    if not sols:
        lines.append("  (SymPy found none - try a simpler function.)")
    return lines


def double_integral(f_xy, a, b, c, d):
    inner = sp.integrate(f_xy, (X, a, b))
    val = sp.integrate(inner, (Y, c, d))
    try:
        vs = sp.simplify(val)
        num = float(val.evalf())
    except Exception:
        vs, num = val, float("nan")
    lines = [f"Double integral over rectangle [{a:g},{b:g}] x [{c:g},{d:g}]",
             f"f(x,y) = {tx(f_xy)}",
             f"∫∫ f dA = ∫[{c:g} to {d:g}] ( ∫[{a:g} to {b:g}] f dx ) dy = {tx(vs)} = {fmt(num, 6)}"]
    return lines, vs


def lagrange(f_xy, g_xy, cval):
    lam = sp.Symbol("lambda", real=True)
    fx, fy = sp.diff(f_xy, X), sp.diff(f_xy, Y)
    gx, gy = sp.diff(g_xy, X), sp.diff(g_xy, Y)
    eqs = [sp.Eq(fx, lam * gx), sp.Eq(fy, lam * gy), sp.Eq(g_xy, cval)]
    lines = [f"Maximize/minimize f(x,y) = {tx(f_xy)} subject to g(x,y) = {tx(g_xy)} = {cval:g}", "",
             f"System: fx = λ gx,  fy = λ gy,  g = {cval:g}", ""]
    try:
        sols = sp.solve(eqs, (X, Y, lam), dict=True)
        lines.append(f"Solutions found: {len(sols)}")
        for s in sols:
            try:
                xv, yv = float(s[X].evalf()), float(s[Y].evalf())
                fv = float(f_xy.subs({X: xv, Y: yv}).evalf())
                lines.append(f"  (x,y) = ({fmt(xv, 4)}, {fmt(yv, 4)}),  f = {fmt(fv)},  λ = {tx(s[lam])}")
            except Exception:
                lines.append(f"  {s}")
    except Exception as e:
        lines.append(f"Could not solve Lagrange system: {e}")
    return lines


# =============================================================================
# DRAWING HELPERS (2-D)
# =============================================================================
def label(ax, x, y, text, size=13, **kw):
    ax.text(x, y, text, fontsize=fs(size), fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.92), **kw)


def plot_function(ax, expr, lo, hi, color="tab:blue", lw=3, n=1200, var=X, label_text=None):
    xs = np.linspace(lo, hi, n)
    with np.errstate(all="ignore"):
        ys = evaluate(expr, xs, var)
    # mask wild values for clean plot
    finite = np.isfinite(ys)
    if finite.any():
        med = np.nanmedian(np.abs(ys[finite])) if finite.any() else 1
        lim = max(10 * (med if med > 0 else 1), 10)
        ys_plot = np.where(np.abs(ys) > lim, np.nan, ys)
    else:
        ys_plot = ys
    ax.plot(xs, ys_plot, color=color, lw=lw, label=label_text)
    return xs, ys


def shade_area(ax, expr, a, b, color="tab:blue", alpha=0.3, var=X):
    xs = np.linspace(a, b, 800)
    ys = evaluate(expr, xs, var)
    ax.fill_between(xs, ys, 0, where=np.isfinite(ys), color=color, alpha=alpha)
    ax.plot(xs, ys, color=color, lw=2.5)


def draw_slope_field(ax, f_xy, xlim, ylim, nx=18, ny=14):
    fn = sp.lambdify((X, Y), f_xy, "numpy")
    xs = np.linspace(xlim[0], xlim[1], nx)
    ys = np.linspace(ylim[0], ylim[1], ny)
    dx = (xlim[1] - xlim[0]) / nx
    dy = (ylim[1] - ylim[0]) / ny
    for x in xs:
        for y in ys:
            with np.errstate(all="ignore"):
                slope = float(fn(x, y))
            if not np.isfinite(slope):
                continue
            length = 0.4 * min(dx, dy)
            ang = np.arctan(slope)
            ax.plot([x - length * np.cos(ang), x + length * np.cos(ang)],
                    [y - length * np.sin(ang), y + length * np.sin(ang)], color="0.5", lw=1)


def fit3(ax, pts, pad=0.1):
    ax.computed_zorder = False
    p = np.asarray(pts, float)
    lo, hi = p.min(0), p.max(0)
    span = np.maximum(hi - lo, 1e-6)
    m = span.max()
    lo = lo - pad * m
    hi = hi + pad * m
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-6)))
    ax.view_init(elev=22, azim=-62)
    ax.set_xlabel("x", fontsize=fs(11))
    ax.set_ylabel("y", fontsize=fs(11))
    ax.set_zlabel("z", fontsize=fs(11))


def poly3(ax, faces, color, alpha=0.9, edge="k", lw=1.0, zorder=1):
    pc = Poly3DCollection(faces, facecolors=color, edgecolors=edge, linewidths=lw, alpha=alpha)
    pc.set_zorder(zorder)
    ax.add_collection3d(pc)
    return pc


# =============================================================================
# SIMULATIONS
# =============================================================================
class Sim:
    name = ""
    params = []
    realtime = True

    def check(self, p):
        pass

    def duration(self, p):
        raise NotImplementedError

    def setup(self, fig, p):
        raise NotImplementedError

    def update(self, t):
        raise NotImplementedError

    def summary(self, p):
        return ""

    def label(self, t):
        return f"t = {t:.2f} s"

    def clock_time(self, p):
        return None


class NewtonSim(Sim):
    name = "Newton's method (root finding)"
    params = [("x0", "Initial guess x0", 1.0), ("iters", "Iterations to show", 8)]

    def check(self, p):
        if p["iters"] < 1:
            raise ValueError("Iterations must be at least 1.")

    def duration(self, p):
        return float(p["iters"])

    def setup(self, fig, p):
        self.p = p
        # expression is fixed demo? Use global from tab via attribute set before setup
        expr = getattr(self, "expr", X**3 - 2*X - 5)
        self.expr = expr
        fp = sp.diff(expr, X)
        ax = self.ax = fig.add_subplot(111)
        lo, hi = -3, 3
        xs = np.linspace(lo, hi, 800)
        ys = evaluate(expr, xs)
        ys = np.where(np.abs(ys) > 20, np.nan, ys)
        ax.plot(xs, ys, color="tab:blue", lw=3, label=f"f(x) = {tx(expr)}")
        ax.axhline(0, color="k", lw=1)
        ax.axvline(0, color="0.6", lw=1)
        ax.grid(alpha=0.3)
        # precompute iterates
        rows, root = newtons_method(expr, p["x0"], lo, hi, max_iter=int(p["iters"]) + 1)
        self.rows = rows
        self.root = root
        self.tangent, = ax.plot([], [], color="tab:red", lw=2.5)
        self.pt, = ax.plot([], [], "o", color="tab:red", ms=13, mec="k")
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace",
                           bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax.set_xlim(lo, hi)
        ax.set_ylim(-8, 8)
        ax.set_xlabel("x", fontsize=fs(12))
        ax.set_ylabel("f(x)", fontsize=fs(12))
        ax.legend(fontsize=fs(10))
        ax.set_title("Newton's method: x_{n+1} = x_n - f(x_n)/f'(x_n)", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        i = min(int(t), len(self.rows) - 1)
        _, x, fx, fpx = self.rows[i]
        expr, fp = self.expr, sp.diff(self.expr, X)
        if np.isfinite(fx) and np.isfinite(fpx) and fpx != 0:
            xs = np.linspace(x - 1.2, x + 1.2, 100)
            ys = fx + fpx * (xs - x)
            self.tangent.set_data(xs, ys)
        self.pt.set_data([x], [fx if np.isfinite(fx) else 0])
        self.txt.set_text(f"iteration {i}\nx = {x:.6f}\nf(x) = {fx:.6f}\nf'(x) = {fpx:.4f}\nnext x = {x - fx/fpx if fpx else 0:.6f}")

    def summary(self, p):
        lines = ["Newton iteration table (n, x_n, f(x_n), f'(x_n)):"]
        for i, x, fx, fpx in self.rows:
            lines.append(f"  {i}: x={fmt(x,6)}  f={fmt(fx,6)}  f'={fmt(fpx,4)}")
        lines.append(f"Root approx = {fmt(self.root, 8)}")
        return "\n".join(lines)


class RiemannSim(Sim):
    name = "Riemann sums (integral as area)"
    realtime = False
    params = [("a", "Left endpoint a", 0), ("b", "Right endpoint b", 3), ("nmax", "Max rectangles", 40)]

    def check(self, p):
        if not p["a"] < p["b"] or p["nmax"] < 1:
            raise ValueError("Need a < b and nmax >= 1.")

    def duration(self, p):
        return 12.0

    def setup(self, fig, p):
        self.p = p
        expr = getattr(self, "expr", X**2)
        self.expr = expr
        a, b = p["a"], p["b"]
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})
        xs = np.linspace(a, b, 800)
        ys = evaluate(expr, xs)
        ax1.plot(xs, ys, color="tab:blue", lw=3)
        ax1.fill_between(xs, ys, 0, color="tab:blue", alpha=0.15)
        self.rects = []
        self.ax1 = ax1
        ax1.set_xlim(a, b)
        ax1.set_ylim(min(0, np.nanmin(ys) * 1.1), max(ys) * 1.15 + 0.5)
        ax1.set_title("Rectangles under f", fontsize=fs(14), fontweight="bold")
        ax1.grid(alpha=0.3)
        # exact integral
        exact = float(sp.integrate(expr, (X, a, b)).evalf())
        self.exact = exact
        ns = np.arange(1, int(p["nmax"]) + 1)
        left = []
        for n in ns:
            dx = (b - a) / n
            left.append(sum(safe_eval(expr, a + i * dx) * dx for i in range(n)))
        self.ns, self.left = ns, np.array(left)
        ax2.plot(ns, left, "o-", color="tab:red", lw=2, label="left sum")
        ax2.axhline(exact, color="tab:green", ls="--", lw=2, label=f"exact {exact:.4f}")
        self.mark, = ax2.plot([], [], "o", color="k", ms=12)
        ax2.set_xlabel("n rectangles", fontsize=fs(12))
        ax2.set_ylabel("left Riemann sum", fontsize=fs(12))
        ax2.legend(fontsize=fs(10))
        ax2.grid(alpha=0.3)
        ax2.set_title("Sum -> integral as n grows", fontsize=fs(14), fontweight="bold")
        self.txt = ax1.text(0.02, 0.97, "", transform=ax1.transAxes, va="top", fontsize=fs(11), family="monospace",
                            bbox=dict(fc="white", ec="0.6", alpha=0.9))

    def update(self, t):
        frac = t / self.duration(self.p)
        n = max(1, int(round(1 + frac * (self.p["nmax"] - 1))))
        a, b = self.p["a"], self.p["b"]
        dx = (b - a) / n
        for r in self.rects:
            r.remove()
        self.rects = []
        total = 0
        for i in range(n):
            x = a + i * dx
            h = safe_eval(self.expr, x)
            total += h * dx
            self.rects.append(Rectangle((x, 0), dx, h, facecolor="tab:orange", edgecolor="k", alpha=0.6))
            self.ax1.add_patch(self.rects[-1])
        self.mark.set_data([n], [total])
        self.txt.set_text(f"n = {n}\nleft sum = {total:.5f}\nexact = {self.exact:.5f}\nerror = {abs(total-self.exact):.5f}")

    def summary(self, p):
        return f"Exact integral = {fmt(self.exact, 6)}\nLeft sums approach it as n -> infinity.\nRight/midpoint/trapezoid converge faster (error ~ 1/n or 1/n^2)."


class TaylorSim(Sim):
    name = "Taylor polynomials (approximation)"
    realtime = False
    params = [("center", "Center a", 0), ("degmax", "Max degree", 10), ("xeval", "Evaluate at x", 1.0)]

    def check(self, p):
        if p["degmax"] < 1:
            raise ValueError("Degree must be at least 1.")

    def duration(self, p):
        return 12.0

    def setup(self, fig, p):
        self.p = p
        expr = getattr(self, "expr", sp.exp(X))
        self.expr = expr
        a, degmax, xe = p["center"], int(p["degmax"]), p["xeval"]
        ax = self.ax = fig.add_subplot(111)
        lo, hi = min(a, xe) - 1.5, max(a, xe) + 1.5
        xs = np.linspace(lo, hi, 800)
        ys = evaluate(expr, xs)
        ys = np.where(np.abs(ys) > 30, np.nan, ys)
        ax.plot(xs, ys, color="tab:blue", lw=3, label=f"f(x) = {tx(expr)}")
        ax.axhline(0, color="k", lw=1)
        ax.grid(alpha=0.3)
        self.polys = []
        self.errs = []
        for d in range(degmax + 1):
            poly = sp.series(expr, X, a, d + 1).removeO()
            self.polys.append(poly)
            pv = safe_eval(poly, xe)
            fv = safe_eval(expr, xe)
            self.errs.append(abs(fv - pv))
        self.poly_line, = ax.plot([], [], color="tab:red", lw=2.5, label="Taylor polynomial")
        self.pt, = ax.plot([], [], "o", color="k", ms=10)
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace",
                           bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax.set_xlim(lo, hi)
        ax.set_ylim(-2, max(5, np.nanmax(ys) * 1.1) if np.isfinite(np.nanmax(ys)) else 5)
        ax.legend(fontsize=fs(10))
        ax.set_title("Taylor polynomials get closer near the center", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        frac = t / self.duration(self.p)
        d = min(int(round(frac * (self.p["degmax"]))), len(self.polys) - 1)
        poly = self.polys[d]
        xs = np.linspace(self.ax.get_xlim()[0], self.ax.get_xlim()[1], 600)
        ys = evaluate(poly, xs)
        ys = np.where(np.abs(ys) > 30, np.nan, ys)
        self.poly_line.set_data(xs, ys)
        xe = self.p["xeval"]
        self.pt.set_data([xe], [safe_eval(self.expr, xe)])
        self.txt.set_text(f"degree {d}\nP({xe:g}) = {safe_eval(poly, xe):.6f}\nf({xe:g}) = {safe_eval(self.expr, xe):.6f}\nerror = {self.errs[d]:.6f}")

    def summary(self, p):
        return f"At x={p['xeval']:g}, errors by degree: " + ", ".join(f"{i}:{fmt(e,4)}" for i, e in enumerate(self.errs))


class EulerSim(Sim):
    name = "Euler's method (ODE approximation)"
    realtime = False
    params = [("x0", "Start x0", 0), ("y0", "Start y0", 1), ("xend", "End x", 2), ("h", "Step h", 0.2)]

    def check(self, p):
        if p["h"] == 0 or p["xend"] == p["x0"]:
            raise ValueError("h != 0 and xend != x0.")

    def duration(self, p):
        return 10.0

    def setup(self, fig, p):
        self.p = p
        f_xy = getattr(self, "f_xy", Y)  # dy/dx = y
        self.f_xy = f_xy
        ax = self.ax = fig.add_subplot(111)
        xs_e, ys_e = euler_method(f_xy, p["x0"], p["y0"], p["xend"], p["h"])
        self.xs_e, self.ys_e = xs_e, ys_e
        ax.plot(xs_e, ys_e, "o-", color="tab:red", lw=2, label="Euler polygon")
        # true solution if known via dsolve
        try:
            yfun = sp.Function("y")
            sol = sp.dsolve(sp.Eq(sp.Derivative(yfun(X), X), f_xy.subs({X: X, Y: yfun(X)})), yfun(X), ics={yfun(p["x0"]): p["y0"]})
            rhs = sol.rhs
            xs = np.linspace(p["x0"], p["xend"], 400)
            ys = evaluate(rhs, xs)
            ax.plot(xs, ys, color="tab:blue", lw=3, label="true solution")
            self.true = (xs, ys)
        except Exception:
            self.true = None
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_xlabel("x", fontsize=fs(12))
        ax.set_ylabel("y", fontsize=fs(12))
        ax.set_title("Euler: y_{n+1} = y_n + h·f(x_n, y_n)  (smaller h = better)", fontsize=fs(13), fontweight="bold")
        self.pt, = ax.plot([], [], "o", color="k", ms=12)
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace",
                           bbox=dict(fc="white", ec="0.6", alpha=0.9))

    def update(self, t):
        frac = t / self.duration(self.p)
        i = max(1, int(round(frac * (len(self.xs_e) - 1))))
        self.pt.set_data([self.xs_e[i]], [self.ys_e[i]])
        self.txt.set_text(f"step {i}/{len(self.xs_e)-1}\nx = {self.xs_e[i]:.3f}\ny (Euler) = {self.ys_e[i]:.5f}")

    def summary(self, p):
        return f"Euler with h={p['h']:g} gives {len(self.xs_e)} points.\nHalve h to roughly halve the error (first-order method)."


class SecantSim(Sim):
    name = "Derivative as limit of secants"
    realtime = False
    params = [("x0", "Point x0", 1.0), ("h0", "Starting h", 1.0)]

    def check(self, p):
        if p["h0"] <= 0:
            raise ValueError("h0 must be positive.")

    def duration(self, p):
        return 12.0

    def setup(self, fig, p):
        self.p = p
        expr = getattr(self, "expr", X**2)
        self.expr = expr
        x0 = p["x0"]
        ax = self.ax = fig.add_subplot(111)
        xs = np.linspace(x0 - 2, x0 + 2.5, 800)
        ys = evaluate(expr, xs)
        ax.plot(xs, ys, color="tab:blue", lw=3, label=f"f(x) = {tx(expr)}")
        ax.grid(alpha=0.3)
        self.secant, = ax.plot([], [], color="tab:red", lw=2.5, label="secant")
        self.tangent, = ax.plot([], [], color="tab:green", lw=2.5, ls="--", label="tangent (limit)")
        fp = sp.diff(expr, X)
        m = safe_eval(fp, x0)
        b = safe_eval(expr, x0) - m * x0
        ax.plot(xs, m * xs + b, color="tab:green", lw=2, ls="--")
        self.p0, = ax.plot([x0], [safe_eval(expr, x0)], "o", color="k", ms=11)
        self.p1, = ax.plot([], [], "o", color="tab:red", ms=11)
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace",
                           bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax.legend(fontsize=fs(10))
        ax.set_title("As h -> 0, secant slope -> f'(x0)", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        frac = t / self.duration(self.p)
        h = self.p["h0"] * (0.01 ** frac)  # h0 -> h0/100
        x0 = self.p["x0"]
        y0, y1 = safe_eval(self.expr, x0), safe_eval(self.expr, x0 + h)
        slope = (y1 - y0) / h
        xs = np.linspace(x0 - 1, x0 + h + 1, 100)
        self.secant.set_data(xs, y0 + slope * (xs - x0))
        self.p1.set_data([x0 + h], [y1])
        self.txt.set_text(f"h = {h:.6f}\nsecant slope = {slope:.6f}\nf'(x0) = {safe_eval(sp.diff(self.expr, X), x0):.6f}\nerror = {abs(slope - safe_eval(sp.diff(self.expr, X), x0)):.6f}")

    def summary(self, p):
        fp = sp.diff(self.expr, X)
        return f"f'({p['x0']:g}) = {fmt(safe_eval(fp, p['x0']), 6)}\nDefinition: f'(x0) = lim(h->0) [f(x0+h)-f(x0)]/h"


class LogisticSim(Sim):
    name = "Logistic growth (dy/dt = r y (1 - y/K))"
    realtime = False
    params = [("r", "Growth rate r", 0.5), ("K", "Carrying capacity K", 100), ("y0", "Initial population y0", 10)]

    def check(self, p):
        if p["r"] <= 0 or p["K"] <= 0 or p["y0"] < 0:
            raise ValueError("r>0, K>0, y0>=0.")

    def duration(self, p):
        return 12.0

    def setup(self, fig, p):
        self.p = p
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})
        t = np.linspace(0, 12, 600)
        y = logistic_solution(p["r"], p["K"], p["y0"], t)
        ax1.plot(t, y, color="tab:blue", lw=3, label="population")
        ax1.axhline(p["K"], color="tab:red", ls="--", lw=2, label=f"K = {p['K']:g}")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=fs(10))
        ax1.set_xlabel("time", fontsize=fs(12))
        ax1.set_ylabel("population", fontsize=fs(12))
        ax1.set_title("Logistic growth", fontsize=fs(14), fontweight="bold")
        # slope vs y: dy/dt = r y (1-y/K)
        yy = np.linspace(0, p["K"] * 1.1, 400)
        ax2.plot(yy, p["r"] * yy * (1 - yy / p["K"]), color="tab:green", lw=3)
        ax2.axhline(0, color="k", lw=1)
        ax2.grid(alpha=0.3)
        ax2.set_xlabel("y (population)", fontsize=fs(12))
        ax2.set_ylabel("dy/dt", fontsize=fs(12))
        ax2.set_title("Growth rate vs population", fontsize=fs(14), fontweight="bold")
        self.pt, = ax1.plot([], [], "o", color="tab:red", ms=12)
        self.txt = ax1.text(0.02, 0.97, "", transform=ax1.transAxes, va="top", fontsize=fs(11), family="monospace",
                            bbox=dict(fc="white", ec="0.6", alpha=0.9))
        self.t_arr, self.y_arr = t, y

    def update(self, t):
        frac = t / self.duration(self.p)
        idx = min(int(frac * (len(self.t_arr) - 1)), len(self.t_arr) - 1)
        self.pt.set_data([self.t_arr[idx]], [self.y_arr[idx]])
        self.txt.set_text(f"t = {self.t_arr[idx]:.2f}\ny = {self.y_arr[idx]:.2f}\ndy/dt = {self.p['r']*self.y_arr[idx]*(1-self.y_arr[idx]/self.p['K']):.3f}")

    def summary(self, p):
        return f"Solution: y(t) = K / (1 + A e^(-rt)), A = (K-y0)/y0 = {fmt((p['K']-p['y0'])/p['y0'] if p['y0'] else 0, 4)}\nInflection at y=K/2, fastest growth there."


SIMS = [NewtonSim, RiemannSim, TaylorSim, EulerSim, SecantSim, LogisticSim]


# =============================================================================
# GUI WIDGETS
# =============================================================================
class Form:
    def __init__(self, parent, fields, width=14, on_enter=None):
        self.frame = tk.Frame(parent)
        self.fields = fields
        self.vars, self.labels = {}, {}
        for row, (key, text, _default) in enumerate(fields):
            tk.Label(self.frame, text=text, anchor="w").grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            entry = tk.Entry(self.frame, textvariable=var, width=width)
            entry.grid(row=row, column=1, padx=(8, 0), pady=2)
            if on_enter:
                entry.bind("<Return>", lambda _e: on_enter())
            self.vars[key] = var
            self.labels[key] = text.rstrip(":")
        self.reset()

    def reset(self):
        for key, _text, default in self.fields:
            self.vars[key].set("" if default is None else f"{default:g}" if isinstance(default, (int, float)) else str(default))

    def get(self, key):
        text = self.vars[key].get().strip()
        if text == "":
            return None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"'{self.labels[key]}' must be a number.")
        if not np.isfinite(value):
            raise ValueError(f"'{self.labels[key]}' must be a finite number.")
        return value

    def get_text(self, key):
        return self.vars[key].get().strip()

    def set(self, key, value):
        self.vars[key].set(f"{value:g}" if isinstance(value, (int, float)) else str(value))


class Plot:
    def __init__(self, parent):
        self.fig = Figure(figsize=(7, 6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def ax(self, three_d=False):
        self.fig.clear()
        return self.fig.add_subplot(111, projection="3d") if three_d else self.fig.add_subplot(111)

    def draw(self):
        self.canvas.draw_idle()

    def save(self, path):
        self.fig.savefig(path, dpi=150, bbox_inches="tight")

    def message(self, text):
        ax = self.ax()
        ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=fs(15), color="gray", transform=ax.transAxes)
        ax.axis("off")
        self.draw()


class Tab:
    title = "Tab"
    hint = "Enter values and press Solve."

    def __init__(self, app, notebook):
        self.app = app
        self.forms = []
        # animation state (used by every graph tab; Simulations has its own)
        self.anim_id = None
        self.anim_running = False
        self.anim_t = 0.0
        self.anim_dur = 12.0
        self.anim_draw = None
        self.anim_last = 0.0
        self.anim_play_btn = None
        self.anim_loop = None
        self.anim_speed = None
        self.anim_status = None
        self.frame = tk.Frame(notebook)
        self.left = tk.Frame(self.frame, padx=10, pady=8)
        self.left.pack(side=tk.LEFT, fill=tk.Y)
        right = tk.Frame(self.frame)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.plot = Plot(right)
        self.build(self.left)
        self.out = tk.Text(self.left, width=52, height=13, font=("Courier", 10), wrap="word")
        self.out.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.plot.message(self.hint)

    def build(self, parent):
        raise NotImplementedError

    def add_form(self, parent, fields, **kw):
        form = Form(parent, fields, **kw)
        form.frame.pack(anchor="w")
        self.forms.append(form)
        return form

    def buttons(self, parent, items):
        row = tk.Frame(parent)
        row.pack(anchor="w", pady=8)
        for text, fn in items:
            tk.Button(row, text=text, width=12, command=self.cmd(fn)).pack(side=tk.LEFT, padx=(0, 6))
        return row

    # -- animation ------------------------------------------------------
    def add_anim_controls(self, parent):
        row = tk.Frame(parent)
        row.pack(anchor="w", pady=(2, 4))
        tk.Label(row, text="Animation:").pack(side=tk.LEFT)
        tk.Button(row, text="Animate", width=10, command=self.cmd(self.animate)).pack(side=tk.LEFT, padx=(4, 2))
        self.anim_play_btn = tk.Button(row, text="▶ Play", width=10, command=self.toggle_animation)
        self.anim_play_btn.pack(side=tk.LEFT, padx=(2, 4))
        self.anim_loop = tk.IntVar(value=1)
        tk.Checkbutton(row, text="Loop", variable=self.anim_loop).pack(side=tk.LEFT)
        self.anim_speed = tk.Scale(parent, from_=0.25, to=4, resolution=0.25, orient=tk.HORIZONTAL, length=200, label="Speed ×")
        self.anim_speed.set(1)
        self.anim_speed.pack(anchor="w")
        self.anim_status = tk.Label(parent, text="Press Animate, then Play/Pause.", anchor="w", font=("Courier", 9))
        self.anim_status.pack(anchor="w")

    def start_animation(self, draw_fn, duration=12.0):
        self.stop_animation()
        self.anim_draw = draw_fn
        self.anim_dur = float(duration) if duration else 12.0
        self.anim_t = 0.0
        self.anim_running = True
        self.anim_last = time.perf_counter()
        if self.anim_play_btn is not None:
            self.anim_play_btn.config(text="❚❚ Pause")
        self._anim_tick()

    def stop_animation(self):
        self.anim_running = False
        if getattr(self, "anim_id", None) is not None:
            try:
                self.frame.after_cancel(self.anim_id)
            except Exception:
                pass
            self.anim_id = None
        if getattr(self, "anim_play_btn", None) is not None:
            try:
                self.anim_play_btn.config(text="▶ Play")
            except Exception:
                pass

    def toggle_animation(self):
        if self.anim_running:
            self.stop_animation()
            return
        if getattr(self, "anim_draw", None) is None:
            if getattr(self, "anim_status", None) is not None:
                self.anim_status.config(text="Press Animate first to prepare the animation.")
            return
        if self.anim_t >= self.anim_dur:
            self.anim_t = 0.0
        self.anim_running = True
        self.anim_last = time.perf_counter()
        if self.anim_play_btn is not None:
            self.anim_play_btn.config(text="❚❚ Pause")
        self._anim_tick()

    def _anim_tick(self):
        if not self.anim_running or self.anim_draw is None:
            return
        try:
            now = time.perf_counter()
            dt = min(now - self.anim_last, 0.1)
            self.anim_last = now
            speed = float(self.anim_speed.get()) if getattr(self, "anim_speed", None) is not None else 1.0
            self.anim_t += dt * speed
            if self.anim_t >= self.anim_dur:
                loop = bool(self.anim_loop.get()) if getattr(self, "anim_loop", None) is not None else True
                if loop:
                    self.anim_t %= self.anim_dur
                else:
                    self.anim_t = self.anim_dur
                    self.anim_running = False
            frac = self.anim_t / self.anim_dur if self.anim_dur else 0
            self.anim_draw(frac)
            if getattr(self, "anim_status", None) is not None:
                self.anim_status.config(text=f"Animation: {frac*100:.0f}%  (t = {self.anim_t:.1f}s)")
            self.plot.draw()
        except Exception as err:
            traceback.print_exc()
            self.anim_running = False
            try:
                self.fail(f"The animation stopped: {err}")
            except Exception:
                pass
        if self.anim_running:
            self.anim_id = self.frame.after(30, self._anim_tick)
        else:
            self.anim_id = None
            if self.anim_play_btn is not None:
                self.anim_play_btn.config(text="▶ Play")

    def cmd(self, fn):
        return lambda: self.run(fn)

    def run(self, fn):
        if "anim" not in getattr(fn, "__name__", ""):
            self.stop_animation()
        try:
            fn()
        except ValueError as err:
            self.fail(str(err))
        except Exception as err:
            traceback.print_exc()
            self.fail(f"Something went wrong: {err}")

    def fail(self, msg):
        messagebox.showerror("Check your input", msg)

    def show(self, text):
        self.out.delete("1.0", tk.END)
        self.out.insert("1.0", text)

    def clear(self):
        self.stop_animation()
        for form in self.forms:
            form.reset()
        self.show("")
        self.plot.message(self.hint)

    def deactivate(self):
        self.stop_animation()


# =============================================================================
# TABS
# =============================================================================
class LimitsTab(Tab):
    title = "Limits"
    hint = "Type f(x), a point a, and compute\nthe limit, continuity and a table."

    def build(self, p):
        tk.Label(p, text="f(x) in x, e.g.  (x^2-1)/(x-1)  or  sin(x)/x", justify=tk.LEFT).pack(anchor="w", pady=(0, 4))
        self.form = self.add_form(p, [("f", "f(x):", "sin(x)/x"), ("a", "Point a:", 0)], width=30, on_enter=self.cmd(self.solve))
        self.buttons(p, [("Limit", self.solve), ("Continuity", self.continuity), ("Table", self.table), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def _expr(self):
        return parse_math(self.form.get_text("f"))

    def solve(self):
        expr = self._expr()
        a = self.form.get("a")
        if a is None:
            raise ValueError("Type a point a.")
        lim = compute_limit(expr, a)
        ll = compute_limit(expr, a, "left")
        lr = compute_limit(expr, a, "right")
        fa = expr.subs(X, a)
        lines = [f"f(x) = {tx(expr)}", f"a = {a:g}", "",
                 f"lim(x->{a:g}) f(x) = {tx(lim)}",
                 f"  left  = {tx(ll)}", f"  right = {tx(lr)}", f"f({a:g}) = {tx(sp.simplify(fa))}",
                 "", "Epsilon-delta idea: values get arbitrarily close to the limit",
                 "as x gets arbitrarily close to a (from both sides)."]
        self.show("\n".join(lines))
        ax = self.plot.ax()
        lo, hi = a - 2, a + 2
        plot_function(ax, expr, lo, hi)
        try:
            lv = float(lim.evalf())
            if np.isfinite(lv):
                ax.axhline(lv, color="tab:red", ls="--", lw=2, label=f"limit = {lv:.4g}")
                ax.plot([a], [lv], "o", color="tab:red", ms=10)
        except Exception:
            pass
        try:
            fv = float(fa.evalf())
            if np.isfinite(fv):
                ax.plot([a], [fv], "s", color="k", ms=10, label=f"f(a) = {fv:.4g}")
        except Exception:
            pass
        ax.axvline(a, color="0.6", ls=":", lw=1.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title(f"Limit as x -> {a:g}", fontsize=fs(15), fontweight="bold")
        ax.set_xlabel("x", fontsize=fs(12))
        ax.set_ylabel("f(x)", fontsize=fs(12))
        self.plot.draw()

    def continuity(self):
        expr = self._expr()
        a = self.form.get("a")
        if a is None:
            raise ValueError("Type a point a.")
        lines, lim, fa = continuity_report(expr, a)
        self.show("\n".join(lines))
        self.solve_plot_only(expr, a, lim)

    def solve_plot_only(self, expr, a, lim):
        ax = self.plot.ax()
        plot_function(ax, expr, a - 2, a + 2)
        ax.axvline(a, color="0.6", ls=":", lw=1.5)
        ax.grid(alpha=0.3)
        ax.set_title(f"Continuity at x = {a:g}", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def table(self):
        expr = self._expr()
        a = self.form.get("a")
        if a is None:
            raise ValueError("Type a point a.")
        rows = limit_table(expr, a)
        lines = [f"Table approaching x = {a:g} for f(x) = {tx(expr)}", "", "x                 f(x)          side"]
        for x, v, side in rows:
            lines.append(f"{x:12.6f}   {v:12.6f}   {side}" if np.isfinite(v) else f"{x:12.6f}   undefined     {side}")
        self.show("\n".join(lines))


    def animate(self):
        expr = self._expr()
        a = self.form.get("a")
        if a is None:
            raise ValueError("Type a point a.")
        lim = compute_limit(expr, a)
        try:
            lv = float(lim.evalf())
        except Exception:
            lv = None
        def draw(frac):
            ax = self.plot.ax()
            lo, hi = a - 2, a + 2
            plot_function(ax, expr, lo, hi)
            ax.axvline(a, color="0.6", ls=":", lw=1.5)
            if lv is not None and np.isfinite(lv):
                ax.axhline(lv, color="tab:red", ls="--", lw=2, label=f"limit = {lv:.4g}")
            if frac < 0.5:
                tt = frac * 2
                x = a - 2 * np.exp(-3 * tt) - 0.001
                side = "left"
            else:
                tt = (frac - 0.5) * 2
                x = a + 2 * np.exp(-3 * tt) + 0.001
                side = "right"
            y = safe_eval(expr, x)
            if np.isfinite(y):
                ax.plot([x], [y], "o", color="tab:red", ms=12, mec="k")
                if lv is not None and np.isfinite(lv):
                    ax.plot([x, x], [lv, y], color="tab:red", ls=":", lw=1.5)
                ax.plot([a, x], [y, y], color="tab:red", ls=":", lw=1.5)
                ax.text(x, y, f" x={x:.4f}\n f={y:.4f} ({side})", fontsize=fs(10), color="tab:red", fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_title(f"Limit animation: x -> {a:g} from the {side}  ({frac*100:.0f}%)", fontsize=fs(14), fontweight="bold")
            ax.set_xlabel("x", fontsize=fs(12))
            ax.set_ylabel("f(x)", fontsize=fs(12))
        self.show(f"Animating limit of {tx(expr)} as x -> {a:g} ...\nWatch x approach a from the left, then from the right.\nUse Play/Pause, Loop and Speed below.")
        self.start_animation(draw, duration=12.0)


class DerivativesTab(Tab):
    title = "Derivatives"
    hint = "Differentiate, tangent/normal lines,\nlinearization and implicit differentiation."

    def build(self, p):
        self.form = self.add_form(p, [("f", "f(x):", "x^3 - 2x + 1"), ("x0", "Point x0:", 1), ("order", "Order (1-6):", 1)], width=30, on_enter=self.cmd(self.solve))
        tk.Label(p, text="Implicit: F(x,y) = 0, e.g.  x^2 + y^2 - 25").pack(anchor="w", pady=(6, 2))
        self.form2 = self.add_form(p, [("F", "F(x,y):", "x^2 + y^2 - 25")], width=30)
        self.buttons(p, [("Differentiate", self.solve), ("Tangent", self.tangent), ("Implicit dy/dx", self.implicit), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def solve(self):
        expr = parse_math(self.form.get_text("f"))
        x0 = self.form.get("x0")
        order = self.form.get("order") or 1
        lines, ders = derivative_report(expr, x0, int(order))
        self.show("\n".join(lines))
        ax = self.plot.ax()
        lo, hi = (x0 - 3, x0 + 3) if x0 is not None else (-3, 3)
        plot_function(ax, expr, lo, hi, label_text=f"f(x) = {tx(expr)}")
        if len(ders) > 1:
            plot_function(ax, ders[1], lo, hi, color="tab:red", lw=2.5, label_text="f'(x)")
        if x0 is not None:
            ax.plot([x0], [safe_eval(expr, x0)], "o", color="k", ms=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title("f and f'", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def tangent(self):
        expr = parse_math(self.form.get_text("f"))
        x0 = self.form.get("x0")
        if x0 is None:
            raise ValueError("Type a point x0.")
        lines, ders = derivative_report(expr, x0, 1)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        lo, hi = x0 - 3, x0 + 3
        plot_function(ax, expr, lo, hi, label_text="f(x)")
        m = safe_eval(ders[1], x0)
        b = safe_eval(expr, x0) - m * x0
        xs = np.linspace(lo, hi, 200)
        ax.plot(xs, m * xs + b, color="tab:red", lw=2.5, label=f"tangent: y={fmt(m)}x+{fmt(b)}")
        if m != 0:
            ax.plot(xs, safe_eval(expr, x0) - (xs - x0) / m, color="tab:green", lw=2, ls="--", label="normal")
        ax.plot([x0], [safe_eval(expr, x0)], "o", color="k", ms=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title(f"Tangent & normal at x = {x0:g}", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def implicit(self):
        F = parse_math(self.form2.get_text("F"), var=X, extra={"y": Y})
        dydx, Fx, Fy = implicit_derivative(F)
        lines = [f"F(x,y) = {tx(F)} = 0", f"Fx = {tx(sp.simplify(Fx))}", f"Fy = {tx(sp.simplify(Fy))}", "",
                 f"dy/dx = -Fx/Fy = {tx(dydx)}"]
        self.show("\n".join(lines))
        # draw contour F=0
        ax = self.plot.ax()
        xs = np.linspace(-6, 6, 400)
        ys = np.linspace(-6, 6, 400)
        Xg, Yg = np.meshgrid(xs, ys)
        fn = sp.lambdify((X, Y), F, "numpy")
        with np.errstate(all="ignore"):
            Z = fn(Xg, Yg)
        ax.contour(Xg, Yg, Z, levels=[0], colors="tab:blue", linewidths=2.5)
        ax.grid(alpha=0.3)
        ax.set_aspect("equal")
        ax.set_xlabel("x", fontsize=fs(12))
        ax.set_ylabel("y", fontsize=fs(12))
        ax.set_title("Implicit curve F(x,y)=0 (blue)", fontsize=fs(15), fontweight="bold")
        self.plot.draw()


    def animate(self):
        expr = parse_math(self.form.get_text("f"))
        x0 = self.form.get("x0") or 0
        fp = sp.diff(expr, X)
        lo, hi = x0 - 3, x0 + 3
        def draw(frac):
            ax = self.plot.ax()
            plot_function(ax, expr, lo, hi, label_text="f(x)")
            plot_function(ax, fp, lo, hi, color="tab:red", lw=2, label_text="f'(x)")
            x = lo + frac * (hi - lo)
            y = safe_eval(expr, x)
            m = safe_eval(fp, x)
            if np.isfinite(y) and np.isfinite(m):
                xs = np.linspace(lo, hi, 200)
                ax.plot(xs, y + m * (xs - x), color="tab:green", lw=2.5, label=f"tangent at x={x:.2f}, slope={m:.3f}")
                ax.plot([x], [y], "o", color="k", ms=11)
                ax.text(x, y, f" ({x:.2f}, {y:.2f})\n slope {m:.3f}", fontsize=fs(10), fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_title("Derivative animation: tangent point moving along f", fontsize=fs(14), fontweight="bold")
            ax.set_xlabel("x", fontsize=fs(12))
            ax.set_ylabel("f(x)", fontsize=fs(12))
        self.show(f"Animating the tangent to f(x) = {tx(expr)} ...\nThe green line is the tangent at the moving point;\nits slope is f'(x) (red curve).")
        self.start_animation(draw, duration=12.0)


class AnalysisTab(Tab):
    title = "Analysis"
    hint = "Full curve analysis: critical points,\nmonotonicity, concavity, asymptotes,\nmax/min and Newton's method."

    def build(self, p):
        self.form = self.add_form(p, [("f", "f(x):", "x^3 - 3x"), ("a", "Interval a:", -3), ("b", "Interval b:", 3), ("x0", "Newton guess x0:", 1)], width=28, on_enter=self.cmd(self.solve))
        self.buttons(p, [("Analyze", self.solve), ("Newton", self.newton), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def solve(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self.form.get("a"), self.form.get("b")
        if a is None or b is None:
            raise ValueError("Type interval a and b.")
        lines, info = analyze_function(expr, a, b)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        plot_function(ax, expr, a, b, label_text="f(x)")
        plot_function(ax, info["fp"], a, b, color="tab:red", lw=2, label_text="f'(x)")
        for c, fv, kind in info["crit"]:
            ax.plot([c], [fv], "o", color="tab:orange", ms=11, mec="k")
            ax.annotate(f"{fmt(c,2)}", (c, fv), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=fs(10))
        for r in info["roots"]:
            ax.plot([r], [0], "x", color="k", ms=12, mew=2)
        ax.axhline(0, color="k", lw=1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title("Curve analysis: f (blue), f' (red), critical points (orange)", fontsize=fs(13), fontweight="bold")
        self.plot.draw()

    def newton(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self.form.get("a") or -5, self.form.get("b") or 5
        x0 = self.form.get("x0")
        if x0 is None:
            raise ValueError("Type a Newton guess x0.")
        rows, root = newtons_method(expr, x0, a, b)
        lines = ["Newton's method: x_{n+1} = x_n - f(x_n)/f'(x_n)", "", "n    x_n                f(x_n)             f'(x_n)"]
        for i, x, fx, fpx in rows:
            lines.append(f"{i}  {x:16.8f}  {fx:16.8f}  {fpx:12.6f}")
        lines += ["", f"Root approx = {fmt(root, 8)}"]
        self.show("\n".join(lines))
        ax = self.plot.ax()
        plot_function(ax, expr, a, b)
        ax.axhline(0, color="k", lw=1)
        ax.plot([root], [0], "o", color="tab:red", ms=12)
        ax.grid(alpha=0.3)
        ax.set_title("Newton's method root", fontsize=fs(15), fontweight="bold")
        self.plot.draw()


    def animate(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self.form.get("a"), self.form.get("b")
        if a is None or b is None:
            raise ValueError("Type interval a and b.")
        lines, info = analyze_function(expr, a, b)
        self.show("\n".join(lines) + "\n\nAnimating: tracing f and f' from a to b,\ncritical points and roots appear as they are reached.")
        fp = info["fp"]
        def draw(frac):
            ax = self.plot.ax()
            cur = a + frac * (b - a)
            plot_function(ax, expr, a, b, color="0.8", lw=1.5)
            plot_function(ax, fp, a, b, color="0.8", lw=1.2)
            if cur > a:
                xs = np.linspace(a, cur, 600)
                ys = evaluate(expr, xs)
                ys = np.where(np.abs(ys) > 50, np.nan, ys)
                ax.plot(xs, ys, color="tab:blue", lw=3, label="f(x) traced")
                ys2 = evaluate(fp, xs)
                ys2 = np.where(np.abs(ys2) > 50, np.nan, ys2)
                ax.plot(xs, ys2, color="tab:red", lw=2, label="f'(x) traced")
            for c, fv, kind in info["crit"]:
                if c <= cur:
                    ax.plot([c], [fv], "o", color="tab:orange", ms=12, mec="k")
                    ax.annotate(f"{fmt(c,2)}", (c, fv), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=fs(10))
            for r in info["roots"]:
                if r <= cur:
                    ax.plot([r], [0], "x", color="k", ms=12, mew=2)
            y = safe_eval(expr, cur)
            m = safe_eval(fp, cur)
            if np.isfinite(y) and np.isfinite(m):
                xs = np.linspace(a, b, 200)
                ax.plot(xs, y + m * (xs - cur), color="tab:green", lw=2, ls="--", label=f"tangent slope {m:.3f}")
                ax.plot([cur], [y], "o", color="k", ms=10)
            ax.axhline(0, color="k", lw=1)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_title(f"Analysis animation: tracing to x = {cur:.2f}  ({frac*100:.0f}%)", fontsize=fs(14), fontweight="bold")
        self.start_animation(draw, duration=12.0)


class IntegralsTab(Tab):
    title = "Integrals"
    hint = "Indefinite & definite integrals,\nimproper integrals and average value."

    def build(self, p):
        self.form = self.add_form(p, [("f", "f(x):", "x^2"), ("a", "a (or -oo):", 0), ("b", "b (or oo):", 2)], width=28, on_enter=self.cmd(self.definite))
        self.buttons(p, [("Indefinite", self.indefinite), ("Definite", self.definite), ("Improper", self.improper), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def _parse_ab(self):
        ta, tb = self.form.get_text("a"), self.form.get_text("b")
        def parse_bound(t, default):
            if t == "":
                return default
            if t in ("oo", "inf", "Infinity", "∞"):
                return sp.oo
            if t in ("-oo", "-inf", "-∞"):
                return -sp.oo
            return float(t)
        return parse_bound(ta, 0), parse_bound(tb, 2)

    def indefinite(self):
        expr = parse_math(self.form.get_text("f"))
        lines, F = indefinite_integral(expr)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        plot_function(ax, expr, -3, 3, label_text="f(x)")
        plot_function(ax, F, -3, 3, color="tab:red", lw=2, label_text="F(x) (+C)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title("Integrand and antiderivative", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def definite(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self._parse_ab()
        if a == sp.oo or b == -sp.oo:
            raise ValueError("Use Improper for infinite bounds.")
        lines, F, val = definite_integral(expr, float(a), float(b))
        self.show("\n".join(lines))
        ax = self.plot.ax()
        shade_area(ax, expr, float(a), float(b))
        ax.axhline(0, color="k", lw=1)
        ax.grid(alpha=0.3)
        ax.set_title(f"Integral from {a:g} to {b:g} (shaded = signed area)", fontsize=fs(14), fontweight="bold")
        self.plot.draw()

    def improper(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self._parse_ab()
        lines, val = improper_integral(expr, a, b)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        lo = float(a) if a != -sp.oo else -5
        hi = float(b) if b != sp.oo else 5
        plot_function(ax, expr, lo, hi)
        ax.grid(alpha=0.3)
        ax.set_title("Improper integral integrand", fontsize=fs(15), fontweight="bold")
        self.plot.draw()


    def animate(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self._parse_ab()
        if a == sp.oo or b == -sp.oo:
            raise ValueError("Use finite bounds for the animation (e.g. a=0, b=2).")
        a, b = float(a), float(b)
        if not a < b:
            raise ValueError("Need a < b for the animation.")
        F = sp.integrate(expr, X)
        lines, F2, val = definite_integral(expr, a, b)
        self.show("\n".join(lines) + "\n\nAnimating: the shaded area grows from a to b\nand the running integral F(cur)-F(a) is shown.")
        def draw(frac):
            ax = self.plot.ax()
            cur = a + frac * (b - a)
            plot_function(ax, expr, a, b, color="0.8", lw=1.5)
            if cur > a:
                shade_area(ax, expr, a, cur)
            ax.axvline(cur, color="tab:red", ls="--", lw=2)
            ax.axhline(0, color="k", lw=1)
            running = safe_eval(F, cur) - safe_eval(F, a)
            ax.text(0.02, 0.97, f"integral[{a:g} to {cur:.3f}] = {running:.5f}\nfinal = {float(val.evalf()) if val.is_number else 0:.5f}", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace", bbox=dict(fc="white", ec="0.6", alpha=0.9))
            ax.grid(alpha=0.3)
            ax.set_title(f"Integral animation: area sweeping to x = {cur:.2f}  ({frac*100:.0f}%)", fontsize=fs(14), fontweight="bold")
            ax.set_xlabel("x", fontsize=fs(12))
            ax.set_ylabel("f(x)", fontsize=fs(12))
        self.start_animation(draw, duration=12.0)


class IntegralAppsTab(Tab):
    title = "Integral Apps"
    hint = "Area between curves, volumes of\nrevolution, arc length, surface area,\ncentroid."

    def build(self, p):
        self.form = self.add_form(p, [("f", "f(x):", "x^2"), ("g", "g(x) (optional):", "x"), ("a", "a:", 0), ("b", "b:", 1)], width=28)
        self.buttons(p, [("Area between", self.area), ("Volume disk", self.vol_disk), ("Volume shell", self.vol_shell), ("Arc length", self.arc), ("Surface area", self.surf), ("Centroid", self.centroid), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def _fgab(self):
        f = parse_math(self.form.get_text("f"))
        gt = self.form.get_text("g")
        g = parse_math(gt) if gt else sp.Integer(0)
        a, b = self.form.get("a"), self.form.get("b")
        if a is None or b is None or not a < b:
            raise ValueError("Type a < b.")
        return f, g, a, b

    def area(self):
        f, g, a, b = self._fgab()
        lines, total, crossings = area_between(f, g, a, b)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        xs = np.linspace(a, b, 800)
        yf, yg = evaluate(f, xs), evaluate(g, xs)
        ax.plot(xs, yf, color="tab:blue", lw=3, label="f(x)")
        ax.plot(xs, yg, color="tab:red", lw=3, label="g(x)")
        ax.fill_between(xs, yf, yg, color="gold", alpha=0.4)
        for c in crossings:
            ax.plot([c], [safe_eval(f, c)], "o", color="k", ms=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title("Area between curves (gold)", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def vol_disk(self):
        f, g, a, b = self._fgab()
        # washer if g given and non-zero, else disk
        method = "washer" if self.form.get_text("g") else "disk"
        lines, vol = volume_revolution(f, a, b, method, g if method == "washer" else None)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        xs = np.linspace(a, b, 800)
        yf = evaluate(f, xs)
        ax.plot(xs, yf, color="tab:blue", lw=3)
        ax.fill_between(xs, yf, 0, color="tab:blue", alpha=0.25)
        ax.grid(alpha=0.3)
        ax.set_title(f"Volume ({method}) - region rotated about x-axis", fontsize=fs(14), fontweight="bold")
        self.plot.draw()

    def vol_shell(self):
        f, g, a, b = self._fgab()
        lines, vol = volume_revolution(f, a, b, "shell")
        self.show("\n".join(lines))
        ax = self.plot.ax()
        xs = np.linspace(a, b, 800)
        yf = evaluate(f, xs)
        ax.plot(xs, yf, color="tab:blue", lw=3)
        ax.fill_between(xs, yf, 0, color="tab:blue", alpha=0.25)
        ax.grid(alpha=0.3)
        ax.set_title("Volume (shells) - region rotated about y-axis", fontsize=fs(14), fontweight="bold")
        self.plot.draw()

    def arc(self):
        f, g, a, b = self._fgab()
        lines, L = arc_length(f, a, b)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        plot_function(ax, f, a, b)
        ax.grid(alpha=0.3)
        ax.set_title("Arc length", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def surf(self):
        f, g, a, b = self._fgab()
        lines, S = surface_area(f, a, b)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        plot_function(ax, f, a, b)
        ax.grid(alpha=0.3)
        ax.set_title("Surface area (about x-axis)", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def centroid(self):
        f, g, a, b = self._fgab()
        lines = centroid_under(f, a, b)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        xs = np.linspace(a, b, 800)
        yf = evaluate(f, xs)
        ax.plot(xs, yf, color="tab:blue", lw=3)
        ax.fill_between(xs, yf, 0, color="tab:blue", alpha=0.25)
        ax.grid(alpha=0.3)
        ax.set_title("Region under f(x) - centroid inside", fontsize=fs(14), fontweight="bold")
        self.plot.draw()


    def animate(self):
        f, g, a, b = self._fgab()
        def draw(frac):
            ax = self.plot.ax()
            cur = a + frac * (b - a)
            xs = np.linspace(a, b, 800)
            yf, yg = evaluate(f, xs), evaluate(g, xs)
            ax.plot(xs, yf, color="0.8", lw=1.5)
            ax.plot(xs, yg, color="0.8", lw=1.5)
            if cur > a:
                xs2 = np.linspace(a, cur, 600)
                yf2, yg2 = evaluate(f, xs2), evaluate(g, xs2)
                ax.plot(xs2, yf2, color="tab:blue", lw=3, label="f(x)")
                ax.plot(xs2, yg2, color="tab:red", lw=3, label="g(x)")
                ax.fill_between(xs2, yf2, yg2, color="gold", alpha=0.45)
                running = float(np.trapezoid(np.abs(yf2 - yg2), xs2)) if len(xs2) > 1 else 0.0
                ax.text(0.02, 0.97, f"area[{a:g} to {cur:.3f}] = {running:.5f}", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace", bbox=dict(fc="white", ec="0.6", alpha=0.9))
            ax.axvline(cur, color="tab:red", ls="--", lw=2)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_title(f"Area animation: sweeping to x = {cur:.2f}  ({frac*100:.0f}%)  -  same sweep gives volume/arc length", fontsize=fs(12), fontweight="bold")
            ax.set_xlabel("x", fontsize=fs(12))
            ax.set_ylabel("y", fontsize=fs(12))
        self.show(f"Animating area between f(x) = {tx(f)} and g(x) = {tx(g)} on [{a:g},{b:g}] ...\nThe gold region grows; its area is the running integral.\nFor volumes, imagine this region rotating about an axis.")
        self.start_animation(draw, duration=12.0)


class SeriesTab(Tab):
    title = "Series"
    hint = "Sequences, series convergence tests,\nTaylor/Maclaurin polynomials."

    def build(self, p):
        tk.Label(p, text="a_n in n, e.g.  1/n^2  or  (-1)^n / n").pack(anchor="w")
        self.form = self.add_form(p, [("an", "a_n (in n):", "1/n^2"), ("upto", "Partial sum up to:", 10)], width=28)
        tk.Label(p, text="Taylor: f(x) in x").pack(anchor="w", pady=(6, 2))
        self.form2 = self.add_form(p, [("f", "f(x):", "exp(x)"), ("center", "Center a:", 0), ("deg", "Degree:", 5), ("xeval", "Evaluate at x:", 1)], width=28)
        self.buttons(p, [("Sequence", self.seq), ("Series test", self.series), ("Taylor", self.taylor), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def seq(self):
        an = parse_math(self.form.get_text("an"), var=N, extra={"n": N})
        lines, terms, lim = sequence_report(an)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        ns = np.arange(1, 21)
        vals = [float(an.subs(N, int(n)).evalf()) for n in ns]
        ax.plot(ns, vals, "o-", color="tab:blue", lw=2)
        try:
            ax.axhline(float(lim.evalf()), color="tab:red", ls="--", lw=2, label=f"limit {tx(lim)}")
        except Exception:
            pass
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_xlabel("n", fontsize=fs(12))
        ax.set_ylabel("a_n", fontsize=fs(12))
        ax.set_title("Sequence terms", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def series(self):
        an = parse_math(self.form.get_text("an"), var=N, extra={"n": N})
        upto = self.form.get("upto") or 10
        lines, terms, partials, total = series_report(an, int(upto))
        self.show("\n".join(lines))
        ax = self.plot.ax()
        ns = np.arange(1, len(partials) + 1)
        ax.plot(ns, partials, "o-", color="tab:blue", lw=2, label="partial sums S_n")
        try:
            ax.axhline(float(total.evalf()), color="tab:red", ls="--", lw=2, label=f"sum = {tx(total)}")
        except Exception:
            pass
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_xlabel("n", fontsize=fs(12))
        ax.set_ylabel("S_n", fontsize=fs(12))
        ax.set_title("Partial sums", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def taylor(self):
        expr = parse_math(self.form2.get_text("f"))
        center = self.form2.get("center") or 0
        deg = int(self.form2.get("deg") or 5)
        xe = self.form2.get("xeval")
        lines, poly = taylor_report(expr, center, deg, xe)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        lo, hi = center - 2, center + 2
        if xe is not None:
            lo, hi = min(lo, xe - 1), max(hi, xe + 1)
        plot_function(ax, expr, lo, hi, label_text="f(x)")
        plot_function(ax, poly, lo, hi, color="tab:red", lw=2.5, label_text=f"P_{deg}(x)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title(f"Taylor polynomial degree {deg} about {center:g}", fontsize=fs(14), fontweight="bold")
        self.plot.draw()


    def animate(self):
        an = parse_math(self.form.get_text("an"), var=N, extra={"n": N})
        upto = int(self.form.get("upto") or 10)
        nmax = max(upto, 50)
        terms = []
        for n in range(1, nmax + 1):
            try:
                terms.append(float(an.subs(N, n).evalf()))
            except Exception:
                terms.append(float("nan"))
        partials = np.cumsum(terms)
        try:
            total = sp.summation(an, (N, 1, sp.oo))
            total_v = float(total.evalf())
        except Exception:
            total, total_v = None, float("nan")
        lines, _t, _p, _tot = series_report(an, upto)
        self.show("\n".join(lines) + f"\n\nAnimating partial sums S_n up to n={nmax} ...")
        def draw(frac):
            ax = self.plot.ax()
            k = max(1, int(round(frac * nmax)))
            ns = np.arange(1, nmax + 1)
            ax.plot(ns, partials, color="0.8", lw=1.5)
            ax.plot(ns[:k], partials[:k], "o-", color="tab:blue", lw=2.5, label=f"S_n traced to n={k}")
            if np.isfinite(total_v):
                ax.axhline(total_v, color="tab:red", ls="--", lw=2, label=f"sum = {total_v:.5f}")
            ax.plot([k], [partials[k-1]], "o", color="tab:red", ms=12, mec="k")
            ax.text(0.02, 0.97, f"n = {k}\nS_n = {partials[k-1]:.6f}\na_n = {terms[k-1]:.6f}", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace", bbox=dict(fc="white", ec="0.6", alpha=0.9))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_xlabel("n", fontsize=fs(12))
            ax.set_ylabel("S_n (partial sum)", fontsize=fs(12))
            ax.set_title(f"Series animation: partial sums converging  ({frac*100:.0f}%)", fontsize=fs(14), fontweight="bold")
        self.start_animation(draw, duration=12.0)


class ODETab(Tab):
    title = "Diff. Equations"
    hint = "dy/dx = f(x,y) - solve exactly,\nslope field and Euler approximation.\nLogistic growth included."

    def build(self, p):
        self.form = self.add_form(p, [("fxy", "dy/dx = f(x,y):", "y"), ("x0", "x0:", 0), ("y0", "y0:", 1), ("xend", "Plot to x:", 2), ("h", "Euler step h:", 0.2)], width=30, on_enter=self.cmd(self.solve))
        self.buttons(p, [("Solve exactly", self.solve), ("Slope field + Euler", self.field), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def solve(self):
        f_xy = parse_math(self.form.get_text("fxy"), var=X, extra={"y": Y})
        x0, y0 = self.form.get("x0"), self.form.get("y0")
        lines, sol = solve_ode(f_xy, x0, y0)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        xend = self.form.get("xend") or 2
        lo = min(x0 or 0, 0) - 1
        hi = max(xend, 1) + 1
        # try plot solution
        plotted = False
        if sol is not None:
            try:
                rhs = sol.rhs if hasattr(sol, "rhs") else sol
                # rhs may contain C1 - if so, cannot plot uniquely; skip
                if not rhs.has(C1):
                    xs = np.linspace(lo, hi, 600)
                    ys = evaluate(rhs, xs)
                    ys = np.where(np.abs(ys) > 50, np.nan, ys)
                    ax.plot(xs, ys, color="tab:blue", lw=3, label="solution")
                    plotted = True
            except Exception:
                pass
        if not plotted:
            ax.text(0.5, 0.5, "No unique solution to plot\n(see text for general solution)", ha="center", va="center", transform=ax.transAxes, fontsize=fs(13), color="gray")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title("Solution of ODE", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def field(self):
        f_xy = parse_math(self.form.get_text("fxy"), var=X, extra={"y": Y})
        x0, y0 = self.form.get("x0"), self.form.get("y0")
        xend, h = self.form.get("xend") or 2, self.form.get("h") or 0.2
        if x0 is None or y0 is None:
            raise ValueError("Type x0 and y0 for Euler.")
        xs_e, ys_e = euler_method(f_xy, x0, y0, xend, h)
        lines = [f"dy/dx = {tx(f_xy)}", f"Euler: y_(n+1) = y_n + h·f(x_n,y_n), h = {h:g}", "",
                 f"Points ({len(xs_e)}):"]
        for x, y in zip(xs_e[::max(1, len(xs_e)//10)], ys_e[::max(1, len(ys_e)//10)]):
            lines.append(f"  ({fmt(x,3)}, {fmt(y,4)})")
        self.show("\n".join(lines))
        ax = self.plot.ax()
        draw_slope_field(ax, f_xy, (min(x0,0)-1, xend+1), (min(ys_e)-1 if len(ys_e) else -2, max(ys_e)+1 if len(ys_e) else 2))
        ax.plot(xs_e, ys_e, "o-", color="tab:red", lw=2.5, label="Euler solution")
        ax.plot([x0], [y0], "o", color="k", ms=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_xlabel("x", fontsize=fs(12))
        ax.set_ylabel("y", fontsize=fs(12))
        ax.set_title("Slope field (grey) + Euler (red)", fontsize=fs(14), fontweight="bold")
        self.plot.draw()


    def animate(self):
        f_xy = parse_math(self.form.get_text("fxy"), var=X, extra={"y": Y})
        x0, y0 = self.form.get("x0"), self.form.get("y0")
        xend, h = self.form.get("xend") or 2, self.form.get("h") or 0.2
        if x0 is None or y0 is None:
            raise ValueError("Type x0 and y0 for the animation.")
        xs_e, ys_e = euler_method(f_xy, x0, y0, xend, h)
        # true solution for comparison
        true_xs = true_ys = None
        try:
            yfun = sp.Function("y")
            sol = sp.dsolve(sp.Eq(sp.Derivative(yfun(X), X), f_xy.subs({X: X, Y: yfun(X)})), yfun(X), ics={yfun(x0): y0})
            rhs = sol.rhs
            if not rhs.has(C1):
                true_xs = np.linspace(x0, xend, 400)
                true_ys = evaluate(rhs, true_xs)
        except Exception:
            pass
        self.show(f"Animating dy/dx = {tx(f_xy)} ...\nGrey: slope field.  Red: Euler solution traced step by step.\nBlue: true solution (if SymPy found it).")
        def draw(frac):
            ax = self.plot.ax()
            ylim_lo = min(np.nanmin(ys_e) if len(ys_e) else -2, np.nanmin(true_ys) if true_ys is not None else 0) - 1
            ylim_hi = max(np.nanmax(ys_e) if len(ys_e) else 2, np.nanmax(true_ys) if true_ys is not None else 0) + 1
            draw_slope_field(ax, f_xy, (min(x0, 0) - 1, xend + 1), (ylim_lo, ylim_hi))
            k = max(1, int(round(frac * len(xs_e))))
            ax.plot(xs_e[:k], ys_e[:k], "o-", color="tab:red", lw=2.5, label="Euler traced")
            if true_xs is not None:
                cur_x = xs_e[k-1]
                mask = true_xs <= cur_x
                ax.plot(true_xs[mask], true_ys[mask], color="tab:blue", lw=3, label="true solution traced")
            ax.plot([xs_e[k-1]], [ys_e[k-1]], "o", color="k", ms=12)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_xlabel("x", fontsize=fs(12))
            ax.set_ylabel("y", fontsize=fs(12))
            ax.set_title(f"ODE animation: Euler to x = {xs_e[k-1]:.2f}  ({frac*100:.0f}%)", fontsize=fs(14), fontweight="bold")
        self.start_animation(draw, duration=12.0)


class GraphsTab(Tab):
    title = "Graphs"
    hint = "Graph f, f', f'' together, mark roots,\ncritical points and asymptotes.\nRiemann sums for the integral."

    def build(self, p):
        self.form = self.add_form(p, [("f", "f(x):", "x^3 - 3x"), ("a", "a:", -3), ("b", "b:", 3), ("n", "Rectangles n:", 10)], width=28, on_enter=self.cmd(self.solve))
        self.buttons(p, [("Plot f, f', f''", self.solve), ("Riemann sums", self.riemann), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def solve(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self.form.get("a"), self.form.get("b")
        if a is None or b is None:
            raise ValueError("Type a and b.")
        fp, fpp = sp.diff(expr, X), sp.diff(sp.diff(expr, X), X)
        lines = [f"f(x) = {tx(expr)}", f"f'(x) = {tx(sp.simplify(fp))}", f"f''(x) = {tx(sp.simplify(fpp))}", "",
                 f"Roots in [{a:g},{b:g}]: {', '.join(fmt(r,4) for r in numeric_roots(expr, a, b)) or 'none'}",
                 f"f'=0 (critical): {', '.join(fmt(r,4) for r in numeric_roots(fp, a, b)) or 'none'}",
                 f"f''=0 (inflection): {', '.join(fmt(r,4) for r in numeric_roots(fpp, a, b)) or 'none'}"]
        self.show("\n".join(lines))
        ax = self.plot.ax()
        plot_function(ax, expr, a, b, label_text="f(x)")
        plot_function(ax, fp, a, b, color="tab:red", lw=2, label_text="f'(x)")
        plot_function(ax, fpp, a, b, color="tab:green", lw=2, label_text="f''(x)")
        ax.axhline(0, color="k", lw=1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=fs(10))
        ax.set_title("f, f', f''", fontsize=fs(15), fontweight="bold")
        self.plot.draw()

    def riemann(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self.form.get("a"), self.form.get("b")
        n = int(self.form.get("n") or 10)
        if a is None or b is None or n < 1:
            raise ValueError("Type a, b and n >= 1.")
        dx = (b - a) / n
        left = sum(safe_eval(expr, a + i * dx) * dx for i in range(n))
        right = sum(safe_eval(expr, a + (i + 1) * dx) * dx for i in range(n))
        mid = sum(safe_eval(expr, a + (i + 0.5) * dx) * dx for i in range(n))
        trap = (left + right) / 2
        exact = float(sp.integrate(expr, (X, a, b)).evalf())
        lines = [f"Riemann sums for ∫[{a:g} to {b:g}] {tx(expr)} dx, n = {n}, dx = {fmt(dx,4)}", "",
                 f"Left sum    = {fmt(left, 6)}", f"Right sum   = {fmt(right, 6)}", f"Midpoint sum= {fmt(mid, 6)}",
                 f"Trapezoid   = {fmt(trap, 6)}", f"Exact       = {fmt(exact, 6)}",
                 f"Errors: left {fmt(abs(left-exact),6)}, mid {fmt(abs(mid-exact),6)}, trap {fmt(abs(trap-exact),6)}"]
        self.show("\n".join(lines))
        ax = self.plot.ax()
        xs = np.linspace(a, b, 800)
        ys = evaluate(expr, xs)
        ax.plot(xs, ys, color="tab:blue", lw=3)
        for i in range(n):
            x = a + i * dx
            h = safe_eval(expr, x)
            ax.add_patch(Rectangle((x, 0), dx, h, facecolor="tab:orange", edgecolor="k", alpha=0.6))
        ax.grid(alpha=0.3)
        ax.set_title(f"Left Riemann sum, n = {n}", fontsize=fs(15), fontweight="bold")
        self.plot.draw()


    def animate(self):
        expr = parse_math(self.form.get_text("f"))
        a, b = self.form.get("a"), self.form.get("b")
        if a is None or b is None:
            raise ValueError("Type a and b.")
        fp, fpp = sp.diff(expr, X), sp.diff(sp.diff(expr, X), X)
        self.show(f"Animating f(x) = {tx(expr)} ...\nBlue f, red f', green f'' are traced from a to b,\nwith a moving tangent point on f.")
        def draw(frac):
            ax = self.plot.ax()
            cur = a + frac * (b - a)
            plot_function(ax, expr, a, b, color="0.8", lw=1.2)
            plot_function(ax, fp, a, b, color="0.8", lw=1.0)
            plot_function(ax, fpp, a, b, color="0.8", lw=1.0)
            if cur > a:
                xs = np.linspace(a, cur, 600)
                for e, col, lw, lab in ((expr, "tab:blue", 3, "f traced"), (fp, "tab:red", 2, "f' traced"), (fpp, "tab:green", 2, "f'' traced")):
                    ys = evaluate(e, xs)
                    ys = np.where(np.abs(ys) > 50, np.nan, ys)
                    ax.plot(xs, ys, color=col, lw=lw, label=lab)
            y = safe_eval(expr, cur)
            m = safe_eval(fp, cur)
            if np.isfinite(y) and np.isfinite(m):
                xs = np.linspace(a, b, 200)
                ax.plot(xs, y + m * (xs - cur), color="tab:orange", lw=2, ls="--", label=f"tangent slope {m:.3f}")
                ax.plot([cur], [y], "o", color="k", ms=10)
            ax.axhline(0, color="k", lw=1)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=fs(10))
            ax.set_title(f"Graph animation: tracing to x = {cur:.2f}  ({frac*100:.0f}%)", fontsize=fs(14), fontweight="bold")
        self.start_animation(draw, duration=12.0)


class MultivariableTab(Tab):
    title = "Multivariable"
    hint = "f(x,y): partials, gradient, tangent plane,\ncritical points, double integrals,\nLagrange multipliers, 3-D surface."

    def build(self, p):
        self.form = self.add_form(p, [("f", "f(x,y):", "x^2 + y^2"), ("x0", "x0:", 1), ("y0", "y0:", 1),
                                      ("a", "Rect a:", -1), ("b", "Rect b:", 1), ("c", "Rect c:", -1), ("d", "Rect d:", 1),
                                      ("g", "Constraint g(x,y):", "x + y"), ("cval", "Constraint =:", 1)], width=28)
        self.buttons(p, [("Partials & gradient", self.partials), ("Critical points", self.crit), ("Double integral", self.dbl), ("Lagrange", self.lagrange), ("Plot surface", self.surface), ("Clear", self.clear)])
        self.add_anim_controls(p)

    def _f(self):
        return parse_math(self.form.get_text("f"), var=X, extra={"y": Y})

    def partials(self):
        f = self._f()
        x0, y0 = self.form.get("x0"), self.form.get("y0")
        lines, fx, fy = multivariable_report(f, x0, y0)
        self.show("\n".join(lines))
        ax = self.plot.ax()
        # contour of f
        xs = np.linspace(-3, 3, 300)
        ys = np.linspace(-3, 3, 300)
        Xg, Yg = np.meshgrid(xs, ys)
        fn = sp.lambdify((X, Y), f, "numpy")
        with np.errstate(all="ignore"):
            Z = fn(Xg, Yg)
        cs = ax.contour(Xg, Yg, Z, levels=12, cmap="viridis")
        ax.clabel(cs, inline=True, fontsize=fs(8))
        if x0 is not None and y0 is not None:
            ax.plot([x0], [y0], "o", color="tab:red", ms=10)
        ax.grid(alpha=0.3)
        ax.set_xlabel("x", fontsize=fs(12))
        ax.set_ylabel("y", fontsize=fs(12))
        ax.set_title("Contour plot of f(x,y) (red = point)", fontsize=fs(14), fontweight="bold")
        self.plot.draw()

    def crit(self):
        f = self._f()
        lines = critical_points_2d(f)
        self.show("\n".join(lines))

    def dbl(self):
        f = self._f()
        a, b, c, d = self.form.get("a"), self.form.get("b"), self.form.get("c"), self.form.get("d")
        if None in (a, b, c, d):
            raise ValueError("Type rectangle a,b,c,d.")
        lines, val = double_integral(f, a, b, c, d)
        self.show("\n".join(lines))

    def lagrange(self):
        f = self._f()
        g = parse_math(self.form.get_text("g"), var=X, extra={"y": Y})
        cval = self.form.get("cval")
        if cval is None:
            raise ValueError("Type constraint value.")
        lines = lagrange(f, g, cval)
        self.show("\n".join(lines))

    def surface(self):
        f = self._f()
        ax = self.plot.ax(True)
        xs = np.linspace(-2, 2, 40)
        ys = np.linspace(-2, 2, 40)
        Xg, Yg = np.meshgrid(xs, ys)
        fn = sp.lambdify((X, Y), f, "numpy")
        with np.errstate(all="ignore"):
            Zg = fn(Xg, Yg)
        Zg = np.where(np.isfinite(Zg), Zg, np.nan)
        ax.plot_surface(Xg, Yg, Zg, cmap="viridis", alpha=0.9, edgecolor="none")
        ax.set_title(f"Surface z = {tx(f)}  (drag to rotate)", fontsize=fs(14), fontweight="bold")
        fit3(ax, [(-2, -2, np.nanmin(Zg) if np.isfinite(np.nanmin(Zg)) else -2), (2, 2, np.nanmax(Zg) if np.isfinite(np.nanmax(Zg)) else 2)])
        self.plot.draw()


    def animate(self):
        f = self._f()
        xs = np.linspace(-2, 2, 40)
        ys = np.linspace(-2, 2, 40)
        Xg, Yg = np.meshgrid(xs, ys)
        fn = sp.lambdify((X, Y), f, "numpy")
        with np.errstate(all="ignore"):
            Zg = fn(Xg, Yg)
        Zg = np.where(np.isfinite(Zg), Zg, np.nan)
        zmin = np.nanmin(Zg) if np.isfinite(np.nanmin(Zg)) else -2
        zmax = np.nanmax(Zg) if np.isfinite(np.nanmax(Zg)) else 2
        self.show(f"Animating surface z = {tx(f)} ...\nThe surface rotates so you can see it from every side.\nDrag manually any time to rotate yourself.")
        def draw(frac):
            ax = self.plot.ax(True)
            ax.plot_surface(Xg, Yg, Zg, cmap="viridis", alpha=0.9, edgecolor="none")
            azim = -60 + 180 * frac
            ax.view_init(elev=25, azim=azim)
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.set_zlim(zmin, zmax)
            ax.set_xlabel("x", fontsize=fs(11))
            ax.set_ylabel("y", fontsize=fs(11))
            ax.set_zlabel("z", fontsize=fs(11))
            ax.set_title(f"Surface animation: z = {tx(f)}  azimuth {azim:.0f}°  ({frac*100:.0f}%)", fontsize=fs(13), fontweight="bold")
        self.start_animation(draw, duration=12.0)


class SimTab(Tab):
    title = "Simulations"
    hint = "Pick a simulation, type your own numbers,\nthen press 'Apply / Reset' and 'Play'.\nFor Newton/Taylor/Euler/Secant, the\nexpression is taken from the Graphs tab\nstyle: type it in the box below."

    def build(self, p):
        self.sims = [cls() for cls in SIMS]
        self.sim, self.running, self.t, self.dur, self.rate = self.sims[0], False, 0.0, 1.0, 1.0
        self.after_id, self.prepared = None, False
        tk.Label(p, text="Simulation:").pack(anchor="w")
        self.var = tk.StringVar(value=self.sims[0].name)
        combo = ttk.Combobox(p, textvariable=self.var, values=[s.name for s in self.sims], state="readonly", width=46)
        combo.pack(anchor="w")
        combo.bind("<<ComboboxSelected>>", lambda _e: self.choose(self.var.get()))
        tk.Label(p, text="Expression f(x) / dy/dx (for Newton, Riemann, Taylor, Euler, Secant):").pack(anchor="w", pady=(6, 2))
        self.expr_var = tk.StringVar(value="x^3 - 2x - 5")
        tk.Entry(p, textvariable=self.expr_var, width=40).pack(anchor="w")
        self.holder = tk.Frame(p)
        self.holder.pack(anchor="w", pady=6)
        self.form = None
        row = tk.Frame(p)
        row.pack(anchor="w")
        tk.Button(row, text="Apply / Reset", width=12, command=self.cmd(self.apply)).pack(side=tk.LEFT, padx=(0, 6))
        self.play_btn = tk.Button(row, text="▶ Play", width=10, command=self.cmd(self.play_pause))
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.speed = tk.Scale(p, from_=0.25, to=4, resolution=0.25, orient=tk.HORIZONTAL, length=230, label="Speed ×")
        self.speed.set(1)
        self.speed.pack(anchor="w")
        self.loop = tk.IntVar(value=1)
        tk.Checkbutton(p, text="Loop", variable=self.loop).pack(anchor="w")
        self.status = tk.Label(p, text="", anchor="w", font=("Courier", 10))
        self.status.pack(anchor="w")
        self.choose(self.sims[0].name)

    def choose(self, name):
        self.stop()
        self.sim = next(s for s in self.sims if s.name == name)
        self.var.set(name)
        for child in self.holder.winfo_children():
            child.destroy()
        self.form = Form(self.holder, self.sim.params, width=10, on_enter=self.cmd(self.apply))
        self.form.frame.pack(anchor="w")
        self.prepared = False
        if hasattr(self, "out"):
            self.show("")
            self.plot.message(self.hint)

    def read(self):
        p = {}
        for key, label_, _d in self.sim.params:
            v = self.form.get(key)
            if v is None:
                raise ValueError(f"Please fill in: {label_}")
            p[key] = v
        self.sim.check(p)
        return p

    def apply(self):
        self.stop()
        p = self.read()
        # attach expression to sims that need it
        expr_text = self.expr_var.get().strip()
        if isinstance(self.sim, (NewtonSim, RiemannSim, TaylorSim, SecantSim)):
            self.sim.expr = parse_math(expr_text)
        if isinstance(self.sim, EulerSim):
            self.sim.f_xy = parse_math(expr_text, var=X, extra={"y": Y})
        self.dur = self.sim.duration(p)
        self.rate = 1.0 if self.sim.realtime else self.dur / 15
        self.plot.fig.clear()
        self.sim.setup(self.plot.fig, p)
        self.t = 0.0
        self.sim.update(0.0)
        self.status.config(text=self.sim.label(0.0))
        self.plot.draw()
        self.show(self.sim.summary(p))
        self.prepared = True
        self.p = p

    def play_pause(self):
        if self.running:
            self.stop()
            return
        if not self.prepared:
            self.apply()
        if self.t >= self.dur:
            self.t = 0.0
        self.running = True
        self.play_btn.config(text="❚❚ Pause")
        self.last_time = time.perf_counter()
        self.tick()

    def tick(self):
        if not self.running:
            return
        try:
            now = time.perf_counter()
            dt = min(now - self.last_time, 0.1)
            self.last_time = now
            self.t += dt * self.rate * float(self.speed.get())
            if self.t >= self.dur:
                if self.loop.get():
                    self.t %= self.dur
                else:
                    self.t = self.dur
                    self.running = False
            self.sim.update(self.t)
            self.status.config(text=self.sim.label(self.t))
            self.plot.draw()
        except Exception as err:
            traceback.print_exc()
            self.running = False
            self.fail(f"The simulation stopped: {err}")
        if self.running:
            self.after_id = self.frame.after(30, self.tick)
        else:
            self.after_id = None
            self.play_btn.config(text="▶ Play")

    def stop(self):
        self.running = False
        if self.after_id is not None:
            try:
                self.frame.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None
        if hasattr(self, "play_btn"):
            self.play_btn.config(text="▶ Play")

    def deactivate(self):
        self.stop()

    def clear(self):
        self.stop()
        self.form.reset()
        self.prepared = False
        self.show("")
        self.plot.message(self.hint)


# =============================================================================
# FORMULA SHEET + MAIN WINDOW
# =============================================================================
FORMULA_SHEET = """CALCULUS FORMULA SHEET  -  kompart-s1

LIMITS
  lim(x->a) f(x) = L  means f(x) gets close to L as x gets close to a.
  Continuity at a:  lim(x->a) f(x) = f(a)
  Squeeze: if g <= f <= h and g,h -> L, then f -> L.

DERIVATIVES (power, product, quotient, chain)
  d/dx x^n = n x^(n-1)      d/dx sin x = cos x    d/dx cos x = -sin x
  d/dx e^x = e^x            d/dx ln x = 1/x       d/dx a^x = a^x ln a
  Product: (fg)' = f'g + fg'        Quotient: (f/g)' = (f'g - fg')/g^2
  Chain: dy/dx = dy/du * du/dx
  Implicit: dy/dx = -Fx / Fy   for F(x,y)=0
  Tangent: y - f(a) = f'(a)(x-a)     Normal slope = -1/f'(a)
  Linearization: L(x) = f(a) + f'(a)(x-a)

APPLICATIONS OF DERIVATIVES
  Increasing iff f' > 0, decreasing iff f' < 0
  Critical points: f' = 0 or undefined (inside domain)
  2nd derivative test: f''>0 local min, f''<0 local max
  Concave up iff f''>0, down iff f''<0; inflection where concavity changes
  Mean Value Theorem: f'(c) = [f(b)-f(a)]/(b-a) for some c in (a,b)

INTEGRALS
  Fundamental Theorem: integral[a to b] f = F(b)-F(a) where F' = f
  Average value = [1/(b-a)] integral[a to b] f(x) dx
  Improper: integral[a to oo] f = lim(b->oo) integral[a to b] f

INTEGRAL APPLICATIONS
  Area between curves: integral |f-g| dx
  Volume (disk/washer, about x-axis): pi integral (R^2 - r^2) dx
  Volume (shells, about y-axis): 2 pi integral x * height dx
  Arc length: integral sqrt(1+(f')^2) dx
  Surface area (about x-axis): 2 pi integral x sqrt(1+(f')^2) dx
  Centroid: x-bar = (1/A) integral x f(x) dx,  y-bar = (1/A) integral f^2/2 dx

SERIES
  Geometric: sum r^n converges iff |r|<1, sum = a/(1-r)
  p-series: sum 1/n^p converges iff p>1
  Ratio test: lim |a(n+1)/a(n)| <1 converges, >1 diverges
  Root test: lim |a_n|^(1/n) <1 converges
  Alternating: if a_n decreasing to 0, series converges
  Taylor: f(x) = sum f^(n)(a)/n! * (x-a)^n

DIFFERENTIAL EQUATIONS
  Separable: dy/dx = g(x)h(y) -> integral dy/h(y) = integral g(x) dx
  Exponential: dy/dt = ky -> y = y0 e^(kt)
  Logistic: dy/dt = r y (1 - y/K) -> y = K / (1 + A e^(-rt)), A=(K-y0)/y0
  Euler: y(n+1) = y(n) + h f(x(n), y(n))

MULTIVARIABLE
  Gradient: grad f = (fx, fy); direction of steepest ascent
  Tangent plane: z = f(a,b) + fx(x-a) + fy(y-b)
  2nd derivative test: D = fxx*fyy - fxy^2; D>0 & fxx>0 min, D>0 & fxx<0 max, D<0 saddle
  Double integral over rectangle: integral integral f dA = iterated integral
  Lagrange: grad f = lambda grad g, with g = constant

NUMERICAL
  Newton: x(n+1) = x(n) - f(x(n))/f'(x(n))
  Riemann sums: left/right/midpoint/trapezoid -> integral as n -> infinity
"""


class App:
    def __init__(self, root):
        self.root = root
        root.title(f"Calculus Suite — Calc 1 to 3  ({SOFTWARE})")
        root.geometry("1400x860")
        root.minsize(1000, 650)
        self.status = tk.Label(root, text="Tip: 3-D surfaces can be rotated by dragging with the mouse. Type expressions in x (or x,y / n).", anchor="w", relief=tk.SUNKEN)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self.tabs = []
        for cls in (LimitsTab, DerivativesTab, AnalysisTab, IntegralsTab, IntegralAppsTab,
                    SeriesTab, ODETab, GraphsTab, MultivariableTab, SimTab):
            tab = cls(self, self.nb)
            self.nb.add(tab.frame, text=cls.title)
            self.tabs.append(tab)
        self.nb.bind("<<NotebookTabChanged>>", lambda _e: self.on_tab_change())
        self.build_menu()

    def current(self):
        return self.tabs[self.nb.index(self.nb.select())]

    def on_tab_change(self):
        cur = self.current()
        for tab in self.tabs:
            if tab is not cur:
                tab.deactivate()

    def build_menu(self):
        bar = tk.Menu(self.root)
        file_m = tk.Menu(bar, tearoff=0)
        file_m.add_command(label="Save plot as PNG…", accelerator="Ctrl+S", command=self.save_plot)
        file_m.add_command(label="Save results as text…", command=self.save_text)
        file_m.add_command(label="Copy results", command=self.copy_results)
        file_m.add_separator()
        file_m.add_command(label="Quit", accelerator="Ctrl+Q", command=self.root.destroy)
        bar.add_cascade(label="File", menu=file_m)

        edit_m = tk.Menu(bar, tearoff=0)
        edit_m.add_command(label="Clear this tab", command=lambda: self.current().clear())
        edit_m.add_command(label="Clear all tabs", command=lambda: [t.clear() for t in self.tabs])
        bar.add_cascade(label="Edit", menu=edit_m)

        set_m = tk.Menu(bar, tearoff=0)
        dec_m = tk.Menu(set_m, tearoff=0)
        self.dec = tk.IntVar(value=SETTINGS["dec"])
        for d in (2, 3, 4, 6):
            dec_m.add_radiobutton(label=f"{d} decimal places", variable=self.dec, value=d, command=self.apply_settings)
        set_m.add_cascade(label="Decimal places", menu=dec_m)
        font_m = tk.Menu(set_m, tearoff=0)
        self.font = tk.DoubleVar(value=SETTINGS["font"])
        for label_, v in (("Normal", 1.0), ("Large", 1.25), ("Extra large", 1.5)):
            font_m.add_radiobutton(label=label_, variable=self.font, value=v, command=self.apply_settings)
        set_m.add_cascade(label="Drawing text size", menu=font_m)
        bar.add_cascade(label="Settings", menu=set_m)

        tabs_m = tk.Menu(bar, tearoff=0)
        for i, cls in enumerate([type(t) for t in self.tabs]):
            tabs_m.add_command(label=f"{i + 1}. {cls.title}", command=lambda i=i: self.nb.select(i))
        bar.add_cascade(label="Tabs", menu=tabs_m)

        help_m = tk.Menu(bar, tearoff=0)
        help_m.add_command(label="Formula sheet", command=self.formula_sheet)
        help_m.add_command(label="How to use", command=self.how_to)
        help_m.add_command(label="About", command=lambda: messagebox.showinfo(
            "About", f"Calculus Suite - {SOFTWARE}\nCalc 1 - Calc 3 solver with graphs, 3-D surfaces and simulations.\nBuilt with NumPy, SymPy and Matplotlib."))
        bar.add_cascade(label="Help", menu=help_m)
        self.root.config(menu=bar)
        self.root.bind("<Control-s>", lambda _e: self.save_plot())
        self.root.bind("<Control-q>", lambda _e: self.root.destroy())

    def apply_settings(self):
        SETTINGS["dec"], SETTINGS["font"] = self.dec.get(), self.font.get()
        self.status.config(text="Settings applied. Press Solve / Plot again to redraw with them.")

    def save_plot(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")], initialfile="calculus_plot.png")
        if path:
            self.current().plot.save(path)
            self.status.config(text=f"Saved {path}")

    def save_text(self):
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")], initialfile="calculus_results.txt")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.current().out.get("1.0", tk.END))
            self.status.config(text=f"Saved {path}")

    def copy_results(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.current().out.get("1.0", tk.END))
        self.status.config(text="Results copied to the clipboard.")

    def window(self, title, text, width=86, height=34):
        win = tk.Toplevel(self.root)
        win.title(title)
        box = tk.Text(win, width=width, height=height, font=("Courier", 10), wrap="word")
        bar = tk.Scrollbar(win, command=box.yview)
        box.config(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        box.insert("1.0", text)

    def formula_sheet(self):
        self.window("Calculus formula sheet", FORMULA_SHEET)

    def how_to(self):
        self.window("How to use", (
            "TABS\n"
            "  Limits           limit (both/left/right), continuity classification, table of values.\n"
            "  Derivatives      f', higher derivatives, tangent/normal, linearization, implicit dy/dx.\n"
            "  Analysis         critical points, increasing/decreasing, concavity, inflection,\n"
            "                   global max/min, asymptotes, roots, Newton's method.\n"
            "  Integrals        indefinite (with check), definite (FTC), improper, average value.\n"
            "  Integral Apps    area between curves, volumes (disk/washer/shell), arc length,\n"
            "                   surface area, centroid.\n"
            "  Series           sequence limit, series convergence tests, partial sums, Taylor.\n"
            "  Diff. Equations  dy/dx = f(x,y): exact solution (dsolve), slope field, Euler.\n"
            "  Graphs           f, f', f'' together; Riemann sums (left/right/mid/trapezoid).\n"
            "  Multivariable    partials, gradient, tangent plane, critical points (D test),\n"
            "                   double integrals, Lagrange multipliers, 3-D surface.\n"
            "  Simulations      Newton's method, Riemann sums, Taylor polynomials, Euler's method,\n"
            "                   derivative as limit of secants, logistic growth. Change numbers, Apply, Play.\n\n"
            "ANIMATIONS (every graph tab)\n"
            "  Each tab now has Animation controls: Animate -> Play/Pause, Loop, Speed.\n"
            "  Limits: x approaches a from left then right.  Derivatives: tangent point moves.\n"
            "  Analysis/Graphs: f, f', f'' are traced with a moving tangent.\n"
            "  Integrals/Integral Apps: shaded area sweeps from a to b with running total.\n"
            "  Series: partial sums S_n converge live.  ODEs: slope field + Euler traced.\n"
            "  Multivariable: the 3-D surface rotates.  Simulations: as before.\n\n"
            "TIPS\n  Type expressions like  x^3 - 2x + 1,  sin(x)/x,  exp(x),  1/n^2.\n"
            "  Use oo for infinity in Integrals (e.g. b = oo). Drag 3-D drawings to rotate.\n"
            "  Settings -> Drawing text size makes labels bigger."), width=100, height=26)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
