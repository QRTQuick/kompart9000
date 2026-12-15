#!/usr/bin/env python3
"""Trigonometry Suite (Trig 1 - Trig 3) - classic tkinter GUI.

Tabs: Right Triangle | Pythagoras | Functions | Any Triangle | Graphs |
      Identities & Equations | Polar & Complex | 3D Vectors | 3D Scenes | Simulations

SymPy      : formulas, exact values, identities, equations
NumPy      : all numeric work
Matplotlib : 2-D drawings, rotatable 3-D scenes and animations (embedded in
             tkinter through Figure + TkAgg; pyplot is never used, so no GTK).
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
from matplotlib.patches import Arc, Circle, Polygon
from matplotlib.ticker import FuncFormatter, MultipleLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3-D projection)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

SETTINGS = {"dec": 4, "font": 1.0}


def fmt(v, dec=None):
    d = SETTINGS["dec"] if dec is None else dec
    return f"{v:.{d}f}"


def fs(size):
    """Font size scaled by the user's 'Plot text size' setting."""
    return size * SETTINGS["font"]


def tx(expr):
    return str(expr).replace("**", "^").replace("pi", "π")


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


def deg_sin(d):
    return np.sin(np.radians(d))


def deg_cos(d):
    return np.cos(np.radians(d))


# =============================================================================
# 1. RIGHT TRIANGLE MATHS  (SymPy derives the formulas, NumPy evaluates them)
# =============================================================================
SIDES = {"opp": "opposite", "adj": "adjacent", "hyp": "hypotenuse"}
opp, adj, hyp, theta = sp.symbols("opp adj hyp theta", positive=True)
SYMBOLS = {"opp": opp, "adj": adj, "hyp": hyp}

EQUATIONS = {
    frozenset(("opp", "hyp")): sp.Eq(sp.sin(theta), opp / hyp),  # SOH
    frozenset(("adj", "hyp")): sp.Eq(sp.cos(theta), adj / hyp),  # CAH
    frozenset(("opp", "adj")): sp.Eq(sp.tan(theta), opp / adj),  # TOA
}
INVERSE = {sp.sin: sp.asin, sp.cos: sp.acos, sp.tan: sp.atan}


def side_formula(target, known):
    expr = sp.solve(EQUATIONS[frozenset((target, known))], SYMBOLS[target])[0]
    return sp.lambdify((theta, SYMBOLS[known]), expr, "numpy"), expr


def angle_formula(first, second):
    eq = EQUATIONS[frozenset((first, second))]
    expr = INVERSE[eq.lhs.func](eq.rhs)
    return sp.lambdify((opp, adj, hyp), expr, "numpy"), expr


def third_side(values):
    if "hyp" not in values:
        values["hyp"] = float(np.hypot(values["opp"], values["adj"]))
    elif "opp" not in values:
        values["opp"] = float(np.sqrt(values["hyp"] ** 2 - values["adj"] ** 2))
    else:
        values["adj"] = float(np.sqrt(values["hyp"] ** 2 - values["opp"] ** 2))


def solve_triangle(angle, known):
    """angle + ONE side, or TWO sides (angle=None) -> (sides, angle_deg, formulas)."""
    if angle is not None and len(known) == 1:
        if not 0 < angle < 90:
            raise ValueError("The angle must be between 0 and 90 degrees.")
        (given, value), = known.items()
        rad = np.radians(angle)
        values, formulas = dict(known), []
        for side in SIDES:
            if side != given:
                func, expr = side_formula(side, given)
                values[side] = float(func(rad, value))
                formulas.append(f"{SYMBOLS[side]} = {expr}")
        return values, angle, formulas
    if angle is None and len(known) == 2:
        first, second = known
        if "hyp" in known and any(v >= known["hyp"] for k, v in known.items() if k != "hyp"):
            raise ValueError("The hypotenuse must be the longest side.")
        func, expr = angle_formula(first, second)
        angle = float(np.degrees(func(*(known.get(k, 1.0) for k in SIDES))))
        values = dict(known)
        third_side(values)
        return values, angle, [f"theta = {expr}"]
    raise ValueError("Fill in either:\n  - an angle and ONE side, or\n  - TWO sides (leave the angle blank).")


def exact_trig_values(deg):
    """Exact sin/cos/tan/csc/sec/cot of a rational-multiple-of-pi angle, or []."""
    q = Fraction(float(deg) / 180).limit_denominator(360)
    if abs(float(q) * 180 - deg) > 1e-9:
        return [], None
    rat = sp.Rational(q.numerator, q.denominator)
    out = []
    for func in (sp.sin, sp.cos, sp.tan):
        val = func(sp.pi * rat)
        if val.has(sp.sin, sp.cos, sp.tan):
            continue
        out.append(f"{func.__name__}({fmt(deg, 2).rstrip('0').rstrip('.')}°) = " + ("undefined" if val in (sp.zoo, sp.nan) else tx(val)))
    return out, rat


# =============================================================================
# 2. PYTHAGORAS / ANY-TRIANGLE MATHS
# =============================================================================
def solve_pythagoras(a, b, c):
    given = [v for v in (a, b, c) if v is not None]
    if len(given) == 2:
        if c is None:
            c = float(np.hypot(a, b))
        elif a is None:
            if b >= c:
                raise ValueError("The hypotenuse c must be longer than leg b.")
            a = float(np.sqrt(c * c - b * b))
        else:
            if a >= c:
                raise ValueError("The hypotenuse c must be longer than leg a.")
            b = float(np.sqrt(c * c - a * a))
        return a, b, c, "right"
    if len(given) == 3:
        x, y, z = sorted([a, b, c])
        if x + y <= z:
            raise ValueError("Those lengths can't make a triangle.")
        lhs = x * x + y * y
        kind = "right" if np.isclose(lhs, z * z, rtol=1e-9) else ("acute" if lhs > z * z else "obtuse")
        return a, b, c, kind
    raise ValueError("Enter exactly TWO sides to find the third,\nor all THREE to classify the triangle.")


def from_sss(s):
    a, b, c = s["a"], s["b"], s["c"]
    if a + b <= c or a + c <= b or b + c <= a:
        raise ValueError("These sides can't form a triangle\n(the two shorter sides must add up to more than the longest).")

    def ang(x, y, z):
        return float(np.degrees(np.arccos(np.clip((y * y + z * z - x * x) / (2 * y * z), -1, 1))))

    return {"a": a, "b": b, "c": c, "A": ang(a, b, c), "B": ang(b, a, c), "C": ang(c, a, b)}


def solve_oblique(sides, angles):
    """sides {'a':..}, angles {'A':..} -> (case name, [solutions])."""
    ns, na = len(sides), len(angles)
    if ns + na != 3 or ns == 0:
        raise ValueError("Enter exactly three values, including at least one side.")
    if any(not 0 < v < 180 for v in angles.values()):
        raise ValueError("Angles must be between 0 and 180 degrees.")
    if sum(angles.values()) >= 180:
        raise ValueError("The angles of a triangle add up to 180 degrees.")
    if ns == 3:
        return "SSS (law of cosines)", [from_sss(sides)]
    if na == 2:
        (sk, sv), = sides.items()
        ang = dict(angles)
        missing = next(k for k in "ABC" if k not in ang)
        ang[missing] = 180 - sum(angles.values())
        k = sv / np.sin(np.radians(ang[sk.upper()]))
        sol = {x.lower(): float(k * np.sin(np.radians(ang[x]))) for x in "ABC"}
        sol.update(ang)
        return "ASA / AAS (law of sines)", [sol]
    (ak, av), = angles.items()
    opp_side = ak.lower()
    if opp_side not in sides:  # the angle is between the two given sides
        y, z = sides.values()
        full = dict(sides)
        full[opp_side] = float(np.sqrt(y * y + z * z - 2 * y * z * np.cos(np.radians(av))))
        return "SAS (law of cosines)", [from_sss(full)]
    x = sides[opp_side]
    yk = next(k for k in sides if k != opp_side)
    sin_y = sides[yk] * np.sin(np.radians(av)) / x
    if sin_y > 1 + 1e-12:
        raise ValueError("No triangle exists: the side opposite the given angle is too short.")
    y1 = float(np.degrees(np.arcsin(min(sin_y, 1.0))))
    cands = [y1] if abs(y1 - 90) < 1e-9 else [y1, 180 - y1]
    sols = []
    for yv in cands:
        if av + yv < 180 - 1e-9:
            ang = {ak: av, yk.upper(): yv}
            ang[next(k for k in "ABC" if k not in ang)] = 180 - av - yv
            scale = x / np.sin(np.radians(av))
            sol = {l.lower(): float(scale * np.sin(np.radians(ang[l]))) for l in "ABC"}
            sol.update(ang)
            sols.append(sol)
    if not sols:
        raise ValueError("No triangle fits these values.")
    name = "SSA (law of sines) - TWO triangles fit!" if len(sols) == 2 else "SSA (law of sines)"
    return name, sols


# =============================================================================
# 3. GRAPHS / PARSING HELPERS
# =============================================================================
TRIG_NAMES = ("sin", "cos", "tan", "csc", "sec", "cot")
GRAPH_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "csc": lambda t: 1 / np.sin(t), "sec": lambda t: 1 / np.cos(t), "cot": lambda t: 1 / np.tan(t),
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
}

X = sp.Symbol("x", real=True)
TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)


def parse_math(text):
    text = text.strip()
    if not text:
        raise ValueError("Type an expression in x, for example  sin(x)^2 + cos(x)^2")
    try:
        return parse_expr(text, local_dict={"x": X, "pi": sp.pi}, transformations=TRANSFORMS)
    except Exception:
        raise ValueError(f"I couldn't read '{text}'.\nUse x as the variable, e.g.  sin(2x)  or  tan(x)^2 + 1")


def evaluate(expr, xs):
    fn = sp.lambdify(X, expr, "numpy")
    with np.errstate(all="ignore"):
        try:
            ys = np.asarray(fn(xs), dtype=float)
        except (TypeError, ValueError):
            raise ValueError("That expression can't be evaluated for real numbers.")
    return np.broadcast_to(ys, xs.shape).copy()


def numeric_roots(expr, lo, hi, n=6000):
    fn = sp.lambdify(X, expr, "numpy")
    xs = np.linspace(lo, hi, n)
    ys = evaluate(expr, xs)
    roots = []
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


# =============================================================================
# 4. DRAWING HELPERS (2-D)
# =============================================================================
def label(ax, x, y, text, size=13, **kw):
    ax.text(x, y, text, fontsize=fs(size), fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.92), **kw)


def draw_right_triangle(ax, values, angle):
    a, o, h = values["adj"], values["opp"], values["hyp"]
    ax.fill([0, a, a], [0, 0, o], color="#cfe8ff", alpha=0.8)
    ax.plot([0, a, a, 0], [0, 0, o, 0], color="#1f5fa8", lw=3, marker="o", ms=8)
    k = 0.1 * min(a, o)
    ax.plot([a - k, a - k, a], [0, k, k], color="#1f5fa8", lw=1.8)
    pad = 0.04 * max(a, o)
    r = 0.3 * min(a, h)
    ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=0, theta2=angle, lw=2.5, color="crimson"))
    mid = np.radians(angle / 2)
    label(ax, 1.75 * r * np.cos(mid), 1.75 * r * np.sin(mid), f"{angle:.1f}°", 13, ha="center", va="center", color="crimson")
    other = 90 - angle
    r2 = 0.3 * min(o, h)
    ax.add_patch(Arc((a, o), 2 * r2, 2 * r2, theta1=180 + angle, theta2=270, lw=2.5, color="darkgreen"))
    m2 = np.radians(225 + angle / 2)
    label(ax, a + 1.75 * r2 * np.cos(m2), o + 1.75 * r2 * np.sin(m2), f"{other:.1f}°", 12, ha="center", va="center", color="darkgreen")
    label(ax, a / 2, -pad, f"adjacent = {fmt(a, 3)}", 14, ha="center", va="top")
    label(ax, a + pad, o / 2, f"opposite = {fmt(o, 3)}", 14, ha="left", va="center")
    nx, ny = -np.sin(np.radians(angle)), np.cos(np.radians(angle))
    label(ax, a / 2 + nx * 2 * pad, o / 2 + ny * 2 * pad, f"hypotenuse = {fmt(h, 3)}", 14,
          ha="center", va="center", rotation=angle, rotation_mode="anchor")
    ax.set_aspect("equal")
    ax.margins(0.3)
    ax.axis("off")
    ax.set_title(f"Right triangle  (θ = {angle:.2f}°)", fontsize=fs(16), fontweight="bold")


def draw_oblique(ax, sol, color="#cfe8ff", title=None):
    a, b, c = sol["a"], sol["b"], sol["c"]
    pts = {"A": np.array([0.0, 0.0]), "B": np.array([c, 0.0]),
           "C": np.array([b * np.cos(np.radians(sol["A"])), b * np.sin(np.radians(sol["A"]))])}
    cen = sum(pts.values()) / 3
    size = max(a, b, c)
    poly = np.array([pts["A"], pts["B"], pts["C"], pts["A"]])
    ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=0.8)
    ax.plot(poly[:, 0], poly[:, 1], color="#1f5fa8", lw=3, marker="o", ms=7)
    for name, p in pts.items():
        d = p - cen
        d = d / (np.linalg.norm(d) + 1e-12)
        q = p + d * 0.07 * size
        ax.text(q[0], q[1], name, fontsize=fs(18), fontweight="bold", color="navy", ha="center", va="center")
        ang_pos = p - d * 0.2 * size
        ax.text(ang_pos[0], ang_pos[1], f"{sol[name]:.1f}°", fontsize=fs(12), color="crimson", fontweight="bold", ha="center", va="center")
    for name, (p, q) in {"a": ("B", "C"), "b": ("C", "A"), "c": ("A", "B")}.items():
        m = (pts[p] + pts[q]) / 2
        d = m - cen
        d = d / (np.linalg.norm(d) + 1e-12)
        pos = m + d * 0.1 * size
        label(ax, pos[0], pos[1], f"{name} = {fmt(sol[name], 3)}", 12, ha="center", va="center")
    ax.set_aspect("equal")
    ax.margins(0.25)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=fs(15), fontweight="bold")


def draw_pythagoras(ax, a, b, c):
    ax.fill([0, a, 0], [0, 0, b], color="#cfe8ff", ec="#1f5fa8", lw=2.5)
    k = 0.1 * min(a, b)
    ax.plot([k, k, 0], [0, k, k], color="#1f5fa8", lw=1.8)
    squares = [
        ([0, a, a, 0], [0, 0, -a, -a], "#ffd9d9", f"a² = {fmt(a * a, 2)}\n(a = {fmt(a, 2)})", (a / 2, -a / 2)),
        ([0, -b, -b, 0], [0, 0, b, b], "#d9f5d9", f"b² = {fmt(b * b, 2)}\n(b = {fmt(b, 2)})", (-b / 2, b / 2)),
        ([a, 0, b, a + b], [0, b, a + b, a], "#fff2c4", f"c² = {fmt(c * c, 2)}\n(c = {fmt(c, 2)})", ((a + b) / 2, (a + b) / 2)),
    ]
    for xs, ys, col, text, (cx, cy) in squares:
        ax.add_patch(Polygon(np.c_[xs, ys], closed=True, fc=col, ec="0.3", lw=2, alpha=0.9))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs(13), fontweight="bold")
    ax.set_aspect("equal")
    ax.margins(0.1)
    ax.axis("off")
    ax.set_title(f"a² + b² = c²   →   {fmt(a * a, 2)} + {fmt(b * b, 2)} = {fmt(c * c, 2)}", fontsize=fs(15), fontweight="bold")


def draw_unit_circle(ax, deg):
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(t), np.sin(t), color="0.35", lw=2.5)
    ax.axhline(0, color="0.6", lw=1)
    ax.axvline(0, color="0.6", lw=1)
    for d in range(0, 360, 30):
        r = np.radians(d)
        ax.plot([0.94 * np.cos(r), 1.0 * np.cos(r)], [0.94 * np.sin(r), 1.0 * np.sin(r)], color="0.4", lw=1.5)
        ax.text(1.17 * np.cos(r), 1.17 * np.sin(r), f"{d}°", fontsize=fs(9), ha="center", va="center", color="0.35")
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    with np.errstate(all="ignore"):
        tn = np.tan(th)
    ax.plot([-1.3, 1.3], [-1.3 * tn, 1.3 * tn], color="0.7", ls="--", lw=1) if np.isfinite(tn) and abs(tn) < 50 else None
    ax.plot([0, c], [0, s], color="black", lw=3)
    ax.plot([c, c], [0, s], color="tab:red", lw=4, label=f"sin θ = {s:.4f}")
    ax.plot([0, c], [0, 0], color="tab:blue", lw=4, label=f"cos θ = {c:.4f}")
    if np.isfinite(tn) and abs(tn) < 50:
        ty = float(np.clip(tn, -1.4, 1.4))
        ax.plot([1, 1], [0, ty], color="tab:green", lw=4, label=f"tan θ = {tn:.4f}")
        ax.plot([1], [ty], "o", color="tab:green", ms=8)
    else:
        ax.plot([], [], color="tab:green", lw=4, label="tan θ = undefined")
    ax.add_patch(Arc((0, 0), 0.5, 0.5, theta1=0, theta2=deg % 360 if deg % 360 else 0.1, lw=2.5, color="crimson"))
    ax.plot([c], [s], "o", color="black", ms=11)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=fs(11))
    ax.set_title(f"Unit circle,  θ = {deg:g}°", fontsize=fs(15), fontweight="bold")


# =============================================================================
# 5. DRAWING HELPERS (3-D)
# =============================================================================
def poly3(ax, faces, color, alpha=0.9, edge="k", lw=1.0, zorder=1):
    pc = Poly3DCollection(faces, facecolors=color, edgecolors=edge, linewidths=lw, alpha=alpha)
    pc.set_zorder(zorder)
    ax.add_collection3d(pc)
    return pc


def box3(ax, x0, y0, z0, dx, dy, dz, color="#d9c7a3", alpha=0.9, edge="k"):
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    poly3(ax, [[v[i] for i in f] for f in idx], color, alpha, edge)


def ground(ax, x0, x1, y0, y1, color="#b9dca8", alpha=0.55, z=0.0):
    poly3(ax, [[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]], color, alpha, edge="0.6", lw=0.5, zorder=0)


def line3(ax, p, q, color="k", lw=2.0, ls="-"):
    ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], color=color, lw=lw, ls=ls, zorder=5)


def text3(ax, p, s, size=12, color="k"):
    ax.text(p[0], p[1], p[2], s, fontsize=fs(size), color=color, ha="center", va="center", fontweight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5), zorder=10)


def arc3(ax, c, u, v, r, a0, a1, color="crimson", lw=2.5):
    t = np.linspace(a0, a1, 40)
    c, u, v = (np.asarray(q, float) for q in (c, u, v))
    pts = c[None, :] + r * (np.cos(t)[:, None] * u[None, :] + np.sin(t)[:, None] * v[None, :])
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=lw, zorder=5)


def fit3(ax, pts, pad=0.1):
    ax.computed_zorder = False  # draw in our zorder: ground < solids < lines < labels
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


def person3(ax, x, y, h, color="#2a4d8f"):
    hip, sh, w = 0.5 * h, 0.82 * h, 0.08 * h
    line3(ax, (x, y, hip), (x, y - w, 0), color, 3.5)
    line3(ax, (x, y, hip), (x, y + w, 0), color, 3.5)
    line3(ax, (x, y, hip), (x, y, sh), color, 4.5)
    line3(ax, (x, y, sh - 0.03 * h), (x, y - 1.6 * w, hip + 0.06 * h), color, 3)
    line3(ax, (x, y, sh - 0.03 * h), (x, y + 1.6 * w, hip + 0.06 * h), color, 3)
    ax.scatter([x], [y], [0.91 * h], s=170, color="#e0b48f", edgecolors="k", depthshade=False, zorder=6)


def wedge3(ax, a, o, w, color="#e7c9a0"):
    P = [(0, 0, 0), (a, 0, 0), (a, 0, o)]
    Q = [(0, w, 0), (a, w, 0), (a, w, o)]
    poly3(ax, [P, Q, [P[0], P[1], Q[1], Q[0]], [P[1], P[2], Q[2], Q[1]], [P[0], P[2], Q[2], Q[0]]], color, 0.9)


# =============================================================================
# 6. 3-D SCENES  (chosen from the user's problem text)
# =============================================================================
class Scene:
    name = ""
    keywords = ()
    fields = []     # (key, label, default, kind) kind: len | ang | brg
    optional = ()

    def solve(self, p):
        raise NotImplementedError

    def draw(self, ax, p, r):
        raise NotImplementedError


class HouseScene(Scene):
    name = "House & roof (pitch, rafters)"
    keywords = ("house", "roof", "rafter", "gable", "pitch", "truss", "attic", "shed", "cabin", "bungalow")
    fields = [("W", "House width (span)", 8, "len"), ("L", "House length", 10, "len"),
              ("H", "Wall height", 3, "len"), ("theta", "Roof pitch angle (deg)", 30, "ang")]

    def solve(self, p):
        W, L, H, t = p["W"], p["L"], p["H"], np.radians(p["theta"])
        half = W / 2
        rise, rafter = half * np.tan(t), half / np.cos(t)
        r = dict(half=half, rise=rise, rafter=rafter, area=2 * rafter * L)
        u = p["unit"]
        return r, [
            f"Roof rise = (W/2)·tan θ = {fmt(rise)} {u}",
            f"Rafter length = (W/2)/cos θ = {fmt(rafter)} {u}",
            f"Ridge height = H + rise = {fmt(H + rise)} {u}",
            f"Roof area (2 sides) = 2·rafter·L = {fmt(r['area'])} {u}²",
            f"Pitch = {fmt(12 * np.tan(t), 2)} in 12",
            f"Gable end area = ½·W·rise = {fmt(0.5 * W * rise)} {u}²",
        ]

    def draw(self, ax, p, r):
        W, L, H, t = p["W"], p["L"], p["H"], np.radians(p["theta"])
        half, rise = r["half"], r["rise"]
        e = 0.012 * L
        ground(ax, -0.3 * W, 1.3 * W, -0.3 * L, 1.3 * L)
        box3(ax, 0, 0, 0, W, L, H, "#f3e3c3")
        for y in (0, L):
            poly3(ax, [[(0, y, H), (W, y, H), (half, y, H + rise)]], "#f3e3c3")
        poly3(ax, [[(0, 0, H), (half, 0, H + rise), (half, L, H + rise), (0, L, H)]], "#b5523b", 0.95)
        poly3(ax, [[(W, 0, H), (half, 0, H + rise), (half, L, H + rise), (W, L, H)]], "#9c432f", 0.95)
        poly3(ax, [[(0.42 * W, -e, 0), (0.58 * W, -e, 0), (0.58 * W, -e, 0.72 * H), (0.42 * W, -e, 0.72 * H)]], "#7b4a2a")
        for x0 in (0.12, 0.72):
            poly3(ax, [[(x0 * W, -e, 0.4 * H), ((x0 + 0.16) * W, -e, 0.4 * H), ((x0 + 0.16) * W, -e, 0.75 * H), (x0 * W, -e, 0.75 * H)]], "#9fd3f5")
        line3(ax, (half, -3 * e, H), (half, -3 * e, H + rise), "crimson", 2.5, "--")
        line3(ax, (0, -3 * e, H), (half, -3 * e, H), "0.3", 1.5, "--")
        arc3(ax, (0, -3 * e, H), (1, 0, 0), (0, 0, 1), 0.3 * half, 0, t)
        text3(ax, (0.55 * half * np.cos(t / 2), -3 * e, H + 0.55 * half * np.sin(t / 2)), f"{p['theta']:g}°", 12, "crimson")
        text3(ax, (half, -3 * e, H + rise / 2), f"rise {fmt(rise, 2)}", 11)
        text3(ax, (0.3 * half, -3 * e, H + 0.62 * rise), f"rafter {fmt(r['rafter'], 2)}", 11)
        fit3(ax, [(-0.2 * W, -0.2 * L, 0), (1.2 * W, 1.2 * L, H + rise)])


class TowerScene(Scene):
    name = "Tree / tower / building (angle of elevation)"
    keywords = ("tree", "tower", "building", "pole", "flagpole", "skyscraper", "monument", "statue", "mast", "church", "elevation", "height of")
    fields = [("d", "Distance to the base", 40, "len"), ("alpha", "Angle of elevation to top (deg)", 35, "ang"),
              ("eye", "Observer eye height", 1.6, "len")]

    def solve(self, p):
        d, a, eye = p["d"], np.radians(p["alpha"]), p["eye"]
        height = eye + d * np.tan(a)
        sight = d / np.cos(a)
        r = dict(height=height, sight=sight)
        u = p["unit"]
        return r, [f"Height above eye level = d·tan α = {fmt(d * np.tan(a))} {u}",
                   f"Total height = eye + d·tan α = {fmt(height)} {u}",
                   f"Line of sight = d / cos α = {fmt(sight)} {u}"]

    def draw(self, ax, p, r):
        d, a, eye, h = p["d"], np.radians(p["alpha"]), p["eye"], r["height"]
        bw = max(0.12 * h, 1.5)
        ground(ax, -0.2 * d, 1.3 * d, -0.6 * d, 0.6 * d)
        box3(ax, d, -bw / 2, 0, bw, bw, h, "#c9c9d6")
        person3(ax, 0, 0, eye / 0.93)
        line3(ax, (0, 0, eye), (d, 0, h), "crimson", 2.5, "--")
        line3(ax, (0, 0, eye), (d, 0, eye), "0.3", 1.5, "--")
        line3(ax, (d, 0, eye), (d, 0, h), "0.3", 1.5, "--")
        arc3(ax, (0, 0, eye), (1, 0, 0), (0, 0, 1), 0.22 * d, 0, a)
        text3(ax, (0.32 * d * np.cos(a / 2), 0, eye + 0.32 * d * np.sin(a / 2)), f"{p['alpha']:g}°", 12, "crimson")
        text3(ax, (d / 2, 0, 0), f"d = {fmt(d, 1)}", 11)
        text3(ax, (d, 0, (eye + h) / 2), f"h = {fmt(h, 2)}", 12)
        fit3(ax, [(-0.1 * d, -0.4 * d, 0), (1.15 * d, 0.4 * d, h)])


def ellipsoid3(ax, c, rx, ry, rz, color, n=14, m=9):
    u = np.linspace(0, 2 * np.pi, n + 1)
    v = np.linspace(0, np.pi, m + 1)
    X_ = c[0] + rx * np.outer(np.cos(u), np.sin(v))
    Y_ = c[1] + ry * np.outer(np.sin(u), np.sin(v))
    Z_ = c[2] + rz * np.outer(np.ones_like(u), np.cos(v))
    faces = [[(X_[i, j], Y_[i, j], Z_[i, j]), (X_[i + 1, j], Y_[i + 1, j], Z_[i + 1, j]),
              (X_[i + 1, j + 1], Y_[i + 1, j + 1], Z_[i + 1, j + 1]), (X_[i, j + 1], Y_[i, j + 1], Z_[i, j + 1])]
             for i in range(n) for j in range(m)]
    poly3(ax, faces, color, 0.95, edge="#1d5e28", lw=0.3)


def tree3(ax, x, y, h):
    trunk = 0.04 * h
    box3(ax, x - trunk, y - trunk, 0, 2 * trunk, 2 * trunk, 0.5 * h, "#7a4b24")
    ellipsoid3(ax, (x, y, 0.72 * h), 0.28 * h, 0.28 * h, 0.28 * h, "#2e8b3d")


def object3(ax, kind, h):
    if kind == "tree":
        tree3(ax, 0, 0, h)
    elif kind == "pole":
        w = 0.025 * h
        box3(ax, -w, -w, 0, 2 * w, 2 * w, h, "#b0b0b0")
    elif kind == "building":
        w = 0.18 * h
        box3(ax, -w, -w, 0, 2 * w, 2 * w, h, "#c9c9d6")
    else:
        person3(ax, 0, 0, h)


class PersonScene(Scene):
    name = "Object & shadow (person, tree, pole, building)"
    keywords = ("shadow", "sun", "person", "man", "woman", "boy", "girl", "student", "body", "human", "child", "athlete", "stick")
    fields = [("h", "Object height", 1.75, "len"), ("elev", "Sun elevation angle (deg)", 40, "ang"),
              ("shadow", "Shadow length (leave blank to compute)", None, "len")]
    optional = ("elev", "shadow")

    def solve(self, p):
        h = p["h"]
        if p["elev"] is not None and p["shadow"] is not None:
            raise ValueError("Give EITHER the sun's elevation OR the shadow length, and leave the other blank.")
        if p["elev"] is None and p["shadow"] is None:
            raise ValueError("Give the sun's elevation or the shadow length.")
        if p["elev"] is not None:
            el = np.radians(p["elev"])
            s = h / np.tan(el)
        else:
            s = p["shadow"]
            el = np.arctan(h / s)
        u = p["unit"]
        r = dict(shadow=s, el=el, ray=h / np.sin(el))
        return r, [f"Shadow length = h / tan(elevation) = {fmt(s)} {u}",
                   f"Sun elevation = {fmt(np.degrees(el), 3)}°",
                   f"Sun ray from head to shadow tip = h / sin = {fmt(r['ray'])} {u}"]

    def draw(self, ax, p, r):
        h, s, el = p["h"], r["shadow"], r["el"]
        ground(ax, -0.5 * h, s + 1.5 * h, -1.5 * h, 1.5 * h)
        object3(ax, p.get("kind", "person"), h)
        line3(ax, (0, 0, 0), (s, 0, 0), "#333333", 9)
        dirv = np.array([-s, 0, h]) / np.hypot(s, h)
        sun = np.array([0, 0, h]) + dirv * 1.2 * max(h, s)
        line3(ax, (s, 0, 0), tuple(sun), "darkorange", 2.5, "--")
        ax.scatter([sun[0]], [sun[1]], [sun[2]], s=500, color="gold", edgecolors="darkorange", depthshade=False, zorder=6)
        arc3(ax, (s, 0, 0), (-1, 0, 0), (0, 0, 1), 0.3 * min(s, 2 * h) + 0.1, 0, el)
        text3(ax, (s - 0.45 * min(s, 2 * h) * np.cos(el / 2) - 0.1, 0, 0.45 * min(s, 2 * h) * np.sin(el / 2) + 0.1), f"{np.degrees(el):.1f}°", 12, "crimson")
        text3(ax, (s / 2, 0, -0.12 * h), f"shadow {fmt(s, 2)}", 11)
        text3(ax, (0, -0.35 * h, h / 2), f"h = {fmt(h, 2)}", 11)
        fit3(ax, [(-0.5 * h, -1.2 * h, 0), (s + h, 1.2 * h, max(sun[2], h))])


class LadderScene(Scene):
    name = "Ladder against a wall"
    keywords = ("ladder", "wall", "lean", "leaning", "scaffold", "window")
    fields = [("L", "Ladder length", 5, "len"), ("theta", "Angle with the ground (deg)", 75, "ang")]

    def solve(self, p):
        L, t = p["L"], np.radians(p["theta"])
        reach, base = L * np.sin(t), L * np.cos(t)
        u = p["unit"]
        ok = "SAFE (about the 75° rule)" if 70 <= p["theta"] <= 78 else "NOT in the safe 70°–78° range"
        return dict(reach=reach, base=base), [
            f"Height reached = L·sin θ = {fmt(reach)} {u}",
            f"Distance from wall = L·cos θ = {fmt(base)} {u}",
            f"Ratio up : out = {fmt(np.tan(t), 2)} : 1",
            f"Safety check: {ok}"]

    def draw(self, ax, p, r):
        L, t = p["L"], np.radians(p["theta"])
        reach, base = r["reach"], r["base"]
        ww = max(0.7 * L, 2.5)
        ground(ax, -0.2 * L, base + 0.4 * L, -ww / 2, ww / 2)
        poly3(ax, [[(0, -ww / 2, 0), (0, ww / 2, 0), (0, ww / 2, reach * 1.25), (0, -ww / 2, reach * 1.25)]], "#e6e0d4", 0.85)
        for y in (-0.22, 0.22):
            line3(ax, (base, y, 0), (0, y, reach), "#8b5a2b", 4)
        for f in np.linspace(0.12, 0.92, 9):
            line3(ax, (base * (1 - f), -0.22, reach * f), (base * (1 - f), 0.22, reach * f), "#8b5a2b", 2)
        arc3(ax, (base, 0, 0), (-1, 0, 0), (0, 0, 1), 0.28 * L, 0, t)
        text3(ax, (base - 0.4 * L * np.cos(t / 2), 0, 0.4 * L * np.sin(t / 2)), f"{p['theta']:g}°", 12, "crimson")
        text3(ax, (0, 0, reach * 1.1), f"reach {fmt(reach, 2)}", 11)
        text3(ax, (base / 2, 0, -0.06 * L), f"base {fmt(base, 2)}", 11)
        fit3(ax, [(-0.2 * L, -ww / 2, 0), (base + 0.4 * L, ww / 2, reach * 1.25)])


class RampScene(Scene):
    name = "Ramp / slope / roadway"
    keywords = ("ramp", "slope", "incline", "wheelchair", "driveway", "hill", "road", "grade", "stairs", "loading")
    fields = [("rise", "Vertical rise", 0.6, "len"), ("theta", "Slope angle (deg)", 4.76, "ang"),
              ("width", "Ramp width", 1.2, "len")]

    def solve(self, p):
        rise, t = p["rise"], np.radians(p["theta"])
        run, length = rise / np.tan(t), rise / np.sin(t)
        u = p["unit"]
        return dict(run=run, length=length), [
            f"Horizontal run = rise / tan θ = {fmt(run)} {u}",
            f"Ramp length = rise / sin θ = {fmt(length)} {u}",
            f"Gradient = tan θ = {fmt(100 * np.tan(t), 2)} %",
            f"Ratio 1 : {fmt(run / rise, 1)}  (accessibility limit is about 1 : 12 = 4.76°)"]

    def draw(self, ax, p, r):
        rise, run, w, t = p["rise"], r["run"], p["width"], np.radians(p["theta"])
        ground(ax, -0.12 * run, 1.15 * run, -0.8 * w, 1.8 * w)
        wedge3(ax, run, rise, w)
        arc3(ax, (0, -0.03 * w, 0), (1, 0, 0), (0, 0, 1), 0.2 * run, 0, t)
        text3(ax, (0.3 * run, -0.03 * w, 0.4 * rise), f"{p['theta']:g}°", 12, "crimson")
        text3(ax, (run / 2, -0.5 * w, 0), f"run {fmt(run, 2)}", 11)
        text3(ax, (run * 1.06, -0.1 * w, rise / 2), f"rise {fmt(rise, 2)}", 11)
        text3(ax, (run / 2, 1.0 * w, rise * 0.65), f"length {fmt(r['length'], 2)}", 11, "crimson")
        fit3(ax, [(-0.12 * run, -0.8 * w, 0), (1.15 * run, 1.8 * w, max(rise, 0.25 * run))])


class LighthouseScene(Scene):
    name = "Lighthouse / cliff & boat (angle of depression)"
    keywords = ("lighthouse", "boat", "ship", "sea", "depression", "harbor", "harbour", "ocean", "cliff", "lake", "river", "swimmer")
    fields = [("H", "Height of observer above water", 45, "len"), ("delta", "Angle of depression to boat (deg)", 12, "ang")]

    def solve(self, p):
        H, dl = p["H"], np.radians(p["delta"])
        d, sight = H / np.tan(dl), H / np.sin(dl)
        u = p["unit"]
        return dict(d=d, sight=sight), [
            f"Horizontal distance = H / tan δ = {fmt(d)} {u}",
            f"Line of sight = H / sin δ = {fmt(sight)} {u}",
            "Angle of depression = angle of elevation from the boat (alternate angles)."]

    def draw(self, ax, p, r):
        H, d, dl = p["H"], r["d"], np.radians(p["delta"])
        poly3(ax, [[(-0.2 * d, -0.3 * d, 0), (1.2 * d, -0.3 * d, 0), (1.2 * d, 0.3 * d, 0), (-0.2 * d, 0.3 * d, 0)]], "#6ab0e6", 0.45, edge="0.6", lw=0.5, zorder=0)
        wt = max(0.05 * H, 0.04 * d)
        box3(ax, -wt, -wt, 0, 2 * wt, 2 * wt, H, "#f7f7f7")
        box3(ax, -1.4 * wt, -1.4 * wt, H, 2.8 * wt, 2.8 * wt, 0.1 * H, "#d94b4b")
        bl = 0.07 * d
        box3(ax, d - bl / 2, -bl / 4, 0, bl, bl / 2, 0.05 * d, "#8b4513")
        line3(ax, (d, 0, 0.05 * d), (d, 0, 0.16 * d), "k", 2.5)
        poly3(ax, [[(d, 0, 0.16 * d), (d, 0, 0.06 * d), (d - 0.04 * d, 0, 0.06 * d)]], "white", 0.95)
        top = (0, 0, H)
        line3(ax, top, (d, 0, 0.03 * d), "crimson", 2.5, "--")
        line3(ax, top, (d, 0, H), "0.3", 1.5, "--")
        arc3(ax, top, (1, 0, 0), (0, 0, -1), 0.25 * d, 0, dl)
        text3(ax, (0.36 * d * np.cos(dl / 2), 0, H - 0.36 * d * np.sin(dl / 2)), f"{p['delta']:g}°", 12, "crimson")
        text3(ax, (d / 2, 0, -0.04 * d), f"d = {fmt(d, 1)}", 11)
        text3(ax, (-2 * wt, 0, H / 2), f"H = {fmt(H, 1)}", 11)
        fit3(ax, [(-0.2 * d, -0.3 * d, 0), (1.2 * d, 0.3 * d, max(H, 0.2 * d))])


class BoxScene(Scene):
    name = "Room / box (space diagonal)"
    keywords = ("room", "box", "diagonal", "cuboid", "cube", "container", "warehouse", "wire", "pipe", "rod", "crate", "classroom")
    fields = [("L", "Length", 5, "len"), ("W", "Width", 4, "len"), ("H", "Height", 3, "len")]

    def solve(self, p):
        L, W, H = p["L"], p["W"], p["H"]
        bd, sd = np.hypot(L, W), np.sqrt(L * L + W * W + H * H)
        u = p["unit"]
        floor = np.degrees(np.arctan(H / bd))
        return dict(bd=bd, sd=sd, floor=floor), [
            f"Floor diagonal = √(L²+W²) = {fmt(bd)} {u}",
            f"Space diagonal = √(L²+W²+H²) = {fmt(sd)} {u}",
            f"Angle of space diagonal with the floor = atan(H / floor diagonal) = {fmt(floor)}°",
            f"Angle with the vertical edge = acos(H / diagonal) = {fmt(np.degrees(np.arccos(H / sd)))}°",
            f"Volume = {fmt(L * W * H)} {u}³,  surface area = {fmt(2 * (L * W + L * H + W * H))} {u}²"]

    def draw(self, ax, p, r):
        L, W, H = p["L"], p["W"], p["H"]
        box3(ax, 0, 0, 0, L, W, H, "#cfe3f7", alpha=0.18)
        line3(ax, (0, 0, 0), (L, W, H), "crimson", 3.5)
        line3(ax, (0, 0, 0), (L, W, 0), "royalblue", 2.5, "--")
        line3(ax, (L, W, 0), (L, W, H), "0.3", 2, "--")
        f = np.radians(r["floor"])
        arc3(ax, (0, 0, 0), (L / r["bd"], W / r["bd"], 0), (0, 0, 1), 0.3 * min(L, W, H) + 0.2, 0, f)
        text3(ax, (L / 2, W / 2, H / 2), f"d = {fmt(r['sd'], 2)}", 12, "crimson")
        text3(ax, (L / 2, W / 2, -0.04 * H), f"{fmt(r['bd'], 2)}", 11, "royalblue")
        text3(ax, (L / 2, -0.04 * W, 0), f"L = {L:g}", 10)
        text3(ax, (-0.04 * L, W / 2, 0), f"W = {W:g}", 10)
        text3(ax, (-0.04 * L, 0, H / 2), f"H = {H:g}", 10)
        fit3(ax, [(0, 0, 0), (L, W, H)])


class PyramidScene(Scene):
    name = "Pyramid / tent (square base)"
    keywords = ("pyramid", "tent", "cone", "apex", "roof of a tower", "spire")
    fields = [("s", "Base side", 6, "len"), ("h", "Vertical height", 4, "len")]

    def solve(self, p):
        s, h = p["s"], p["h"]
        slant = np.hypot(h, s / 2)
        edge = np.sqrt(h * h + s * s / 2)
        face = np.degrees(np.arctan(h / (s / 2)))
        eang = np.degrees(np.arctan(h / (s / np.sqrt(2))))
        u = p["unit"]
        return dict(slant=slant, face=face), [
            f"Slant height = √(h²+(s/2)²) = {fmt(slant)} {u}",
            f"Lateral edge = √(h²+s²/2) = {fmt(edge)} {u}",
            f"Face angle with the base = atan(h/(s/2)) = {fmt(face)}°",
            f"Edge angle with the base = atan(h/(s/√2)) = {fmt(eang)}°",
            f"Volume = s²h/3 = {fmt(s * s * h / 3)} {u}³",
            f"Lateral surface = 2·s·slant = {fmt(2 * s * slant)} {u}²"]

    def draw(self, ax, p, r):
        s, h = p["s"], p["h"]
        c = [(-s / 2, -s / 2, 0), (s / 2, -s / 2, 0), (s / 2, s / 2, 0), (-s / 2, s / 2, 0)]
        apex = (0, 0, h)
        poly3(ax, [c], "#e8d9a8", 0.9)
        cols = ["#f0c987", "#e0b06a", "#d99a50", "#e9bd78"]
        for i in range(4):
            poly3(ax, [[c[i], c[(i + 1) % 4], apex]], cols[i], 0.93)
        mid = (0, -s / 2, 0)
        line3(ax, apex, mid, "crimson", 3)
        line3(ax, apex, (0, 0, 0), "0.2", 2, "--")
        line3(ax, (0, 0, 0), mid, "0.2", 2, "--")
        f = np.radians(r["face"])
        arc3(ax, mid, (0, 1, 0), (0, 0, 1), 0.2 * s, 0, f)
        text3(ax, (0, -s / 2 + 0.3 * s * np.cos(f / 2), 0.3 * s * np.sin(f / 2)), f"{r['face']:.1f}°", 11, "crimson")
        text3(ax, (0, -s / 4 - 0.1 * s, h / 2 + 0.1 * h), f"slant {fmt(r['slant'], 2)}", 11, "crimson")
        text3(ax, (0.06 * s, 0, h / 2), f"h = {h:g}", 11)
        fit3(ax, [(-s / 2, -s / 2, 0), (s / 2, s / 2, h)])


class DroneScene(Scene):
    name = "Drone / aircraft (bearing & elevation)"
    keywords = ("drone", "plane", "aircraft", "airplane", "helicopter", "bearing", "radar", "kite", "balloon", "flying", "flight", "satellite")
    fields = [("d", "Horizontal ground distance", 60, "len"), ("bearing", "Bearing from north, clockwise (deg)", 50, "brg"),
              ("alt", "Altitude", 30, "len")]

    def solve(self, p):
        d, b, alt = p["d"], np.radians(p["bearing"]), p["alt"]
        slant, el = np.hypot(d, alt), np.degrees(np.arctan(alt / d))
        east, north = d * np.sin(b), d * np.cos(b)
        u = p["unit"]
        return dict(slant=slant, el=el, east=east, north=north), [
            f"Slant range = √(d²+alt²) = {fmt(slant)} {u}",
            f"Elevation angle = atan(alt/d) = {fmt(el)}°",
            f"East offset = d·sin(bearing) = {fmt(east)} {u}",
            f"North offset = d·cos(bearing) = {fmt(north)} {u}",
            f"3-D position (E, N, up) = ({fmt(east, 2)}, {fmt(north, 2)}, {fmt(alt, 2)})"]

    def draw(self, ax, p, r):
        d, alt, b = p["d"], p["alt"], np.radians(p["bearing"])
        E, N = r["east"], r["north"]
        m = 1.25 * d
        ground(ax, -m, m, -m, m)
        line3(ax, (0, 0, 0), (0, m, 0), "0.3", 2)
        line3(ax, (0, 0, 0), (m, 0, 0), "0.3", 2)
        text3(ax, (0, m * 1.06, 0), "N", 13)
        text3(ax, (m * 1.06, 0, 0), "E", 13)
        line3(ax, (0, 0, 0), (E, N, 0), "royalblue", 3)
        line3(ax, (E, N, 0), (E, N, alt), "0.3", 2, "--")
        line3(ax, (0, 0, 0), (E, N, alt), "crimson", 3)
        arm = 0.07 * d
        line3(ax, (E - arm, N, alt), (E + arm, N, alt), "k", 4)
        line3(ax, (E, N - arm, alt), (E, N + arm, alt), "k", 4)
        ax.scatter([E], [N], [alt], s=120, color="darkorange", depthshade=False, edgecolors="k", zorder=6)
        t = np.linspace(0, b, 40)
        rr = 0.35 * d
        ax.plot(rr * np.sin(t), rr * np.cos(t), 0 * t, color="darkgreen", lw=3, zorder=5)
        text3(ax, (0.62 * d * np.sin(b / 2), 0.62 * d * np.cos(b / 2), 0), f"bearing {p['bearing']:g}°", 11, "darkgreen")
        u = np.array([E, N, 0]) / d
        arc3(ax, (0, 0, 0), u, (0, 0, 1), 0.28 * d, 0, np.radians(r["el"]))
        text3(ax, tuple(0.3 * d * u + np.array([0, 0, 0.2 * d])), f"{r['el']:.1f}°", 11, "crimson")
        text3(ax, (E, N, alt * 1.18 + 0.02 * d), f"slant {fmt(r['slant'], 1)}", 11, "crimson")
        fit3(ax, [(-m, -m, 0), (m, m, max(alt * 1.3, 0.3 * d))])


SCENES = [HouseScene(), TowerScene(), PersonScene(), LadderScene(), RampScene(),
          LighthouseScene(), BoxScene(), PyramidScene(), DroneScene()]


def detect_scene(text):
    low = text.lower()
    scores = [sum(1 for kw in s.keywords if kw in low) for s in SCENES]
    best = max(scores)
    return SCENES[scores.index(best)] if best > 0 else None


def extract_numbers(text):
    angles, others = [], []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(°|degrees?|deg\b)?", text):
        (angles if m.group(2) else others).append(float(m.group(1)))
    return angles, others


# =============================================================================
# 7. SIMULATIONS (driven by the numbers the user types in)
# =============================================================================
def sun_geometry(lat, day, hour):
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + day) / 365)
    phi = np.radians(lat)
    ha = np.radians(15 * (np.asarray(hour, float) - 12))
    sin_el = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    el = np.arcsin(np.clip(sin_el, -1, 1))
    cos_az = (np.sin(decl) - np.sin(el) * np.sin(phi)) / (np.cos(el) * np.cos(phi) + 1e-12)
    az = np.arccos(np.clip(cos_az, -1, 1))
    az = np.where(ha > 0, 2 * np.pi - az, az)
    return np.degrees(el), np.degrees(az), np.degrees(decl)


def equation_of_time(day):
    b = 2 * np.pi * (day - 81) / 364
    return 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)


def hm(hours):
    hours = hours % 24
    h, m = int(hours), int(round((hours % 1) * 60))
    if m == 60:
        h, m = (h + 1) % 24, 0
    return f"{h:02d}:{m:02d}"


class Sim:
    name = ""
    params = []        # (key, label, default)
    realtime = True    # True: 1 simulated second per real second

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


class ProjectileSim(Sim):
    name = "Projectile motion (ball, cannon, football)"
    params = [("v0", "Launch speed (m/s)", 20), ("ang", "Launch angle (deg)", 45),
              ("h0", "Launch height (m)", 1.5), ("g", "Gravity (m/s²)", 9.81)]

    def check(self, p):
        if p["v0"] <= 0 or p["g"] <= 0 or p["h0"] < 0 or not 0 < p["ang"] < 90:
            raise ValueError("Speed and gravity must be positive, height ≥ 0,\nand the angle between 0 and 90 degrees.")

    def derive(self, p):
        th = np.radians(p["ang"])
        vx, vy = p["v0"] * np.cos(th), p["v0"] * np.sin(th)
        T = (vy + np.sqrt(vy * vy + 2 * p["g"] * p["h0"])) / p["g"]
        return dict(vx=vx, vy=vy, T=T, R=vx * T, H=p["h0"] + vy * vy / (2 * p["g"]), v0=p["v0"])

    def duration(self, p):
        return self.derive(p)["T"]

    def setup(self, fig, p):
        self.p, d = p, self.derive(p)
        self.d = d
        ax = self.ax = fig.add_subplot(111)
        tt = np.linspace(0, d["T"], 200)
        ax.plot(d["vx"] * tt, p["h0"] + d["vy"] * tt - 0.5 * p["g"] * tt ** 2, "--", color="0.55", lw=1.5)
        ax.axhline(0, color="saddlebrown", lw=5)
        ax.set_xlim(-0.05 * d["R"] - 1, 1.08 * d["R"] + 1)
        ax.set_ylim(-0.1 * d["H"] - 0.5, 1.3 * d["H"] + 0.5)
        ax.set_aspect("equal", adjustable="datalim")
        self.trail, = ax.plot([], [], color="tab:red", lw=2.5)
        self.ball, = ax.plot([], [], "o", ms=15, color="tab:red")
        self.k = 0.22 * max(d["R"], d["H"]) / d["v0"]
        mk = lambda c: ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color=c, width=0.007)
        self.qx, self.qy, self.qv = mk("green"), mk("blue"), mk("black")
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace",
                           bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax.set_xlabel("distance (m)", fontsize=fs(12))
        ax.set_ylabel("height (m)", fontsize=fs(12))
        ax.legend(handles=[Line2D([0], [0], color=c, lw=3, label=l) for c, l in
                           (("green", "vx = v0 cos θ (constant)"), ("blue", "vy = v0 sin θ − g t"), ("black", "speed v"))],
                  loc="upper right", fontsize=fs(10))
        ax.set_title("Projectile motion", fontsize=fs(15), fontweight="bold")

    def update(self, t):
        p, d = self.p, self.d
        x = d["vx"] * t
        y = p["h0"] + d["vy"] * t - 0.5 * p["g"] * t * t
        vy = d["vy"] - p["g"] * t
        tt = np.linspace(0, t, 60)
        self.trail.set_data(d["vx"] * tt, p["h0"] + d["vy"] * tt - 0.5 * p["g"] * tt ** 2)
        self.ball.set_data([x], [y])
        for q, (u, v) in ((self.qx, (d["vx"], 0)), (self.qy, (0, vy)), (self.qv, (d["vx"], vy))):
            q.set_offsets([[x, y]])
            q.set_UVC([u * self.k], [v * self.k])
        spd = np.hypot(d["vx"], vy)
        self.txt.set_text(f"t = {t:5.2f} s\nx = {x:6.1f} m\ny = {max(y, 0):6.1f} m\nv = {spd:5.1f} m/s\nflight angle = {np.degrees(np.arctan2(vy, d['vx'])):5.1f}°")

    def summary(self, p):
        d = self.derive(p)
        vyf = d["vy"] - p["g"] * d["T"]
        return (f"Components: vx = v0·cos θ = {fmt(d['vx'], 2)} m/s,  vy0 = v0·sin θ = {fmt(d['vy'], 2)} m/s\n"
                f"Flight time = {fmt(d['T'], 3)} s\nRange = {fmt(d['R'], 2)} m\nMax height = {fmt(d['H'], 2)} m\n"
                f"Impact speed = {fmt(np.hypot(d['vx'], vyf), 2)} m/s at {fmt(abs(np.degrees(np.arctan2(vyf, d['vx']))), 1)}° below horizontal\n"
                f"(At the same height, range = v0² sin 2θ / g is largest at 45°.)")


class PendulumSim(Sim):
    name = "Pendulum (simple harmonic motion)"
    params = [("L", "Length (m)", 1.0), ("amp", "Starting angle (deg)", 30), ("g", "Gravity (m/s²)", 9.81),
              ("damp", "Air damping (0 = none)", 0.0)]

    def check(self, p):
        if p["L"] <= 0 or p["g"] <= 0 or p["damp"] < 0 or not 0 < p["amp"] < 180:
            raise ValueError("Length and gravity must be positive, damping ≥ 0,\nstarting angle between 0 and 180 degrees.")

    def duration(self, p):
        return 3 * 2 * np.pi * np.sqrt(p["L"] / p["g"])

    def setup(self, fig, p):
        self.p = p
        L, g, damp = p["L"], p["g"], p["damp"]
        T = self.duration(p)
        dt = 0.004
        n = int(T / dt) + 1
        th, w = np.empty(n), np.empty(n)
        th[0], w[0] = np.radians(p["amp"]), 0.0
        f = lambda a, b: (b, -(g / L) * np.sin(a) - damp * b)
        for i in range(n - 1):
            k1 = f(th[i], w[i])
            k2 = f(th[i] + dt / 2 * k1[0], w[i] + dt / 2 * k1[1])
            k3 = f(th[i] + dt / 2 * k2[0], w[i] + dt / 2 * k2[1])
            k4 = f(th[i] + dt * k3[0], w[i] + dt * k3[1])
            th[i + 1] = th[i] + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            w[i + 1] = w[i] + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        self.dt, self.th = dt, th
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.3]})
        r = 1.25 * L
        ax1.set_xlim(-r, r)
        ax1.set_ylim(-1.75 * L, 0.25 * L)
        ax1.set_aspect("equal")
        ax1.plot([-0.4 * L, 0.4 * L], [0, 0], color="0.3", lw=5)
        ax1.plot(L * np.sin(np.radians(p["amp"])) * np.array([1]), -L * np.cos(np.radians(p["amp"])) * np.array([1]), "x", color="0.6")
        ax1.add_patch(Arc((0, 0), 1.0 * L, 1.0 * L, theta1=270 - p["amp"], theta2=270 + p["amp"], color="0.7", ls="--"))
        self.rod, = ax1.plot([], [], color="0.2", lw=3)
        self.bob, = ax1.plot([], [], "o", ms=26, color="tab:red", mec="k")
        self.txt = ax1.text(0.03, 0.02, "", transform=ax1.transAxes, fontsize=fs(11), family="monospace",
                            bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax1.axis("off")
        ax1.set_title("Pendulum", fontsize=fs(14), fontweight="bold")
        tt = np.arange(n) * dt
        ax2.plot(tt, np.degrees(th), color="tab:blue", lw=2)
        ax2.axhline(0, color="0.6", lw=1)
        self.mark, = ax2.plot([], [], "o", color="tab:red", ms=11)
        ax2.set_xlabel("time (s)", fontsize=fs(12))
        ax2.set_ylabel("angle θ (deg)", fontsize=fs(12))
        ax2.set_title("θ(t) — a cosine-like wave", fontsize=fs(14), fontweight="bold")
        ax2.grid(alpha=0.3)

    def update(self, t):
        i = min(int(t / self.dt), len(self.th) - 1)
        a, L = self.th[i], self.p["L"]
        self.rod.set_data([0, L * np.sin(a)], [0, -L * np.cos(a)])
        self.bob.set_data([L * np.sin(a)], [-L * np.cos(a)])
        self.mark.set_data([t], [np.degrees(a)])
        self.txt.set_text(f"t = {t:.2f} s\nθ = {np.degrees(a):6.1f}°\nx = L sin θ = {L * np.sin(a):.3f} m\ny = −L cos θ = {-L * np.cos(a):.3f} m")

    def summary(self, p):
        L, g, th0 = p["L"], p["g"], np.radians(p["amp"])
        T0 = 2 * np.pi * np.sqrt(L / g)
        T = T0 * (1 + th0 ** 2 / 16 + 11 * th0 ** 4 / 3072)
        v = np.sqrt(2 * g * L * (1 - np.cos(th0)))
        return (f"Small-angle period T₀ = 2π√(L/g) = {fmt(T0, 3)} s\nPeriod for this swing ≈ {fmt(T, 3)} s\n"
                f"Frequency ≈ {fmt(1 / T, 3)} Hz\nMax speed at the bottom = √(2gL(1−cos θ₀)) = {fmt(v, 3)} m/s\n"
                f"Horizontal reach = L sin θ₀ = {fmt(L * np.sin(th0), 3)} m")


class UnitCircleSim(Sim):
    name = "Unit circle → sine & cosine waves"
    params = [("f", "Rotation speed (turns per second)", 0.25), ("A", "Radius / amplitude", 1.0)]

    def check(self, p):
        if p["f"] <= 0 or p["A"] <= 0:
            raise ValueError("Speed and radius must be positive.")

    def duration(self, p):
        return 2 / p["f"]

    def setup(self, fig, p):
        self.p = p
        A, T = p["A"], self.duration(p)
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.5]})
        tt = np.linspace(0, 2 * np.pi, 361)
        ax1.plot(A * np.cos(tt), A * np.sin(tt), color="0.4", lw=2.5)
        ax1.axhline(0, color="0.6")
        ax1.axvline(0, color="0.6")
        ax1.set_xlim(-1.4 * A, 1.4 * A)
        ax1.set_ylim(-1.4 * A, 1.4 * A)
        ax1.set_aspect("equal")
        self.radius, = ax1.plot([], [], color="k", lw=3)
        self.vs, = ax1.plot([], [], color="tab:red", lw=4)
        self.vc, = ax1.plot([], [], color="tab:blue", lw=4)
        self.pt, = ax1.plot([], [], "o", color="k", ms=12)
        self.txt = ax1.text(0.03, 0.97, "", transform=ax1.transAxes, va="top", fontsize=fs(11), family="monospace",
                            bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax1.set_title("Rotating point", fontsize=fs(14), fontweight="bold")
        ax2.set_xlim(0, T)
        ax2.set_ylim(-1.3 * A, 1.3 * A)
        ax2.axhline(0, color="0.6")
        ax2.grid(alpha=0.3)
        self.ls, = ax2.plot([], [], color="tab:red", lw=2.5, label="y = A sin(2πft)")
        self.lc, = ax2.plot([], [], color="tab:blue", lw=2.5, label="x = A cos(2πft)")
        self.hs, = ax2.plot([], [], "o", color="tab:red", ms=9)
        self.hc, = ax2.plot([], [], "o", color="tab:blue", ms=9)
        ax2.legend(loc="upper right", fontsize=fs(11))
        ax2.set_xlabel("time (s)", fontsize=fs(12))
        ax2.set_title("The waves it draws", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        A, f = self.p["A"], self.p["f"]
        a = 2 * np.pi * f * t
        c, s = A * np.cos(a), A * np.sin(a)
        self.radius.set_data([0, c], [0, s])
        self.vs.set_data([c, c], [0, s])
        self.vc.set_data([0, c], [0, 0])
        self.pt.set_data([c], [s])
        tt = np.linspace(0, t, 300)
        self.ls.set_data(tt, A * np.sin(2 * np.pi * f * tt))
        self.lc.set_data(tt, A * np.cos(2 * np.pi * f * tt))
        self.hs.set_data([t], [s])
        self.hc.set_data([t], [c])
        self.txt.set_text(f"θ = {np.degrees(a) % 360:6.1f}°\nsin θ = {np.sin(a):6.3f}\ncos θ = {np.cos(a):6.3f}")

    def summary(self, p):
        return (f"Angle θ = 2π·f·t (f = {p['f']:g} turns/s).\nPeriod = 1/f = {fmt(1 / p['f'], 3)} s.\n"
                f"The red height is A·sin θ, the blue width is A·cos θ.\nThey trace the sine and cosine waves in time.")


class FerrisSim(Sim):
    name = "Ferris wheel (height = cosine wave)"
    realtime = False
    params = [("R", "Wheel radius (m)", 15), ("c", "Ground clearance (m)", 2), ("T", "Time for one turn (s)", 60)]

    def check(self, p):
        if p["R"] <= 0 or p["T"] <= 0 or p["c"] < 0:
            raise ValueError("Radius and turn time must be positive, clearance ≥ 0.")

    def duration(self, p):
        return 2 * p["T"]

    def pos(self, t, k=0):
        R, c, T = self.p["R"], self.p["c"], self.p["T"]
        ph = 2 * np.pi * t / T + k * 2 * np.pi / 8
        return R * np.sin(ph), (R + c) - R * np.cos(ph)

    def setup(self, fig, p):
        self.p = p
        R, c, T = p["R"], p["c"], p["T"]
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.4]})
        tt = np.linspace(0, 2 * np.pi, 361)
        ax1.plot(R * np.cos(tt), R + c + R * np.sin(tt), color="0.4", lw=2.5)
        ax1.plot([-1.3 * R, 1.3 * R], [0, 0], color="saddlebrown", lw=5)
        ax1.plot([0, -0.35 * R], [R + c, 0], color="0.4", lw=3)
        ax1.plot([0, 0.35 * R], [R + c, 0], color="0.4", lw=3)
        ax1.set_xlim(-1.4 * R, 1.4 * R)
        ax1.set_ylim(-0.7 * R, 2 * R + c + 0.25 * R)
        ax1.set_aspect("equal")
        self.spokes = [ax1.plot([], [], color="0.55", lw=1.5)[0] for _ in range(8)]
        self.cabins = ax1.scatter(np.zeros(8), np.zeros(8), s=260, c=["tab:red"] + ["0.5"] * 7, zorder=5, edgecolors="k")
        self.txt = ax1.text(0.03, 0.02, "", transform=ax1.transAxes, va="bottom", fontsize=fs(11), family="monospace",
                            bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax1.axis("off")
        ax1.set_title("Ferris wheel", fontsize=fs(14), fontweight="bold")
        t = np.linspace(0, 2 * T, 400)
        ax2.plot(t, (R + c) - R * np.cos(2 * np.pi * t / T), color="tab:blue", lw=2.5)
        ax2.axhline(R + c, color="tab:green", ls="--", lw=1.5, label=f"midline {R + c:g} m")
        ax2.set_xlim(0, 2 * T)
        ax2.set_ylim(0, 2 * R + c + 1)
        ax2.grid(alpha=0.3)
        ax2.legend(loc="upper right", fontsize=fs(11))
        self.mark, = ax2.plot([], [], "o", color="tab:red", ms=12)
        ax2.set_xlabel("time (s)", fontsize=fs(12))
        ax2.set_ylabel("height of red cabin (m)", fontsize=fs(12))
        ax2.set_title("h(t) = (R + c) − R cos(2πt/T)", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        pts = np.array([self.pos(t, k) for k in range(8)])
        R, c = self.p["R"], self.p["c"]
        self.cabins.set_offsets(pts)
        for line, (x, y) in zip(self.spokes, pts):
            line.set_data([0, x], [R + c, y])
        self.mark.set_data([t], [pts[0, 1]])
        self.txt.set_text(f"t = {t:5.1f} s\nheight = {pts[0, 1]:5.1f} m")

    def summary(self, p):
        R, c, T = p["R"], p["c"], p["T"]
        return (f"Height of a cabin: h(t) = {R + c:g} − {R:g}·cos(2πt/{T:g})\nHighest point = {R * 2 + c:g} m, lowest = {c:g} m\n"
                f"Midline = {R + c:g} m, amplitude = {R:g} m, period = {T:g} s\nSpeed of a cabin = 2πR/T = {fmt(2 * np.pi * R / T, 3)} m/s")


class InclineSim(Sim):
    name = "Block on a slope (forces & friction)"
    params = [("m", "Mass (kg)", 5), ("th", "Slope angle (deg)", 30), ("mu", "Friction coefficient μ", 0.2),
              ("s", "Slope length (m)", 4), ("g", "Gravity (m/s²)", 9.81)]

    def check(self, p):
        if p["m"] <= 0 or p["s"] <= 0 or p["g"] <= 0 or p["mu"] < 0 or not 0 < p["th"] < 90:
            raise ValueError("Mass, length and gravity must be positive, μ ≥ 0,\nangle between 0 and 90 degrees.")

    def derive(self, p):
        th = np.radians(p["th"])
        N = p["m"] * p["g"] * np.cos(th)
        par = p["m"] * p["g"] * np.sin(th)
        slides = np.tan(th) > p["mu"]
        a = p["g"] * (np.sin(th) - p["mu"] * np.cos(th)) if slides else 0.0
        T = np.sqrt(2 * p["s"] / a) if slides else 4.0
        return dict(N=N, par=par, fr=(p["mu"] * N if slides else par), a=a, T=T, slides=slides)

    def duration(self, p):
        return self.derive(p)["T"]

    def setup(self, fig, p):
        self.p, self.d = p, self.derive(p)
        th, s = np.radians(p["th"]), p["s"]
        self.u = np.array([np.cos(th), np.sin(th)])
        self.n = np.array([-np.sin(th), np.cos(th)])
        ax = self.ax = fig.add_subplot(111)
        top = s * self.u
        ax.add_patch(Polygon([(0, 0), (top[0], 0), top], closed=True, fc="#e8d9a8", ec="k", lw=2))
        ax.plot([top[0], top[0]], [0, top[1]], color="0.5", ls=":")
        ax.add_patch(Arc((0, 0), 0.4 * s, 0.4 * s, theta1=0, theta2=p["th"], color="crimson", lw=2.5))
        ax.text(0.27 * s * np.cos(th / 2), 0.27 * s * np.sin(th / 2), f"{p['th']:g}°", fontsize=fs(13), color="crimson", fontweight="bold", va="center")
        self.b = 0.14 * s
        self.block = Polygon(np.zeros((4, 2)), closed=True, fc="tab:blue", ec="k", lw=2, zorder=5)
        ax.add_patch(self.block)
        self.k = 0.3 * s / (p["m"] * p["g"])
        mk = lambda c: ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color=c, width=0.006, zorder=6)
        self.qw, self.qn, self.qp, self.qf = mk("black"), mk("tab:green"), mk("purple"), mk("tab:red")
        ax.legend(handles=[Line2D([0], [0], color=c, lw=3, label=l) for c, l in
                           (("black", "weight mg"), ("tab:green", "normal N = mg cos θ"),
                            ("purple", "slope part mg sin θ"), ("tab:red", "friction"))], loc="upper right", fontsize=fs(10))
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=fs(11), family="monospace",
                           bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax.set_xlim(-0.2 * s, 1.15 * s)
        ax.set_ylim(-0.25 * s, 1.0 * s)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Forces on a block", fontsize=fs(15), fontweight="bold")

    def update(self, t):
        p, d, s = self.p, self.d, self.p["s"]
        dist = min(0.5 * d["a"] * t * t, s - self.b) if d["slides"] else 0.0
        pos = (s - self.b / 2 - dist) * self.u + self.n * self.b / 2
        h = self.b / 2
        corners = [pos + sx * h * self.u + sy * h * self.n for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.block.set_xy(np.array(corners))
        mg = p["m"] * p["g"]
        vecs = [(self.qw, np.array([0, -mg])), (self.qn, d["N"] * self.n), (self.qp, -d["par"] * self.u),
                (self.qf, d["fr"] * self.u)]
        for q, v in vecs:
            q.set_offsets([pos])
            q.set_UVC([v[0] * self.k], [v[1] * self.k])
        speed = d["a"] * t if d["slides"] else 0.0
        self.txt.set_text(f"t = {t:4.2f} s\nspeed = {speed:5.2f} m/s\nslid = {dist:5.2f} m")

    def summary(self, p):
        d = self.derive(p)
        out = (f"Weight mg = {fmt(p['m'] * p['g'], 2)} N\nNormal force N = mg·cos θ = {fmt(d['N'], 2)} N\n"
               f"Pull down the slope = mg·sin θ = {fmt(d['par'], 2)} N\n")
        if d["slides"]:
            out += (f"Kinetic friction = μN = {fmt(d['fr'], 2)} N\nAcceleration = g(sin θ − μ cos θ) = {fmt(d['a'], 3)} m/s²\n"
                    f"Time to slide {p['s']:g} m = {fmt(d['T'], 2)} s,  final speed = {fmt(d['a'] * d['T'], 2)} m/s")
        else:
            out += (f"Static friction = {fmt(d['fr'], 2)} N holds the block (tan θ ≤ μ).\n"
                    f"It starts to slide when tan θ > μ, i.e. θ > {fmt(np.degrees(np.arctan(p['mu'])), 2)}°.")
        return out


class SunSim(Sim):
    name = "Sun & shadow through the day (real clock maths)"
    realtime = False
    params = [("lat", "Latitude (deg, north +)", 4.8), ("lon", "Longitude (deg, east +)", 7.0),
              ("day", "Day of year (1-366)", datetime.date.today().timetuple().tm_yday),
              ("h", "Object height (m)", 10),
              ("tz", "UTC offset (hours)", round(-time.timezone / 3600 + (1 if time.localtime().tm_isdst > 0 else 0), 2))]

    def check(self, p):
        if not -90 <= p["lat"] <= 90 or not -180 <= p["lon"] <= 180 or not 1 <= p["day"] <= 366 or p["h"] <= 0:
            raise ValueError("Latitude −90…90, longitude −180…180, day 1…366, object height > 0.")

    def duration(self, p):
        return 24.0

    def offset(self, p):
        """Hours to add to the local clock to get solar time."""
        return (4 * (p["lon"] - 15 * p["tz"]) + equation_of_time(p["day"])) / 60

    def clock_time(self, p):
        now = datetime.datetime.now()
        return (now.hour + now.minute / 60 + now.second / 3600 + self.offset(p)) % 24

    def setup(self, fig, p):
        self.p = p
        h = p["h"]
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.3]})
        self.R = 4 * h
        tt = np.linspace(0, 2 * np.pi, 361)
        ax1.plot(self.R * np.cos(tt), self.R * np.sin(tt), color="0.5", lw=1.5)
        for name, (x, y) in {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}.items():
            ax1.text(1.1 * self.R * x, 1.1 * self.R * y, name, ha="center", va="center", fontsize=fs(14), fontweight="bold")
        ax1.plot([0], [0], "s", color="k", ms=12)
        self.shadow, = ax1.plot([], [], color="#333333", lw=7, solid_capstyle="round")
        self.sun, = ax1.plot([], [], "o", ms=22, color="gold", mec="darkorange")
        self.txt = ax1.text(0.02, 0.02, "", transform=ax1.transAxes, fontsize=fs(10), family="monospace",
                            bbox=dict(fc="white", ec="0.6", alpha=0.9))
        ax1.set_xlim(-1.3 * self.R, 1.3 * self.R)
        ax1.set_ylim(-1.9 * self.R, 1.3 * self.R)
        ax1.set_aspect("equal")
        ax1.axis("off")
        ax1.set_title("Top view: object, shadow, sun", fontsize=fs(14), fontweight="bold")
        hrs = np.linspace(0, 24, 481)
        el, _az, _d = sun_geometry(p["lat"], p["day"], hrs)
        ax2.plot(hrs, el, color="tab:orange", lw=2.5)
        ax2.axhline(0, color="0.4")
        ax2.fill_between(hrs, el, 0, where=el > 0, color="gold", alpha=0.3)
        ax2.set_xlim(0, 24)
        ax2.set_xticks(range(0, 25, 3))
        ax2.grid(alpha=0.3)
        self.mark, = ax2.plot([], [], "o", color="tab:red", ms=12)
        ax2.set_xlabel("solar time (hours)", fontsize=fs(12))
        ax2.set_ylabel("sun elevation (deg)", fontsize=fs(12))
        ax2.set_title("Sun elevation", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        p = self.p
        el, az, _ = (float(v) for v in sun_geometry(p["lat"], p["day"], t))
        azr = np.radians(az)
        self.sun.set_data([1.12 * self.R * np.sin(azr)], [1.12 * self.R * np.cos(azr)])
        self.sun.set_color("gold" if el > 0 else "0.7")
        if el > 0.5:
            length = p["h"] / np.tan(np.radians(el))
            shown = min(length, 1.2 * self.R)
            self.shadow.set_data([0, -shown * np.sin(azr)], [0, -shown * np.cos(azr)])
            info = f"shadow = h / tan(elev) = {length:.1f} m"
        else:
            self.shadow.set_data([], [])
            info = "sun is below the horizon"
        self.mark.set_data([t], [el])
        self.txt.set_text(f"solar {hm(t)}  (clock ≈ {hm(t - self.offset(p))})\nelevation {el:5.1f}°  azimuth {az:5.1f}°\n{info}")

    def label(self, t):
        return f"solar time {hm(t)}"

    def summary(self, p):
        lat, day = p["lat"], p["day"]
        _el, _az, decl = sun_geometry(lat, day, 12)
        cos_h0 = -np.tan(np.radians(lat)) * np.tan(np.radians(decl))
        noon_el = 90 - abs(lat - float(decl))
        off = self.offset(p)
        lines = [f"Solar declination δ = 23.44°·sin(360°(284+day)/365) = {fmt(float(decl), 2)}°",
                 f"Solar-noon elevation = 90° − |lat − δ| = {fmt(noon_el, 2)}°",
                 f"Shortest shadow (noon) = h / tan(elev) = {fmt(p['h'] / np.tan(np.radians(noon_el)), 2) if noon_el > 0 else 'n/a'} m"]
        if abs(cos_h0) <= 1:
            h0 = np.degrees(np.arccos(cos_h0)) / 15
            lines.append(f"Sunrise ≈ {hm(12 - h0 - off)},  sunset ≈ {hm(12 + h0 - off)}  (local clock)")
            lines.append(f"Day length = {fmt(2 * h0, 2)} hours")
        else:
            lines.append("Polar day: the sun never sets." if cos_h0 < -1 else "Polar night: the sun never rises.")
        lines.append("Elevation: sin(elev) = sin φ sin δ + cos φ cos δ cos H,  H = 15°·(solar time − 12)")
        lines.append("Press 'Now (clock)' to jump to this moment by your computer clock.")
        return "\n".join(lines)


class WaveSim(Sim):
    name = "Two waves adding up (beats & interference)"
    params = [("f1", "Wave 1 frequency (Hz)", 1.0), ("f2", "Wave 2 frequency (Hz)", 1.2),
              ("A1", "Wave 1 amplitude", 1.0), ("A2", "Wave 2 amplitude", 1.0), ("v", "Wave speed (m/s)", 2.0)]

    def check(self, p):
        if any(p[k] <= 0 for k in p):
            raise ValueError("All values must be positive.")

    def duration(self, p):
        diff = abs(p["f1"] - p["f2"])
        return 2 / diff if diff > 1e-9 else 6.0

    def setup(self, fig, p):
        self.p = p
        self.x = np.linspace(0, 10, 800)
        top, bot = fig.subplots(2, 1, sharex=True)
        amp = p["A1"] + p["A2"]
        for a in (top, bot):
            a.set_ylim(-1.2 * amp, 1.2 * amp)
            a.axhline(0, color="0.6", lw=1)
            a.grid(alpha=0.3)
        top.set_xlim(0, 10)
        self.l1, = top.plot([], [], color="tab:red", lw=2, label="wave 1")
        self.l2, = top.plot([], [], color="tab:blue", lw=2, label="wave 2")
        top.legend(loc="upper right", fontsize=fs(10))
        top.set_title("The two waves", fontsize=fs(14), fontweight="bold")
        self.ls, = bot.plot([], [], color="k", lw=2.5, label="sum")
        self.le1, = bot.plot([], [], color="0.5", ls="--", lw=1.5, label="envelope")
        self.le2, = bot.plot([], [], color="0.5", ls="--", lw=1.5)
        bot.legend(loc="upper right", fontsize=fs(10))
        bot.set_xlabel("position x (m)", fontsize=fs(12))
        bot.set_title("Their sum", fontsize=fs(14), fontweight="bold")

    def update(self, t):
        p, x = self.p, self.x
        ph1 = 2 * np.pi * p["f1"] * (t - x / p["v"])
        ph2 = 2 * np.pi * p["f2"] * (t - x / p["v"])
        y1, y2 = p["A1"] * np.sin(ph1), p["A2"] * np.sin(ph2)
        env = np.sqrt(p["A1"] ** 2 + p["A2"] ** 2 + 2 * p["A1"] * p["A2"] * np.cos(ph1 - ph2))
        self.l1.set_data(x, y1)
        self.l2.set_data(x, y2)
        self.ls.set_data(x, y1 + y2)
        self.le1.set_data(x, env)
        self.le2.set_data(x, -env)

    def summary(self, p):
        diff = abs(p["f1"] - p["f2"])
        return (f"Wavelengths λ = v/f: {fmt(p['v'] / p['f1'], 3)} m and {fmt(p['v'] / p['f2'], 3)} m\n"
                f"Beat frequency = |f1 − f2| = {fmt(diff, 3)} Hz\nAverage frequency = {fmt((p['f1'] + p['f2']) / 2, 3)} Hz\n"
                f"Loudest = A1 + A2 = {fmt(p['A1'] + p['A2'], 3)}, quietest = |A1 − A2| = {fmt(abs(p['A1'] - p['A2']), 3)}\n"
                f"Sum-to-product: sin α + sin β = 2 sin((α+β)/2) cos((α−β)/2)")


SIMS = [ProjectileSim, PendulumSim, UnitCircleSim, FerrisSim, InclineSim, SunSim, WaveSim]


# =============================================================================
# 8. GUI WIDGETS
# =============================================================================
class Form:
    """A labelled column of entry boxes. Blank default (None) = empty box."""

    def __init__(self, parent, fields, width=12, on_enter=None):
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

    def set(self, key, value):
        self.vars[key].set(f"{value:g}")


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
        self.frame = tk.Frame(notebook)
        self.left = tk.Frame(self.frame, padx=10, pady=8)
        self.left.pack(side=tk.LEFT, fill=tk.Y)
        right = tk.Frame(self.frame)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.plot = Plot(right)
        self.build(self.left)
        self.out = tk.Text(self.left, width=48, height=12, font=("Courier", 10), wrap="word")
        self.out.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.plot.message(self.hint)

    # -- helpers ------------------------------------------------------------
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
            tk.Button(row, text=text, width=10, command=self.cmd(fn)).pack(side=tk.LEFT, padx=(0, 6))
        return row

    def cmd(self, fn):
        return lambda: self.run(fn)

    def run(self, fn):
        try:
            fn()
        except ValueError as err:
            self.fail(str(err))
        except Exception as err:  # keep the window alive, show the problem
            traceback.print_exc()
            self.fail(f"Something went wrong: {err}")

    def fail(self, msg):
        messagebox.showerror("Check your input", msg)

    def show(self, text):
        self.out.delete("1.0", tk.END)
        self.out.insert("1.0", text)

    def clear(self):
        for form in self.forms:
            form.reset()
        self.show("")
        self.plot.message(self.hint)

    def deactivate(self):
        pass


# =============================================================================
# 9. TABS
# =============================================================================
class RightTriangleTab(Tab):
    title = "Right Triangle"
    hint = "Fill in an angle and one side,\nor two sides, then press Solve."

    def build(self, p):
        self.last = None
        tk.Label(p, text="Fill in what you know:\n  • an angle and ONE side, or\n  • TWO sides (leave the angle blank)", justify=tk.LEFT).pack(anchor="w", pady=(0, 6))
        self.form = self.add_form(p, [("angle", "Angle (degrees):", None), ("opp", "Opposite:", None),
                                      ("adj", "Adjacent:", None), ("hyp", "Hypotenuse:", None)], on_enter=self.cmd(self.solve))
        self.buttons(p, [("Solve", self.solve), ("3-D view", self.view3d), ("Clear", self.clear)])

    def solve(self):
        angle = self.form.get("angle")
        known = {k: v for k in SIDES if (v := self.form.get(k)) is not None}
        if (angle is not None and angle <= 0) or any(v <= 0 for v in known.values()):
            raise ValueError("All values must be greater than 0.")
        values, angle, formulas = solve_triangle(angle, known)
        self.last = (values, angle)
        lines = [f"{SIDES[k]:>10}: {fmt(values[k])}" for k in SIDES]
        lines += [f"{'angle':>10}: {fmt(angle)}°", f"{'other':>10}: {fmt(90 - angle)}°", "",
                  f"Area = ½·adj·opp = {fmt(values['adj'] * values['opp'] / 2)}",
                  f"Perimeter = {fmt(sum(values.values()))}",
                  f"Pythagoras: {fmt(values['adj'] ** 2)} + {fmt(values['opp'] ** 2)} = {fmt(values['hyp'] ** 2)}", "", "Formulas used:"]
        lines += [f"  {f}" for f in formulas]
        exact, _ = exact_trig_values(angle)
        if exact:
            lines += ["", "Exact values:"] + [f"  {e}" for e in exact]
        self.show("\n".join(lines))
        draw_right_triangle(self.plot.ax(), values, angle)
        self.plot.draw()

    def view3d(self):
        if not self.last:
            raise ValueError("Solve a triangle first, then open the 3-D view.")
        values, angle = self.last
        a, o, h = values["adj"], values["opp"], values["hyp"]
        w = 0.4 * a
        ax = self.plot.ax(True)
        wedge3(ax, a, o, w)
        arc3(ax, (0, 0, 0), (1, 0, 0), (0, 0, 1), 0.25 * a, 0, np.radians(angle))
        text3(ax, (0.4 * a, 0, 0.1 * o), f"{angle:.1f}°", 12, "crimson")
        text3(ax, (a / 2, -0.05 * w, -0.06 * o), f"adj {fmt(a, 2)}", 11)
        text3(ax, (a, -0.05 * w, o / 2), f"opp {fmt(o, 2)}", 11)
        text3(ax, (a / 2, 0, o / 2 + 0.08 * o), f"hyp {fmt(h, 2)}", 11, "crimson")
        ax.set_title("The triangle as a 3-D wedge (drag to rotate)", fontsize=fs(14), fontweight="bold")
        fit3(ax, [(0, 0, 0), (a, w, o)])
        self.plot.draw()


class PythagorasTab(Tab):
    title = "Pythagoras"
    hint = "a² + b² = c²\nEnter two sides to find the third,\nor all three to classify the triangle."

    def build(self, p):
        tk.Label(p, text="a, b = the two legs     c = hypotenuse\nEnter TWO to find the third, or ALL THREE to classify.", justify=tk.LEFT).pack(anchor="w", pady=(0, 6))
        self.form = self.add_form(p, [("a", "Leg a:", None), ("b", "Leg b:", None), ("c", "Hypotenuse c:", None)], on_enter=self.cmd(self.solve))
        self.buttons(p, [("Solve", self.solve), ("Clear", self.clear)])

    def solve(self):
        a, b, c = (self.form.get(k) for k in "abc")
        if any(v is not None and v <= 0 for v in (a, b, c)):
            raise ValueError("All sides must be greater than 0.")
        was_two = sum(v is not None for v in (a, b, c)) == 2
        a, b, c, kind = solve_pythagoras(a, b, c)
        lines = []
        if was_two:
            lines += [f"a = {fmt(a)}", f"b = {fmt(b)}", f"c = {fmt(c)}", "", "c² = a² + b²", f"{fmt(c * c)} = {fmt(a * a)} + {fmt(b * b)}",
                      "", f"Area = ab/2 = {fmt(a * b / 2)}", f"Perimeter = {fmt(a + b + c)}",
                      f"Angle opposite a = atan(a/b) = {fmt(np.degrees(np.arctan2(a, b)))}°",
                      f"Angle opposite b = atan(b/a) = {fmt(np.degrees(np.arctan2(b, a)))}°"]
        else:
            x, y, z = sorted([a, b, c])
            lines += [f"Sides: {fmt(a)}, {fmt(b)}, {fmt(c)}", f"Longest² = {fmt(z * z)},  sum of the other squares = {fmt(x * x + y * y)}",
                      "", f"This is a(n) {kind.upper()} triangle.",
                      {"right": "(the squares match, so Pythagoras holds)", "acute": "(the other squares add up to MORE than the longest²)",
                       "obtuse": "(the other squares add up to LESS than the longest²)"}[kind]]
        ints = [int(round(v)) for v in (a, b, c)]
        if all(abs(v - i) < 1e-9 and i > 0 for v, i in zip((a, b, c), ints)) and kind == "right":
            s = sorted(ints)
            g = gcd(gcd(s[0], s[1]), s[2])
            lines += ["", f"Integer Pythagorean triple ({s[0]}, {s[1]}, {s[2]}){' - primitive' if g == 1 else f' - a multiple of ({s[0] // g}, {s[1] // g}, {s[2] // g})'}"]
        self.show("\n".join(lines))
        ax = self.plot.ax()
        if kind == "right":
            x, y, z = sorted([a, b, c])
            draw_pythagoras(ax, x, y, z)
        else:
            draw_oblique(ax, from_sss({"a": a, "b": b, "c": c}), title=f"{kind.capitalize()} triangle")
        self.plot.draw()


class FunctionsTab(Tab):
    title = "Functions"
    hint = "Type an angle to see all six trig functions\non the unit circle."

    def build(self, p):
        self.form = self.add_form(p, [("angle", "Angle:", 30), ("val", "Value for inverse (−1…1):", 0.5)], on_enter=self.cmd(self.solve))
        self.unit = tk.StringVar(value="deg")
        row = tk.Frame(p)
        row.pack(anchor="w")
        for text, v in (("degrees", "deg"), ("radians", "rad"), ("gradians", "grad")):
            tk.Radiobutton(row, text=text, variable=self.unit, value=v).pack(side=tk.LEFT)
        self.buttons(p, [("Calculate", self.solve), ("Clear", self.clear)])

    def solve(self):
        ang = self.form.get("angle")
        if ang is None:
            raise ValueError("Type an angle.")
        u = self.unit.get()
        deg = ang if u == "deg" else float(np.degrees(ang)) if u == "rad" else ang * 0.9
        rad = np.radians(deg)
        s, c = np.sin(rad), np.cos(rad)

        def ratio(n, d):
            return "undefined" if abs(d) < 1e-12 else fmt(n / d)

        th = deg % 360
        quad = "on an axis" if abs(th % 90) < 1e-9 or abs(th % 90 - 90) < 1e-9 else f"Quadrant {int(th // 90) + 1}"
        ref = min(th % 180, 180 - th % 180)
        lines = [f"{fmt(deg)}°  =  {fmt(rad)} rad  =  {fmt(deg / 0.9)} grad"]
        exact, rat = exact_trig_values(deg)
        if rat is not None:
            lines.append(f"       =  {tx(sp.pi * rat)} rad")
        lines += ["", f"sin = {fmt(s)}", f"cos = {fmt(c)}", f"tan = {ratio(s, c)}", f"csc = {ratio(1, s)}", f"sec = {ratio(1, c)}", f"cot = {ratio(c, s)}",
                  "", f"{quad};  reference angle = {fmt(ref, 2)}°", f"Coterminal angles: {fmt(th, 2)}°, {fmt(th - 360, 2)}°, {fmt(th + 360, 2)}°"]
        if exact:
            lines += ["", "Exact values:"] + [f"  {e}" for e in exact]
        v = self.form.get("val")
        if v is not None:
            lines += ["", f"Inverse functions of {v:g}:"]
            if abs(v) <= 1:
                lines += [f"  asin = {fmt(np.degrees(np.arcsin(v)))}° ({fmt(np.arcsin(v))} rad)", f"  acos = {fmt(np.degrees(np.arccos(v)))}° ({fmt(np.arccos(v))} rad)"]
            else:
                lines += ["  asin / acos: only defined for −1…1"]
            lines += [f"  atan = {fmt(np.degrees(np.arctan(v)))}° ({fmt(np.arctan(v))} rad)"]
        self.show("\n".join(lines))
        draw_unit_circle(self.plot.ax(), deg)
        self.plot.draw()


class ObliqueTab(Tab):
    title = "Any Triangle"
    hint = "Law of sines & cosines.\nEnter any THREE values (at least one side)."

    def build(self, p):
        tk.Label(p, text="Enter any THREE values (at least one side).\nSSS, SAS, ASA, AAS or SSA all work.", justify=tk.LEFT).pack(anchor="w", pady=(0, 6))
        self.form = self.add_form(p, [("a", "Side a:", None), ("b", "Side b:", None), ("c", "Side c:", None),
                                      ("A", "Angle A (deg):", None), ("B", "Angle B (deg):", None), ("C", "Angle C (deg):", None)],
                                  on_enter=self.cmd(self.solve))
        tk.Label(p, text="(a is opposite A, b opposite B, c opposite C)", fg="gray").pack(anchor="w")
        self.buttons(p, [("Solve", self.solve), ("Clear", self.clear)])

    def solve(self):
        sides = {k: v for k in "abc" if (v := self.form.get(k)) is not None}
        angles = {k: v for k in "ABC" if (v := self.form.get(k)) is not None}
        if any(v <= 0 for v in sides.values()):
            raise ValueError("Sides must be greater than 0.")
        case, sols = solve_oblique(sides, angles)
        lines = [f"Case: {case}"]
        for i, s in enumerate(sols, 1):
            area = 0.5 * s["b"] * s["c"] * np.sin(np.radians(s["A"]))
            sp_ = (s["a"] + s["b"] + s["c"]) / 2
            lines += ["", f"Triangle {i}:" if len(sols) > 1 else "Solution:",
                      f"  a = {fmt(s['a'])}   A = {fmt(s['A'])}°", f"  b = {fmt(s['b'])}   B = {fmt(s['B'])}°", f"  c = {fmt(s['c'])}   C = {fmt(s['C'])}°",
                      f"  Area = ½·b·c·sin A = {fmt(area)}", f"  Perimeter = {fmt(2 * sp_)}",
                      f"  Circumradius R = a/(2 sin A) = {fmt(s['a'] / (2 * np.sin(np.radians(s['A']))))}",
                      f"  Inradius r = area/s = {fmt(area / sp_)}"]
        lines += ["", "Law of sines:  a/sin A = b/sin B = c/sin C", "Law of cosines:  a² = b² + c² − 2bc·cos A"]
        self.show("\n".join(lines))
        fig = self.plot.fig
        fig.clear()
        axes = fig.subplots(1, len(sols), squeeze=False)[0]
        for i, (ax, s) in enumerate(zip(axes, sols)):
            draw_oblique(ax, s, "#cfe8ff" if i == 0 else "#ffe2c4", title=f"Triangle {i + 1}" if len(sols) > 1 else case)
        self.plot.draw()


class GraphsTab(Tab):
    title = "Graphs"
    hint = "Graph y = A·f(B(x − C)) + D\nand read off amplitude, period,\nphase shift and midline."

    def build(self, p):
        self.after_id, self.phase, self.args = None, 0.0, None
        self.func = tk.StringVar(value="sin")
        tk.Label(p, text="Function:").pack(anchor="w")
        ttk.Combobox(p, textvariable=self.func, values=list(GRAPH_FUNCS), state="readonly", width=10).pack(anchor="w")
        tk.Label(p, text="y = A · f( B · (x − C) ) + D", font=("Courier", 11, "bold")).pack(anchor="w", pady=4)
        self.form = self.add_form(p, [("A", "A  (vertical stretch):", 2), ("B", "B  (horizontal squeeze):", 1),
                                      ("C", "C  (phase shift):", 0), ("D", "D  (midline shift):", 0), ("n", "Cycles to show:", 3)],
                                  on_enter=self.cmd(self.plot_it))
        self.unit = tk.StringVar(value="deg")
        row = tk.Frame(p)
        row.pack(anchor="w")
        tk.Radiobutton(row, text="x in degrees", variable=self.unit, value="deg").pack(side=tk.LEFT)
        tk.Radiobutton(row, text="x in radians", variable=self.unit, value="rad").pack(side=tk.LEFT)
        self.parent_on = tk.IntVar(value=1)
        tk.Checkbutton(p, text="Show the plain parent function (grey)", variable=self.parent_on).pack(anchor="w")
        self.buttons(p, [("Plot", self.plot_it), ("Animate", self.toggle), ("Clear", self.clear)])

    def read(self):
        A, B, C, D, n = (self.form.get(k) for k in "ABCDn")
        if None in (A, B, C, D, n):
            raise ValueError("Fill in A, B, C, D and the number of cycles.")
        if A == 0 or B == 0 or n <= 0:
            raise ValueError("A and B can't be 0, and cycles must be positive.")
        return self.func.get(), A, B, C, D, n, self.unit.get() == "deg", bool(self.parent_on.get())

    def plot_it(self):
        self.stop()
        self.args = self.read()
        info = self.render(*self.args)
        self.show(info)

    def render(self, name, A, B, C, D, n, deg, parent_on, shift=None):
        k = np.pi / 180 if deg else 1.0
        trig = name in TRIG_NAMES
        unit = "°" if deg else " rad"
        full = 360.0 if deg else 2 * np.pi
        if trig:
            period = (full if name in ("sin", "cos", "csc", "sec") else full / 2) / abs(B)
            half = n * period / 2
        else:
            period = None
            half = (1.6 if name != "arctan" else 6.0) / abs(B)
        c0 = C if shift is None else shift
        x = np.linspace(c0 - half, c0 + half, 2400)
        with np.errstate(all="ignore"):
            arg = B * (x - c0) * (k if trig else 1.0)
            y = A * GRAPH_FUNCS[name](arg) + D
            yp = GRAPH_FUNCS[name](x * k) if (trig and parent_on) else None
        wild = name in ("tan", "cot", "csc", "sec")
        if wild:
            lim = 6 * abs(A) + abs(D) + 1
            y = np.where(np.abs(y) > lim, np.nan, y)
            if yp is not None:
                yp = np.where(np.abs(yp) > 6, np.nan, yp)
        ax = self.plot.ax()
        if yp is not None:
            ax.plot(x, yp, color="0.6", ls="--", lw=1.8, label=f"parent y = {name}(x)")
        ax.plot(x, y, color="tab:blue", lw=3, label=f"y = {A:g}·{name}({B:g}(x − {c0:.3g})) + {D:g}")
        ax.axhline(D, color="tab:green", ls="--", lw=1.8, label=f"midline y = {D:g}")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", lw=0.8)
        if name in ("sin", "cos"):
            ks = np.array([0, 0.25, 0.5, 0.75, 1.0])
            ys = D + A * (np.array([0, 1, 0, -1, 0]) if name == "sin" else np.array([1, 0, -1, 0, 1]))
            xs = c0 + period * ks
            ax.plot(xs, ys, "o", color="crimson", ms=9, zorder=5)
            for xv, yv in zip(xs, ys):
                ax.annotate(f"({xv:.3g}, {yv:.3g})", (xv, yv), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=fs(10), color="crimson")
        if wild:
            ax.set_ylim(D - 4 * abs(A) - 0.5, D + 4 * abs(A) + 0.5)
        elif name in ("sin", "cos"):
            ax.set_ylim(D - 1.4 * abs(A) - 0.5, D + 1.6 * abs(A) + 0.5)
        if deg:
            ax.xaxis.set_major_locator(MultipleLocator(pick_step(2 * half, [15, 30, 45, 90, 180, 360, 720, 1440])))
        elif trig:
            ax.xaxis.set_major_locator(MultipleLocator(pick_step(2 * half, [np.pi / 6, np.pi / 4, np.pi / 2, np.pi, 2 * np.pi, 4 * np.pi])))
            ax.xaxis.set_major_formatter(FuncFormatter(pi_label))
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=fs(11))
        ax.set_xlabel(f"x ({'degrees' if deg else 'radians'})", fontsize=fs(13))
        ax.set_ylabel("y", fontsize=fs(13))
        ax.legend(loc="best", fontsize=fs(11))
        ax.set_title(f"Graph of {name}", fontsize=fs(16), fontweight="bold")
        self.plot.draw()
        if name in ("sin", "cos"):
            rng = f"[{D - abs(A):g}, {D + abs(A):g}]"
        elif name in ("tan", "cot"):
            rng = "all real numbers"
        elif name in ("csc", "sec"):
            rng = f"(−∞, {D - abs(A):g}] ∪ [{D + abs(A):g}, ∞)"
        else:
            rng = "see graph"
        lines = [f"y = {A:g}·{name}({B:g}(x − {C:g})) + {D:g}", ""]
        if trig:
            lines += [f"Amplitude = |A| = {abs(A):g}" if name in ("sin", "cos") else f"Amplitude: none (|A| = {abs(A):g} stretches it)",
                      f"Period = {'360°' if deg and name in ('sin', 'cos', 'csc', 'sec') else '180°' if deg else '2π' if name in ('sin', 'cos', 'csc', 'sec') else 'π'} / |B| = {period:.4g}{unit}",
                      f"Frequency = 1/period = {1 / period:.4g} per{unit.strip() or ' unit'}",
                      f"Phase shift = C = {C:g}{unit} ({'right' if C > 0 else 'left' if C < 0 else 'none'})",
                      f"Midline: y = {D:g}", f"Range: {rng}"]
            if name in ("tan", "sec"):
                lines.append("Vertical asymptotes where the argument is 90° + k·180° (tan) / 90° + k·180° (sec).")
            if A < 0:
                lines.append("A < 0: the graph is flipped upside down.")
        else:
            lines += ["Inverse trig functions give angles in radians.", f"Argument B(x − C) must satisfy {'−1 ≤ B(x−C) ≤ 1' if name != 'arctan' else 'any real number'}."]
        return "\n".join(lines)

    def toggle(self):
        if self.after_id is not None:
            self.stop()
            return
        self.args = self.read()
        name = self.args[0]
        if name not in TRIG_NAMES:
            raise ValueError("Animation works for the six trig functions.")
        self.show(self.render(*self.args))
        self.phase = 0.0
        self.tick()

    def tick(self):
        try:
            name, A, B, C, D, n, deg, par = self.args
            full = 360.0 if deg else 2 * np.pi
            period = (full if name in ("sin", "cos", "csc", "sec") else full / 2) / abs(B)
            self.phase = (self.phase + 0.02) % 1
            self.render(name, A, B, C, D, n, deg, par, shift=C + self.phase * period)
            self.after_id = self.frame.after(60, self.tick)
        except Exception:
            traceback.print_exc()
            self.after_id = None

    def stop(self):
        if self.after_id is not None:
            self.frame.after_cancel(self.after_id)
            self.after_id = None

    def deactivate(self):
        self.stop()

    def clear(self):
        self.stop()
        super().clear()


class IdentitiesTab(Tab):
    title = "Identities & Equations"
    hint = "Simplify, expand, solve or prove trig\nidentities. Use x as the variable."
    EXAMPLES = [("sin(x)^2 + cos(x)^2", "1"), ("sin(2x)", "2 sin(x) cos(x)"), ("cos(2x)", "cos(x)^2 - sin(x)^2"),
                ("tan(x)", "sin(x)/cos(x)"), ("1 + tan(x)^2", "sec(x)^2"), ("sin(x + pi/6)", "sin(x) cos(pi/6) + cos(x) sin(pi/6)"),
                ("2 sin(x)^2 - 1", "-cos(2x)"), ("sin(x)", "1/2"), ("2 cos(x)^2 + cos(x) - 1", "0"), ("tan(x)", "1"),
                ("sin(x)^2", "0.25")]

    def build(self, p):
        self.f = tk.StringVar(value="sin(x)^2 + cos(x)^2")
        self.g = tk.StringVar(value="1")
        tk.Label(p, text="Examples:").pack(anchor="w")
        self.combo = ttk.Combobox(p, values=[f"{a}   =   {b}" for a, b in self.EXAMPLES], state="readonly", width=44)
        self.combo.pack(anchor="w")
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self.pick())
        tk.Label(p, text="Left side  f(x):").pack(anchor="w", pady=(8, 0))
        tk.Entry(p, textvariable=self.f, width=46).pack(anchor="w")
        tk.Label(p, text="Right side  g(x):").pack(anchor="w")
        tk.Entry(p, textvariable=self.g, width=46).pack(anchor="w")
        grid = tk.Frame(p)
        grid.pack(anchor="w", pady=8)
        items = [("Simplify f", self.simplify), ("Expand f", self.expand), ("f in sin & cos", self.rewrite),
                 ("Solve f = g", self.solve), ("Prove f ≡ g", self.verify), ("Clear", self.clear)]
        for i, (text, fn) in enumerate(items):
            tk.Button(grid, text=text, width=14, command=self.cmd(fn)).grid(row=i // 2, column=i % 2, padx=3, pady=3)

    def pick(self):
        i = self.combo.current()
        if i >= 0:
            self.f.set(self.EXAMPLES[i][0])
            self.g.set(self.EXAMPLES[i][1])

    def clear(self):
        self.f.set("")
        self.g.set("")
        self.show("")
        self.plot.message(self.hint)

    def draw_fg(self, f, g=None):
        xs = np.linspace(-2 * np.pi, 2 * np.pi, 3000)
        ax = self.plot.ax()
        yf = np.where(np.abs(evaluate(f, xs)) > 50, np.nan, evaluate(f, xs))
        ax.plot(xs, yf, color="tab:blue", lw=3, label=f"f(x) = {tx(f)}")
        if g is not None:
            yg = np.where(np.abs(evaluate(g, xs)) > 50, np.nan, evaluate(g, xs))
            ax.plot(xs, yg, color="tab:red", lw=2.5, ls="--", label=f"g(x) = {tx(g)}")
        ax.set_ylim(-4, 4)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", lw=0.8)
        ax.xaxis.set_major_locator(MultipleLocator(np.pi / 2))
        ax.xaxis.set_major_formatter(FuncFormatter(pi_label))
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=fs(11))
        ax.legend(loc="upper right", fontsize=fs(11))
        ax.set_title("Graph of the two sides", fontsize=fs(16), fontweight="bold")
        self.plot.draw()

    def simplify(self):
        f = parse_math(self.f.get())
        a, b = sp.trigsimp(f), sp.simplify(f)
        self.show(f"f(x) = {tx(f)}\n\ntrigsimp:  {tx(a)}\nsimplify:  {tx(b)}")
        self.draw_fg(f, b)

    def expand(self):
        f = parse_math(self.f.get())
        e = sp.expand_trig(f)
        self.show(f"f(x) = {tx(f)}\n\nSum / difference / multiple-angle expansion:\n  {tx(e)}\n\nAfter tidying:\n  {tx(sp.simplify(e))}")
        self.draw_fg(f, e)

    def rewrite(self):
        f = parse_math(self.f.get())
        r = (f.replace(sp.tan, lambda a: sp.sin(a) / sp.cos(a)).replace(sp.cot, lambda a: sp.cos(a) / sp.sin(a))
             .replace(sp.sec, lambda a: 1 / sp.cos(a)).replace(sp.csc, lambda a: 1 / sp.sin(a)))
        self.show(f"f(x) = {tx(f)}\n\nIn terms of sin and cos only:\n  {tx(r)}")
        self.draw_fg(f, r)

    def solve(self):
        f, g = parse_math(self.f.get()), parse_math(self.g.get() or "0")
        lines = [f"Solve  {tx(f)} = {tx(g)}"]
        eq = sp.Eq(f, g)
        for title, dom in (("Exact, 0 ≤ x < 2π", sp.Interval.Ropen(0, 2 * sp.pi)), ("General (n = any integer)", sp.S.Reals)):
            try:
                sol = sp.solveset(eq, X, domain=dom)
                if not isinstance(sol, sp.ConditionSet):
                    lines += ["", f"{title}:", f"  {tx(sol)}"]
            except Exception:
                pass
        roots = numeric_roots(f - g, 0, 2 * np.pi)
        lines += ["", "Numeric roots in [0, 2π]:"]
        lines += [f"  x = {fmt(r)} rad = {fmt(np.degrees(r), 2)}°" for r in roots] or ["  none found"]
        self.show("\n".join(lines))
        self.draw_fg(f, g)

    def verify(self):
        f, g = parse_math(self.f.get()), parse_math(self.g.get())
        proven = any(sp.simplify(sp.trigsimp(d)) == 0 for d in (f - g, sp.expand_trig(f) - sp.expand_trig(g)))
        xs = np.linspace(-6, 6, 1201)
        yf, yg = evaluate(f, xs), evaluate(g, xs)
        ok = np.isfinite(yf) & np.isfinite(yg)
        bad = ok & (np.abs(yf - yg) > 1e-7 * (1 + np.abs(yf)))
        if proven:
            msg = "✓ PROVEN: f(x) ≡ g(x) is an identity (symbolic check)."
        elif ok.any() and not bad.any():
            msg = "✓ Equal at every test point, so it is very likely an identity\n(SymPy could not prove it symbolically)."
        else:
            i = int(np.argmax(bad))
            msg = f"✗ NOT an identity.\nCounterexample: x = {xs[i]:.4f}\n  f = {yf[i]:.5f}\n  g = {yg[i]:.5f}"
        self.show(f"f(x) = {tx(f)}\ng(x) = {tx(g)}\n\n{msg}")
        self.draw_fg(f, g)


class PolarTab(Tab):
    title = "Polar & Complex"
    hint = "Convert (x, y) ↔ (r, θ) and find\ncomplex powers and roots."

    def build(self, p):
        tk.Label(p, text="Give (x, y)  OR  (r, θ).  The other pair is computed.", justify=tk.LEFT).pack(anchor="w", pady=(0, 6))
        self.form = self.add_form(p, [("x", "x (real part):", None), ("y", "y (imaginary part):", None), ("r", "r (modulus):", None),
                                      ("t", "θ (argument, deg):", None), ("n", "n (for powers & roots):", 3)], on_enter=self.cmd(self.solve))
        self.buttons(p, [("Solve", self.solve), ("Clear", self.clear)])

    def solve(self):
        x, y, r, t, n = (self.form.get(k) for k in "xyrtn")
        if x is not None and y is not None:
            r, t = float(np.hypot(x, y)), float(np.degrees(np.arctan2(y, x)))
            if r == 0:
                raise ValueError("The origin has no angle; pick a non-zero point.")
        elif r is not None and t is not None:
            if r <= 0:
                raise ValueError("r must be greater than 0.")
            x, y = float(r * np.cos(np.radians(t))), float(r * np.sin(np.radians(t)))
        else:
            raise ValueError("Give both x and y, or both r and θ.")
        n = int(round(n)) if n else 3
        if n < 1 or n > 24:
            raise ValueError("n must be between 1 and 24.")
        t360 = t % 360
        lines = [f"Rectangular: ({fmt(x)}, {fmt(y)})   z = {fmt(x)} {'+' if y >= 0 else '−'} {fmt(abs(y))}i",
                 f"Polar:       r = {fmt(r)},  θ = {fmt(t360, 3)}°  ({fmt(np.radians(t360))} rad)",
                 f"            z = r(cos θ + i sin θ) = {fmt(r, 3)} cis {fmt(t360, 2)}°",
                 f"            z = r·e^(iθ)", "", f"z^{n} = r^{n} cis({n}θ) = {fmt(r ** n, 3)} cis {fmt((n * t360) % 360, 2)}°",
                 f"      = {fmt(r ** n * np.cos(np.radians(n * t)), 3)} + {fmt(r ** n * np.sin(np.radians(n * t)), 3)}i", "",
                 f"The {n} {n}th roots of z (De Moivre):"]
        rr = r ** (1 / n)
        angs = [(t + 360 * k) / n for k in range(n)]
        for k, a in enumerate(angs):
            lines.append(f"  k={k}: {fmt(rr * np.cos(np.radians(a)), 3)} {'+' if np.sin(np.radians(a)) >= 0 else '−'} {fmt(abs(rr * np.sin(np.radians(a))), 3)}i   ({fmt(rr, 3)} cis {fmt(a % 360, 2)}°)")
        self.show("\n".join(lines))
        ax = self.plot.ax()
        m = max(r, rr) * 1.3
        tt = np.linspace(0, 2 * np.pi, 361)
        ax.plot(rr * np.cos(tt), rr * np.sin(tt), color="0.7", ls="--", label=f"|root| = {rr:.3g}")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", lw=0.8)
        ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:blue", lw=3))
        ax.plot([x], [y], "o", color="tab:blue", ms=10, label=f"z = {x:.3g} + {y:.3g}i")
        ax.add_patch(Arc((0, 0), 0.5 * r, 0.5 * r, theta1=0, theta2=t360 if t360 else 0.1, color="crimson", lw=2.5))
        label(ax, 0.42 * r * np.cos(np.radians(t360 / 2)), 0.42 * r * np.sin(np.radians(t360 / 2)), f"{t360:.1f}°", 12, ha="center", va="center", color="crimson")
        pts = np.array([[rr * np.cos(np.radians(a)), rr * np.sin(np.radians(a))] for a in angs])
        if n > 1:
            loop = np.vstack([pts, pts[:1]])
            ax.plot(loop[:, 0], loop[:, 1], color="tab:green", lw=2)
        ax.plot(pts[:, 0], pts[:, 1], "s", color="tab:green", ms=10, label=f"{n} roots")
        ax.set_xlim(-m, m)
        ax.set_ylim(-m, m)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=fs(11))
        ax.set_xlabel("real", fontsize=fs(13))
        ax.set_ylabel("imaginary", fontsize=fs(13))
        ax.legend(loc="upper right", fontsize=fs(11))
        ax.set_title("Complex plane", fontsize=fs(16), fontweight="bold")
        self.plot.draw()


class VectorsTab(Tab):
    title = "3D Vectors"
    hint = "Enter a 3-D vector (and optionally a second one)\nto see angles, dot & cross products in 3-D."

    def build(self, p):
        tk.Label(p, text="Vector u (required)   Vector v (optional)", justify=tk.LEFT).pack(anchor="w", pady=(0, 6))
        self.form = self.add_form(p, [("ux", "u x:", 3), ("uy", "u y:", 2), ("uz", "u z:", 4),
                                      ("vx", "v x:", 1), ("vy", "v y:", 3), ("vz", "v z:", 2)], on_enter=self.cmd(self.solve))
        self.buttons(p, [("Solve", self.solve), ("Clear", self.clear)])

    def solve(self):
        u = [self.form.get(k) for k in ("ux", "uy", "uz")]
        if None in u:
            raise ValueError("Fill in all three components of u.")
        u = np.array(u, float)
        v = [self.form.get(k) for k in ("vx", "vy", "vz")]
        v = None if all(c is None for c in v) else np.array([0 if c is None else c for c in v], float)
        mu = float(np.linalg.norm(u))
        if mu == 0:
            raise ValueError("u can't be the zero vector.")
        dirs = np.degrees(np.arccos(u / mu))
        rho, phi = mu, float(np.degrees(np.arccos(u[2] / mu)))
        az = float(np.degrees(np.arctan2(u[1], u[0])))
        lines = [f"|u| = {fmt(mu)}", f"Unit vector = ({fmt(u[0] / mu)}, {fmt(u[1] / mu)}, {fmt(u[2] / mu)})",
                 f"Direction angles: α = {fmt(dirs[0], 2)}°, β = {fmt(dirs[1], 2)}°, γ = {fmt(dirs[2], 2)}°",
                 f"  (cos²α + cos²β + cos²γ = {fmt(float(np.sum((u / mu) ** 2)), 4)})",
                 f"Spherical (ρ, azimuth θ, polar φ) = ({fmt(rho, 3)}, {fmt(az, 2)}°, {fmt(phi, 2)}°)",
                 f"Cylindrical (r, θ, z) = ({fmt(float(np.hypot(u[0], u[1])), 3)}, {fmt(az, 2)}°, {fmt(u[2], 3)})"]
        pts = [np.zeros(3), u]
        ax = self.plot.ax(True)
        ax.quiver(0, 0, 0, *u, color="tab:blue", lw=3, arrow_length_ratio=0.1)
        text3(ax, tuple(u * 1.08), f"u = ({u[0]:g}, {u[1]:g}, {u[2]:g})", 11, "tab:blue")
        line3(ax, (u[0], u[1], 0), tuple(u), "0.5", 1.5, "--")
        line3(ax, (0, 0, 0), (u[0], u[1], 0), "0.5", 1.5, "--")
        arc3(ax, (0, 0, 0), (u[0], u[1], 0) / (np.hypot(u[0], u[1]) + 1e-12), (0, 0, 1), 0.3 * mu, 0, np.arcsin(u[2] / mu), "darkgreen")
        if v is not None:
            mv = float(np.linalg.norm(v))
            if mv == 0:
                raise ValueError("v can't be the zero vector (leave all of v blank to skip it).")
            dot = float(u @ v)
            ang = float(np.degrees(np.arccos(np.clip(dot / (mu * mv), -1, 1))))
            cr = np.cross(u, v)
            proj = dot / mv
            lines += ["", f"|v| = {fmt(mv)}", f"u · v = {fmt(dot)}", f"Angle between u and v = acos(u·v / |u||v|) = {fmt(ang, 3)}°",
                      f"u × v = ({fmt(cr[0])}, {fmt(cr[1])}, {fmt(cr[2])}),  |u × v| = {fmt(float(np.linalg.norm(cr)))}",
                      f"Parallelogram area = |u × v| = {fmt(float(np.linalg.norm(cr)))};  triangle area = {fmt(float(np.linalg.norm(cr)) / 2)}",
                      f"Scalar projection of u on v = {fmt(proj)}",
                      "Check: |u × v| = |u||v| sin θ → " + fmt(mu * mv * float(np.sin(np.radians(ang)))),
                      "Parallel" if np.allclose(cr, 0) else ("Perpendicular" if abs(dot) < 1e-9 else "Neither parallel nor perpendicular")]
            ax.quiver(0, 0, 0, *v, color="tab:red", lw=3, arrow_length_ratio=0.1)
            text3(ax, tuple(v * 1.08), f"v = ({v[0]:g}, {v[1]:g}, {v[2]:g})", 11, "tab:red")
            if np.linalg.norm(cr) > 1e-9:
                ax.quiver(0, 0, 0, *cr, color="tab:green", lw=3, arrow_length_ratio=0.1)
                text3(ax, tuple(cr * 1.08), "u × v", 11, "tab:green")
                pts.append(cr)
            uh, vh = u / mu, v / mv
            w = vh - (vh @ uh) * uh
            if np.linalg.norm(w) > 1e-9:
                arc3(ax, (0, 0, 0), uh, w / np.linalg.norm(w), 0.35 * min(mu, mv), 0, np.radians(ang), "crimson")
                mid = np.radians(ang / 2)
                text3(ax, tuple(0.5 * min(mu, mv) * (np.cos(mid) * uh + np.sin(mid) * w / np.linalg.norm(w))), f"{ang:.1f}°", 11, "crimson")
            pts.append(v)
        fit3(ax, pts + [np.zeros(3)])
        ax.set_title("3-D vectors (drag to rotate)", fontsize=fs(14), fontweight="bold")
        self.plot.draw()
        self.show("\n".join(lines))


class SceneTab(Tab):
    title = "3D Scenes"
    hint = "Describe your problem (a house roof, a tree,\na ladder, a boat…) and press 'Detect scene',\nor pick a scene yourself."

    def build(self, p):
        self.scene = SCENES[0]
        self.form = None
        tk.Label(p, text="Describe your problem (optional):").pack(anchor="w")
        self.problem = tk.Text(p, width=48, height=4, wrap="word")
        self.problem.pack(anchor="w")
        tk.Button(p, text="Detect scene & fill numbers", command=self.cmd(self.detect)).pack(anchor="w", pady=4)
        tk.Label(p, text="Scene:").pack(anchor="w")
        self.var = tk.StringVar(value=SCENES[0].name)
        combo = ttk.Combobox(p, textvariable=self.var, values=[s.name for s in SCENES], state="readonly", width=44)
        combo.pack(anchor="w")
        combo.bind("<<ComboboxSelected>>", lambda _e: self.choose(self.var.get()))
        row = tk.Frame(p)
        row.pack(anchor="w", pady=4)
        tk.Label(row, text="Length unit:").pack(side=tk.LEFT)
        self.unit = tk.StringVar(value="m")
        tk.Entry(row, textvariable=self.unit, width=6).pack(side=tk.LEFT, padx=6)
        orow = tk.Frame(p)
        orow.pack(anchor="w", pady=(0, 4))
        tk.Label(orow, text="Object drawn in the shadow scene:").pack(side=tk.LEFT)
        self.kind = tk.StringVar(value="person")
        ttk.Combobox(orow, textvariable=self.kind, values=["person", "tree", "pole", "building"], state="readonly", width=9).pack(side=tk.LEFT, padx=6)
        self.holder = tk.Frame(p)
        self.holder.pack(anchor="w")
        self.buttons(p, [("Solve", self.solve), ("Reset", self.reset_form)])
        self.choose(SCENES[0].name)

    def choose(self, name):
        self.scene = next(s for s in SCENES if s.name == name)
        self.var.set(name)
        for child in self.holder.winfo_children():
            child.destroy()
        self.form = Form(self.holder, [(k, label_, d) for k, label_, d, _kind in self.scene.fields], width=10, on_enter=self.cmd(self.solve))
        self.form.frame.pack(anchor="w")

    def reset_form(self):
        self.form.reset()

    def clear(self):
        self.problem.delete("1.0", tk.END)
        self.reset_form()
        self.show("")
        self.plot.message(self.hint)

    def detect(self):
        text = self.problem.get("1.0", tk.END).strip()
        if not text:
            raise ValueError("Type or paste your problem first, e.g.\n'A ladder 5 m long leans against a wall at 75 degrees.'")
        scene = detect_scene(text)
        if scene is None:
            raise ValueError("I couldn't tell which scene fits. Pick one from the list.")
        self.choose(scene.name)
        low = text.lower()
        for word, kind in (("tree", "tree"), ("pole", "pole"), ("building", "building"), ("tower", "building"), ("house", "building")):
            if word in low:
                self.kind.set(kind)
                break
        angles, others = extract_numbers(text)
        filled = []
        for key, _label, _d, kind in scene.fields:
            pool = others if kind == "len" else angles
            if pool:
                self.form.set(key, pool.pop(0))
                filled.append(key)
        self.show(f"Detected scene: {scene.name}\nAuto-filled: {', '.join(filled) or 'nothing'}\nPlease check the numbers, then press Solve.")

    def solve(self):
        sc = self.scene
        p = {"unit": self.unit.get().strip() or "units", "kind": self.kind.get()}
        for key, label_, _d, kind in sc.fields:
            v = self.form.get(key)
            if v is None and key not in sc.optional:
                raise ValueError(f"Please fill in: {label_}")
            if v is not None:
                if kind == "len" and v <= 0:
                    raise ValueError(f"'{label_}' must be greater than 0.")
                if kind == "ang" and not 0 < v < 90:
                    raise ValueError(f"'{label_}' must be between 0 and 90 degrees.")
                if kind == "brg" and not 0 <= v < 360:
                    raise ValueError(f"'{label_}' must be from 0 to 360 degrees.")
            p[key] = v
        r, lines = sc.solve(p)
        ax = self.plot.ax(True)
        sc.draw(ax, p, r)
        ax.set_title(sc.name + "  (drag to rotate)", fontsize=fs(14), fontweight="bold")
        self.plot.draw()
        self.show("\n".join([sc.name, ""] + lines))


class SimTab(Tab):
    title = "Simulations"
    hint = "Pick a simulation, type your own numbers,\nthen press 'Apply / Reset' and 'Play'."

    def build(self, p):
        self.sims = [cls() for cls in SIMS]
        self.sim, self.running, self.t, self.dur, self.rate = self.sims[0], False, 0.0, 1.0, 1.0
        self.after_id, self.prepared, self.last_time = None, False, 0.0
        tk.Label(p, text="Simulation:").pack(anchor="w")
        self.var = tk.StringVar(value=self.sims[0].name)
        combo = ttk.Combobox(p, textvariable=self.var, values=[s.name for s in self.sims], state="readonly", width=44)
        combo.pack(anchor="w")
        combo.bind("<<ComboboxSelected>>", lambda _e: self.choose(self.var.get()))
        self.holder = tk.Frame(p)
        self.holder.pack(anchor="w", pady=6)
        self.form = None
        row = tk.Frame(p)
        row.pack(anchor="w")
        tk.Button(row, text="Apply / Reset", width=12, command=self.cmd(self.apply)).pack(side=tk.LEFT, padx=(0, 6))
        self.play_btn = tk.Button(row, text="▶ Play", width=10, command=self.cmd(self.play_pause))
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(row, text="Now (clock)", width=10, command=self.cmd(self.now)).pack(side=tk.LEFT)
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
        if hasattr(self, "out"):  # not yet built while the tab is being created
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

    def now(self):
        if not self.prepared:
            self.apply()
        hours = self.sim.clock_time(self.p)
        if hours is None:
            raise ValueError("'Now (clock)' works for the Sun & shadow simulation.")
        self.t = hours
        self.sim.update(self.t)
        self.status.config(text=self.sim.label(self.t))
        self.plot.draw()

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
            self.frame.after_cancel(self.after_id)
            self.after_id = None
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
# 10. MAIN WINDOW + MENUS
# =============================================================================
FORMULA_SHEET = """TRIGONOMETRY FORMULA SHEET

RIGHT TRIANGLE (SOH CAH TOA)
  sin θ = opp/hyp     cos θ = adj/hyp     tan θ = opp/adj
  csc θ = 1/sin θ     sec θ = 1/cos θ     cot θ = 1/tan θ
  Pythagoras: a² + b² = c²

SPECIAL ANGLES
  30°: sin 1/2, cos √3/2, tan √3/3
  45°: sin √2/2, cos √2/2, tan 1
  60°: sin √3/2, cos 1/2, tan √3

UNITS
  180° = π rad     rad = deg·π/180     400 grad = 360°

ANY TRIANGLE
  Law of sines:    a/sin A = b/sin B = c/sin C = 2R
  Law of cosines:  a² = b² + c² − 2bc cos A
  Area = ½ab sin C = √(s(s−a)(s−b)(s−c))
  Ambiguous case (SSA): sin B = b sin A / a  → 0, 1 or 2 triangles

IDENTITIES
  sin²θ + cos²θ = 1    1 + tan²θ = sec²θ    1 + cot²θ = csc²θ
  tan θ = sin θ / cos θ
  sin(−θ) = −sin θ     cos(−θ) = cos θ     tan(−θ) = −tan θ
  sin(90°−θ) = cos θ   cos(90°−θ) = sin θ
  sin(A±B) = sin A cos B ± cos A sin B
  cos(A±B) = cos A cos B ∓ sin A sin B
  tan(A±B) = (tan A ± tan B)/(1 ∓ tan A tan B)
  sin 2θ = 2 sin θ cos θ
  cos 2θ = cos²θ − sin²θ = 2cos²θ − 1 = 1 − 2sin²θ
  tan 2θ = 2 tan θ/(1 − tan²θ)
  sin²θ = (1 − cos 2θ)/2     cos²θ = (1 + cos 2θ)/2
  sin A + sin B = 2 sin((A+B)/2) cos((A−B)/2)
  sin A sin B = ½[cos(A−B) − cos(A+B)]

GRAPHS  y = A f(B(x − C)) + D
  amplitude |A|, period 2π/|B| (π/|B| for tan, cot),
  phase shift C, midline y = D

POLAR & COMPLEX
  x = r cos θ, y = r sin θ, r = √(x²+y²), θ = atan2(y, x)
  z = r(cos θ + i sin θ);   zⁿ = rⁿ(cos nθ + i sin nθ)
  nth roots: r^(1/n) [cos((θ+360°k)/n) + i sin((θ+360°k)/n)]

VECTORS
  u·v = |u||v| cos θ        |u×v| = |u||v| sin θ
  direction cosines: cos α = ux/|u|, cos β = uy/|u|, cos γ = uz/|u|
  spherical: x = ρ sin φ cos θ, y = ρ sin φ sin θ, z = ρ cos φ

BEARINGS & ELEVATION
  elevation angle = atan(height/horizontal distance)
  angle of depression = angle of elevation (alternate angles)
"""


class App:
    def __init__(self, root):
        self.root = root
        root.title("Trigonometry Suite — Trig 1 to 3")
        root.geometry("1400x860")
        root.minsize(1000, 650)
        self.status = tk.Label(root, text="Tip: 3-D drawings can be rotated by dragging with the mouse.", anchor="w", relief=tk.SUNKEN)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self.tabs = []
        for cls in (RightTriangleTab, PythagorasTab, FunctionsTab, ObliqueTab, GraphsTab, IdentitiesTab,
                    PolarTab, VectorsTab, SceneTab, SimTab):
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
            "About", "Trigonometry Suite\nTrig 1 – Trig 3 solver with graphs, 3-D scenes and simulations.\nBuilt with NumPy, SymPy and Matplotlib."))
        bar.add_cascade(label="Help", menu=help_m)
        self.root.config(menu=bar)
        self.root.bind("<Control-s>", lambda _e: self.save_plot())
        self.root.bind("<Control-q>", lambda _e: self.root.destroy())

    def apply_settings(self):
        SETTINGS["dec"], SETTINGS["font"] = self.dec.get(), self.font.get()
        self.status.config(text="Settings applied. Press Solve / Plot again to redraw with them.")

    def save_plot(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")], initialfile="trig_plot.png")
        if path:
            self.current().plot.save(path)
            self.status.config(text=f"Saved {path}")

    def save_text(self):
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")], initialfile="trig_results.txt")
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
        self.window("Trigonometry formula sheet", FORMULA_SHEET)

    def how_to(self):
        self.window("How to use", (
            "TABS\n"
            "  Right Triangle   angle + 1 side, or 2 sides. 'Solve' draws it; '3-D view' makes a rotatable wedge.\n"
            "  Pythagoras       two sides give the third; three sides classify (right / acute / obtuse).\n"
            "  Functions        all six trig functions on the unit circle, exact values, inverses.\n"
            "  Any Triangle     law of sines & cosines: SSS, SAS, ASA, AAS and the ambiguous SSA case.\n"
            "  Graphs           y = A·f(B(x−C)) + D with amplitude, period, phase shift; 'Animate' slides the phase.\n"
            "  Identities       simplify, expand, solve equations, prove identities (x is the variable).\n"
            "  Polar & Complex  (x, y) ↔ (r, θ), powers and roots (De Moivre).\n"
            "  3D Vectors       dot/cross product, direction angles, spherical coordinates.\n"
            "  3D Scenes        type your word problem and press 'Detect scene': a house roof, tree, person\n"
            "                   and shadow, ladder, ramp, lighthouse and boat, room, pyramid or drone.\n"
            "  Simulations      projectile, pendulum, unit circle, Ferris wheel, block on a slope, sun and\n"
            "                   shadow (uses your clock), two interfering waves. Change numbers, Apply, Play.\n\n"
            "TIPS\n  Drag a 3-D drawing to rotate it. Use the toolbar under each drawing to zoom and save.\n"
            "  Settings → Drawing text size makes labels bigger."), width=100, height=24)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()