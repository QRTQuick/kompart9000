"""Right-angled triangle solver (SOH CAH TOA) - classic tkinter GUI.

SymPy  : derives the formulas and gives exact values for special angles.
NumPy  : numeric work.
Matplotlib : draws the triangle inside the window (Figure + TkAgg canvas,
             no pyplot, so no GTK backend is ever loaded).
"""

import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import sympy as sp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

SIDES = {"opp": "opposite", "adj": "adjacent", "hyp": "hypotenuse"}

# --- SymPy: the three trig relations as equations ---------------------------
opp, adj, hyp, theta = sp.symbols("opp adj hyp theta", positive=True)
SYMBOLS = {"opp": opp, "adj": adj, "hyp": hyp}

EQUATIONS = {
    frozenset(("opp", "hyp")): sp.Eq(sp.sin(theta), opp / hyp),  # SOH
    frozenset(("adj", "hyp")): sp.Eq(sp.cos(theta), adj / hyp),  # CAH
    frozenset(("opp", "adj")): sp.Eq(sp.tan(theta), opp / adj),  # TOA
}
INVERSE = {sp.sin: sp.asin, sp.cos: sp.acos, sp.tan: sp.atan}


def side_formula(target, known):
    """Solve the right equation for `target`; return (numpy function, expression)."""
    expr = sp.solve(EQUATIONS[frozenset((target, known))], SYMBOLS[target])[0]
    return sp.lambdify((theta, SYMBOLS[known]), expr, "numpy"), expr


def angle_formula(first, second):
    """Return (numpy function(opp, adj, hyp) -> radians, expression)."""
    eq = EQUATIONS[frozenset((first, second))]
    expr = INVERSE[eq.lhs.func](eq.rhs)
    return sp.lambdify((opp, adj, hyp), expr, "numpy"), expr


# --- Maths ------------------------------------------------------------------
def third_side(values):
    """Fill in the missing side with Pythagoras (NumPy)."""
    if "hyp" not in values:
        values["hyp"] = float(np.hypot(values["opp"], values["adj"]))
    elif "opp" not in values:
        values["opp"] = float(np.sqrt(values["hyp"] ** 2 - values["adj"] ** 2))
    else:
        values["adj"] = float(np.sqrt(values["hyp"] ** 2 - values["opp"] ** 2))


def solve_triangle(angle, known):
    """Return (all sides, angle in degrees, formula strings).

    Either `angle` + ONE side, or TWO sides with angle=None.
    Raises ValueError with a friendly message otherwise.
    """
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

    raise ValueError(
        "Fill in either:\n  - an angle and ONE side, or\n  - TWO sides (leave the angle blank)."
    )


def exact_ratios_text(angle):
    """Exact sin/cos/tan for whole-number angles with a closed form (30, 45, 60...)."""
    if abs(angle - round(angle)) > 1e-9:
        return ""
    n = int(round(angle))
    rad = sp.pi * n / 180
    parts = []
    for func in (sp.sin, sp.cos, sp.tan):
        value = func(rad)
        if not value.has(sp.sin, sp.cos, sp.tan):
            parts.append(f"{func.__name__}({n}°) = {value}")
    return "\n".join(parts)


# --- Drawing ----------------------------------------------------------------
def draw_triangle(fig, values, angle):
    """Draw the solved triangle onto a Matplotlib Figure."""
    a, o, h = values["adj"], values["opp"], values["hyp"]
    fig.clear()
    ax = fig.add_subplot(111)
    ax.plot([0, a, a, 0], [0, 0, o, 0], "-o", color="tab:blue", linewidth=2)

    k = 0.08 * min(a, o)  # right-angle marker
    ax.plot([a - k, a - k, a], [0, k, k], color="tab:blue", linewidth=1)

    ax.text(a / 2, 0, f"adj = {a:.2f}", ha="center", va="top")
    ax.text(a, o / 2, f"  opp = {o:.2f}", ha="left", va="center")
    ax.text(a / 2, o / 2, f"hyp = {h:.2f}", rotation=angle, ha="center", va="bottom")
    ax.text(0.12 * a, 0.015 * o, f"{angle:.1f}°", ha="left", va="bottom")

    ax.set_aspect("equal")
    ax.margins(0.3)
    ax.axis("off")


def draw_placeholder(fig):
    fig.clear()
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, "Your triangle will appear here", ha="center", va="center", color="gray")
    ax.axis("off")


# --- GUI --------------------------------------------------------------------
class App:
    FIELDS = [
        ("angle", "Angle (degrees):"),
        ("opp", "Opposite:"),
        ("adj", "Adjacent:"),
        ("hyp", "Hypotenuse:"),
    ]

    def __init__(self, root):
        self.root = root
        self.solved = False
        root.title("Right-angled Triangle Solver")

        left = tk.Frame(root, padx=12, pady=12)
        left.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(
            left,
            text="Fill in what you know:\n"
                 "  - an angle and ONE side, or\n"
                 "  - TWO sides (leave angle blank)",
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 8))

        form = tk.Frame(left)
        form.pack(anchor="w")
        self.entries = {}
        for row, (key, label) in enumerate(self.FIELDS):
            tk.Label(form, text=label, anchor="w").grid(row=row, column=0, sticky="w", pady=2)
            entry = tk.Entry(form, width=14)
            entry.grid(row=row, column=1, padx=(8, 0), pady=2)
            entry.bind("<Return>", lambda _e: self.solve())
            self.entries[key] = entry
        self.entries["angle"].focus_set()

        buttons = tk.Frame(left)
        buttons.pack(anchor="w", pady=10)
        tk.Button(buttons, text="Solve", width=8, command=self.solve).pack(side=tk.LEFT)
        tk.Button(buttons, text="Clear", width=8, command=self.clear).pack(side=tk.LEFT, padx=6)
        tk.Button(buttons, text="Save PNG", width=8, command=self.save).pack(side=tk.LEFT)

        self.result = tk.Label(left, text="", justify=tk.LEFT, anchor="nw", font=("Courier", 10))
        self.result.pack(anchor="w", fill=tk.X)

        self.fig = Figure(figsize=(5, 4), dpi=100)
        draw_placeholder(self.fig)
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas.draw()

    def read(self, key):
        """Return a positive float, or None if the field is blank."""
        text = self.entries[key].get().strip()
        if not text:
            return None
        name = dict(self.FIELDS)[key].rstrip(":")
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{name} must be a number.")
        if value <= 0:
            raise ValueError(f"{name} must be greater than 0.")
        return value

    def solve(self):
        try:
            angle = self.read("angle")
            known = {k: v for k in SIDES if (v := self.read(k)) is not None}
            values, angle, formulas = solve_triangle(angle, known)
        except ValueError as err:
            messagebox.showerror("Check your input", str(err))
            return

        lines = [f"{SIDES[k]:>10}: {values[k]:.4f}" for k in SIDES]
        lines.append(f"{'angle':>10}: {angle:.4f}°")
        lines.append(f"{'other':>10}: {90 - angle:.4f}°")
        lines.append("")
        lines.append("Formula:")
        lines.extend(f"  {f}" for f in formulas)
        exact = exact_ratios_text(angle)
        if exact:
            lines.append("")
            lines.append("Exact values:")
            lines.extend(f"  {ln}" for ln in exact.splitlines())
        self.result.config(text="\n".join(lines))

        draw_triangle(self.fig, values, angle)
        self.canvas.draw()
        self.solved = True

    def clear(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        self.result.config(text="")
        draw_placeholder(self.fig)
        self.canvas.draw()
        self.solved = False
        self.entries["angle"].focus_set()

    def save(self):
        if not self.solved:
            messagebox.showinfo("Nothing to save", "Solve a triangle first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG image", "*.png")], initialfile="triangle.png"
        )
        if path:
            self.fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()