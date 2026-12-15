"""Right-angled triangle solver (SOH CAH TOA) using NumPy, SymPy and Matplotlib.

- SymPy  : holds the SOH CAH TOA equations, derives every formula by solving
           them symbolically, and gives exact values for special angles.
- NumPy  : does the fast numeric work (lambdified SymPy formulas, hypot, sqrt).
- Matplotlib : draws the finished triangle.
"""

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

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
    """Return (numpy function(opp, adj, hyp) -> radians, expression) for the angle."""
    eq = EQUATIONS[frozenset((first, second))]
    expr = INVERSE[eq.lhs.func](eq.rhs)
    return sp.lambdify((opp, adj, hyp), expr, "numpy"), expr


# --- Input helpers ----------------------------------------------------------
def ask_float(prompt):
    """Keep asking until the user enters a valid positive number."""
    while True:
        try:
            value = float(input(prompt))
            if value > 0:
                return value
            print("Please enter a number greater than 0.")
        except ValueError:
            print("That's not a number, try again.")


def ask_choice(prompt, options):
    """Keep asking until the user enters one of the allowed options."""
    while True:
        choice = input(prompt).strip().lower()
        if choice in options:
            return choice
        print(f"Please choose one of: {', '.join(options)}")


def other_sides(exclude):
    return [s for s in SIDES if s != exclude]


# --- Maths helpers ----------------------------------------------------------
def third_side(values):
    """Fill in the missing side with Pythagoras (NumPy)."""
    if "hyp" not in values:
        values["hyp"] = float(np.hypot(values["opp"], values["adj"]))
    elif "opp" not in values:
        values["opp"] = float(np.sqrt(values["hyp"] ** 2 - values["adj"] ** 2))
    else:
        values["adj"] = float(np.sqrt(values["hyp"] ** 2 - values["opp"] ** 2))


def print_exact_ratios(angle):
    """For whole-number angles with a closed form (30, 45, 60...), show exact values."""
    if angle != int(angle):
        return
    rad = sp.pi * int(angle) / 180
    parts = []
    for func in (sp.sin, sp.cos, sp.tan):
        value = func(rad)
        if not value.has(sp.sin, sp.cos, sp.tan):
            parts.append(f"{func.__name__}({int(angle)}°) = {value}")
    if parts:
        print("Exact values: " + ", ".join(parts))


def draw_triangle(values, angle, filename="triangle.png", show=True):
    """Draw the triangle with Matplotlib and save it as a PNG."""
    a, o, h = values["adj"], values["opp"], values["hyp"]
    corners = np.array([[0, 0], [a, 0], [a, o], [0, 0]])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(corners[:, 0], corners[:, 1], "-o", color="tab:blue", linewidth=2)

    # right-angle marker
    k = 0.08 * min(a, o)
    ax.plot([a - k, a - k, a], [0, k, k], color="tab:blue", linewidth=1)

    ax.text(a / 2, 0, f"adj = {a:.2f}", ha="center", va="top")
    ax.text(a, o / 2, f"  opp = {o:.2f}", ha="left", va="center")
    ax.text(a / 2, o / 2, f"hyp = {h:.2f}", rotation=angle, ha="center", va="bottom")
    ax.text(0.12 * a, 0.015 * o, f"{angle:.1f}°", ha="left", va="bottom")

    ax.set_aspect("equal")
    ax.margins(0.25)
    ax.axis("off")
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"Saved a drawing to {filename}")
    if show:
        plt.show()
    plt.close(fig)


def report(values, angle):
    """Print the full solved triangle and offer to draw it."""
    print("\n--- Solved triangle ---")
    for key, name in SIDES.items():
        print(f"{name:>10}: {values[key]:.4f}")
    print(f"{'angle':>10}: {angle:.4f}°  (other acute angle: {90 - angle:.4f}°)")
    print_exact_ratios(angle)
    if ask_choice("Draw the triangle? (y/n): ", ("y", "n")) == "y":
        draw_triangle(values, angle)


# --- Modes ------------------------------------------------------------------
def find_side():
    target = ask_choice("Which side are you looking for? (opp / adj / hyp): ", SIDES)
    known = ask_choice(
        f"Which side do you know? ({' / '.join(other_sides(target))}): ",
        other_sides(target),
    )
    angle = ask_float("What is the angle (degrees)? : ")
    if not 0 < angle < 90:
        print("The angle must be between 0 and 90 degrees.")
        return
    value = ask_float(f"What is the {SIDES[known]} side? : ")

    func, expr = side_formula(target, known)
    print(f"Formula: {SYMBOLS[target]} = {expr}")

    rad = np.radians(angle)
    values = {known: value, target: float(func(rad, value))}
    missing = next(s for s in SIDES if s not in values)
    values[missing] = float(side_formula(missing, known)[0](rad, value))
    report(values, angle)


def find_angle():
    first = ask_choice("First known side (opp / adj / hyp): ", SIDES)
    second = ask_choice(
        f"Second known side ({' / '.join(other_sides(first))}): ",
        other_sides(first),
    )
    values = {
        first: ask_float(f"What is the {SIDES[first]}? : "),
        second: ask_float(f"What is the {SIDES[second]}? : "),
    }
    if "hyp" in values and any(v >= values["hyp"] for k, v in values.items() if k != "hyp"):
        print("The hypotenuse must be the longest side.")
        return

    func, expr = angle_formula(first, second)
    print(f"Formula: theta = {expr}")

    angle = float(np.degrees(func(*(values.get(k, 1.0) for k in SIDES))))
    third_side(values)
    report(values, angle)


def main():
    print("Right-angled triangle solver (type 'help' for options, 'quit' to exit)")
    while True:
        choice = input("\nFind a 'side' or an 'angle'? : ").strip().lower()
        if choice == "side":
            find_side()
        elif choice == "angle":
            find_angle()
        elif choice == "help":
            print("opp = opposite, adj = adjacent, hyp = hypotenuse")
        elif choice in ("quit", "q", "exit"):
            break
        else:
            print("Please type 'side', 'angle', 'help' or 'quit'.")


if __name__ == "__main__":
    main()