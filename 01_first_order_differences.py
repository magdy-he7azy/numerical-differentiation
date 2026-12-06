"""
 Forward, Backward and Central Difference
------------------------------------------------
Lecture example:
    f(x) = -0.1x^4 - 0.15x^3 - 0.5x^2 - 0.25x + 1.2
    estimate f'(0.5) using h = 0.5 and h = 0.25
    true value: f'(0.5) = -0.9125
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ----------------------------------------------------------------------
# 1) The function and its exact derivative (used only to measure error)
# ----------------------------------------------------------------------
def f(x):
    return -0.1 * x**4 - 0.15 * x**3 - 0.5 * x**2 - 0.25 * x + 1.2


def f_prime_true(x):
    return -0.4 * x**3 - 0.45 * x**2 - 1.0 * x - 0.25


# ----------------------------------------------------------------------
# 2) The three difference formulas
# ----------------------------------------------------------------------
def forward_difference(f, x, h):
    # f'(x) ~ [f(x+h) - f(x)] / h          error = O(h)
    return (f(x + h) - f(x)) / h


def backward_difference(f, x, h):
    # f'(x) ~ [f(x) - f(x-h)] / h          error = O(h)
    return (f(x) - f(x - h)) / h


def central_difference(f, x, h):
    # f'(x) ~ [f(x+h) - f(x-h)] / (2h)     error = O(h^2)
    return (f(x + h) - f(x - h)) / (2 * h)


def relative_error(true, approx):
    # true relative error in percent: |(true - approx) / true| * 100
    return abs((true - approx) / true) * 100


# ----------------------------------------------------------------------
# 3) Solve the lecture example
# ----------------------------------------------------------------------
x0 = 0.5
true_value = f_prime_true(x0)
step_sizes = [0.5, 0.25]
methods = {
    "Forward": forward_difference,
    "Backward": backward_difference,
    "Central": central_difference,
}

estimates = {}   # estimates[(method, h)] = approximate derivative
errors = {}      # errors[(method, h)]    = relative error in %

print(f"f(x) = -0.1x^4 - 0.15x^3 - 0.5x^2 - 0.25x + 1.2,   x = {x0}")
print(f"True value f'({x0}) = {true_value}\n")

for h in step_sizes:
    print(f"--- Step size h = {h} ---")
    print(f"{'Method':<10}{'Estimate':>12}{'Error %':>12}")
    for name, method in methods.items():
        est = method(f, x0, h)
        err = relative_error(true_value, est)
        estimates[(name, h)] = est
        errors[(name, h)] = err
        print(f"{name:<10}{est:>12.4f}{err:>12.2f}")
    print()

# Observation from the lecture (Discussion slide)
print("Halving h: Forward/Backward error ~ halves (O(h)),")
print("           Central error ~ quarters (O(h^2)).")

# ----------------------------------------------------------------------
# 4) Plots
# ----------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# --- Left: the function and the slope given by each formula (h = 0.5) ---
h = 0.5
xs = np.linspace(-0.2, 1.3, 300)
ax1.plot(xs, f(xs), "k", lw=2, label="f(x)")

# every line passes through (x0, f(x0)) with the slope estimated by the formula
line_x = np.linspace(x0 - 0.5, x0 + 0.5, 50)
styles = {"Forward": "tab:red", "Backward": "tab:green", "Central": "tab:blue"}
ax1.plot(line_x, f(x0) + true_value * (line_x - x0), "--", color="gray",
         lw=2, label=f"True tangent (slope {true_value:.4f})")
for name in methods:
    slope = estimates[(name, h)]
    ax1.plot(line_x, f(x0) + slope * (line_x - x0), color=styles[name],
             label=f"{name} (slope {slope:.3f})")

# the sample points used by the formulas
pts = np.array([x0 - h, x0, x0 + h])
ax1.scatter(pts, f(pts), color="black", zorder=5)
for p, tag in zip(pts, ["x-h", "x", "x+h"]):
    ax1.annotate(tag, (p, f(p)), textcoords="offset points", xytext=(0, 10),
                 ha="center")

ax1.set_title(f"Slope estimates at x = {x0}  (h = {h})")
ax1.set_xlabel("x")
ax1.set_ylabel("f(x)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

# --- Right: relative error for each method and each step size ---
width = 0.35
positions = np.arange(len(methods))
for i, h in enumerate(step_sizes):
    vals = [errors[(name, h)] for name in methods]
    bars = ax2.bar(positions + (i - 0.5) * width, vals, width, label=f"h = {h}")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%",
                 ha="center", fontsize=9)

ax2.set_xticks(positions)
ax2.set_xticklabels(methods.keys())
ax2.set_ylabel("Relative error (%)")
ax2.set_title("Error of each method for h = 0.5 and h = 0.25")
ax2.grid(axis="y", alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("01_first_order_differences.png", dpi=150)

# ----------------------------------------------------------------------
# 5) Animation: shrink h and watch the error of each method
#    Left : the slope lines rotate toward the true tangent as h -> 0
#    Right: the error (log-log) is drawn point by point;
#           slope 1 = O(h) (forward/backward), slope 2 = O(h^2) (central)
# ----------------------------------------------------------------------
anim_h = np.geomspace(0.5, 0.005, 70)          # h decreases from 0.5 to 0.005
err_curves = {name: [relative_error(true_value, m(f, x0, h)) for h in anim_h]
              for name, m in methods.items()}

fig2, (axl, axr) = plt.subplots(1, 2, figsize=(14, 5.5))

# --- left panel: function, true tangent, and one line per method ---
xs2 = np.linspace(-0.2, 1.3, 300)
axl.plot(xs2, f(xs2), "k", lw=2, label="f(x)")
line_x = np.linspace(x0 - 0.5, x0 + 0.5, 50)
axl.plot(line_x, f(x0) + true_value * (line_x - x0), "--", color="gray",
         lw=2, label="True tangent")
slope_lines = {name: axl.plot([], [], color=styles[name], lw=2, label=name)[0]
               for name in methods}
points = axl.scatter([], [], color="black", zorder=5)
h_text = axl.text(0.03, 0.05, "", transform=axl.transAxes, fontsize=12,
                  bbox=dict(boxstyle="round", fc="white", alpha=0.8))
axl.set_xlabel("x")
axl.set_ylabel("f(x)")
axl.set_title("Slope lines approach the tangent as h decreases")
axl.grid(alpha=0.3)
axl.legend(fontsize=9)

# --- right panel: error curves (drawn progressively) ---
err_lines = {name: axr.loglog([], [], "o-", ms=3, color=styles[name], label=name)[0]
             for name in methods}
dots = {name: axr.loglog([], [], "o", ms=9, color=styles[name])[0] for name in methods}
axr.loglog(anim_h, 0.5 * 100 * anim_h, "k:", lw=1, alpha=0.5, label="slope 1 (h)")
axr.loglog(anim_h, 0.5 * 100 * anim_h**2, "k--", lw=1, alpha=0.5, label="slope 2 (h^2)")
axr.set_xlim(0.6, 0.004)                      # reversed: h shrinks left -> right
axr.set_ylim(1e-6, 300)
axr.set_xlabel("h  (decreasing)")
axr.set_ylabel("Relative error (%)")
axr.set_title("Error vs step size")
axr.grid(True, which="both", alpha=0.3)
axr.legend(fontsize=9, loc="lower left")


def update(i):
    h = anim_h[i]
    # left: rotate each line to the slope estimated with the current h
    for name, method in methods.items():
        slope = method(f, x0, h)
        slope_lines[name].set_data(line_x, f(x0) + slope * (line_x - x0))
    pts = np.array([x0 - h, x0, x0 + h])
    points.set_offsets(np.column_stack([pts, f(pts)]))
    h_text.set_text(f"h = {h:.4f}\n" + "\n".join(
        f"{n:<9}error = {err_curves[n][i]:.4f}%" for n in methods))
    # right: extend each error curve up to the current frame
    for name in methods:
        err_lines[name].set_data(anim_h[:i + 1], err_curves[name][:i + 1])
        dots[name].set_data([h], [err_curves[name][i]])
    return (*slope_lines.values(), points, h_text, *err_lines.values(), *dots.values())


# keep a reference to the animation object, otherwise it is garbage collected
anim = FuncAnimation(fig2, update, frames=len(anim_h), interval=120, repeat=True)
plt.tight_layout()

# save as GIF (optional - handy for slides); requires the pillow package
try:
    anim.save("01_error_animation.gif", writer=PillowWriter(fps=10))
    print("Saved animation: 01_error_animation.gif")
except Exception as e:
    print("GIF not saved:", e)

plt.show()
