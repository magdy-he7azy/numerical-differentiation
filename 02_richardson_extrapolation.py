"""
File 2: Richardson Extrapolation (one extrapolation step)
---------------------------------------------------------
Idea: combine two central-difference estimates (error O(h^2)) so that the
h^2 error term cancels, giving an estimate with error O(h^4).

    phi(h)    = [f(x+h) - f(x-h)] / (2h)
    phi(h)    = f'(x) - a2*h^2 - a4*h^4 - ...
    phi(h/2)  = f'(x) - a2*(h/2)^2 - a4*(h/2)^4 - ...

    phi(h) - 4*phi(h/2) = -3 f'(x) + O(h^4)
    =>  f'(x) = 4/3 * phi(h/2) - 1/3 * phi(h) + O(h^4)

Lecture example:
    f(x) = -0.1x^4 - 0.15x^3 - 0.5x^2 - 0.25x + 1.2
    h1 = 0.5, h2 = 0.25, x = 0.5      (true value f'(0.5) = -0.9125)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


# ----------------------------------------------------------------------
# 1) Function, exact derivative (only for measuring the error)
# ----------------------------------------------------------------------
def f(x):
    return -0.1 * x**4 - 0.15 * x**3 - 0.5 * x**2 - 0.25 * x + 1.2


def f_prime_true(x):
    return -0.4 * x**3 - 0.45 * x**2 - 1.0 * x - 0.25


# ----------------------------------------------------------------------
# 2) Central difference and the Richardson step
# ----------------------------------------------------------------------
def phi(f, x, h):
    # central difference, error O(h^2)
    return (f(x + h) - f(x - h)) / (2 * h)


def richardson_step(phi_h, phi_h_half):
    # f'(x) ~ 4/3 * phi(h/2) - 1/3 * phi(h), error O(h^4)
    return (4 / 3) * phi_h_half - (1 / 3) * phi_h


def relative_error(true, approx):
    return abs((true - approx) / true) * 100


# ----------------------------------------------------------------------
# 3) Solve the lecture example step by step
# ----------------------------------------------------------------------
x0, h1 = 0.5, 0.5
h2 = h1 / 2
true_value = f_prime_true(x0)

phi_h1 = phi(f, x0, h1)       # phi(0.5)  = [f(1) - f(0)] / 1
phi_h2 = phi(f, x0, h2)       # phi(0.25) = [f(0.75) - f(0.25)] / 0.5
rich = richardson_step(phi_h1, phi_h2)

print("Richardson Extrapolation - lecture example, x = 0.5")
print(f"True value f'(0.5) = {true_value}\n")
print(f"Step 1: phi({h1})  = [f({x0 + h1}) - f({x0 - h1})] / {2 * h1}")
print(f"                  = ({f(x0 + h1):.4f} - {f(x0 - h1):.4f}) / {2 * h1}"
      f" = {phi_h1:.6f}   error = {relative_error(true_value, phi_h1):.2f}%")
print(f"Step 2: phi({h2}) = [f({x0 + h2}) - f({x0 - h2})] / {2 * h2}")
print(f"                  = ({f(x0 + h2):.4f} - {f(x0 - h2):.4f}) / {2 * h2}"
      f" = {phi_h2:.6f}   error = {relative_error(true_value, phi_h2):.2f}%")
print(f"Step 3: f'(0.5) ~ 4/3*({phi_h2:.6f}) - 1/3*({phi_h1:.6f}) = {rich:.6f}")
print(f"        error = {relative_error(true_value, rich):.2e}%")
print("\nThe result is exact here because the remaining O(h^4) term depends on")
print("f^(5)(x), which is zero for a 4th degree polynomial.\n")

# ----------------------------------------------------------------------
# 4) Order check with sin(x): central O(h^2) vs Richardson O(h^4)
#    (sin has non-zero derivatives of every order, so the error is visible)
# ----------------------------------------------------------------------
xs_ = 1.0
true_sin = np.cos(xs_)
hs = np.array([0.8 / 2**k for k in range(6)])            # 0.8, 0.4, ..., 0.025
err_central = np.array([abs(true_sin - phi(np.sin, xs_, h)) for h in hs])
err_rich = np.array([abs(true_sin - richardson_step(phi(np.sin, xs_, h),
                                                    phi(np.sin, xs_, h / 2)))
                     for h in hs])

p_central = np.log2(err_central[:-1] / err_central[1:]).mean()
p_rich = np.log2(err_rich[:-1] / err_rich[1:]).mean()
print("Order check with sin(x) at x = 1 (p = log2(error(h) / error(h/2))):")
print(f"  central difference   p = {p_central:.2f}   (expected 2)")
print(f"  Richardson           p = {p_rich:.2f}   (expected 4)")

# ----------------------------------------------------------------------
# 5) Plots
# ----------------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))

# --- (a) slopes: which estimate is closest to the true tangent? ---
xx = np.linspace(-0.2, 1.3, 300)
ax1.plot(xx, f(xx), "k", lw=2, label="f(x)")
line_x = np.linspace(x0 - 0.5, x0 + 0.5, 50)
slopes = [("True tangent", true_value, "gray", "--"),
          (f"phi({h1})", phi_h1, "tab:orange", "-"),
          (f"phi({h2})", phi_h2, "tab:blue", "-"),
          ("Richardson", rich, "tab:green", ":")]
for name, s, color, ls in slopes:
    ax1.plot(line_x, f(x0) + s * (line_x - x0), color=color, ls=ls, lw=2,
             label=f"{name} (slope {s:.4f})")
ax1.scatter([x0], [f(x0)], color="black", zorder=5)
ax1.set_title("Slope estimates at x = 0.5")
ax1.set_xlabel("x")
ax1.set_ylabel("f(x)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

# --- (b) errors for the lecture example (log scale, floor avoids log(0)) ---
labels = [f"phi({h1})", f"phi({h2})", "Richardson"]
errs = [relative_error(true_value, v) for v in (phi_h1, phi_h2, rich)]
bars = ax2.bar(labels, np.maximum(errs, 1e-12),
               color=["tab:orange", "tab:blue", "tab:green"])
ax2.set_yscale("log")
ax2.set_ylabel("Relative error (%)  [log scale]")
ax2.set_title("Lecture example: error comparison")
for b, e in zip(bars, errs):
    txt = f"{e:.2f}%" if e > 1e-6 else "~0 (exact)"
    ax2.text(b.get_x() + b.get_width() / 2, max(e, 1e-12) * 1.5, txt,
             ha="center", fontsize=10)
ax2.grid(axis="y", alpha=0.3)

# --- (c) order of accuracy with sin(x) ---
ax3.loglog(hs, err_central, "o-", label=f"Central  (p = {p_central:.2f})")
ax3.loglog(hs, err_rich, "s-", label=f"Richardson  (p = {p_rich:.2f})")
ax3.loglog(hs, 0.1 * hs**2, "k--", lw=1, label="slope 2")
ax3.loglog(hs, 0.01 * hs**4, "k:", lw=1, label="slope 4")
ax3.xaxis.set_minor_formatter(NullFormatter())   # hide crowded minor tick labels
ax3.set_xlabel("h")
ax3.set_ylabel("|absolute error|")
ax3.set_title("Order check with sin(x) at x = 1")
ax3.grid(True, which="both", alpha=0.3)
ax3.legend()

plt.tight_layout()
plt.savefig("02_richardson_extrapolation.png", dpi=150)
plt.show()
