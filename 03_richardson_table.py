"""
 Richardson Extrapolation Table
--------------------------------------
Repeating the extrapolation step gives a triangular table D(n, m):

    First column :  D(n,0) = phi(h / 2^n)               (n = row number)
    Other columns:  D(n,m) = 4^m/(4^m - 1) * D(n,m-1) - 1/(4^m - 1) * D(n-1,m-1)
                                                        (m = column number)

Each new column raises the accuracy: O(h^2) -> O(h^4) -> O(h^6) ...
The best estimate is the last diagonal entry D(n,n).

Lecture example:
    f(x) = x^cos(x),  x = 0.6,  h = 0.1,  obtain D(2,2)
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 1) Function and its exact derivative (only for measuring the error)
# ----------------------------------------------------------------------
def f(x):
    return x ** np.cos(x)


def f_prime_true(x):
    # d/dx x^cos(x) = x^cos(x) * [ -sin(x) ln(x) + cos(x)/x ]
    return x ** np.cos(x) * (-np.sin(x) * np.log(x) + np.cos(x) / x)


# ----------------------------------------------------------------------
# 2) Central difference and the Richardson table
# ----------------------------------------------------------------------
def phi(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def richardson_table(f, x, h, levels, verbose=False):
    """Return the (levels+1) x (levels+1) table D (unused cells are NaN)."""
    D = np.full((levels + 1, levels + 1), np.nan)

    # first column: central differences with h, h/2, h/4, ...
    for n in range(levels + 1):
        D[n, 0] = phi(f, x, h / 2**n)
        if verbose:
            print(f"D({n},0) = phi({h / 2**n:g}) = {D[n, 0]:.5f}")

    # other columns: general Richardson formula
    for m in range(1, levels + 1):
        a = 4**m / (4**m - 1)        # weight of the better (lower) estimate
        b = 1 / (4**m - 1)           # weight of the older (upper) estimate
        for n in range(m, levels + 1):
            D[n, m] = a * D[n, m - 1] - b * D[n - 1, m - 1]
            if verbose:
                print(f"D({n},{m}) = {4**m}/{4**m - 1}*D({n},{m - 1}) "
                      f"- 1/{4**m - 1}*D({n - 1},{m - 1}) "
                      f"= {a:.4f}*({D[n, m - 1]:.5f}) - {b:.4f}*({D[n - 1, m - 1]:.5f})"
                      f" = {D[n, m]:.5f}")
    return D


def relative_error(true, approx):
    return abs((true - approx) / true) * 100


# ----------------------------------------------------------------------
# 3) Solve the lecture example
# ----------------------------------------------------------------------
x0, h, levels = 0.6, 0.1, 2
true_value = f_prime_true(x0)

print(f"f(x) = x^cos(x),  x = {x0},  h = {h}\n")
D = richardson_table(f, x0, h, levels, verbose=True)

print("\nRichardson table:")
print(f"{'':6}" + "".join(f"{'m=' + str(m):>12}" for m in range(levels + 1)))
for n in range(levels + 1):
    cells = "".join(f"{D[n, m]:>12.5f}" if not np.isnan(D[n, m]) else " " * 12
                    for m in range(levels + 1))
    print(f"n={n}   {cells}")

print(f"\nBest estimate D({levels},{levels}) = {D[levels, levels]:.5f}   (lecture: 1.09157)")
print(f"Exact derivative      = {true_value:.8f}")
print(f"Error of D(0,0) = {relative_error(true_value, D[0, 0]):.4f}%")
print(f"Error of D({levels},{levels}) = {relative_error(true_value, D[levels, levels]):.2e}%")

# ----------------------------------------------------------------------
# 4) Plots
# ----------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# --- Left: the table drawn as a picture (best estimate highlighted) ---
ax1.axis("off")
cell_text = [[f"{D[n, m]:.5f}" if not np.isnan(D[n, m]) else ""
              for m in range(levels + 1)] for n in range(levels + 1)]
row_labels = [f"n={n}   h/{2**n}" if n else f"n=0   h" for n in range(levels + 1)]
col_labels = [f"m={m}  O(h^{2 * (m + 1)})" for m in range(levels + 1)]
tbl = ax1.table(cellText=cell_text, rowLabels=row_labels, colLabels=col_labels,
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(12)
tbl.scale(1, 2.5)
tbl[(levels + 1, levels)].set_facecolor("#a8e6a1")     # D(levels, levels)
ax1.set_title(f"Richardson table for f(x) = x^cos(x) at x = {x0}\n"
              f"(green = best estimate D({levels},{levels}))")

# --- Right: error of every table entry, one line per column ---
for m in range(levels + 1):
    rows = [n for n in range(levels + 1) if not np.isnan(D[n, m])]
    errs = [max(relative_error(true_value, D[n, m]), 1e-12) for n in rows]
    ax2.semilogy(rows, errs, "o-", label=f"column m = {m}")
ax2.set_xticks(range(levels + 1))
ax2.set_xlabel("Row n  (h is halved each row)")
ax2.set_ylabel("Relative error (%)  [log scale]")
ax2.set_title("Error of the table entries")
ax2.grid(True, which="both", alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("03_richardson_table.png", dpi=150)
plt.show()
