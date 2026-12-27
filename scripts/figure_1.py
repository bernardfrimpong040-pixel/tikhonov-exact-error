"""
The heat example and Figure 1 of the paper.

Run from the project folder:   python scripts/figure_1.py       (a few seconds)
It writes images/note_figure1.pdf, images/note_figure1.png and data/note_figure1.csv.
"""

# ===========================================================================
# HOW TO READ THIS FILE
# Every line of code has its explanation directly ABOVE it.
# Names: A the heat operator, b the data, a = alpha, s = sqrt(a),
#        X the inputs of the k products, Y = A X their results.
# ===========================================================================

# PART 1: tools
# csv writes tables, pathlib builds file paths.
import csv
# Path finds the project folder from the place of this file.
from pathlib import Path
# NumPy, for arrays and matrices.
import numpy as np
# Matplotlib, for the figure.
import matplotlib
# Draw into files, without a window.
matplotlib.use("Agg")
# The plotting commands.
import matplotlib.pyplot as plt

# The project folder is one level above the folder "scripts".
root = Path(__file__).resolve().parent.parent
# A random number generator with a fixed start, so every run gives the same.
rng = np.random.default_rng(2026)
# A short name for the length of a vector.
norm = np.linalg.norm


# The two guarantees and the two centers, for products X -> Y.
def guarantees(X, Y, b, a):
    # The square root of alpha.
    s = np.sqrt(a)
    # The least-squares problem with REAL coefficients: smallest |b - Y y|^2 + a |X y|^2.
    big, rhs = np.vstack([Y, s * X]), np.append(b, np.zeros(len(X)))
    # Its solution.
    y = np.linalg.lstsq(big, rhs, rcond=None)[0]
    # The same problem with COMPLEX coefficients: smallest |b - (Y + i s X) z|.
    Z = Y + 1j * s * X
    # Its solution.
    z = np.linalg.lstsq(Z, b.astype(complex), rcond=None)[0]
    # Theorem 1: the radius and the center.
    general = norm(rhs - big @ y) / (2 * s), X @ y / 2
    # Theorem 2: the radius and the center (valid because 2k < n here).
    symmetric = norm(b - Z @ z) / (2 * s), X @ z.real / 2 - Y @ z.imag / (2 * s)
    # Return both.
    return general, symmetric


# k Krylov inputs: b, A b, A^2 b, ... made orthonormal step by step (Lanczos).
def krylov(A, b, k):
    # The first input is b with length 1.
    Q = [b / norm(b)]
    # k - 1 more inputs.
    for _ in range(k - 1):
        # One product with A.
        w = A @ Q[-1]
        # Remove all earlier directions, twice, against rounding.
        for q in Q + Q:
            # Subtract the part along q.
            w = w - q * (q @ w)
        # The next input with length 1.
        Q.append(w / norm(w))
    # The inputs as columns.
    return np.array(Q).T


# PART 2: the problem
# The number of grid points.
n = 200
# The second difference matrix, scaled for a rod of length 1.
K = (n + 1) ** 2 * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
# Its eigenvalues and eigenvectors (the sines, the smoothest first).
lam, V = np.linalg.eigh(K)
# The heat operator after the time 0.005. It is symmetric, with eigenvalues between 0 and 1.
A = V @ np.diag(np.exp(-0.005 * lam)) @ V.T
# Remove tiny rounding differences between A and its transpose.
A = (A + A.T) / 2
# The grid points.
t = np.arange(1, n + 1) / (n + 1)
# The true start temperature: two bumps.
start = np.exp(-100 * (t - 0.3) ** 2) + 0.5 * np.exp(-200 * (t - 0.7) ** 2)
# The smoothing number alpha.
a = 1e-4


# Data with a random error of 1 percent.
def noisy_data():
    # A random vector.
    e = rng.normal(size=n)
    # The exact data plus the error, scaled to 1 percent.
    return A @ start + 0.01 * norm(A @ start) * e / norm(e)


# The data for the figure.
b = noisy_data()
# The Tikhonov solution with the full operator, and its length.
x_true = np.linalg.solve(A.T @ A + a * np.eye(n), A.T @ b)
# All numbers are divided by this length.
size = norm(x_true)

# PART 3: the numbers for the figure
# The numbers of products.
ks = range(1, 13)
# The names of the three kinds of inputs.
kinds = ["Random inputs", "Smooth inputs (sines)", "Krylov inputs (start from b)"]
# The table: one list of rows for each kind.
table = {kind: [] for kind in kinds}
# Every number of products.
for k in ks:
    # Random inputs: 50 draws. The two others: one choice.
    choices = [[rng.normal(size=(n, k)) for _ in range(50)], [V[:, :k]], [krylov(A, b, k)]]
    # Every kind of input.
    for kind, inputs in zip(kinds, choices):
        # One row per draw.
        rows = []
        # Every draw.
        for X in inputs:
            # The guarantees and centers.
            (R1, c1), (R2, c2) = guarantees(X, A @ X, b, a)
            # In percent: guarantee 1, guarantee 2, real error of center 1, real error of center 2.
            rows.append([100 * R1 / size, 100 * R2 / size, 100 * norm(c1 - x_true) / size, 100 * norm(c2 - x_true) / size])
        # Keep the middle value (median) of the draws.
        table[kind].append(np.median(rows, axis=0))

# PART 4: print and save the table
# The head of the printed table.
print("Percent of the size of the Tikhonov solution. k = number of products.")
# The columns.
print("kind of inputs                 k   guarantee any   guarantee symmetric   real error of the symmetric center")
# Open the csv file.
with open(root / "data" / "note_figure1.csv", "w", newline="") as file:
    # A writer for tables.
    writer = csv.writer(file)
    # The names of the columns.
    writer.writerow(["inputs", "k", "guarantee_any_percent", "guarantee_symmetric_percent", "real_error_center_any_percent", "real_error_center_symmetric_percent"])
    # Every kind of input.
    for kind in kinds:
        # Every number of products.
        for k, row in zip(ks, table[kind]):
            # Save the row with 6 digits.
            writer.writerow([kind, k] + [f"{value:.6g}" for value in row])
            # Print a few of the rows.
            if k in (1, 4, 8, 10, 12):
                # The numbers with one or two digits after the point.
                print(f"{kind:28s} {k:3d}   {row[0]:10.1f}   {row[1]:15.2f}   {row[3]:20.2f}")

# PART 5: does the result depend on the random error in b?
# An empty list.
many = []
# 100 new data vectors.
for _ in range(100):
    # New data.
    d = noisy_data()
    # Its Tikhonov solution.
    x = np.linalg.solve(A.T @ A + a * np.eye(n), A.T @ d)
    # Ten Krylov inputs for this data.
    X = krylov(A, d, 10)
    # Both guarantees.
    (R1, _), (R2, _) = guarantees(X, A @ X, d, a)
    # In percent.
    many.append([100 * R1 / norm(x), 100 * R2 / norm(x)])
# The smallest, middle and largest value of each column.
low, middle, high = np.min(many, axis=0), np.median(many, axis=0), np.max(many, axis=0)
# Print them.
print(f"10 Krylov products, 100 data vectors: any matrix {low[0]:.1f} to {high[0]:.1f} (median {middle[0]:.1f}); symmetric {low[1]:.2f} to {high[1]:.2f} (median {middle[1]:.2f})")

# PART 6: would the known limit |A| <= 1 help in Theorem 3?
# The ten Krylov inputs for the data of the figure.
X = krylov(A, b, 10)
# The visible part C = A X X^T (the columns of X are orthonormal).
C = A @ X @ X.T
# The eigenvalues d and eigenvectors U of C C^T (tiny negative rounding is set to zero).
d, U = np.linalg.eigh(C @ C.T)
# No negative values.
d = np.maximum(d, 0)
# The data in these coordinates, and r0 = a (C C^T + a I)^(-1) b.
r0 = a / (d + a) * (U.T @ b)
# The eigenvalues of (C C^T + a I)^(-1) and of (I - C C^T)^(-1).
h_inv, g_inv = 1 / (d + a), 1 / (1 - d)
# The vector h for a multiplier mu.
h_of = lambda mu: r0 / (2 * (h_inv + mu * g_inv))
# The function f(h) = r0^T h - h^T H^(-1) h.
f = lambda h: r0 @ h - h @ (h_inv * h)
# The equation q(mu) = 0 of Theorem 3.
q = lambda mu: f(h_of(mu)) - h_of(mu) @ (g_inv * h_of(mu))
# Start with the interval from 0 to 1.
lower, upper = 0.0, 1.0
# Halve it 60 times.
for _ in range(60):
    # The middle.
    mid = (lower + upper) / 2
    # Keep the half that holds the root.
    lower, upper = (mid, upper) if q(mid) < 0 else (lower, mid)
# The radius of Theorem 3 in percent (if q(0) >= 0 the limit does not help and mu = 0).
limited = 100 * np.sqrt(f(h_of(upper if q(0) < 0 else 0.0))) / a / size
# The radius of Theorem 1 in percent.
plain = 100 * guarantees(X, A @ X, b, a)[0][0] / size
# Print both.
print(f"10 Krylov products, any matrix: {plain:.1f} without a limit, {limited:.1f} with the known limit |A| <= 1")

# PART 7: the figure
# A font that comes with matplotlib, font sizes and thin frames for a printed page.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# Three plots side by side with the same vertical axis.
figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
# The style of each line: column in the table, label, color, marker, size of the marker, line type.
styles = [(0, "worst case, any matrix", "#0072B2", "o", 7, "-"), (1, "worst case, symmetric matrix", "#C44E00", "s", 3, "-"), (3, "actual error of the symmetric center", "#555555", None, 1, "--")]
# Every plot.
for axis, kind, letter in zip(axes, kinds, "abc"):
    # The numbers of this kind as an array.
    values = np.array(table[kind])
    # Every line.
    for column, label, color, marker, width, line in styles:
        # Draw it. The large circles are empty, so that the small squares stay visible inside them.
        axis.plot(ks, values[:, column], color=color, marker=marker, markerfacecolor="white" if marker == "o" else color, linestyle=line, markersize=width, linewidth=1.4, label=label)
    # A thin line at 100 percent.
    axis.axhline(100, color="#BBBBBB", linewidth=0.8, zorder=0)
    # A logarithmic vertical axis.
    axis.set_yscale("log")
    # The same limits for all.
    axis.set_ylim(0.01, 10000)
    # The marks on the vertical axis.
    axis.set_yticks([0.01, 0.1, 1, 10, 100, 1000, 10000], ["0.01", "0.1", "1", "10", "100", "1000", "10000"])
    # No small marks between them.
    axis.minorticks_off()
    # The marks on the horizontal axis.
    axis.set_xticks([1, 4, 8, 12])
    # The name of the horizontal axis.
    axis.set_xlabel("number of products $k$")
    # The title of the plot.
    axis.set_title(f"({letter}) {kind}", loc="left")
# The name of the vertical axis.
axes[0].set_ylabel("error (% of $\\|x_A\\|$)")
# One legend below all plots.
figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, columnspacing=1.2, handlelength=2.4)
# Leave room for the legend.
figure.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.2)
# Save the figure for LaTeX.
figure.savefig(root / "images" / "note_figure1.pdf")
# Save the figure as a picture.
figure.savefig(root / "images" / "note_figure1.png", dpi=300)
# The end.
print("saved images/note_figure1.pdf, images/note_figure1.png and data/note_figure1.csv")
