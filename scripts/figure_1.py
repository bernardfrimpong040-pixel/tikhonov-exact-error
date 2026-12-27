"""
The small example of the introduction and Figure 1 of the paper.

Run from the project folder:   python scripts/figure_1.py       (a few seconds)
It writes images/note_figure1.pdf, images/note_figure1.png and data/note_figure1.csv.
"""

# ===========================================================================
# HOW TO READ THIS FILE
# Every line of code has its explanation directly ABOVE it.
# The example: one product (1,0,0) -> (1,0,0), data b = (1,1,0), alpha = 1.
# Names: B a matrix with this product, x its Tikhonov solution, r = b - B x its residual.
# ===========================================================================

# PART 1: tools
# csv writes tables.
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
rng = np.random.default_rng(1)
# A short name for the length of a vector.
norm = np.linalg.norm


# A function that prints PASS or FAIL for one claim, and stops if it is false.
def check(claim, true):
    # Print the verdict, then the claim.
    print(f"  {'PASS' if true else 'FAIL'}  {claim}")
    # Stop at once if the claim is false.
    assert true


# PART 2: the example
# The data.
b = np.array([1.0, 1, 0])
# The input, which is also its result: B e1 = e1.
e1 = np.array([1.0, 0, 0])
# Theorem 1: center and radius for any matrix.
center_any, radius_any = np.array([0.25, 0, 0]), np.sqrt(6) / 4
# Theorem 2: center and radius for symmetric matrices.
center_sym, radius_sym = np.array([0.5, 0, 0]), 0.5


# The Tikhonov solution of a matrix B for alpha = 1.
def solution(B):
    # Solve (B^T B + I) x = B^T b.
    return np.linalg.solve(B.T @ B + np.eye(3), B.T @ b)


# Any matrix with the product e1 -> e1: the first column is e1, the 3 x 2 block C is free.
def any_matrix(C):
    # Put the columns next to each other.
    return np.column_stack([e1, C])


# A symmetric matrix with the product e1 -> e1: 1 in the corner, a free symmetric 2 x 2 block S.
def symmetric_matrix(S):
    # Start with zeros.
    B = np.zeros((3, 3))
    # The corner and the block.
    B[0, 0], B[1:, 1:] = 1, S
    # Return the matrix.
    return B


# The left side of the ellipsoid inequality of the paper: 2 (x1 - 1/4)^2 + x2^2 + x3^2. It must be at most 3/8.
def ellipsoid(x):
    # The formula.
    return 2 * (x[0] - 0.25) ** 2 + x[1] ** 2 + x[2] ** 2


# PART 3: checks for any matrix
# The title of this part.
print("1. Any matrix with the product (1,0,0) -> (1,0,0)")
# The largest value of the ellipsoid formula and the largest distance from the center.
largest, far = 0, 0
# 20,000 random matrices of very different sizes.
for _ in range(20000):
    # The solution of one of them.
    x = solution(any_matrix(10 ** rng.uniform(-2, 2) * rng.normal(size=(3, 2))))
    # Keep the largest values.
    largest, far = max(largest, ellipsoid(x)), max(far, norm(x - center_any))
# No solution may be outside the ellipsoid.
check(f"all solutions are in the ellipsoid (largest value {largest:.4f}, limit 0.3750)", largest <= 0.375 + 1e-9)
# No solution may be outside the ball.
check(f"all solutions are in the ball (largest distance {far:.4f}, radius {radius_any:.4f})", far <= radius_any + 1e-9)
# The largest error when we build a matrix for a wanted solution.
error = 0
# 2,000 wanted points inside the ellipsoid.
for _ in range(2000):
    # A random point of the unit ball: a random direction and a random length.
    u = rng.normal(size=3)
    # Give it a length between 0 and 1.
    u *= rng.uniform() ** (1 / 3) / norm(u)
    # Stretch the unit ball to the ellipsoid: half-axes sqrt(3)/4 (first direction) and sqrt(6)/4 (the two others).
    x = np.array([0.25 + np.sqrt(3) / 4 * u[0], np.sqrt(6) / 4 * u[1], np.sqrt(6) / 4 * u[2]])
    # The part x' = (x2, x3).
    part = x[1:]
    # The number r2 - r2^2 that is needed.
    need = part @ part - x[0] + 2 * x[0] ** 2
    # The residual r = (x1, r2, 0), with r2 from the quadratic equation r2^2 - r2 + need = 0.
    r = np.array([x[0], 0.5 + np.sqrt(0.25 - need), 0])
    # The block C = (b - r - x1 e1) x'^T / |x'|^2.
    C = np.outer(b - r - x[0] * e1, part) / (part @ part)
    # The solution of this matrix must be the wanted point.
    error = max(error, norm(solution(any_matrix(C)) - x))
# The verdict.
check("every tested point of the ellipsoid is a solution of a matrix that we can write down", error < 1e-6)
# The two extreme matrices of the proof of Theorem 1: J = 3/2, v = (0,1,0).
extreme_any = [solution(any_matrix(np.column_stack([sign * np.sqrt(2 / 3) * b, 0 * b]))) for sign in (1, -1)]
# They must be opposite points of the ball.
check("two matrices have solutions at opposite points of the ball: (1/4, +-sqrt(6)/4, 0)", np.allclose(extreme_any, [[0.25, radius_any, 0], [0.25, -radius_any, 0]]))

# PART 4: checks for symmetric matrices
# The title of this part.
print("2. Symmetric matrices with the same product")
# The largest error in the first coordinate and the largest distance from the center.
first, far = 0, 0
# 20,000 random symmetric matrices of very different sizes.
for _ in range(20000):
    # A random 2 x 2 matrix.
    S = 10 ** rng.uniform(-2, 2) * rng.normal(size=(2, 2))
    # The solution for the symmetric matrix with the block S + S^T.
    x = solution(symmetric_matrix(S + S.T))
    # Keep the largest values.
    first, far = max(first, abs(x[0] - 0.5)), max(far, norm(x - center_sym))
# The first coordinate is always 1/2.
check("the first coordinate of every solution is 1/2", first < 1e-9)
# No solution may be outside the ball.
check(f"all solutions are in the ball (largest distance {far:.4f}, radius {radius_sym:.4f})", far <= radius_sym + 1e-9)
# The two extreme matrices: diag(1, 1, 0) and diag(1, -1, 0).
extreme_sym = [solution(np.diag([1.0, sign, 0])) for sign in (1, -1)]
# They must be opposite points of the ball.
check("diag(1,1,0) and diag(1,-1,0) have solutions at opposite points: (1/2, +-1/2, 0)", np.allclose(extreme_sym, [[0.5, 0.5, 0], [0.5, -0.5, 0]]))
# How much smaller the radius is.
print(f"  the symmetric radius is {100 * (1 - radius_sym / radius_any):.1f} percent smaller")

# PART 5: the points of the figure
# The figure shows the plane x3 = 0. A matrix whose third column is zero has its solution in this plane.
points_any = np.array([solution(any_matrix(np.column_stack([10 ** rng.uniform(-0.7, 0.7) * rng.normal(size=3), np.zeros(3)]))) for _ in range(150)])
# Symmetric matrices diag(1, s, 0) with random s.
points_sym = np.array([solution(np.diag([1, 10 ** rng.uniform(-1, 1) * rng.choice([-1, 1]), 0])) for _ in range(25)])
# Open the csv file.
with open(root / "data" / "note_figure1.csv", "w", newline="") as file:
    # A writer for tables.
    writer = csv.writer(file)
    # The names of the columns.
    writer.writerow(["matrices", "x1", "x2", "x3"])
    # Both kinds of matrices.
    for kind, points in (("any", points_any), ("symmetric", points_sym)):
        # Every point, with 6 digits. Adding 0.0 turns -0 into 0.
        writer.writerows([kind] + [f"{value + 0.0:.6g}" for value in x] for x in points)

# PART 6: the figure
# Font, font sizes and thin frames for a printed page.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# Two plots side by side with the same axes. The width is the text width of the paper.
figure, axes = plt.subplots(1, 2, figsize=(5.4, 3.25), sharex=True, sharey=True)
# Angles for circles and ellipses.
angle = np.linspace(0, 2 * np.pi, 400)
# The closure of the set of solutions (all solutions and their limits) in plot (a): a filled ellipse with the half-axes sqrt(3)/4 and sqrt(6)/4.
axes[0].fill(0.25 + np.sqrt(3) / 4 * np.cos(angle), radius_any * np.sin(angle), facecolor="#CFE3F1", edgecolor="#0072B2", linewidth=1, label="closure of solution set")
# The set of all solutions in plot (b): seen from the side, the disk is a line.
axes[1].plot([0.5, 0.5], [-0.5, 0.5], color="#8FBFDD", linewidth=5, solid_capstyle="butt", label="closure of solution set")
# What differs between the plots: axis, points, center, radius, extreme points, title, text for the radius.
plots = [(axes[0], points_any, center_any, radius_any, extreme_any, "(a) Any matrix", r"$R_{\rm gen}=\sqrt{6}/4$"),
         (axes[1], points_sym, center_sym, radius_sym, extreme_sym, "(b) Symmetric matrices", r"$R_{\rm sym}=1/2$")]
# Both plots.
for axis, points, center, radius, extreme, title, text in plots:
    # The solutions of the random matrices.
    axis.plot(points[:, 0], points[:, 1], "o", color="#0072B2", markersize=1.8, markeredgewidth=0, label="solutions of random matrices")
    # The smallest ball, cut by the plane: a circle.
    axis.plot(center[0] + radius * np.cos(angle), radius * np.sin(angle), "--", color="black", linewidth=1.1, label="smallest ball")
    # The radius: a line from the center to the right.
    axis.plot([center[0], center[0] + radius], [0, 0], color="#C44E00", linewidth=1.2, label="radius")
    # The two extreme solutions.
    axis.plot(*np.array(extreme)[:, :2].T, "D", color="black", markersize=4, label="two extreme solutions")
    # The center, in front of everything.
    axis.plot(center[0], 0, "s", color="#C44E00", markeredgecolor="white", markersize=6, label="center = best answer", zorder=5)
    # The value of the radius, right of the ball and above the line's end.
    axis.annotate(text, (center[0] + 0.88 * radius, 0), (1.17, 0.62), ha="right", va="bottom", color="#A34100", arrowprops=dict(arrowstyle="-", color="#A34100", linewidth=0.6, shrinkA=1, shrinkB=1))
    # One unit has the same length in both directions, so that circles look round.
    axis.set_aspect("equal")
    # The limits of the axes.
    axis.set(xlim=(-0.45, 1.2), ylim=(-0.75, 0.75))
    # The marks on the axes.
    axis.set(xticks=[-0.25, 0, 0.25, 0.5, 0.75, 1], yticks=[-0.5, -0.25, 0, 0.25, 0.5])
    # The names of the horizontal axis.
    axis.set_xlabel("first coordinate $x_1$")
    # The title of the plot.
    axis.set_title(title, loc="left")
# The name of the vertical axis.
axes[0].set_ylabel("second coordinate $x_2$")
# One legend below both plots.
figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, columnspacing=1.4, handlelength=1.8)
# Leave room for the legend.
figure.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.2)
# Save the figure for LaTeX.
figure.savefig(root / "images" / "note_figure1.pdf")
# Save the figure as a picture.
figure.savefig(root / "images" / "note_figure1.png", dpi=300)
# The end.
print("ALL CHECKS PASSED")
