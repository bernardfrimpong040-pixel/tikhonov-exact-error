"""
Checks of the comparison in Proposition 2 of the paper.

Run from the project folder:   python scripts/check_3_comparison.py       (a few seconds)
"""

# ===========================================================================
# HOW TO READ THIS FILE
# Every line of code has its explanation directly ABOVE it.
# Names: a = alpha, M = 1 is the limit for the size of A, sigma = sqrt(a) / M,
#        rho = sigma + sqrt(1 + sigma^2), r = 1 / rho^2, k = number of products.
# ===========================================================================

# PART 1: tools
# NumPy, for arrays and matrices.
import numpy as np

# A short name for the length of a vector.
norm = np.linalg.norm


# A function that prints PASS or FAIL for one claim, and stops if it is false.
def check(claim, true):
    # Print the verdict, then the claim.
    print(f"  {'PASS' if true else 'FAIL'}  {claim}")
    # Stop at once if the claim is false.
    assert true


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


# The symmetric radius by the short formula: smallest |b - (A + i s I) X y| divided by 2 s.
def radius(A, b, X, a):
    # Z = (A + i s I) X.
    Z = A @ X + 1j * np.sqrt(a) * X
    # The smallest residual.
    g = b - Z @ np.linalg.lstsq(Z, b.astype(complex), rcond=None)[0]
    # Its length divided by 2 s.
    return norm(g) / (2 * np.sqrt(a))


# All angles between 0 and pi where the function F is zero (found by a sign change and halving).
def zeros(F, points):
    # A fine grid of angles. Its number of steps is odd, so that pi/2 is not a grid point.
    grid = np.linspace(1e-9, np.pi - 1e-9, points)
    # The values on the grid.
    value = F(grid)
    # The places where the sign changes.
    place = np.where(value[:-1] * value[1:] < 0)[0]
    # The left and right ends of these small intervals.
    low, up = grid[place], grid[place + 1]
    # Halve all intervals 60 times.
    for _ in range(60):
        # The middle points.
        mid = (low + up) / 2
        # Is there still a sign change between the left end and the middle?
        left = F(low) * F(mid) <= 0
        # Keep the half with the sign change.
        low, up = np.where(left, low, mid), np.where(left, mid, up)
    # The zeros.
    return (low + up) / 2


# The number Lambda_k of the paper for |b| = 1 and M = 1.
def big_lambda(a, k):
    # rho.
    rho = np.sqrt(a) + np.sqrt(1 + a)
    # 1 / (2 sqrt(a) sqrt(1 + a) rho^(k-1)).
    return 1 / (2 * np.sqrt(a) * np.sqrt(1 + a) * rho ** (k - 1))


# PART 2: Rivlin's formula from 1962
# The title of this part.
print("1. The best polynomial for t/(t^2 + sigma^2): Rivlin (1962), Example 2")
# The points of the interval, as cosines of angles.
angle = np.linspace(0, np.pi, 4001)
# The points themselves.
t = np.cos(angle)
# The largest differences for two statements.
value, polynomial = 0.0, 0.0
# Five values of sigma.
for sigma in (0.01, 0.1, 0.5, 1.0, 2.0):
    # rho.
    rho = sigma + np.sqrt(1 + sigma ** 2)
    # r.
    r = rho ** -2
    # Rivlin's number j. The degrees 2j+1 and 2j+2 have the same error.
    for j in range(5):
        # The error printed by Rivlin, in our letters.
        printed = 4 * r ** (j + 2) / ((1 - r ** 2) * (1 + r))
        # The number delta in a second form, for k = 2j+2.
        delta = 1 / (2 * sigma * (1 + sigma ** 2) * rho ** (2 * j + 1))
        # They must be equal.
        value = max(value, abs(printed / delta - 1))
        # Rivlin's polynomial: the first j terms of the series.
        q = sum(((-r) ** i * np.cos((2 * i + 1) * angle) for i in range(j)), np.zeros_like(t))
        # The last term is divided by 1 - r^2, and everything is multiplied by 4 r / (1 + r).
        q = 4 * r / (1 + r) * (q + (-r) ** j / (1 - r ** 2) * np.cos((2 * j + 1) * angle))
        # The largest error of this polynomial on the interval, compared with the printed number.
        polynomial = max(polynomial, abs(np.abs(t / (t ** 2 + sigma ** 2) - q).max() / printed - 1))
# The two verdicts.
check("Rivlin's printed error is exactly our delta", value < 1e-12)
# The polynomial.
check("his polynomial has this error", polynomial < 1e-6)

# PART 3: the largest radius is exactly Lambda_k
# The title of this part.
print("2. Part (a): the largest radius over all symmetric A with |A| <= 1 is Lambda_k (n = k + 2)")
# The largest difference.
worst = 0.0
# Five values of alpha.
for a in (1e-4, 0.01, 0.25, 1.0, 4.0):
    # sigma (M = 1).
    sigma = np.sqrt(a)
    # rho.
    rho = sigma + np.sqrt(1 + a)
    # One to eight products.
    for k in range(1, 9):
        # Freund and Ruscheweyh, Lemma (4.1)b: the extreme points are the zeros of this function.
        inner = zeros(lambda x: rho ** 2 * np.sin(k * x) + np.sin((k - 2) * x), 20000)
        # The k + 1 extreme points: the two ends 1 and -1, and the zeros between them.
        node = np.cos(np.concatenate([[0], inner, [np.pi]]))
        # There must be k + 1 points.
        assert len(node) == k + 1
        # The weights 1 / (product of |t_j - t_i| times |t_j + i sigma|).
        mu = np.array([1 / (np.prod(np.abs(node[j] - np.delete(node, j))) * abs(node[j] + 1j * sigma)) for j in range(k + 1)])
        # The data: square roots of the weights (sum 1), and one zero.
        b = np.append(np.sqrt(mu / mu.sum()), 0)
        # The matrix with these eigenvalues, and one eigenvalue 0.
        A = np.diag(np.append(node, 0))
        # The radius after k Lanczos steps, compared with Lambda_k.
        worst = max(worst, abs(radius(A, b, krylov(A, b, k), a) / big_lambda(a, k) - 1))
# The verdict.
check("for the special matrix the radius is equal to Lambda_k", worst < 1e-9)

# PART 4: the best possible worst-case error, for even and odd k
# The title of this part.
print("3. Part (b): the hard matrices for even and odd k (n = 2k + 3)")
# The largest difference.
worst = 0.0
# Three values of alpha.
for a in (0.01, 0.25, 1.0):
    # rho.
    rho = np.sqrt(a) + np.sqrt(1 + a)
    # r.
    r = rho ** -2
    # One to eight products.
    for k in range(1, 9):
        # The even number that belongs to k: k itself or k + 1.
        even = k + k % 2
        # The angle inside the error function: error = +-delta cos(phase).
        phase = lambda x: (even + 1) * x - 2 * np.angle(1 + r * np.exp(2j * x))
        # The extreme points between the ends are the zeros of sin(phase).
        inner = zeros(lambda x: np.sin(phase(x)), 20000)
        # All even + 2 extreme points. We take the first k + 2 of them.
        node = np.cos(np.concatenate([[0], inner, [np.pi]]))[:k + 2]
        # The weights 1 / product of |t_i - t_j|.
        weight = np.array([1 / np.prod(np.abs(node[i] - np.delete(node, i))) for i in range(k + 2)])
        # The data of length 1, with zeros up to the size n = 2k + 3.
        b = np.append(np.sqrt(weight / weight.sum()), np.zeros(k + 1))
        # The hard matrix.
        A = np.diag(np.append(node, np.full(k + 1, node[0])))
        # Its Tikhonov solution.
        x = np.linalg.solve(A @ A + a * np.eye(len(b)), A @ b)
        # An orthonormal basis of all combinations of b, A b, ..., A^k b.
        Q = krylov(A, b, k + 1)
        # The smallest error that such a combination can have.
        smallest = norm(x - Q @ (Q.T @ x))
        # The number E_k of the paper: one factor for even k, one more factor rho for odd k.
        E = big_lambda(a, k) / np.sqrt(1 + a) / (rho if k % 2 else 1)
        # Compare.
        worst = max(worst, abs(smallest / E - 1))
# The verdict.
check("no polynomial method with k products has a smaller error than E_k", worst < 1e-6)

# PART 5: by hand, sigma = 3/4, so rho = 2, and |b| = 1
# The title of this part.
print("4. By hand: alpha = 9/16, rho = 2, one product")
# The matrix diag(1, -1, 0) and the data (1, 1, 0) / sqrt(2).
A, b = np.diag([1.0, -1.0, 0.0]), np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
# The radius must be 8/15, and Lambda_1 too.
check("the largest radius is 8/15", np.isclose(radius(A, b, krylov(A, b, 1), 9 / 16), 8 / 15) and np.isclose(big_lambda(9 / 16, 1), 8 / 15))

# PART 6: the numbers for the heat example in the paper
# The title of this part.
print("5. The heat example, 10 Krylov products (absolute numbers)")
# The same random numbers as in figure_1.py, so the data are the same.
rng = np.random.default_rng(2026)
# The number of grid points.
n = 200
# The second difference matrix, scaled for a rod of length 1.
L = (n + 1) ** 2 * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
# Its eigenvalues and eigenvectors.
lam, V = np.linalg.eigh(L)
# The heat operator after the time 0.005.
A = V @ np.diag(np.exp(-0.005 * lam)) @ V.T
# Remove tiny rounding differences between A and its transpose.
A = (A + A.T) / 2
# The grid points.
xi = np.arange(1, n + 1) / (n + 1)
# The true start temperature.
start = np.exp(-100 * (xi - 0.3) ** 2) + 0.5 * np.exp(-200 * (xi - 0.7) ** 2)
# The exact data.
exact = A @ start
# A random vector.
e = rng.normal(size=n)
# The data with 1 percent noise.
b = exact + 0.01 * norm(exact) * e / norm(e)
# alpha.
a = 1e-4
# The Tikhonov solution with the full matrix.
x = np.linalg.solve(A @ A + a * np.eye(n), A @ b)
# Lambda_10, the radius from the observed products, and the length of the solution.
print(f"  Lambda_10 = {norm(b) * big_lambda(a, 10):.2f}, R_sym = {radius(A, b, krylov(A, b, 10), a):.4f}, |x_A| = {norm(x):.3f}")
# The end.
print("ALL CHECKS PASSED")
