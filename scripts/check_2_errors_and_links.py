"""
More checks: products with errors, links to older formulas, and Proposition 2.

Run from the project folder:   python scripts/check_2_errors_and_links.py       (less than a minute)
"""

# ===========================================================================
# HOW TO READ THIS FILE
# Every line of code has its explanation directly ABOVE it.
# Names: A the symmetric matrix, b the data, a the smoothing number alpha, s = sqrt(a),
#        X the inputs of the k products, Y = A X their results.
#        M is a known limit for the size of A.
# ===========================================================================

# PART 1: tools
# NumPy, for arrays and matrices.
import numpy as np

# A random number generator with a fixed start, so every run prints the same.
rng = np.random.default_rng(15)
# A short name for the length of a vector (or, with a second argument 2, the size of a matrix).
norm = np.linalg.norm


# A function that prints PASS or FAIL for one claim, and stops if it is false.
def check(claim, true):
    # Print the verdict, then the claim.
    print(f"  {'PASS' if true else 'FAIL'}  {claim}")
    # Stop at once if the claim is false.
    assert true


# The Tikhonov solution: the x that solves (A^T A + a I) x = A^T b.
def tikhonov(A, b, a):
    # np.eye(len(b)) is the identity matrix I.
    return np.linalg.solve(A.T @ A + a * np.eye(len(b)), A.T @ b)


# Theorem 2 of the paper: center and radius when A is known to be symmetric.
def symmetric_ball(X, Y, b, a):
    # G = a X^T X + Y^T Y, a small k x k matrix.
    G = a * X.T @ X + Y.T @ Y
    # K = a X G^(-1) X^T + Y G^(-1) Y^T.
    K = a * X @ np.linalg.solve(G, X.T) + Y @ np.linalg.solve(G, Y.T)
    # The center (X G^(-1) Y^T b + Y G^(-1) X^T b) / 2.
    center = (X @ np.linalg.solve(G, Y.T @ b) + Y @ np.linalg.solve(G, X.T @ b)) / 2
    # The largest eigenvalue of I - K.
    top = np.linalg.eigvalsh(np.eye(len(b)) - K)[-1]
    # The radius.
    return center, np.sqrt(max(b @ (b - K @ b), 0) * top / a) / 2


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


# A random symmetric matrix of size n.
def random_symmetric(n):
    # A random matrix.
    A = rng.normal(size=(n, n))
    # The sum of the matrix and its transpose is symmetric.
    return A + A.T


# Remove from Y the part that no symmetric matrix can have (X has orthonormal columns).
def repair(X, Y):
    # Y - X (X^T Y - Y^T X) / 2.
    return Y - X @ (X.T @ Y - Y.T @ X) / 2


# PART 2: products with errors, the constant 2/sqrt(3)
# The title of this part.
print("1. Products with errors: the constant 2/sqrt(3) (5,000 random problems)")
# The constant.
constant = 2 / np.sqrt(3)
# The largest size of the repaired error, and the largest (distance / guarantee).
largest, ratio = 0.0, 0.0
# 5,000 random problems.
for _ in range(5000):
    # The size, and fewer products than columns.
    n = rng.integers(3, 9)
    # The number of products.
    k = rng.integers(1, n)
    # A random alpha, and a random size eps of the error.
    a, eps = 10 ** rng.uniform(-2, 1), 10 ** rng.uniform(-4, 0)
    # Inputs with columns of length 1 at right angles.
    X = np.linalg.qr(rng.normal(size=(n, k)))[0]
    # An error matrix with orthonormal columns, times eps. Its size is exactly eps.
    E = eps * np.linalg.qr(rng.normal(size=(n, k)))[0]
    # The repaired error, compared with eps.
    largest = max(largest, norm(repair(X, E), 2) / eps)
    # A random symmetric matrix and random data.
    A, b = random_symmetric(n), rng.normal(size=n)
    # The ball from the repaired products.
    c, R = symmetric_ball(X, repair(X, A @ X + E), b, a)
    # The real distance divided by the new guarantee.
    ratio = max(ratio, norm(tikhonov(A, b, a) - c) / (R + constant * eps * norm(b) / a))
# The verdict for the error.
check(f"the repaired error is at most 2/sqrt(3) = {constant:.4f} times eps (largest {largest:.4f})", largest <= constant + 1e-9)
# The verdict for the guarantee.
check(f"the new guarantee is safe (largest ratio {ratio:.4f})", ratio <= 1)
# An example: two inputs e1 and e2, and an error matrix of size 1.
X, E = np.eye(3)[:, :2], np.array([[0, 1], [1 / 3, 0], [2 * np.sqrt(2) / 3, 0]])
# Its repaired error has exactly the size 2/sqrt(3).
check("in the example the constant 2/sqrt(3) is reached", np.isclose(norm(E, 2), 1) and np.isclose(norm(repair(X, E), 2), constant))

# PART 3: the older formulas behind Theorem 2
# The title of this part.
print("2. Links to older formulas (2,000 random problems)")
# The largest differences for three statements.
average, circle, weyl = 0.0, 0.0, 0.0
# 2,000 random problems.
for _ in range(2000):
    # The size and the number of Krylov inputs, with k + 1 < n.
    n = rng.integers(4, 10)
    # The number of products.
    k = rng.integers(1, min(n - 1, 6))
    # A random alpha.
    a = 10 ** rng.uniform(-2, 1)
    # Its square root.
    s = np.sqrt(a)
    # A random symmetric matrix and random data.
    A, b = random_symmetric(n), rng.normal(size=n)
    # Krylov inputs.
    X = krylov(A, b, k)
    # The products.
    Y = A @ X
    # The ball.
    c, R = symmetric_ball(X, Y, b, a)
    # Z = (A + i s I) X.
    Z = Y + 1j * s * X
    # The coefficients of the smallest residual |b - Z y|.
    y = np.linalg.lstsq(Z, b.astype(complex), rcond=None)[0]
    # Freund's first method (smallest residual): X y.
    v_mr = X @ y
    # The exact solution of the shifted system (A + i s I) v = b.
    v = np.linalg.solve(A + 1j * s * np.eye(n), b)
    # Freund's second method (smallest error): the point nearest to v in the range of (A - i s I) X.
    v_me = Z.conj() @ np.linalg.lstsq(Z.conj(), v, rcond=None)[0]
    # The center is the average of the real parts.
    average = max(average, norm((v_mr + v_me).real / 2 - c) / R)
    # The residual g.
    g = b - Z @ y
    # The distance of v from X y - i g / (2 s) is EXACTLY |g| / (2 s).
    circle = max(circle, abs(norm(v - (X @ y - 1j * g / (2 * s))) / (norm(g) / (2 * s)) - 1))
    # One more Lanczos vector, for the numbers of the orthogonal polynomials.
    Q = krylov(A, b, k + 1)
    # The matrix T with one more row and column.
    T = Q.T @ A @ Q
    # The polynomials at the point z = -i s: p_0 = 1.
    p = [1.0 + 0j]
    # The three-term recurrence for p_1, ..., p_k.
    for j in range(k):
        # beta_{j+1} p_{j+1} = (z - alpha_j) p_j - beta_j p_{j-1}.
        p.append(((-1j * s - T[j, j]) * p[j] - (T[j, j - 1] * p[j - 1] if j else 0)) / T[j + 1, j])
    # The radius of the Weyl circle: |b|^2 / (2 s (|p_0|^2 + ... + |p_k|^2)).
    r_weyl = norm(b) ** 2 / (2 * s * np.sum(np.abs(p) ** 2))
    # Our radius squared is the Weyl radius divided by 2 s.
    weyl = max(weyl, abs(R ** 2 / (r_weyl / (2 * s)) - 1))
# The three verdicts.
check("the center is the average of the real parts of Freund's two answers", average < 1e-6)
# The distance formula.
check("the shifted solution has exactly the distance |g|/(2 sqrt(a)) from X y - i g/(2 sqrt(a))", circle < 1e-6)
# The Weyl circle.
check("R_sym^2 = (radius of the Weyl circle) / (2 sqrt(a))", weyl < 1e-6)
# The example where X and Y fill the whole space: n = 2, X = e1, Y = e2, b = e1, alpha = 1.
R = symmetric_ball(np.array([[1.0], [0]]), np.array([[0.0], [1]]), np.array([1.0, 0]), 1.0)[1]
# The exact radius is 1/4. The short formula would give 1/(2 sqrt(2)) = 0.354.
check(f"if X and Y fill the space the eigenvalue factor is needed (exact radius {R:.4f}, short formula {1 / np.sqrt(8):.4f})", np.isclose(R, 0.25))


# PART 4: Proposition 2, what can be promised before the products are seen
# The number R of Proposition 2 (called rho here, because R is a radius in this file).
def rate(a, M):
    # rho = (sqrt(a) + sqrt(M^2 + a)) / M.
    return (np.sqrt(a) + np.sqrt(M ** 2 + a)) / M


# The promise of Proposition 2 for data of length 1.
def promise(a, M, k):
    # 1 / (2 sqrt(a) sqrt(1 + a/M^2) rho^(k-1)).
    return 1 / (2 * np.sqrt(a) * np.sqrt(1 + a / M ** 2) * rate(a, M) ** (k - 1))


# The title of this part.
print("3. Proposition 2: symmetric A with |A| <= M")
# Largest value of the polynomial on [-1, 1], error of its value at the special point, largest (radius / promise).
high, point, ratio = 0.0, 0.0, 0.0
# The angles and the points t = cos(angle) of the interval.
angle = np.linspace(0, np.pi, 2001)
# 3,000 random problems.
for _ in range(3000):
    # A random alpha, limit M and number of products.
    a, M, k = 10 ** rng.uniform(-3, 1), 10 ** rng.uniform(-0.5, 0.5), rng.integers(1, 9)
    # sigma = sqrt(a) / M and rho.
    sigma, rho = np.sqrt(a) / M, rate(a, M)
    # The number p of the proof.
    p = (rho ** 2 - 1) / (rho ** 2 + 1)
    # The three coefficients of T_k, T_(k-1) and T_(k-2).
    c0, c1, c2 = (1 + p) / 2, -1j * np.sqrt(1 - p ** 2), (p - 1) / 2
    # The values of the polynomial at t = cos(angle), because T_j(cos(angle)) = cos(j angle).
    values = c0 * np.cos(k * angle) + c1 * np.cos((k - 1) * angle) + c2 * np.cos((k - 2) * angle)
    # The largest absolute value.
    high = max(high, np.abs(values).max())
    # T_j at the point -i sigma, with w = -i rho.
    cheb = lambda j: ((-1j * rho) ** float(j) + (-1j * rho) ** float(-j)) / 2
    # The absolute value there must be (rho^k + rho^(k-2)) / 2.
    point = max(point, abs(abs(c0 * cheb(k) + c1 * cheb(k - 1) + c2 * cheb(k - 2)) / ((rho ** k + rho ** (k - 2)) / 2) - 1))
    # A size with k + 1 < n.
    n = k + rng.integers(2, 12)
    # Random eigenvalues between -M and M.
    values = M * np.cos(np.pi * rng.uniform(size=n))
    # Random eigenvectors.
    V = np.linalg.qr(rng.normal(size=(n, n)))[0]
    # The matrix and the data.
    A, b = V @ np.diag(values) @ V.T, rng.normal(size=n)
    # The Krylov inputs.
    X = krylov(A, b, k)
    # Z = (A + i s I) X. The radius can be tiny here, so we use the short formula, which does not lose digits.
    Z = A @ X + 1j * np.sqrt(a) * X
    # The smallest residual g = b - Z y.
    g = b - Z @ np.linalg.lstsq(Z, b.astype(complex), rcond=None)[0]
    # The radius |g| / (2 s) divided by the promise.
    ratio = max(ratio, norm(g) / (2 * np.sqrt(a)) / (norm(b) * promise(a, M, k)))
# The polynomial stays below 1.
check(f"the polynomial of the proof is at most 1 on the interval (largest {high:.6f})", high <= 1 + 1e-9)
# The value at the special point.
check("its value at -i sigma is (rho^k + rho^(k-2)) / 2", point < 1e-9)
# The promise.
check(f"the radius is never larger than the promise (largest ratio {ratio:.4f})", ratio <= 1 + 1e-9)

# The hard matrices: no method can be better.
# The largest difference for the smallest error, and the largest (error of our center / promise).
hard, ours = 0.0, 0.0
# A few values of alpha, with M = 1.
for a in (0.01, 0.1, 1.0):
    # Even numbers of products.
    for k in (2, 4, 6, 8):
        # rho, and r = 1 / rho^2.
        rho = rate(a, 1.0)
        # The number r.
        r = rho ** -2
        # The phase (k+1) angle - 2 arg(1 + r e^(2 i angle)). It grows from 0 to (k+1) pi.
        phase = lambda t: (k + 1) * t - 2 * np.angle(1 + r * np.exp(2j * t))
        # The lower and upper ends for k + 2 angles.
        low, up = np.zeros(k + 2), np.full(k + 2, np.pi)
        # Halve all intervals 60 times.
        for _ in range(60):
            # The middle points.
            mid = (low + up) / 2
            # Is the phase still below 0, pi, 2 pi, ..., (k+1) pi?
            below = phase(mid) < np.pi * np.arange(k + 2)
            # Keep the half that holds the solution.
            low, up = np.where(below, mid, low), np.where(below, up, mid)
        # The k + 2 eigenvalues of the hard matrix.
        t = np.cos((low + up) / 2)
        # The weights 1 / product of |t_i - t_j|.
        weight = np.array([1 / np.prod(np.abs(t[i] - np.delete(t, i))) for i in range(k + 2)])
        # The data of length 1: square roots of the weights, and zeros up to the size n = 2k + 3.
        b = np.append(np.sqrt(weight / weight.sum()), np.zeros(k + 1))
        # The matrix: these eigenvalues, and the first one again for the rest.
        A = np.diag(np.append(t, np.full(k + 1, t[0])))
        # Its Tikhonov solution.
        x = tikhonov(A, b, a)
        # An orthonormal basis of all combinations of b, A b, ..., A^k b.
        Q = krylov(A, b, k + 1)
        # The smallest error that any such combination can have.
        smallest = norm(x - Q @ (Q.T @ x))
        # Proposition 2 says: this is the promise divided by sqrt(1 + a / M^2).
        hard = max(hard, abs(smallest / (promise(a, 1.0, k) / np.sqrt(1 + a)) - 1))
        # Our center from k Krylov products.
        c = symmetric_ball(Q[:, :k], A @ Q[:, :k], b, a)[0]
        # Its error divided by the promise.
        ours = max(ours, norm(x - c) / promise(a, 1.0, k))
# The verdict for the hard matrices.
check("for the hard matrices the smallest possible error is the promise / sqrt(1 + a/M^2)", hard < 1e-6)
# Our center.
check(f"on them our center keeps the promise (largest ratio {ours:.4f})", ours <= 1 + 1e-9)

# PART 5: numbers for the heat example
# The title of this part.
print("4. The heat example, 10 Krylov products")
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
t = np.arange(1, n + 1) / (n + 1)
# The true start temperature.
start = np.exp(-100 * (t - 0.3) ** 2) + 0.5 * np.exp(-200 * (t - 0.7) ** 2)
# The exact data.
exact = A @ start
# A random vector.
e = rng.normal(size=n)
# The noise, 1 percent of the data.
noise = 0.01 * norm(exact) * e / norm(e)
# The data and alpha.
b, a = exact + noise, 1e-4
# Ten Krylov inputs.
X = krylov(A, b, 10)
# The center and the radius (2k < n, so the short formula would give the same).
c, R = symmetric_ball(X, A @ X, b, a)
# The Tikhonov solution with the full matrix.
x = tikhonov(A, b, a)
# The guarantee and the real error in percent of |x_A|. In practice |x_A| is not known.
print(f"  guarantee {100 * R / norm(x):.2f} percent of |x_A|, real error {100 * norm(x - c) / norm(x):.2f} percent")
# A limit that needs only the products: |x_A| >= |c| - R.
print(f"  limit R / (|c| - R) that needs only the products: {100 * R / (norm(c) - R):.2f} percent")
# The promise of Proposition 2 before any product, with M = 1.
print(f"  promise of Proposition 2 before any product: {100 * norm(b) * promise(a, 1.0, 10) / norm(x):.0f} percent; rho = {rate(a, 1.0):.4f}, sqrt(1 + a/M^2) = {np.sqrt(1 + a):.6f}")
# The part of the data outside the 12 smoothest sines: from the exact data and from the noise.
outside = [norm(d - V[:, :12] @ (V[:, :12].T @ d)) for d in (exact, noise)]
# Print both, compared with the noise.
print(f"  12 sines: part of b outside their span / |noise|: from the exact data {outside[0] / norm(noise):.4f}, from the noise {outside[1] / norm(noise):.4f}")
# The end.
print("ALL CHECKS PASSED")
