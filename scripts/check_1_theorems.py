"""
Checks of Theorems 1, 2 and 3, the corollaries and Proposition 1 of the paper.

Run from the project folder:   python scripts/check_1_theorems.py       (a few seconds)
"""

# ===========================================================================
# HOW TO READ THIS FILE
# Every line of code has its explanation directly ABOVE it.
# Names: A the matrix, b the data, a the smoothing number alpha, s = sqrt(a),
#        X the inputs of the k products, Y = A X their results.
#        B is any other matrix with B X = Y ("consistent with the products").
# ===========================================================================

# PART 1: tools
# NumPy, for arrays and matrices.
import numpy as np

# A random number generator with a fixed start, so every run prints the same.
rng = np.random.default_rng(14)
# A short name for the length of a vector (or, with a second argument 2, the size of a matrix).
norm = np.linalg.norm


# The Tikhonov solution: the x that solves (A^T A + a I) x = A^T b.
def tikhonov(A, b, a):
    # A.shape[1] is the number of columns of A, so np.eye(...) is the identity matrix I.
    return np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ b)


# A function that prints PASS or FAIL for one claim, and stops if it is false.
def check(claim, true):
    # Print the verdict, then the claim.
    print(f"  {'PASS' if true else 'FAIL'}  {claim}")
    # Stop at once if the claim is false.
    assert true


# Theorem 1: center and radius when nothing else is known about A.
def general_ball(X, Y, b, a):
    # G = a X^T X + Y^T Y, a small k x k matrix.
    G = a * X.T @ X + Y.T @ Y
    # The coefficients y = G^(-1) Y^T b.
    y = np.linalg.solve(G, Y.T @ b)
    # The center X y / 2, and the radius sqrt(b^T (b - Y y)) / (2 sqrt(a)).
    return X @ y / 2, np.sqrt(max(b @ (b - Y @ y), 0) / a) / 2


# Theorem 2: center and radius when A is known to be symmetric.
def symmetric_ball(X, Y, b, a):
    # The same small matrix G.
    G = a * X.T @ X + Y.T @ Y
    # K = a X G^(-1) X^T + Y G^(-1) Y^T.
    K = a * X @ np.linalg.solve(G, X.T) + Y @ np.linalg.solve(G, Y.T)
    # The center (X G^(-1) Y^T b + Y G^(-1) X^T b) / 2.
    center = (X @ np.linalg.solve(G, Y.T @ b) + Y @ np.linalg.solve(G, X.T @ b)) / 2
    # The largest eigenvalue of I - K. It is 1 if the columns of X and Y do not fill the whole space.
    top = np.linalg.eigvalsh(np.eye(len(b)) - K)[-1]
    # The radius.
    return center, np.sqrt(max(b @ (b - K @ b), 0) * top / a) / 2


# The lemma: a symmetric unitary matrix V with V p = q, for complex vectors of equal length.
def symmetric_unitary(p, q):
    # The number of entries.
    n = len(p)
    # u is the complex conjugate of p.
    u = p.conj()
    # An empty list for vectors of length 1 at right angles.
    W = []
    # The two vectors f1 = u + q and f2 = i (u - q). Their inner product is a real number.
    for f in (u + q, 1j * (u - q)):
        # Remove the part along the vectors that we already have, with REAL coefficients.
        for w in W:
            # np.vdot conjugates its first argument; .real keeps the real number.
            f = f - w * np.vdot(w, f).real
        # Keep the rest if it is not zero.
        if norm(f) > 1e-10 * norm(q):
            # Give it the length 1.
            W.append(f / norm(f))
    # The vectors as columns.
    W = np.array(W).T
    # Fill up with more columns, at right angles to the first ones (from a full SVD).
    W = np.hstack([W, np.linalg.svd(W)[0][:, W.shape[1]:]])
    # V = W W^T is symmetric and unitary.
    return W @ W.T


# PART 2: Theorem 1
# The title of this part.
print("1. Theorem 1, any matrix (3,000 random problems)")
# The largest errors that we see: the residual formula, a point outside the ball, the two extreme matrices.
residual, outside, extreme = 0.0, 0.0, 0.0
# 3,000 random problems.
for _ in range(3000):
    # Random sizes: m rows and n columns, from 2 to 7.
    m, n = rng.integers(2, 8, 2)
    # Fewer products than columns.
    k = rng.integers(1, n)
    # A random alpha between 0.01 and 10.
    a = 10 ** rng.uniform(-2, 1)
    # Random inputs, a random matrix and random data.
    X, A, b = rng.normal(size=(n, k)), rng.normal(size=(m, n)), rng.normal(size=m)
    # The products.
    Y = A @ X
    # The ball of Theorem 1.
    c, R = general_ball(X, Y, b, a)
    # The smallest value of |b - Y y|^2 + a |X y|^2, solved as one least-squares problem.
    big, rhs = np.vstack([Y, np.sqrt(a) * X]), np.append(b, np.zeros(n))
    # Its solution y.
    y = np.linalg.lstsq(big, rhs, rcond=None)[0]
    # Compare the radius with (smallest value)^(1/2) / (2 sqrt(a)).
    residual = max(residual, abs(norm(rhs - big @ y) / (2 * np.sqrt(a)) / R - 1))
    # A matrix that removes everything that the products can see.
    N = np.eye(n) - X @ np.linalg.pinv(X)
    # Another matrix with the same products, small or large changes.
    B = A + rng.normal(size=(m, n)) * 10 ** rng.uniform(-1, 1) @ N
    # Its distance from the center, divided by the radius.
    outside = max(outside, norm(tikhonov(B, b, a) - c) / R)
    # A direction of length 1 that no product has touched.
    v = N @ rng.normal(size=n)
    # Give it the length 1.
    v /= norm(v)
    # J = 4 a R^2.
    J = 4 * a * R ** 2
    # The two extreme matrices.
    for sign in (1, -1):
        # B = Y X^+ plus or minus sqrt(a/J) b v^T.
        B = Y @ np.linalg.pinv(X) + sign * np.sqrt(a / J) * np.outer(b, v)
        # Its solution must be the center plus or minus R v.
        extreme = max(extreme, norm(tikhonov(B, b, a) - c - sign * R * v) / R)
# The verdicts.
check("the radius is the smallest residual with real coefficients / (2 sqrt(a))", residual < 1e-7)
# Nothing lies outside.
check(f"every consistent matrix gives a point in the ball (largest ratio {outside:.4f})", outside <= 1 + 1e-9)
# The ends are reached.
check("the two extreme matrices reach opposite ends", extreme < 1e-7)

# PART 3: Theorem 2
# The title of this part.
print("2. Theorem 2, symmetric matrix (3,000 random problems, also with 2k >= n)")
# The same kind of numbers, and the smallest distance between the two ends divided by 2R.
residual, outside, reached, gain = 0.0, 0.0, 1.0, 0.0
# 3,000 random problems.
for _ in range(3000):
    # The size, and any number of products below n.
    n = rng.integers(2, 9)
    # The number of products.
    k = rng.integers(1, n)
    # A random alpha and its square root.
    a = 10 ** rng.uniform(-2, 1)
    # The square root.
    s = np.sqrt(a)
    # A random matrix.
    A = rng.normal(size=(n, n))
    # Make it symmetric.
    A = A + A.T
    # Random inputs and data.
    X, b = rng.normal(size=(n, k)), rng.normal(size=n)
    # The products.
    Y = A @ X
    # The ball of Theorem 2.
    c, R = symmetric_ball(X, Y, b, a)
    # Only if the columns of X and Y do not fill the whole space:
    if 2 * k < n:
        # The columns of (A + i s I) X.
        Z = Y + 1j * s * X
        # The best complex coefficients.
        y = np.linalg.lstsq(Z, b.astype(complex), rcond=None)[0]
        # Compare the radius with the smallest residual / (2 s).
        residual = max(residual, abs(norm(b - Z @ y) / (2 * s) / R - 1))
        # The radius of Theorem 1.
        R1 = general_ball(X, Y, b, a)[1]
        # The gain formula: R1^2 - R^2 = b^T X G^(-1) X^T b / 4.
        right = b @ X @ np.linalg.solve(a * X.T @ X + Y.T @ Y, X.T @ b) / 4
        # Compare both sides.
        gain = max(gain, abs(R1 ** 2 - R ** 2 - right) / R1 ** 2)
    # The matrix that removes everything that the products can see.
    N = np.eye(n) - X @ np.linalg.pinv(X)
    # A random symmetric change.
    D = rng.normal(size=(n, n)) * 10 ** rng.uniform(-1, 1)
    # Another symmetric matrix with the same products.
    B = A + N @ (D + D.T) @ N
    # Its distance from the center, divided by the radius.
    outside = max(outside, norm(tikhonov(B, b, a) - c) / R)
    # Now build two extreme matrices as in the proof. First D = s X - i Y.
    D = s * X - 1j * Y
    # The eigenvalues and eigenvectors of G = D^* D.
    e, U = np.linalg.eigh(D.conj().T @ D)
    # Q1 = D G^(-1/2) has columns of length 1 at right angles.
    Q1 = D @ (U / np.sqrt(e)) @ U.conj().T
    # Q2 fills up to a full unitary matrix.
    Q2 = np.linalg.svd(Q1)[0][:, k:]
    # The part of the data that decides the radius.
    p = Q2.conj().T @ b
    # The map from v to the imaginary part of conj(Q2) v, written with real numbers.
    _, _, right = np.linalg.svd(np.hstack([Q2.conj().imag, Q2.conj().real]))
    # The direction that is stretched most, as a complex vector of the length |p|.
    v = (right[0, :n - k] + 1j * right[0, n - k:]) * norm(p)
    # A list for the two solutions.
    ends = []
    # Plus and minus this direction.
    for sign in (1, -1):
        # The small symmetric unitary matrix with V p = +v or -v, turned by a tiny angle.
        V = symmetric_unitary(p, sign * v) * np.exp(1e-7j)
        # The large one: U = conj(Q1) Q1^* + conj(Q2) V Q2^*.
        U = Q1.conj() @ Q1.conj().T + Q2.conj() @ V @ Q2.conj().T
        # Back to a real symmetric matrix: B = -i s (U - I)(U + I)^(-1).
        B = (-1j * s * (U - np.eye(n)) @ np.linalg.inv(U + np.eye(n))).real
        # Store its Tikhonov solution.
        ends.append(tikhonov(B, b, a))
    # The distance of the two ends divided by 2R. It should be 1.
    reached = min(reached, norm(ends[0] - ends[1]) / (2 * R))
# The verdicts.
check("the radius is the smallest residual with complex coefficients / (2 sqrt(a))", residual < 1e-7)
# Nothing lies outside.
check(f"every symmetric consistent matrix gives a point in the ball (largest ratio {outside:.4f})", outside <= 1 + 1e-9)
# The ends are reached.
check(f"two symmetric matrices come as close as we like to opposite ends (smallest ratio {reached:.6f})", reached > 0.9999)
# The gain.
check("gain: R1^2 - R2^2 = b^T X G^(-1) X^T b / 4", gain < 1e-9)

# PART 4: products that start from the data (Lanczos)
# The title of this part.
print("3. Corollary for Krylov products (1,000 random problems)")
# The largest difference.
worst = 0.0
# 1,000 random problems.
for _ in range(1000):
    # The size and the number of steps.
    n = rng.integers(5, 12)
    # At least one step, and k + 1 < n.
    k = rng.integers(1, n - 1)
    # A random alpha.
    a = 10 ** rng.uniform(-2, 1)
    # A random matrix.
    A = rng.normal(size=(n, n))
    # A symmetric matrix and random data.
    A, b = A + A.T, rng.normal(size=n)
    # The first Lanczos vector is b with length 1. Two empty lists for the numbers in T.
    Q, diagonal, below = [b / norm(b)], [], []
    # k Lanczos steps.
    for j in range(k):
        # One product with A.
        w = A @ Q[-1]
        # The diagonal number.
        diagonal.append(w @ Q[-1])
        # Remove all earlier directions, twice, against rounding.
        for q in Q + Q:
            # Subtract the part along q.
            w = w - q * (q @ w)
        # The number next to the diagonal.
        below.append(norm(w))
        # The next vector.
        Q.append(w / norm(w))
    # The k inputs as columns, and the small matrix T = X^T A X.
    X, T = np.array(Q[:k]).T, np.diag(diagonal) + np.diag(below[:-1], 1) + np.diag(below[:-1], -1)
    # g = (T^2 + a I)^(-1) e_k, the last column of the inverse.
    g = np.linalg.inv(T @ T + a * np.eye(k))[:, -1]
    # The corner entry of (T + i sqrt(a) I)^(-1).
    corner = abs(np.linalg.inv(T + 1j * np.sqrt(a) * np.eye(k))[-1, 0])
    # The formula of the corollary.
    R = norm(b) * below[-1] * corner / (2 * np.sqrt(a) * np.sqrt(1 + below[-1] ** 2 * g[-1]))
    # Compare with Theorem 2.
    worst = max(worst, abs(R - symmetric_ball(X, A @ X, b, a)[1]) / norm(b) * np.sqrt(a))
# The verdict.
check("the radius needs only the small matrix T and the next number beta", worst < 1e-7)

# PART 5: Theorem 3, a known limit M for the size of A
# The title of this part.
print("4. Theorem 3, a known limit |A| <= M (3,000 random problems)")
# Points outside, the ends, and how often the limit helps.
outside, extreme, helped, rule = 0.0, 0.0, 0, True
# 3,000 random problems.
for _ in range(3000):
    # Random sizes.
    m, n = rng.integers(2, 7, 2)
    # Fewer products than columns.
    k = rng.integers(1, n)
    # A random alpha.
    a = 10 ** rng.uniform(-1, 1.3)
    # Random inputs, matrix and data.
    X, A, b = rng.normal(size=(n, k)), rng.normal(size=(m, n)), rng.normal(size=m)
    # The products.
    Y = A @ X
    # The visible part C = Y X^+.
    C = Y @ np.linalg.pinv(X)
    # A limit M a little larger than |C|.
    M = norm(C, 2) * rng.uniform(1.02, 1.6)
    # The eigenvalues t and eigenvectors U of C C^T.
    t, U = np.linalg.eigh(C @ C.T)
    # The data in these coordinates, and r0 = a H^(-1) b with H = C C^T + a I.
    r0 = a / (t + a) * (U.T @ b)
    # The eigenvalues of H^(-1) and of (M^2 I - C C^T)^(-1).
    h_inv, g_inv = 1 / (t + a), 1 / (M ** 2 - t)
    # The vector h for a multiplier mu.
    h_of = lambda mu: r0 / (2 * (h_inv + mu * g_inv))
    # The function f(h) = r0^T h - h^T H^(-1) h.
    f = lambda h: r0 @ h - h @ (h_inv * h)
    # q(mu) = f(h) - h^T G_M^(-1) h. It grows with mu.
    q = lambda mu: f(h_of(mu)) - h_of(mu) @ (g_inv * h_of(mu))
    # The radius of Theorem 1.
    R1 = general_ball(X, Y, b, a)[1]
    # The rule: the limit helps exactly when a b^T G_M^(-1) b > J.
    says = a * np.sum(g_inv * (U.T @ b) ** 2) > 4 * a * R1 ** 2
    # Does q(0) < 0 say the same?
    rule = rule and says == (q(0) < 0)
    # Start with mu = 0.
    low, high = 0.0, 0.0
    # If the limit helps, the root lies between 0 and 1.
    if says:
        # Count it, and set the upper end.
        helped, high = helped + 1, 1.0
        # Halve the interval 60 times.
        for _ in range(60):
            # The middle.
            mid = (low + high) / 2
            # Keep the half that holds the root.
            low, high = (mid, high) if q(mid) < 0 else (low, mid)
    # The best h.
    h = h_of(high)
    # The radius and the center of Theorem 3.
    R, c = np.sqrt(f(h)) / a, C.T @ (U @ (r0 - h_inv * h)) / a
    # The matrix that removes everything that the products can see.
    N = np.eye(n) - X @ np.linalg.pinv(X)
    # A random hidden part.
    V = rng.normal(size=(m, n)) @ N
    # The largest factor that keeps the size below M.
    room = 1 / np.sqrt(np.linalg.eigvals(np.linalg.solve(M ** 2 * np.eye(m) - C @ C.T, V @ V.T)).real.max())
    # Another matrix with the same products and a size of at most M.
    B = C + V * room * rng.uniform(0.3, 1)
    # Its distance from the center, divided by the radius.
    outside = max(outside, norm(tikhonov(B, b, a) - c) / R)
    # A direction that no product has touched.
    v = N @ rng.normal(size=n)
    # Give it the length 1.
    v /= norm(v)
    # The two extreme matrices.
    for sign in (1, -1):
        # B = C plus or minus h v^T / sqrt(f(h)).
        B = C + sign * np.outer(U @ h, v) / np.sqrt(f(h))
        # It must respect the limit, and reach the end of the ball.
        extreme = max(extreme, norm(B, 2) / M - 1, norm(tikhonov(B, b, a) - c - sign * R * v) / R)
# The verdicts.
check(f"every allowed matrix gives a point in the ball (largest ratio {outside:.4f})", outside <= 1 + 1e-9)
# The ends are reached.
check("the two extreme matrices respect M and reach opposite ends", extreme < 1e-7)
# The rule.
check(f"the rule says correctly when M helps (it helped in {helped} of 3000)", rule)

# PART 6: products with errors
# The title of this part.
print("5. Proposition 1, products with errors of size eps (3,000 random problems each)")
# The largest (distance / guarantee), without and with symmetry, and how often the plain radius fails.
ratio, fails = [0.0, 0.0], [0, 0]
# 3,000 random problems.
for _ in range(3000):
    # The size and the number of products.
    n = rng.integers(2, 9)
    # Fewer products than columns.
    k = rng.integers(1, n)
    # A random alpha, and a random size of the error.
    a, eps = 10 ** rng.uniform(-2, 1), 10 ** rng.uniform(-4, 0)
    # Inputs with columns of length 1 at right angles, and random data.
    X, b = np.linalg.qr(rng.normal(size=(n, k)))[0], rng.normal(size=n)
    # A random error matrix.
    E = rng.normal(size=(n, k))
    # Give it the size eps.
    E *= eps / norm(E, 2)
    # A random matrix.
    A = rng.normal(size=(n, n))
    # Case 0: any matrix. Case 1: a symmetric matrix.
    for case, matrix in enumerate((A, A + A.T)):
        # The products with errors.
        Y = matrix @ X + E
        # Only for the symmetric case:
        if case:
            # Remove the part of Y that no symmetric matrix can have.
            Y = Y - X @ (X.T @ Y - Y.T @ X) / 2
        # The ball that ignores the errors.
        c, R = (general_ball, symmetric_ball)[case](X, Y, b, a)
        # The real distance.
        distance = norm(tikhonov(matrix, b, a) - c)
        # The radius of Theorem 1 for these products. The added term contains it, also in the symmetric case.
        R_gen = general_ball(X, Y, b, a)[1]
        # Proposition 1: add 2 eps / sqrt(a) times R_gen, or 2/sqrt(3) times that in the symmetric case.
        ratio[case] = max(ratio[case], distance / (R + [1, 2 / np.sqrt(3)][case] * 2 * eps / np.sqrt(a) * R_gen))
        # Did the plain radius fail?
        fails[case] += distance > R
# The verdicts.
check(f"any matrix: the larger radius is safe (largest ratio {ratio[0]:.4f}); the plain one failed {fails[0]} times", ratio[0] <= 1)
# The symmetric case.
check(f"symmetric: the larger radius is safe (largest ratio {ratio[1]:.4f}); the plain one failed {fails[1]} times", ratio[1] <= 1)

# PART 7: the hand example
# The title of this part.
print("6. By hand: one product (1,0,0) -> (1,0,0), b = (1,1,0), alpha = 1")
# The input and its result as one column.
X = np.array([[1.0], [0], [0]])
# Both balls.
(c1, R1), (c2, R2) = general_ball(X, X, np.array([1.0, 1, 0]), 1), symmetric_ball(X, X, np.array([1.0, 1, 0]), 1)
# Compare with the values computed by hand.
check("centers (1/4,0,0) and (1/2,0,0), radii sqrt(6)/4 and 1/2", np.allclose([*c1, R1, *c2, R2], [.25, 0, 0, 6 ** .5 / 4, .5, 0, 0, .5]))
# The end.
print("ALL CHECKS PASSED")
