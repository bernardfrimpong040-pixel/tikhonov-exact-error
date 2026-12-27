"""
Two small examples for the paper.

Run from the project folder:   python scripts/check_4_small_examples.py       (a few seconds)
"""

# ===========================================================================
# HOW TO READ THIS FILE
# Every line of code has its explanation directly ABOVE it.
# Check 1: the center of the matrices does not give the center of the answers.
# Check 2: why "one bad matrix for all methods" is false.
# ===========================================================================

# PART 1: tools
# NumPy, for arrays and matrices.
import numpy as np


# A function that prints PASS or FAIL for one claim, and stops if it is false.
def check(claim, true):
    # Print the verdict, then the claim.
    print(f"  {'PASS' if true else 'FAIL'}  {claim}")
    # Stop at once if the claim is false.
    assert true


# The Tikhonov solution: the x that solves (A^T A + a I) x = A^T b.
def tikhonov(A, b, a):
    # A.shape[1] is the number of columns, so np.eye(...) is the identity matrix I.
    return np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ b)


# PART 2: the example with matrices (1, t)
# The title of this part.
print("1. Matrices (1, t) with |t| <= sqrt(3), b = 1, alpha = 1")
# The data b = 1 as a vector with one entry.
b = np.array([1.0])
# Many values of t between -sqrt(3) and sqrt(3), and the two special values -sqrt(2), sqrt(2).
t = np.append(np.linspace(-np.sqrt(3), np.sqrt(3), 2001), [-np.sqrt(2), np.sqrt(2)])
# The answer for each matrix (1, t).
x = np.array([tikhonov(np.array([[1.0, v]]), b, 1.0) for v in t])
# The formula of the paper: (1, t) / (2 + t^2).
check("the answers are (1, t) / (2 + t^2)", np.allclose(x, np.column_stack([1 / (2 + t ** 2), t / (2 + t ** 2)])))
# The distances of all answers from the point (1/4, 0).
distance = np.linalg.norm(x - [0.25, 0], axis=1)
# No distance is larger than 1/(2 sqrt(2)).
check(f"all answers lie in the ball around (1/4, 0) with radius 1/(2 sqrt(2)) = {1 / np.sqrt(8):.4f}", distance.max() <= 1 / np.sqrt(8) + 1e-12)
# The last two answers belong to t = -sqrt(2) and t = sqrt(2). Their distance is two radii, so no ball can be smaller.
check("the answers for t = -sqrt(2) and sqrt(2) are opposite points", np.isclose(np.linalg.norm(x[-1] - x[-2]), 2 / np.sqrt(8)))
# The answer of the center matrix (1, 0).
middle = tikhonov(np.array([[1.0, 0.0]]), b, 1.0)
# The largest error if we use this answer.
worst = np.linalg.norm(x - middle, axis=1).max()
# It is larger than the radius.
check(f"the answer of the center matrix, {middle}, has a larger worst error: {worst:.4f}", worst > 1 / np.sqrt(8) + 0.01)

# PART 3: the order of the words "for every method" and "there is a matrix"
# The title of this part.
print("2. For ONE fixed matrix there is always a method without error")
# A random number generator with a fixed start, so every run prints the same.
rng = np.random.default_rng(17)
# A random matrix.
B = rng.normal(size=(6, 6))
# Make it symmetric.
B = B + B.T
# Divide by its size, so that its size is 1.
B = B / np.linalg.norm(B, 2)
# Random data.
b = rng.normal(size=6)
# The answer for this matrix, computed once and written down.
written = tikhonov(B, b, 0.01)


# A "method" that uses no product at all. It always returns the answer that was written down.
def stubborn_method():
    # The answer for B.
    return written


# For B this method is perfect.
check("the method that only knows the answer for B has error 0 for B", np.linalg.norm(stubborn_method() - tikhonov(B, b, 0.01)) == 0)
# For the matrix -B the right answer is the opposite one, so the same method is very wrong.
check("but for the matrix -B its error is twice the size of the answer", np.isclose(np.linalg.norm(stubborn_method() - tikhonov(-B, b, 0.01)), 2 * np.linalg.norm(written)))
# The end.
print("ALL CHECKS PASSED")
