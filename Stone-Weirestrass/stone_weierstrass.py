import numpy as np
from scipy.optimize import brentq

def polynomial_approximation(rho, degree=6, grid_size=200):
    """
    Approximate rho(b) on [0,1] by polynomial sum a_k b^k using least squares.
    """
    b = np.linspace(0, 1, grid_size)
    y = rho(b)
    X = np.vstack([b**k for k in range(1, degree + 1)]).T
    a, *_ = np.linalg.lstsq(X, y, rcond=None)

    return a

def rho_poly(b, a):
    """Polynomial rho approximation."""
    val = np.zeros_like(b, dtype=float)
    for k, ak in enumerate(a, start=1):
        val += ak * b**k
    return val

def rho_poly_prime(b, a):
    """Derivative of polynomial rho."""
    val = np.zeros_like(b, dtype=float)
    for k, ak in enumerate(a, start=1):
        val += k * ak * b ** (k - 1)
    return val

def solve_b_for_v(v, mu, a, n, clip=1e-8):
    """
    Solve FOC for b(v) given mu.
    """
    if v == 0:
        return 0.0

    def f(b):
        b = max(b, clip)
        rho = rho_poly(b, a)
        rho_p = rho_poly_prime(b, a)
        rho_p = np.clip(rho_p, clip, 1e6)
        lhs = rho_p * v
        rhs = (rho + (n - 1) * mu) ** 2 / ((n - 1) * mu)
        return lhs - rhs
    try:
        root = brentq(f, -1.0, 2.0, maxiter=200)
    except ValueError:
        root = 0.0
    return root

def compute_proxy_bid_function(
    rho,
    n=5,
    degree=6,
    grid_size=200,
    max_iter=200,
    tol=1e-6,
):
    """
    Compute proxy bidding function using Stone-Weierstrass polynomial approximation.
    """
    v_grid = np.linspace(0, 1, grid_size)

    # polynomial approximation
    a = polynomial_approximation(rho, degree=degree)
    mu = 0.05

    for _ in range(max_iter):
        b_vals = np.array([solve_b_for_v(v, mu, a, n) for v in v_grid])

        # prevent blowups
        b_vals = np.clip(b_vals, -5, 5)
        rho_vals = rho_poly(b_vals, a)
        mu_new = np.mean(rho_vals)
        if abs(mu_new - mu) < tol:
            break

        mu = 0.5 * mu + 0.5 * mu_new
    return v_grid, b_vals, mu, a