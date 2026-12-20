#!/usr/bin/env python3
"""Original archive code for the SADL supply/demand gate demonstration.

This is an independent, small-scale implementation of the equations in the
primary research report, not a copy of the upstream SADL implementation. It
uses only the Python standard library, synthetic matrices, and no network,
data, weights, checkpoints, or model artifacts.

The toy unit-scale Demand Regularizer below is not SIGReg, VISReg, or QQWorld.
The script evaluates capacities and a scalar supply derivative; it does not
train a JEPA or perform automatic differentiation. ``sg(Z)`` is represented by
using a fixed endpoint matrix for demand and transmission. In a training
framework, the Supply Regularizer differentiates through H, not through the
stopped Z or the projector parameters.
"""

import math
import random


GAMMA = 9.0
RHO = 1.0e-3
EPSILON = 1.0e-6


def transpose(a):
    return [list(column) for column in zip(*a)]


def matmul(a, b):
    columns = transpose(b)
    return [
        [sum(x * y for x, y in zip(row, column)) for column in columns]
        for row in a
    ]


def identity(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def scale(a, factor):
    return [[factor * value for value in row] for row in a]


def center(u):
    """Subtract each column's finite-batch mean."""
    n = len(u)
    means = [sum(row[j] for row in u) / n for j in range(len(u[0]))]
    return [[value - means[j] for j, value in enumerate(row)] for row in u]


def covariance(u):
    centered = center(u)
    return scale(matmul(transpose(centered), centered), 1.0 / len(u))


def cross_covariance(h, z):
    centered_h = center(h)
    centered_z = center(z)
    return scale(matmul(transpose(centered_h), centered_z), 1.0 / len(h))


def frobenius_squared(u):
    return sum(value * value for row in u for value in row)


def cholesky(a):
    """Lower Cholesky factor of a small positive-definite matrix."""
    n = len(a)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = a[i][j] - sum(
                lower[i][k] * lower[j][k] for k in range(j)
            )
            if i == j:
                if value <= 0.0:
                    raise ValueError("matrix is not positive definite")
                lower[i][i] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]
    return lower


def logdet_spd(a):
    lower = cholesky(a)
    return 2.0 * sum(math.log(lower[i][i]) for i in range(len(a)))


def excitation(u, gamma=GAMMA, epsilon=EPSILON):
    """Finite-batch excitation capacity F_exc from report Eq. (3)."""
    n = len(u)
    d = len(u[0])
    if n < 2:
        raise ValueError("excitation needs at least two samples")
    sigma = covariance(u)
    energy = max(frobenius_squared(u) / (n * d), epsilon)
    modes = min(d, n - 1)
    matrix = [
        [float(i == j) + (gamma / energy) * sigma[i][j] for j in range(d)]
        for i in range(d)
    ]
    denominator = modes * math.log1p(gamma * d / modes)
    return logdet_spd(matrix) / denominator


def solve_lower(lower, b):
    """Solve lower * x = b for a matrix of right-hand sides."""
    n = len(lower)
    columns = len(b[0])
    x = [[0.0] * columns for _ in range(n)]
    for i in range(n):
        for j in range(columns):
            value = b[i][j] - sum(
                lower[i][k] * x[k][j] for k in range(i)
            )
            x[i][j] = value / lower[i][i]
    return x


def solve_upper(upper, b):
    """Solve upper * x = b for a matrix of right-hand sides."""
    n = len(upper)
    columns = len(b[0])
    x = [[0.0] * columns for _ in range(n)]
    for i in reversed(range(n)):
        for j in range(columns):
            value = b[i][j] - sum(
                upper[i][k] * x[k][j] for k in range(i + 1, n)
            )
            x[i][j] = value / upper[i][i]
    return x


def solve_spd(a, b):
    lower = cholesky(a)
    return solve_upper(transpose(lower), solve_lower(lower, b))


def symmetrize(a):
    return [
        [0.5 * (a[i][j] + a[j][i]) for j in range(len(a))]
        for i in range(len(a))
    ]


def symmetric_eigenvalues(a):
    """Jacobi eigenvalues for a small real symmetric matrix."""
    a = [row[:] for row in a]
    n = len(a)
    for _ in range(100):
        diagonal_scale = max(1.0, max(abs(a[i][i]) for i in range(n)))
        largest = max(
            (abs(a[p][q]) for p in range(n) for q in range(p + 1, n)),
            default=0.0,
        )
        if largest <= 1.0e-13 * diagonal_scale:
            return sorted((a[i][i] for i in range(n)), reverse=True)
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= 1.0e-16 * diagonal_scale:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = a[k][p]
                    akq = a[k][q]
                    a[k][p] = a[p][k] = c * akp - s * akq
                    a[k][q] = a[q][k] = s * akp + c * akq
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
    raise ArithmeticError("Jacobi eigensolver did not converge")


def transmission(h, z, gamma=GAMMA, rho=RHO, epsilon=EPSILON):
    """Ridge-regularized linear transmission F_tr, report Eqs. (4)-(5).

    Cholesky solves avoid explicit inverse square roots. The eigenvalues of
    the whitened cross-covariance are the squared canonical correlations.
    """
    n = len(h)
    d_h = len(h[0])
    d_z = len(z[0])
    if len(z) != n or n < 2:
        raise ValueError("H and Z must have the same sample count, at least two")

    sigma_h = covariance(h)
    sigma_z = covariance(z)
    sigma_hz = cross_covariance(h, z)
    tau_h = max(sum(sigma_h[i][i] for i in range(d_h)) / d_h, epsilon)
    tau_z = max(sum(sigma_z[i][i] for i in range(d_z)) / d_z, epsilon)
    a_h = [
        [sigma_h[i][j] + (rho * tau_h * float(i == j)) for j in range(d_h)]
        for i in range(d_h)
    ]
    a_z = [
        [sigma_z[i][j] + (rho * tau_z * float(i == j)) for j in range(d_z)]
        for i in range(d_z)
    ]

    # C = Sigma_ZH A_H^-1 Sigma_HZ.
    ah_inverse_cross = solve_spd(a_h, sigma_hz)
    c = symmetrize(matmul(transpose(sigma_hz), ah_inverse_cross))

    # If A_Z = L L^T, B = L^-1 C L^-T is symmetric and similar to
    # A_Z^-1 C. Its eigenvalues are therefore those of K^T K.
    lower_z = cholesky(a_z)
    left = solve_lower(lower_z, c)
    right_transpose = solve_lower(lower_z, transpose(left))
    whitened = symmetrize(transpose(right_transpose))
    eigenvalues = symmetric_eigenvalues(whitened)

    modes = min(d_h, d_z, n - 1)
    selected = eigenvalues[:modes]
    numerator = 0.0
    for value in selected:
        # Exact arithmetic is nonnegative; remove only roundoff-scale negatives.
        if value < -1.0e-8:
            raise ArithmeticError("unexpected negative canonical eigenvalue")
        numerator += math.log1p(gamma * max(0.0, value))
    return numerator / (modes * math.log1p(gamma))


def unit_scale_demand(z):
    """Original toy D(Z): squared deviation of mean column std from one.

    It is nonnegative and D(0) = 1, satisfying the report's calibration
    prerequisites. It is deliberately not an upstream Demand Regularizer.
    """
    n = len(z)
    d = len(z[0])
    centered = center(z)
    mean_std = sum(
        math.sqrt(sum(row[j] * row[j] for row in centered) / n)
        for j in range(d)
    ) / d
    return (mean_std - 1.0) ** 2


def regularizer_readout(demand, zero_demand):
    """F_reg from report Eq. (6)."""
    if zero_demand <= 0.0:
        raise ValueError("D(0) must be finite and positive")
    return min(1.0, max(0.0, 1.0 - demand / zero_demand))


def adaptive_demand(q_reg, q_exc):
    """Main-text Eq. (7), alpha=1/2, without the appendix epsilon variant."""
    return math.sqrt(q_reg * q_exc)


def one_sided_gate(q, k, epsilon=EPSILON):
    """Return S, dS/dk, and the positive log-deficit from report Eq. (9)."""
    if q < 0.0 or k < 0.0 or epsilon <= 0.0:
        raise ValueError("capacities must be nonnegative and epsilon positive")
    log_deficit = max(math.log((q + epsilon) / (k + epsilon)), 0.0)
    penalty = log_deficit * log_deficit
    derivative = -2.0 * log_deficit / (k + epsilon)
    return penalty, derivative, log_deficit


def max_abs_difference(a, b):
    return max(
        abs(x - y)
        for row_a, row_b in zip(a, b)
        for x, y in zip(row_a, row_b)
    )


def main():
    rng = random.Random(42)
    sample_count = 16
    latent = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(sample_count)]

    # A large shared row component dominates H; only the residual varies by sample.
    h = [[12.0 + 0.2 * row[0], -9.0 + 0.2 * row[1]] for row in latent]

    # Emulate the common-shift removal of training-mode BatchNorm, then apply
    # an original fixed linear projector and unit-scale each output column.
    centered_h = center(h)
    projected = [
        [row[0] + 0.3 * row[1], 0.2 * row[0] - row[1]]
        for row in centered_h
    ]
    centered_projected = center(projected)
    column_stds = [
        math.sqrt(sum(row[j] * row[j] for row in centered_projected) / sample_count)
        for j in range(2)
    ]
    z = [[row[j] / column_stds[j] for j in range(2)] for row in centered_projected]

    common_shift = [5.0, -2.0]
    shifted_h = [
        [value + common_shift[j] for j, value in enumerate(row)] for row in h
    ]
    batchnorm_error = max_abs_difference(center(h), center(shifted_h))
    assert batchnorm_error < 1.0e-12
    assert excitation([[3.0, -2.0] for _ in range(4)]) == 0.0

    demand = unit_scale_demand(z)
    zero_demand = unit_scale_demand([[0.0, 0.0] for _ in z])
    q_reg = regularizer_readout(demand, zero_demand)
    q_exc = excitation(z)
    q = adaptive_demand(q_reg, q_exc)

    # Z is fixed here to represent sg(Z) in the demand and transmission terms.
    k_exc = excitation(h)
    k_tr = transmission(h, z)
    k = min(k_exc, k_tr)
    penalty, derivative, log_deficit = one_sided_gate(q, k)

    assert 0.0 <= k_exc <= 1.0 + 1.0e-10
    assert 0.0 <= k_tr <= 1.0 + 1.0e-10
    assert 0.0 <= q_exc <= 1.0 + 1.0e-10
    assert (penalty > 0.0) == (k < q)

    at_demand = one_sided_gate(q, q)[0]
    above_demand = one_sided_gate(q, 1.25 * q)[0]
    assert at_demand == 0.0 and above_demand == 0.0
    if q > 0.0:
        low_penalty, low_derivative, _ = one_sided_gate(q, 0.5 * q)
        assert low_penalty > 0.0 and low_derivative < 0.0

    task_loss = 0.25
    lambda_d = 0.03
    lambda_s = 0.01
    total = task_loss + lambda_d * demand + lambda_s * penalty

    print("Original archive code; synthetic data only; not a benchmark reproduction.")
    print(f"BatchNorm common-shift max error: {batchnorm_error:.3e}")
    print(f"encoder excitation k_exc: {k_exc:.9f}")
    print(f"transmission k_tr:        {k_tr:.9f}")
    print(f"endpoint excitation q_exc: {q_exc:.9f}")
    print(f"toy D(Z), D(0):            {demand:.9f}, {zero_demand:.1f}")
    print(f"regularizer demand q_reg:  {q_reg:.9f}")
    print(f"adaptive demand q:         {q:.9f}")
    print(f"supply k=min(k_exc,k_tr):  {k:.9f}")
    print(f"positive log-deficit:      {log_deficit:.9f}")
    print(f"one-sided penalty S:       {penalty:.9f}")
    print(f"dS/dk:                     {derivative:.9f}")
    print(f"total toy objective:       {total:.9f}")
    print(f"gate at k=q: {at_demand:.1f}; at k=1.25q: {above_demand:.1f}")
    print("Routing: sg(Z) fixes demand/transmission; S differentiates through H only.")


if __name__ == "__main__":
    main()
