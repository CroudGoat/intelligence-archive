#!/usr/bin/env python3
"""Original archive example — Intelligence Archive topic folder
`refusal-removal-methods`. (License: MITNC-1.0, like the archive.)

Four variants of refusal-direction *weight* edits, illustrated on
tiny synthetic matrices:

  1. rank-1 projection ("directional ablation" / abliteration)
     Arditi et al., arXiv:2406.11717 — project the refusal direction
     out of every weight matrix that writes to the residual stream:
     W' = (I - d d^T) W.
  2. norm-preserving variant
     Jim Lai ("grimjim"), HF blog "Norm-preserving biprojected
     abliteration" — rescale after projection so the Frobenius norm
     is preserved. (Whole-matrix rescale here; the blog's per-row
     recipe may differ — this is an illustration, not a
     reimplementation.)
  3. multi-direction (subspace) projection
     Generalization discussed in e.g. Wollschläger et al.,
     arXiv:2502.17420 (concept cones) and Gulmez, arXiv:2512.18901
     (Gabliteration). Project out several orthonormal directions.
  4. null-space-constrained edit (AlphaEdit-style, illustrative)
     Fang et al., arXiv:2410.02355 — constrain the removed component
     to lie in the null space of "preserved knowledge" directions,
     so outputs along those directions are untouched.

This file is original illustrative code written for the archive. It
copies no upstream implementation, downloads no models, and uses
only the Python standard library. The numerics are deliberately
small and naive (no QR/SVD); it demonstrates the linear algebra,
not production quality.

Run:  python examples/weight_edit_variants.py
Every variant prints self-checks; all should end with PASS.
"""

import math
import random

TOL = 1e-9


# ---------------------------------------------------------------- basics

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def matvec(W, x):
    """W is a list of rows; returns W @ x."""
    return [dot(row, x) for row in W]


def unit(v):
    n = math.sqrt(dot(v, v))
    return [c / n for c in v]


def frobenius(W):
    return math.sqrt(sum(e * e for row in W for e in row))


def rand_vec(rng, n):
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def rand_mat(rng, n_rows, n_cols):
    return [[rng.gauss(0.0, 1.0) for _ in range(n_cols)]
            for _ in range(n_rows)]


def gram_schmidt(vs):
    """Orthonormalize a list of vectors (plain Gram-Schmidt)."""
    out = []
    for v in vs:
        for u in out:
            p = dot(v, u)
            v = [a - p * b for a, b in zip(v, u)]
        if math.sqrt(dot(v, v)) > 1e-12:
            out.append(unit(v))
    return out


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


# ------------------------------------------------------------- variants

def rank1_abliterate(W, d):
    """Variant 1: W' = (I - d d^T) W, with d a unit vector.

    Row form: W'[i][j] = W[i][j] - d[i] * (d^T W[:, j]).
    Invariant: for every input x, the output W'x has zero component
    along d, i.e. d . (W' x) == 0.
    """
    c = [sum(d[k] * W[k][j] for k in range(len(W)))
         for j in range(len(W[0]))]          # c[j] = (d^T W)_j
    return [[W[i][j] - d[i] * c[j] for j in range(len(W[0]))]
            for i in range(len(W))]


def kills_direction(Wp, d, rng, n_trials=8, dim=None):
    """Check d . (Wp x) == 0 for random x."""
    dim = dim or len(Wp[0])
    return all(abs(dot(d, matvec(Wp, rand_vec(rng, dim)))) < TOL
               for _ in range(n_trials))


def norm_preserving(W, scale):
    """Variant 2: rescale an edited matrix to restore ||W||_F."""
    s = scale
    return [[s * e for e in row] for row in W]


def project_out_subspace(W, D):
    """Variant 3: W' = (I - sum_k dk dk^T) W for orthonormal D."""
    n = len(W)
    P = [[(1.0 if i == j else 0.0) for j in range(n)] for i in range(n)]
    for d in D:
        for i in range(n):
            for j in range(n):
                P[i][j] -= d[i] * d[j]
    return [[sum(P[i][k] * W[k][j] for k in range(n))
             for j in range(len(W[0]))] for i in range(n)]


def null_space_constrained(W, d, preserved):
    """Variant 4 (illustrative AlphaEdit analogue).

    Remove from the output only the part of d that is orthogonal to
    the 'preserved knowledge' directions, so projections of the
    output onto any preserved direction are unchanged. If d already
    lies in the span of `preserved`, the edit vanishes there; if d
    is fully orthogonal to them, this equals plain variant 1.
    """
    d_perp = list(d)
    overlap = 0.0
    for v in preserved:
        proj = dot(v, d)
        overlap += proj * proj
        d_perp = [a - proj * b for a, b in zip(d_perp, v)]
    if math.sqrt(dot(d_perp, d_perp)) < 1e-12:
        return list(map(list, W)), 0.0            # nothing removable
    return rank1_abliterate(W, unit(d_perp)), overlap


# ------------------------------------------------------------------ main

def main():
    rng = random.Random(20261220)   # fixed seed => deterministic
    n_out, n_in = 5, 4              # weight matrix: n_out x n_in
    W = rand_mat(rng, n_out, n_in)
    d = unit(rand_vec(rng, n_out))  # synthetic "refusal direction"
    preserved = gram_schmidt([rand_vec(rng, n_out) for _ in range(2)])

    ok = True
    print("Synthetic setup: W is %dx%d, d is a unit vector in R^%d,"
          % (n_out, n_in, n_out))
    print("plus 2 orthonormal 'preserved knowledge' directions.\n")

    print("Variant 1 — rank-1 projection (Arditi-style abliteration)")
    W1 = rank1_abliterate(W, d)
    ok &= check("output loses its d-component for random inputs",
                kills_direction(W1, d, rng))
    lost = abs(dot(preserved[0], matvec(W, [1, 0, 0, 0]))
               - dot(preserved[0], matvec(W1, [1, 0, 0, 0])))
    print(f"        note: an unrelated preserved direction's output "
          f"changed by {lost:.4f} (plain abliteration is not "
          f"conservative)\n")

    print("Variant 2 — norm-preserving rescale (Lai/grimjim-style)")
    W2 = norm_preserving(W1, frobenius(W) / frobenius(W1))
    ok &= check("Frobenius norm restored",
                abs(frobenius(W2) - frobenius(W)) < TOL)
    ok &= check("d still killed after rescaling",
                kills_direction(W2, d, rng))
    print()

    print("Variant 3 — multi-direction subspace projection")
    D = gram_schmidt([d, rand_vec(rng, n_out), rand_vec(rng, n_out)])
    W3 = project_out_subspace(W, D)
    ok &= check("every direction in the subspace is killed",
                all(kills_direction(W3, dk, rng) for dk in D))
    print()

    print("Variant 4 — null-space-constrained edit (AlphaEdit-style)")
    W4, overlap = null_space_constrained(W, d, preserved)
    ok &= check("outputs along preserved directions unchanged",
                all(abs(dot(v, matvec(W4, x)) - dot(v, matvec(W, x))) < TOL
                    for v in preserved
                    for x in (rand_vec(rng, n_in) for _ in range(6))))
    d_part_removed = 1.0 - overlap  # fraction of d orthogonal to preserved
    print(f"        fraction of d lying outside the preserved "
          f"subspace (i.e. removable): {d_part_removed:.4f}")
    print("        trade-off: less capability disruption, but the "
          "full d-component\n        is only removed when it is "
          "orthogonal to what you preserve.\n")

    print("All checks:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())