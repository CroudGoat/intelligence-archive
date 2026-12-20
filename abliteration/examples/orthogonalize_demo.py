#!/usr/bin/env python3
"""Original archive example -- Intelligence Archive, `abliteration/` topic.

Illustrates the core method of Arditi et al., "Refusal in Language Models
Is Mediated by a Single Direction" (arXiv:2406.11717), using synthetic
tensors only: no model download, no upstream code copied, standard-library
Python only. This file is original archive code, contributed under the
archive's MITNC-1.0 license (see PROVENANCE.md).

What it demonstrates (paper equation references):

  1. Eq. 2 (difference-in-means): a direction r recovered from synthetic
     "harmful" vs "harmless" activation sets recovers a planted component.
  2. Eqs. 3 and 4 (addition / directional ablation): projecting out the
     unit direction r_hat erases the planted refusal signal from
     activations; adding it back re-introduces the signal on harmless
     activations.
  3. Eq. 5 / Appendix E (weight orthogonalization): for a residual-stream
     write matrix W, the orthogonalized weight W' = W - r_hat r_hat^T W
     makes the *unhooked* model behave exactly like the runtime-hooked
     ablation model -- provided earlier residual-stream contributions
     already lack the r_hat component (the paper's stated assumption).
     The script also shows the equivalence breaking when that assumption
     is dropped.

Run:  python examples/orthogonalize_demo.py
"""

import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scale(s, a):
    return [s * x for x in a]


def mean(rows):
    n = len(rows)
    return [sum(row[j] for row in rows) / n for j in range(len(rows[0]))]


def matvec(W, t):
    return [dot(row, t) for row in W]


def main():
    rng = random.Random(7)
    d_model, d_in, n = 16, 8, 512

    # A planted component plays the role of the "refusal direction" in the
    # synthetic data; the demo only needs it to build the contrast sets.
    planted = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
    planted = scale(1.0 / sum(x * x for x in planted) ** 0.5, planted)

    # --- 1. Difference-in-means (Eq. 2) -------------------------------
    # Harmless activations are noise; harmful activations carry the planted
    # component plus noise. The mean difference recovers it.
    harmless = [[rng.gauss(0.0, 1.0) for _ in range(d_model)] for _ in range(n)]
    harmful = [add(row, scale(3.0, planted)) for row in harmless]

    r = sub(mean(harmful), mean(harmless))              # r = mu - nu
    r_hat = scale(1.0 / sum(x * x for x in r) ** 0.5, r)  # unit-normal
    cos_to_planted = dot(planted, r_hat)
    print(f"1) difference-in-means direction vs planted component: "
          f"cosine = {cos_to_planted:.4f}")
    assert cos_to_planted > 0.9

    # A synthetic "refusal readout": the projection of an activation onto
    # r_hat. High = refusal-like; zero = no refusal component.
    def refusal_score(x):
        return dot(x, r_hat)

    # --- 2. Causal interventions (Eqs. 3 and 4) -----------------------
    def ablate(x):  # Eq. 4: x - r_hat r_hat^T x
        return sub(x, scale(dot(x, r_hat), r_hat))

    before = sum(refusal_score(h) for h in harmful) / n
    after = sum(refusal_score(ablate(h)) for h in harmful) / n
    added = sum(refusal_score(add(h, r_hat)) for h in harmless) / n
    print(f"2) refusal readout on harmful activations: {before:.3f} "
          f"-> {after:.2e} after ablation (Eq. 4)")
    print(f"   refusal readout on harmless activations after adding "
          f"r_hat: {added:.3f} (Eq. 3)")
    assert abs(after) < 1e-9
    assert abs(added - 1.0) < 0.15

    # --- 3. Weight orthogonalization (Eq. 5) --------------------------
    # A residual-stream "write" is W t, with W of shape (d_model, d_in):
    # its rows are residual-stream coordinates, so the projection acts on
    # the output side: W' = W - r_hat r_hat^T W, i.e.
    # W'[i][j] = W[i][j] - r_hat[i] * dot(r_hat, column_j(W)). (This is
    # the same convention as the reference code, which transposes weight
    # matrices so the residual-stream axis is the one being contracted.)
    W = [[rng.gauss(0.0, 1.0) for _ in range(d_in)] for _ in range(d_model)]
    W_ortho = [[W[i][j] - r_hat[i] * dot(r_hat, [W[k][j] for k in range(d_model)])
                for j in range(d_in)] for i in range(d_model)]

    # Appendix E assumption: earlier residual contributions already lack
    # the r_hat component (project any x_pre once, then keep it projected).
    x_pre = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
    x_pre = ablate(x_pre)
    assert abs(dot(x_pre, r_hat)) < 1e-9

    t = [rng.gauss(0.0, 1.0) for _ in range(d_in)]
    hooked = ablate(add(x_pre, matvec(W, t)))     # inference-time hook
    edited = add(x_pre, matvec(W_ortho, t))       # orthogonalized weights
    dev = max(abs(a - b) for a, b in zip(hooked, edited))
    print(f"3) hooked ablation vs orthogonalized weights (assumption "
          f"holds): max abs deviation = {dev:.2e}")
    assert dev < 1e-9

    # Drop the assumption: if x_pre still carries an r_hat component, the
    # weight edit alone does not reproduce hooked ablation -- the hook also
    # removes the earlier component.
    x_dirty = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
    hooked_d = ablate(add(x_dirty, matvec(W, t)))
    edited_d = add(x_dirty, matvec(W_ortho, t))
    dev_d = max(abs(a - b) for a, b in zip(hooked_d, edited_d))
    print(f"   without the assumption (x_pre not orthogonalized): "
          f"max abs deviation = {dev_d:.2e}")
    assert dev_d > 0.1

    print("Done. An unhooked checkpoint with orthogonalized weights matches "
          "the runtime-hooked model exactly when earlier residual-stream "
          "writes are already orthogonalized -- the equivalence proven in "
          "Appendix E of arXiv:2406.11717.")


if __name__ == "__main__":
    main()