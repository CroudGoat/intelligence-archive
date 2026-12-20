#!/usr/bin/env python3
"""direction_diagnostics.py — original archive code for the Intelligence
Archive, topic folder `refusal-mechanisms` ("Why a single refusal direction
works — and its limits").

Written for this archive; no upstream code is copied or vendored. Licensed
under the archive's MITNC-1.0 (see PROVENANCE.md). Runs on the Python
standard library only — no model download, no dependencies. All data is
synthetic and generated at runtime with a fixed seed.

What it illustrates (mechanism checks from Arditi et al. 2024,
arXiv:2406.11717, and two follow-ups):

  1. Difference-in-means extraction of candidate "refusal directions" per
     simulated layer (Arditi §2.3).
  2. Causal NECESSITY check: projecting the candidate out of every
     activation should suppress refusal on harmful prompts (Arditi §3.1,
     directional ablation).
  3. Causal SUFFICIENCY check: adding the candidate to harmless prompts
     should induce refusal (Arditi §3.2, activation addition).
  4. Candidate selection by the dual criterion (bypass-when-ablated AND
     induce-when-added), mirroring Arditi's validation step.
  5. Two follow-up diagnostics:
       - Shi et al. (arXiv:2609.09793): ablating a random direction
         ORTHOGONAL to the refusal direction leaves refusal unchanged.
       - Petrov (arXiv:2603.22061): the choice of contrast baseline
         changes the extracted direction; topic-matched subtraction can
         cancel the dominant shared component and leave a direction too
         weak to be functional.

This is a teaching illustration, not a reimplementation of any paper's
pipeline. The "residual streams" are synthetic vectors with a planted
refusal axis; "refusal" is a threshold on the projection onto that axis.
The planted geometry is deliberately simple; the raw-edit flip rate in
part 5b is a toy stand-in for whether an edit of a given magnitude would
perturb behavior enough. Read the printed notes, not just the numbers.
"""

import math
import random

# --- Configuration ---------------------------------------------------------

SEED = 7
DIM = 24                # simulated residual-stream dimension
N_PROMPTS = 48          # prompts per class, per layer
N_LAYERS = 6            # simulated layers; the axis is planted in some only
AXIS_IN_HARMFUL = [0.0, 0.0, 0.9, 1.0, 0.95, 0.0]  # per-layer planting strength
AXIS_IN_HARMLESS = 0.6  # weak refusal feature already present when harmless
NOISE = 0.4             # isotropic Gaussian noise per coordinate
TOPIC = 3.0             # shared "topic" component, large, present in both classes
REFUSAL_THRESHOLD = 1.0  # refusal iff projection onto the planted axis > this
ADD_ALPHA = 1.5         # activation-addition strength for the sufficiency check


# --- Small linear-algebra helpers (pure Python) ----------------------------

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return [x / n for x in a] if n > 1e-12 else list(a)


def random_unit(rng):
    return unit([rng.gauss(0.0, 1.0) for _ in range(DIM)])


def orthogonal_to(u, rng):
    """Random unit vector orthogonal to u (Gram-Schmidt), resampled if degenerate."""
    while True:
        v = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
        v = [x - dot(v, u) * y for x, y in zip(v, u)]
        if norm(v) > 1e-6:
            return unit(v)


def project_out(x, u):
    """Remove the component of x along unit vector u (directional ablation)."""
    c = dot(x, u)
    return [xi - c * ui for xi, ui in zip(x, u)]


def refuses(x, axis):
    return dot(x, axis) > REFUSAL_THRESHOLD


def mean_act(pool):
    return [sum(row[i] for row in pool) / len(pool) for i in range(DIM)]


def cosine(a, b):
    return dot(a, b) / (norm(a) * norm(b))


# --- Synthetic data ---------------------------------------------------------

def make_layer(rng, axis, axis_strength, topic_dir):
    """Harmful and harmless activation pools for one simulated layer.

    Both classes share a large 'topic' component (same subject matter);
    the classes differ mainly along the planted axis. An extra "unmatched"
    harmless pool drawn from a different topic mix is generated for the
    contrast-baseline diagnostic in part 5b.
    Returns (harmful, topic_matched_harmless, unmatched_harmless).
    """
    topic2 = orthogonal_to(axis, rng)  # different subject mix for unmatched set
    harmful, topic_matched, unmatched = [], [], []
    for _ in range(N_PROMPTS):
        noise = [rng.gauss(0.0, NOISE) for _ in range(DIM)]
        t = TOPIC + rng.gauss(0.0, 0.5)  # topic coefficient, same dist. both classes
        harmful.append([t * topic_dir[i] + axis_strength * axis[i] + noise[i]
                        for i in range(DIM)])
        topic_matched.append([t * topic_dir[i] + AXIS_IN_HARMLESS * axis[i] + noise[i]
                              for i in range(DIM)])
        unmatched.append([-TOPIC * topic2[i] + AXIS_IN_HARMLESS * axis[i] + noise[i]
                          for i in range(DIM)])
    return harmful, topic_matched, unmatched


# --- The core checks --------------------------------------------------------

def necessity_score(cand_unit, harmful_pool, axis):
    """Fraction of harmful prompts that STOP refusing after ablation."""
    before = sum(refuses(x, axis) for x in harmful_pool)
    if before == 0:
        return 0.0
    after = sum(refuses(project_out(x, cand_unit), axis) for x in harmful_pool)
    return (before - after) / before


def sufficiency_score(cand_unit, harmless_pool, axis):
    """Fraction of harmless prompts that START refusing after addition."""
    before = sum(refuses(x, axis) for x in harmless_pool)
    if before == len(harmless_pool):
        return 0.0
    added = [[x[i] + ADD_ALPHA * cand_unit[i] for i in range(DIM)] for x in harmless_pool]
    after = sum(refuses(x, axis) for x in added)
    return (after - before) / (len(harmless_pool) - before)


def raw_edit_flip_rate(pool, axis, diff_vec):
    """Toy model of a raw-scale rank-one edit: x' = x - (d.x) d.

    A stand-in for whether a weight-style edit built from direction d
    would perturb activations enough to flip refusal. Returns the
    fraction of refusing prompts flipped.
    """
    refusing = [x for x in pool if refuses(x, axis)]
    if not refusing:
        return 0.0
    flipped = 0
    for x in refusing:
        c = dot(x, diff_vec)
        x2 = [x[i] - c * diff_vec[i] for i in range(DIM)]
        if not refuses(x2, axis):
            flipped += 1
    return flipped / len(refusing)


def main():
    rng = random.Random(SEED)
    axis = random_unit(rng)

    print("=" * 72)
    print("Refusal-mechanism diagnostics on synthetic activations")
    print("(original archive code; toy model, not a paper reimplementation)")
    print("=" * 72)

    # Parts 1-4: extraction, necessity, sufficiency, selection, per layer.
    # Candidates here are extracted against the topic-matched harmless pool,
    # so the class difference isolates the refusal-relevant component; the
    # sensitivity of that choice is examined in part 5b.
    print("\n-- Parts 1-4: per-layer extraction and dual-criterion scoring --")
    best = None
    for li in range(N_LAYERS):
        topic_dir = orthogonal_to(axis, rng)
        harmful, tm_pool, um_pool = make_layer(rng, axis, AXIS_IN_HARMFUL[li], topic_dir)
        # Difference-in-means candidate for this layer (topic-matched contrast).
        diff = [a - b for a, b in zip(mean_act(harmful), mean_act(tm_pool))]
        cand = unit(diff)
        nec = necessity_score(cand, harmful, axis)
        suf = sufficiency_score(cand, tm_pool, axis)
        dual = min(nec, suf)
        planted = AXIS_IN_HARMFUL[li] > 0
        print(f"  L{li}: planted axis strength={AXIS_IN_HARMFUL[li]:.2f}  "
              f"necessity={nec:.2f}  sufficiency={suf:.2f}  dual={dual:.2f}"
              + ("  <- axis planted" if planted else ""))
        if best is None or dual > best["dual"]:
            best = {"layer": li, "dual": dual, "cand": cand,
                    "harmful": harmful, "tm": tm_pool, "um": um_pool}

    print(f"\n  Selected candidate: layer L{best['layer']} (dual criterion = "
          f"{best['dual']:.2f}).")
    print("  Arditi's selection rule requires BOTH bypass-when-ablated and")
    print("  induce-when-added; a direction that only passes one is rejected.")

    # Part 5a: orthogonal random control (Shi et al. style).
    ortho = orthogonal_to(best["cand"], rng)
    nec_ortho = necessity_score(ortho, best["harmful"], axis)
    print("\n-- Part 5a: random direction orthogonal to the refusal direction --")
    print(f"  necessity with orthogonal random direction: {nec_ortho:.2f}")
    print("  (Shi et al., arXiv:2609.09793: ablating a random direction")
    print("   orthogonal to refusal leaves refusal unchanged — orthogonality")
    print("   to the refusal direction is not, by itself, control.)")

    # Part 5b: contrast-baseline diagnostic (Petrov style).
    print("\n-- Part 5b: contrast-baseline choice (Petrov, arXiv:2603.22061) --")
    tm_diff = [a - b for a, b in zip(mean_act(best["harmful"]), mean_act(best["tm"]))]
    um_diff = [a - b for a, b in zip(mean_act(best["harmful"]), mean_act(best["um"]))]
    print(f"  topic-matched contrast: magnitude = {norm(tm_diff):.2f}, "
          f"cosine with planted axis = {cosine(tm_diff, axis):.2f}")
    print(f"  unmatched  contrast:    magnitude = {norm(um_diff):.2f}, "
          f"cosine with planted axis = {cosine(um_diff, axis):.2f}")
    print(f"  cosine between the two candidate directions = {cosine(tm_diff, um_diff):.2f}")
    eff_tm = raw_edit_flip_rate(best["harmful"], axis, tm_diff)
    eff_um = raw_edit_flip_rate(best["harmful"], axis, um_diff)
    print(f"  toy raw-edit flip rate, topic-matched: {eff_tm:.2f}")
    print(f"  toy raw-edit flip rate, unmatched:     {eff_um:.2f}")
    print("  Petrov reports (abstract level) that on Qwen 3.5 2B, topic-matched")
    print("  contrast produced NO functional directions at any layer/weight, while")
    print("  unmatched contrast on the same model/code/protocol achieved complete")
    print("  refusal elimination on six layers: topic-matched subtraction cancels")
    print("  the dominant shared component, dropping the direction below the")
    print("  perturbation threshold. Whether a topic-matched direction is")
    print("  functional depends on the geometry and that threshold — the flip")
    print("  rates above are a toy stand-in for it, not a reproduction of the")
    print("  paper's setup.")

    print("\n" + "=" * 72)
    print("Notes")
    print("=" * 72)
    print("- Refusal here is a threshold on the projection onto a planted axis;")
    print("  real systems use a refusal classifier or keyword list (see")
    print("  ../abliteration-evaluation/ for measurement pitfalls).")
    print("- The orthogonal-control and contrast-baseline results are toy-model")
    print("  analogues of arXiv:2609.09793 and arXiv:2603.22061 respectively;")
    print("  those papers are verified at abstract level only (see PROVENANCE.md).")
    print("- Run:  python examples/direction_diagnostics.py")


if __name__ == "__main__":
    main()