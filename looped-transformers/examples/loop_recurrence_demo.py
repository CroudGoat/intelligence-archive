"""Original standard-library demo of loop counts and simplified BPTT accounting.

One forward loop costs one unit and one backward loop costs two units, following
the simplified accounting described in README.md. These are accounting units,
not measured FLOPs, latency, or a reproduction of any upstream implementation.
"""

FORWARD_UNITS_PER_LOOP = 1
BACKWARD_UNITS_PER_LOOP = 2


def account(forward_loops, backward_loops):
    """Return loop schedules and training units for T forward and B backward loops."""
    T, B = forward_loops, backward_loops
    if T < 1 or not 1 <= B <= T:
        raise ValueError("require T >= 1 and 1 <= B <= T")

    forward_steps = tuple(range(1, T + 1))
    # With B < T, gradients flow only through the final B-loop suffix.
    backward_steps = tuple(range(T - B + 1, T + 1))
    forward_units = len(forward_steps) * FORWARD_UNITS_PER_LOOP
    backward_units = len(backward_steps) * BACKWARD_UNITS_PER_LOOP
    total_units = forward_units + backward_units
    full_units = T * (FORWARD_UNITS_PER_LOOP + BACKWARD_UNITS_PER_LOOP)

    return {
        "forward_steps": forward_steps,
        "backward_steps": backward_steps,
        "forward_units": forward_units,
        "backward_units": backward_units,
        "total_units": total_units,
        "full_units": full_units,
        "saved_units": full_units - total_units,
    }


def main():
    print("Simplified training units: forward loop = 1; backward loop = 2")
    print("Full BPTT has B=T; truncated BPTT has B<T. Prelude/coda are excluded.")
    print()
    print(" T  B  mode        detach_after  forward  backward  total  full  saved")
    for T, B in ((1, 1), (4, 4), (8, 8), (8, 3), (8, 1)):
        result = account(T, B)
        mode = "full" if B == T else "truncated"
        print(
            f"{T:2d} {B:2d}  {mode:<11} {T - B:12d} "
            f"{result['forward_units']:8d} {result['backward_units']:9d} "
            f"{result['total_units']:6d} {result['full_units']:5d} "
            f"{result['saved_units']:6d}"
        )

    detail = account(8, 3)
    print()
    print(f"(T=8, B=3) forward loops: {detail['forward_steps']}")
    print(f"(T=8, B=3) backward suffix: {detail['backward_steps']}")
    print("Evaluation with T=8: 8 forward units and 0 backward units.")

    assert account(8, 8)["total_units"] == 24
    assert account(8, 3)["saved_units"] == 10


if __name__ == "__main__":
    main()
