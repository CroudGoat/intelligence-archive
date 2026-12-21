"""Original standard-library numerical debugging and timing example."""

import math
import statistics
import timeit


VALUES = [1e16] + [1.0] * 1000 + [-1e16]
NUMBER = 100
REPEAT = 5


def naive_sum(values):
    """Sum from left to right using one ordinary float accumulator."""
    total = 0.0
    for value in values:
        total += value
    return total


def main():
    naive = naive_sum(VALUES)
    accurate = math.fsum(VALUES)
    print(f"naive_sum={naive:.1f}")
    print(f"math_fsum={accurate:.1f}")
    assert accurate == 1000.0

    for name, function in (("naive_sum", naive_sum), ("math_fsum", math.fsum)):
        samples = timeit.repeat(
            lambda: function(VALUES), number=NUMBER, repeat=REPEAT
        )
        per_call = [sample / NUMBER for sample in samples]
        print(
            f"{name}: median={statistics.median(per_call):.9f}s "
            f"min={min(per_call):.9f}s per call"
        )


if __name__ == "__main__":
    main()
