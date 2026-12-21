#!/usr/bin/env python3
"""Original standard-library benchmark and accounting example.

The two timed implementations perform the same finite floating-point operation on
a shared input list that the implementations do not mutate.  The example is intentionally synchronous and host-only: it
does not model CUDA launches, GPU events, allocation on a device, or distributed
execution.  It demonstrates a correctness gate, warmup, randomized interleaving,
nanosecond wall-clock samples, robust summaries, and explicit accounting.
"""

import argparse
import json
import operator
import platform
import random
import statistics
import time
from typing import Callable, Dict, List, Sequence


Implementation = Callable[[Sequence[float]], List[float]]
NAMES = ("comprehension", "operator_map")
IMPLEMENTATIONS: Dict[str, Implementation] = {
    "comprehension": lambda values: [value * value for value in values],
    "operator_map": lambda values: list(map(operator.mul, values, values)),
}


def reference_square(values: Sequence[float]) -> List[float]:
    """Compute an independent explicit-loop reference outside the timed region."""
    result = []
    for value in values:
        result.append(value * value)
    return result


def make_values(size: int) -> List[float]:
    """Make deterministic finite inputs from a repeating pattern containing negative, zero, and positive values."""
    return [((index % 2001) - 1000) / 16.0 for index in range(size)]


def checked_timed_call(
    name: str, values: Sequence[float], expected: Sequence[float]
) -> int:
    """Time one call, then check its result outside the timed region."""
    start_ns = time.perf_counter_ns()
    actual = IMPLEMENTATIONS[name](values)
    elapsed_ns = time.perf_counter_ns() - start_ns
    if actual != expected:
        raise AssertionError("correctness gate failed for " + name)
    return elapsed_ns


def summarize(values: Sequence[int]) -> Dict[str, float]:
    """Return median, unscaled MAD, and extrema for one implementation."""
    median_ns = statistics.median(values)
    mad_ns = statistics.median(abs(value - median_ns) for value in values)
    return {
        "median_ns": median_ns,
        "mad_ns": mad_ns,
        "min_ns": min(values),
        "max_ns": max(values),
        "sample_count": len(values),
    }


def run_benchmark(size: int, rounds: int, warmup: int, seed: int) -> Dict[str, object]:
    """Run the interleaved experiment and return samples plus derived accounting."""
    values = make_values(size)
    expected = reference_square(values)
    checks = 0

    # Warmup is deliberately not included in any reported sample.
    for _ in range(warmup):
        for name in NAMES:
            checked_timed_call(name, values, expected)
            checks += 1

    rng = random.Random(seed)
    samples = []
    round_times = []
    for round_index in range(rounds):
        order = list(NAMES)
        rng.shuffle(order)
        current_round = {}
        for name in order:
            elapsed_ns = checked_timed_call(name, values, expected)
            checks += 1
            samples.append(
                {
                    "round": round_index,
                    "name": name,
                    "order": "-".join(order),
                    "elapsed_ns": elapsed_ns,
                }
            )
            current_round[name] = elapsed_ns
        round_times.append(current_round)

    summary = {}
    for name in NAMES:
        observations = [sample["elapsed_ns"] for sample in samples if sample["name"] == name]
        summary[name] = summarize(observations)

    if any(sample["elapsed_ns"] <= 0 for sample in samples):
        raise RuntimeError("non-positive timing sample; increase the workload or use a higher-resolution timer")

    # Each ratio uses the two measurements from the same round.  This is a
    # descriptive paired summary, not a confidence interval or a significance test.
    ratios = [
        current["operator_map"] / current["comprehension"]
        for current in round_times
    ]
    ratio_median = statistics.median(ratios)
    ratio_summary = {
        "median": ratio_median,
        "mad": statistics.median(abs(ratio - ratio_median) for ratio in ratios),
        "min": min(ratios),
        "max": max(ratios),
        "sample_count": len(ratios),
    }

    return {
        "metadata": {
            "schema": 1,
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "timer": "time.perf_counter_ns",
            "timing_boundary": "Python dispatch, implementation call, and output-list allocation; correctness comparison is outside the timed region",
            "input": "deterministic finite list; values repeat every 2001 elements",
            "size": size,
            "warmup_calls_per_implementation": warmup,
            "rounds": rounds,
            "seed": seed,
            "order": "independent random shuffle of both implementations each round",
            "correctness": "exact list equality with explicit-loop reference; checks outside timed region",
        },
        "correctness_checks_passed": checks,
        "summary": summary,
        "paired_ratio_operator_map_over_comprehension": ratio_summary,
        "samples": samples,
    }


def print_human(report: Dict[str, object]) -> None:
    metadata = report["metadata"]
    print(
        "correctness checks passed: {0} ({1} elements, {2} rounds, seed {3})".format(
            report["correctness_checks_passed"],
            metadata["size"],
            metadata["rounds"],
            metadata["seed"],
        )
    )
    for name in NAMES:
        values = report["summary"][name]
        print(
            "{0}: median={1} ns; MAD={2} ns; range={3}..{4} ns".format(
                name, values["median_ns"], values["mad_ns"], values["min_ns"], values["max_ns"]
            )
        )
    ratio = report["paired_ratio_operator_map_over_comprehension"]
    print(
        "paired operator_map/comprehension ratio: median={0:.6f}; "
        "MAD={1:.6f}; range={2:.6f}..{3:.6f}".format(
            ratio["median"], ratio["mad"], ratio["min"], ratio["max"]
        )
    )
    print("Scope: synchronous host-only list workload; not a GPU or distributed measurement.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=200000, help="list length")
    parser.add_argument("--rounds", type=int, default=21, help="paired measurement rounds")
    parser.add_argument("--warmup", type=int, default=3, help="warmup calls per implementation")
    parser.add_argument("--seed", type=int, default=1729, help="seed for round-order shuffling")
    parser.add_argument("--json", action="store_true", help="emit all samples and metadata as JSON")
    args = parser.parse_args()
    if args.size < 1 or args.rounds < 2 or args.warmup < 0:
        parser.error("require size >= 1, rounds >= 2, and warmup >= 0")

    report = run_benchmark(args.size, args.rounds, args.warmup, args.seed)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human(report)


if __name__ == "__main__":
    main()
