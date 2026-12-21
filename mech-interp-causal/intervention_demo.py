"""Original toy activation-patching illustration; no dependencies or downloads.

The hand-specified graph has two parallel hidden nodes and a nonlinear output:

    h1 = x * z
    h2 = x * (1 - z)
    y  = h1 + h2 + h1 * h2

A patch replaces selected hidden values after they are computed, while the
other hidden values and the output mechanism remain unchanged.  This is a
small computational experiment, not a trained model or an empirical result.
"""


def run(x, z, overrides=None):
    """Evaluate the graph, optionally overriding h1 and/or h2."""
    h1 = x * z
    h2 = x * (1 - z)
    if overrides is not None:
        h1 = overrides.get("h1", h1)
        h2 = overrides.get("h2", h2)
    y = h1 + h2 + h1 * h2
    return h1, h2, y


def main():
    base_input = (2, 1)
    source_input = (2, 0)
    base = run(*base_input)
    source = run(*source_input)

    patch_h1 = run(base_input[0], base_input[1], {"h1": source[0]})
    patch_h2 = run(base_input[0], base_input[1], {"h2": source[1]})
    patch_both = run(
        base_input[0],
        base_input[1],
        {"h1": source[0], "h2": source[1]},
    )

    # Exact checks make the example self-testing.
    assert base == (2, 0, 2)
    assert source == (0, 2, 2)
    assert patch_h1 == (0, 0, 0)
    assert patch_h2 == (2, 2, 8)
    assert patch_both == source
    assert base[2] == source[2]

    single_change_sum = (patch_h1[2] - base[2]) + (patch_h2[2] - base[2])
    joint_change = patch_both[2] - base[2]
    assert single_change_sum == 4
    assert joint_change == 0

    cases = (
        ("base", base),
        ("source", source),
        ("patch h1 only", patch_h1),
        ("patch h2 only", patch_h2),
        ("patch both", patch_both),
    )
    for name, (h1, h2, y) in cases:
        print(f"{name:16s} h1={h1:g} h2={h2:g} y={y:g}")
    print(f"sum of single-output changes={single_change_sum:g}")
    print(f"joint-output change={joint_change:g}")


if __name__ == "__main__":
    main()
