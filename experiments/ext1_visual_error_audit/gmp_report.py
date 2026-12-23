"""Replay the locked GMP transfer comparisons from the per-query tables."""

from experiments.ext1_visual_error_audit.transfer_report import collect, summarize


def report():
    base = ("uniform", "fixed")
    variants = ("weighted", "rhs")
    raw, labels = collect("gmp", "research/sbir-mass-gmp", base, variants)
    tests = [("uniform", "fixed"), ("rhs", "uniform"), ("rhs", "fixed")]
    return summarize("gmp", raw, labels, variants[0], ("uniform", "rhs"), tests)


if __name__ == "__main__":
    report()
