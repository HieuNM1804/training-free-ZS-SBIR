"""Replay the locked SCLIP transfer comparisons from the per-query tables."""

from experiments.ext1_visual_error_audit.transfer_report import collect, summarize


def report():
    base = ("native", "csa12", "fixed")
    variants = ("preserve", "csa11", "csa11_half")
    raw, labels = collect("csa", "research/sbir-csa-moments", base, variants)
    tests = [
        ("csa12", "native"),
        ("csa11", "fixed"),
        ("csa11_half", "csa11"),
        ("csa11_half", "fixed"),
    ]
    return summarize("csa", raw, labels, variants[0], variants[1:], tests)


if __name__ == "__main__":
    report()
