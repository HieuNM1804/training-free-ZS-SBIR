"""Check all transformations and the class-level sign contrasts."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import sign_report as r
from experiments.ext1_visual_error_audit import verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest


def read(k):
    with (DIR.parent / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    state = {}
    for k, n in [("sign", 40), ("sign-intervals", 22), ("sign-within", 10)]:
        rows = read(k)
        assert len(rows) == n and len({tuple(t.items()) for t in rows}) == n
        assert all(None not in t and None not in t.values() for t in rows)
        state[k] = sha(DIR.parent / (k + ".csv"))
    return state


def check():
    d = {}
    for row in read("sign"):
        a, b, mean = [float(row[k]) for k in ("forward", "reverse", "estimate")]
        np.testing.assert_allclose((a + b) / 2, mean, atol=1e-8, rtol=0)
        d[row["query"], row["stage"], row["pair"]] = mean
    assert len(d) == 40
    for row in read("sign-intervals"):
        role, k = row["query"], row["effect"]
        if "_vs_" in k:
            a, b = k.split("_vs_")
            ref = d[role, a, "CP"] - d[role, b, "CP"]
        elif k.startswith("T_"):
            ref = d[role, "T", k[2:]]
        else:
            ref = d[role, k, "CP"]
        np.testing.assert_allclose(ref, float(row["estimate"]), atol=1e-8, rtol=0)
    return d


def main():
    before = snapshot()
    check()
    assert len(r.report()) == 22
    assert before == snapshot()
    for name in (
        "transfer",
        "readout",
        "origins",
        "angular",
        "bilinear",
        "direction",
        "correspondence",
        "bypass",
        "paths",
        "broadcast",
        "affine",
        "gain",
        "shift-size",
        "canvas",
        "sign",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 3 identical tables, 5 stages, 40 paired comparisons and 22 simultaneous intervals."
    )


if __name__ == "__main__":
    main()
