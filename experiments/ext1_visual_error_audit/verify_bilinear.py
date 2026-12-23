"""Replay the matched analysis and the 13th trial with only Python and NumPy."""

import csv
import itertools
import re

import numpy as np

from experiments.ext1_visual_error_audit import (
    bilinear_report,
    candidate_ledger,
    support_figure,
    support_ink_report,
    support_link,
    support_report,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "bilinear": 9,
    "bilinear-contrasts": 38,
    "support": 24,
    "support-coverage": 6,
    "support-classes": 100,
    "support-ink": 64,
    "support-class-gain": 25,
    "support-link": 2,
    "support-bound": 2,
    "candidates-13": 13,
}


def snapshot():
    report = {}
    for key, n in FILES.items():
        p = DIR.parent / (key + ".csv")
        with p.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == n and all(
            None not in r and None not in r.values() for r in rows
        )
        assert len({tuple(r.items()) for r in rows}) == n
        if key == "candidates-13":
            assert len({r["trial"] for r in rows}) == 13
            assert all(float(r["passed_primary"]) == 0 for r in rows)
            assert (
                rows[-1]["trial"]
                == max(rows, key=lambda r: float(r["mAP"]))["trial"]
                == "bilinear"
            )
            assert p.read_bytes().startswith(
                (DIR.parent / "candidates-12.csv").read_bytes()
            )
        report[key] = sha(p)
    html = DIR.parent / "support.html"
    report["html"] = sha(html)
    for link in re.findall('href="([^"]+)"', html.read_text(encoding="utf8")):
        assert (html.parent / link).is_file()
    return report


def exhaustive():
    # Every valid ordering on six rows. Includes duplicate scores and boundary ties.
    scores = (8, 6, 2, 9, 6, 6)
    for eps in (0, 1, 2, 4):
        constraints = [
            (j, i) for i in range(3) for j in range(3, 6) if scores[j] > scores[i] + eps
        ]
        best = 0
        for order in itertools.permutations(range(6)):
            if any(order.index(j) > order.index(i) for j, i in constraints):
                continue
            positions = sorted(order.index(i) + 1 for i in range(3))
            best = max(best, sum(j / k for j, k in enumerate(positions, 1)) / 3)
        predicted = (
            sum(
                j / (j + sum(s > v + eps for s in scores[3:]))
                for j, v in enumerate(scores[:3], 1)
            )
            / 3
        )
        np.testing.assert_allclose(predicted, best, rtol=0, atol=1e-12)


def main():
    initial = snapshot()
    exhaustive()
    assert support_report.report() == [
        ("sketch", "support", "opposite"),
        ("sketch", "opposition", "opposite"),
    ]
    assert support_ink_report.report() == [("negative", 1), ("energy", 1)]
    assert not bilinear_report.report()
    assert support_link.report() == [1, 1]
    support_figure.build()
    candidate_ledger.report()
    assert initial == snapshot()
    for key in ("transfer", "readout", "origins", "angular", "bilinear"):
        verify_manifest(key + "-sha256.txt")
    verify.main()
    print(
        "PASS | 7 archives, 10 identical tables plus chart, exhaustive AP bound and 13 decisions."
    )


if __name__ == "__main__":
    main()
