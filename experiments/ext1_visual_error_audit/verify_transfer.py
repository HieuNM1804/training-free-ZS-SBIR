"""Replay the two transfer tests and exploratory statistics using only local Ext-1 archives."""

import csv
import os
import re
import subprocess
import sys

from experiments.ext1_visual_error_audit.details import DIR, ROOT, load, sha


def digest():
    p = DIR.parent
    return {f.name: sha(f) for f in (*p.glob("*.csv"), p / "geometry.html")}


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    prev = digest()
    for sub in (
        "csa_report",
        "covariance_report",
        "gap_report",
        "orientation_report",
        "disjoint_report",
        "relations_report",
        "geometry_figure",
        "gmp_report",
        "verify",
    ):
        r = subprocess.run(
            [sys.executable, "-m", "experiments.ext1_visual_error_audit." + sub],
            cwd=ROOT,
            check=False,
            text=True,
            capture_output=True,
        )
        assert r.returncode == 0, (sub, r.stdout[-550:], r.stderr[-550:])
        print(sub, r.stdout.strip().splitlines()[-1][:120], flush=True)
    after = digest()
    print("Identical CSV + HTML", len(prev), prev == after)
    assert prev == after
    p = DIR.parent
    tags = {"csa": (8, 25), "gmp": (6, 22)}
    for k, (num, n) in tags.items():
        with (p / (k + ".csv")).open() as f:
            assert len(list(csv.DictReader(f))) == num
        with (p / (k + "-contrasts.csv")).open() as f:
            rows = list(csv.DictReader(f))
            assert (
                len(rows) == n
                and len({(r["method"], r["reference"], r["metric"]) for r in rows}) == n
            )
            expected = (
                {"fixed", "recorded", "b1", "uniform", "rhs"}
                if k == "gmp"
                else {"fixed", "recorded", "b1", "csa11", "csa11_half"}
            )
            actual = {
                r["reference"]
                for r in rows
                if r["method"] in ("weighted", "preserve") and r["metric"] == "mAP"
            }
            assert actual == expected, (actual, expected)
    for k in (
        "csa-base",
        "csa-transfer",
        "gmp-base",
        "gmp-transfer",
        "gap-patch",
        "gap-cls",
        "orientation-patch",
        "orientation-cls",
        "disjoint-patch",
        "disjoint-cls",
        "gate-covariance",
    ):
        _, m = load(k)
        assert (
            m["seen"] == 0
            and m["gpu"] == "Tesla T4"
            and m["seed"] == 42
            and m["base_commit"] == "e04f01ef40504c31c564b8cfdf6853175ac83488"
        )
        assert all(
            m["inputs"][j]["role"] == role for j, role in enumerate(["sketch", "photo"])
        )
    for h in (
        "geometry.html",
        "README.md",
        "literature.md",
        "disjoint.md",
        "gap.md",
        "gmp-results.md",
        "csa-results.md",
        "covariance.md",
        "reproduce-transfer.md",
    ):
        f = p / h
        s = f.read_text("utf8")
        assert not any(word in s for word in ("undefined", "@@DATA@@", "\ufffd"))
        for link in re.findall(r'href="([^"]+)"', s):
            assert (p / link).is_file(), link
    print(
        "Verified both decisions, all 11 new score and analysis manifests and comparison tables"
    )
    print("PASS")


if __name__ == "__main__":
    main()
