"""Verify the two distinct analyses of preference movements, from the frozen archives."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import flips_report, gain_report, verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "gain": 4,
    "gain-intervals": 12,
    "flips": 4,
    "flips-costs": 4,
    "flips-omit": 100,
}


def read(name):
    with (DIR.parent / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    result = {}
    for name, n in FILES.items():
        r = read(name)
        assert len(r) == n and len({tuple(x.items()) for x in r}) == n
        assert all(None not in x and None not in x.values() for x in r)
        result[name] = sha(DIR.parent / (name + ".csv"))
    return result


def independent():
    gains = {x["contrast"]: float(x["delta_mAP"]) for x in read("gain")}
    for r in read("flips-costs"):
        c, n, p, s, t = [
            float(r[k])
            for k in (
                "corrected",
                "created",
                "persistent",
                "strict_corrected",
                "strict_created",
            )
        ]
        np.testing.assert_allclose(c - n + p, float(r["delta_mAP"]), atol=1e-7, rtol=0)
        np.testing.assert_allclose(c - n + p, gains[r["contrast"]], atol=1e-4, rtol=0)
        np.testing.assert_allclose(c + n - s - t, float(r["ties"]), atol=1e-7, rtol=0)
    for r in read("flips"):
        x = [t for t in read("flips-omit") if t["contrast"] == r["contrast"]]
        assert sorted(float(u["omitted"]) for u in x) == list(range(25))
        for var, low, high in [
            ("correction", "low_omit", "high_omit"),
            ("all", "low_all_omit", "high_all_omit"),
        ]:
            vals = [float(u[var]) for u in x]
            assert min(vals) == float(r[low]) and max(vals) == float(r[high])


def main():
    before = snapshot()
    independent()
    gain_report.report()
    flips_report.report()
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
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | Five tables, cross-source energy, 4 exact AP decompositions and 100 sensitivity checks"
    )


if __name__ == "__main__":
    main()
