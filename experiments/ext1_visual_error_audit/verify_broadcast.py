"""Recreate both levels of the source decomposition and recheck query-level accounting."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import broadcast_cls_report as d
from experiments.ext1_visual_error_audit import broadcast_joint_report as joint
from experiments.ext1_visual_error_audit import broadcast_report as b
from experiments.ext1_visual_error_audit import verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

TABLES = {
    "broadcast-joint": 8,
    "broadcast-joint-effects": 8,
    "broadcast": 16,
    "broadcast-effects": 27,
    "broadcast-features": 2,
    "broadcast-cls": 16,
    "broadcast-cls-effects": 18,
    "broadcast-cls-features": 2,
    "broadcast-bias": 16,
    "broadcast-bias-features": 2,
    "broadcast-bias-effects": 18,
}


def rows(k):
    with (DIR.parent / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    for k, n in TABLES.items():
        r = rows(k)
        assert len(r) == n and len({tuple(x.items()) for x in r}) == n
        assert all(None not in x and None not in x.values() for x in r)
    return {k: sha(DIR.parent / (k + ".csv")) for k in TABLES}


def synthetic():
    rng = np.random.default_rng(42)
    m = rng.normal(size=(4, 115, 3))
    a = {}
    for k in b.KEYS + d.KEYS:
        a[k] = (
            int(k[0]) * m[0]
            + int(k[-1]) * m[3]
            + int(k[1] in "C1") * m[1]
            + int(k[1] in "P1") * m[2]
        )
    v = b.shapley(a)
    w = d.nested(a)
    for x, y in zip((v["U"], w["C"], w["P"], v["R"]), m, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-9)
    for i in range(15):
        g = {k: rng.uniform(-100, 100, size=(115, 3)) for k in a}
        d.nested(g)
    a = {}
    for k in b.KEYS + d.BIAS:
        a[k] = (
            int(k[0] in "B1") * m[0]
            + int(k[0] in "Z1") * m[1]
            + int(k[1]) * m[2]
            + int(k[2]) * m[3]
        )
    w = d.nested(a, "bias")
    for x, y in zip((w["B"], w["Z"]), m[:2], strict=True):
        np.testing.assert_allclose(x, y, atol=1e-9)
    for _ in range(15):
        d.nested({k: rng.uniform(-100, 100, size=(115, 3)) for k in a}, "bias")
    print("Synthetic Shapley tests pass")


def reconcile():
    effects = {
        (x["side"], x["component"], x["metric"]): float(x["estimate"])
        for name in [
            "broadcast-effects",
            "broadcast-cls-effects",
            "broadcast-bias-effects",
        ]
        for x in rows(name)
    }
    assert len(effects) == 63
    means = {(x["side"], x["corner"]): x for x in rows("broadcast")}
    for m in ("mAP", "P100", "source10"):
        for s in ("sketch", "photo", "difference"):
            np.testing.assert_allclose(
                effects[s, "C", m] + effects[s, "P", m],
                effects[s, "G", m],
                rtol=0,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                effects[s, "B", m] + effects[s, "Z", m],
                effects[s, "U", m],
                rtol=0,
                atol=1e-8,
            )
            if s != "difference":
                np.testing.assert_allclose(
                    sum(effects[s, k, m] for k in "UGR"),
                    float(means[s, "111"][m]) - float(means[s, "000"][m]),
                    atol=1e-8,
                    rtol=0,
                )
        for k in "UGRCPBZ":
            np.testing.assert_allclose(
                effects["difference", k, m],
                effects["sketch", k, m] - effects["photo", k, m],
                rtol=0,
                atol=1e-8,
            )


def main():
    before = snapshot()
    synthetic()
    first = b.report()
    second = d.report()
    print("Evidence for photo-specific loss", first, second)
    d.report("bias")
    joint.report()
    assert not first
    reconcile()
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
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | Eleven tables identical, individual Shapley accounting, both sources and reference endpoints."
    )


if __name__ == "__main__":
    main()
