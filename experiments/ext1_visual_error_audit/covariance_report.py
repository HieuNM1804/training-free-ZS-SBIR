"""CPU checks and paired uncertainty for the unmodified ranking."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit.details import (
    DIR,
    ROOT,
    ci,
    cluster,
    load,
    sha,
)


def report():
    a, m = load("gate-covariance")
    z, zm = load("zero")
    h, _ = load("head-accounting")
    assert m["seen"] == 0 and m["seed"] == 42 and m["coverage"] == zm["coverage"]
    assert (
        m["checkpoint"] == zm["checkpoint"]
        and m["branch"] == "research/sbir-gate-covariance"
    )
    assert m["base_commit"] == "e04f01ef40504c31c564b8cfdf6853175ac83488"
    assert len(m["inputs"]) == 2
    for u, role in zip(m["inputs"], ("sketch", "photo")):
        assert u["reference"] == zm["tensors"][role] and u["role"] == role
        assert u["plan"] == sha(DIR.parent / "covariance-protocol.md")
        assert u["source"] == sha(
            ROOT / "experiments/ext1_visual_error_audit/covariance.py"
        )
        assert u["worst"] < 1e-5 and u["floor"] > -1e-4
        assert u["n"] == (14179 if role == "sketch" else 17100)
        print(
            role,
            "max reconstruction error",
            u["worst"],
            "avg covariance",
            a[role + "_cov"].mean(dtype=float),
        )
    for k in ("class_id", "source_id", "photo_class"):
        np.testing.assert_array_equal(a[k], z[k])
    np.testing.assert_array_equal(h["loss"], a["loss"])
    np.testing.assert_allclose(a["total"], h["total"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(a["loss"], 1 - z["ap_p"][:, 0], atol=1e-6, rtol=0)
    x = a["matrix"]
    assert x.shape == (14179, 4, 3, 3) and np.isfinite(x).all()
    np.testing.assert_allclose(x.sum((2, 3)), a["total"], atol=4e-6, rtol=0)
    parts = (x.sum(2) + x.sum(3)) / 2
    fields = np.concatenate((parts, a["total"][:, :, None]), axis=2)
    samples = cluster(fields.reshape(len(parts), -1), a["class_id"]).reshape(-1, 4, 4)
    assert samples.shape == (5000, 4, 4) and np.all(samples[:, :, 3] > 0)
    samples = np.concatenate((fields.mean(0, keepdims=True), samples))
    props = 100 * samples[:, :, :3] / samples[:, :, 3:]
    gap = props[:, 3, 2] - props[:, 1, 2]
    low, _ = ci(gap[1:, None])[0]
    print("contrast, contributions and total, shares in percent, covariance 95% CI")
    with (DIR.parent / "covariance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "contrast",
                "term",
                "contribution",
                "total",
                "share_percent",
                "low",
                "high",
            ]
        )
        for i, name in enumerate(m["contrasts"]):
            bounds = ci(props[1:, i])
            print(
                name, samples[0, i].round(6), props[0, i].round(3), bounds[2].round(3)
            )
            for j, term in enumerate(m["terms"]):
                values = [
                    samples[0, i, j],
                    samples[0, i, 3],
                    props[0, i, j],
                    *bounds[j],
                ]
                writer.writerow([name, term, *[f"{v:.9f}" for v in values]])
    for j, term in enumerate(m["terms"]):
        contrast = props[:, 3, j] - props[:, 1, j]
        print(term, "errors minus category", contrast[0], ci(contrast[1:, None])[0])
    print("test intervention" if low > 0 and props[0, 3, 2] > 0 else "stop")


if __name__ == "__main__":
    report()
