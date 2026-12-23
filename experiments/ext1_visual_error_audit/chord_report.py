"""Individual directional and radial accounting at the chord midpoint."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    a, m = load("chord")
    v, vm = load("origins")
    b, _ = load("gap-patch")
    for key in (
        "coverage",
        "inputs",
        "branch",
        "base_commit",
        "checkpoint",
        "seen",
        "seed",
        "contrasts",
    ):
        assert m[key] == vm[key]
    assert m["seen"] == 0 and m["seed"] == 42 and m["variants"] == ["raw", "tangent"]
    for k in ("source_id", "class_id", "photo_class", "loss"):
        np.testing.assert_array_equal(a[k], v[k])
    xy = a["totals"]
    assert xy.shape == (14179, 2, 4) and a["effects"].shape == (14179, 2, 9, 4)
    np.testing.assert_allclose(xy[:, 0], v["total"], atol=3e-6, rtol=0)
    anchor = b["by_class"][:, :, 0].sum(0) / len(xy)
    np.testing.assert_allclose(xy[:, 1].mean(0), anchor, atol=1e-6, rtol=0)
    delta = xy[:, 0] - xy[:, 1]
    print("pair totals", delta.mean(0).round(6))
    rows = []
    for i, key in enumerate(m["variants"]):
        x = a["effects"][:, i]
        np.testing.assert_allclose(x.sum(1), delta, rtol=0, atol=4e-6)
        for j, target in enumerate(m["contrasts"]):
            score = x[:, :, j]
            stats = np.column_stack((score.mean(0), ci(cluster(score, a["class_id"]))))
            for name, vv in zip(m["terms"], stats, strict=True):
                rows.append([key, target, name, *vv])
    save("chord", "method contrast term mean low high", rows)
    for t, name in enumerate(m["terms"]):
        d = a["effects"][:, 1, t][:, [1, 3]]
        pp = np.column_stack((d.mean(0), ci(cluster(d, a["class_id"]))))
        print(name, pp.round(5).flatten().tolist())
    radial = a["effects"][:, 0] - a["effects"][:, 1]
    assert abs(radial.sum(1)).max() < 4e-6
    print("radial net max", abs(radial.sum(1)).max())


if __name__ == "__main__":
    report()
