"""Do spatial groups have more directional evidence than their trace predicts?"""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    resample,
)
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    z, zm = load("zero")
    ends, _ = load("direction-ends")
    burden, _ = load("burden-cost")
    cls, src = z["class_id"], z["source_id"]
    counts = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    out = []
    recorded = []
    passed = []
    for role in ("matched", "inverted"):
        a, m = load("direction-pairs-" + role)
        assert (
            m["branch"] == "research/paired-direction-audit"
            and m["base_commit"] == BASE
            and m["gpu"] == "Tesla T4"
        )
        assert (
            m["role"] == role
            and m["seen"] == 0
            and m["seed"] == 42
            and m["coverage"] == zm["coverage"]
        )
        assert m["checkpoint"] == zm["checkpoint"] and m["inputs"] == zm["tensors"]
        assert m["cache"]["input"] == zm["tensors"]["sketch"] and m["columns"] == [
            "trace",
            "contrast",
        ]
        groups = m["groups"]
        assert groups == ["all", "ink", "mixed", "flat", "local", "far"]
        for k in ("class_id", "source_id", "photo_class"):
            np.testing.assert_array_equal(a[k], z[k])
        if role == "matched":
            np.testing.assert_array_equal(a["control"], ends["matched"][:, 0])
            np.testing.assert_allclose(
                a["value"][:, 0, 1], ends["matched"][:, 3], atol=1e-7, rtol=0
            )
            w = 1 / np.bincount(src)[src]
        else:
            np.testing.assert_allclose(
                a["control"], burden["totals"][:, 0], atol=1e-10, rtol=0
            )
            w = np.ones(len(cls))
        v = a["value"]
        assert v.shape == (14179, 6, 2) and np.isfinite(v).all()
        np.testing.assert_allclose(v[:, 1:4].sum(1), v[:, 0], rtol=0, atol=1e-9)
        np.testing.assert_allclose(v[:, 4:].sum(1), v[:, 0], rtol=0, atol=1e-9)
        t = v[:, :, 0]
        assert t[:, 0].min() > 0 and t.min() > -1e-10
        recorded.append(t)
        np.testing.assert_allclose(
            t[:, 0],
            ends["sketch_only"][:, 4] - ends["sketch_only"][:, 3],
            rtol=1e-9,
            atol=1e-9,
        )
        share = t / t[:, :1]
        x = v[:, :, 1]
        excess = x - share * x[:, :1]
        boot = resample(np.column_stack([share, x, excess]), cls, w, counts)
        s, d, e = np.split(boot, 3, axis=1)
        bounds = interval(e, 6)
        signal = []
        for j, name in enumerate(groups):
            row = [role, name, s[0, j], d[0, j], d[0, j] - e[0, j], e[0, j], *bounds[j]]
            print(role, name, np.round(row[2:], 9))
            out.append(row)
            if name in ("ink", "mixed", "local"):
                signal.append(np.sign(e[0, j]) if bounds[j].prod() > 0 else 0)
        passed.append(signal)
    np.testing.assert_allclose(*recorded, atol=1e-10, rtol=0)
    save(
        "direction-pairs",
        "scope group length_share contrast expected excess low_bonf6 high_bonf6",
        out,
    )
    common = (np.array(passed[0]) * np.array(passed[1]) > 0) * passed[0]
    print("ink, mixed, local", common)
    return common.tolist()


if __name__ == "__main__":
    report()
