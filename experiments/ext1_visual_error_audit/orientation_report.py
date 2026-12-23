"""Length vs orientation of centered class means. No fitted transformation."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save, triples

FIELDS = (
    "sketch_norm",
    "photo_norm",
    "cosine",
    "sketch_margin",
    "photo_margin",
    "change",
    "length",
    "orientation",
    "angle_minus_length",
)


def breakdown(a, count, draws):
    w = draws * count
    w /= w.sum(1, keepdims=True)

    def centered(k):
        self_ip = a[k, :, k, :]
        with_t = a[k, :, 2, :]
        cross = w @ self_ip
        length = np.sqrt(self_ip.diagonal() - 2 * cross + (cross * w).sum(1)[:, None])
        value = with_t.diagonal() - w @ with_t
        assert length.min() > 1e-7
        return length, value / length

    x, ax = centered(0)
    y, ay = centered(1)
    cross = a[0, :, 1, :]
    dot = cross.diagonal() - w @ cross - w @ cross.T + ((w @ cross) * w).sum(1)[:, None]
    cosine = dot / (x * y)
    assert abs(cosine).max() <= 1.0000001
    length = (x - y) * (ax + ay) / 2
    orientation = (x + y) * (ax - ay) / 2
    change = x * ax - y * ay
    np.testing.assert_allclose(change, length + orientation, atol=1e-12)
    return np.stack(
        [
            (w * t).sum(1)
            for t in (
                x,
                y,
                cosine,
                x * ax,
                y * ay,
                change,
                length,
                orientation,
                orientation - length,
            )
        ],
        axis=1,
    )


def report():
    z, ref = load("zero")
    rows = []
    w = np.vstack(
        [
            np.ones(25),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=5000),
        ]
    )
    for kind in ("patch", "cls"):
        a, meta = load("orientation-" + kind)
        g, gm = load("gap-" + kind)
        assert (
            meta["inputs"] == gm["inputs"] and meta["seen"] == 0 and meta["seed"] == 42
        )
        assert (
            meta["coverage"] == ref["coverage"]
            and meta["checkpoint"] == ref["checkpoint"]
        )
        assert (
            meta["branch"] == gm["branch"] and meta["base_commit"] == gm["base_commit"]
        )
        for k in ("source_id", "photo_class", "class_id"):
            np.testing.assert_array_equal(z[k], a[k])
        counts = np.bincount(z["class_id"])
        scount = np.bincount(z["photo_class"][np.unique(z["source_id"])])
        for i, stage in enumerate(meta["stages"]):
            for j, unit in enumerate(meta["weights"]):
                matrix = a["gram"][i, j]
                n = a["count"][i, j]
                np.testing.assert_allclose(n, [counts, scount][j], atol=1e-10, rtol=0)
                assert np.linalg.eigvalsh(matrix.reshape(75, 75)).min() > -1e-10
                estimates = breakdown(matrix, n, w)
                if unit == "query":
                    combined = (
                        matrix[0, :, 0, :]
                        + matrix[1, :, 1, :]
                        - matrix[0, :, 1, :]
                        - matrix[1, :, 0, :]
                    )
                    np.testing.assert_allclose(
                        combined * np.outer(n, n),
                        g["gram"][gm["stages"].index(stage)],
                        atol=1e-8,
                        rtol=1e-9,
                    )
                    if stage == "mlp11":
                        local = (w @ g["by_class"][:, 1, 3]) / (w @ n)
                        global_part = ((w @ g["inner"][1]) * w).sum(1) / (w @ n) ** 2
                        np.testing.assert_allclose(
                            estimates[:, 5], local - global_part, rtol=0, atol=1e-6
                        )
                t = triples(estimates)
                print(kind, stage, unit, estimates[0].round(5))
                if stage == "mlp11":
                    print("length, angle, angle minus length", t[6:].round(5).tolist())
                    assert estimates[:, 5].max() < 0
                    share = triples(100 * estimates[:, 7:8] / estimates[:, 5:6])[0]
                    rows.append([kind, stage, unit, "direction_percent", *share])
                for field, v in zip(FIELDS, t, strict=True):
                    rows.append([kind, stage, unit, field, *v])
    save("orientation", "kind stage unit metric estimate low high", rows)


if __name__ == "__main__":
    report()
