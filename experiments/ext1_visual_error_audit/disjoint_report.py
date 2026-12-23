"""Disjoint-source contrasts with symmetric class centering and a fixed comparison set."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save, triples

PROBES = ("other_photo", "other_sketch", "extra_photo")


def analysis(g, w, count):
    # Fixed reference per class. Only query-side centering is resampled for these margins.
    def dot(i, j):
        a = g[i, :, j, :]
        xa = w @ a
        return a.diagonal() - xa - w @ a.T + (xa * w).sum(1, keepdims=True)

    norms = [np.sqrt(np.maximum(dot(i, i), 0)) for i in range(4)]
    assert min(x.min() for x in norms) > 1e-8

    def cos(i, j):
        return dot(i, j) / (norms[i] * norms[j])

    term = {}
    r = (cos(0, 1) + cos(2, 3) - cos(0, 3) - cos(2, 1)) / 2
    term["repeat"] = (r * w).sum(1)
    term["within_sketch"] = (cos(0, 1) * w).sum(1)
    term["within_photo"] = (cos(2, 3) * w).sum(1)
    term["cross_domain"] = ((cos(0, 3) + cos(2, 1)) * w).sum(1) / 2
    term["repeat_classes"] = (r[0] > 0).sum()
    for probe, sides in zip(PROBES, ((3, 2), (1, 0), (4, 4)), strict=True):
        parts = []
        for i, j in enumerate(sides):
            wt = count[j].astype(float)
            comparison = np.eye(25) - (1 - np.eye(25)) * wt[None, :] / (
                wt.sum() - wt[:, None]
            )
            np.testing.assert_allclose(comparison.sum(1), 0, atol=1e-12)

            def value(k, j=j, comparison=comparison):
                m = g[k, :, j, :] @ comparison.T
                return m.diagonal() - w @ m

            x, y = norms[i], norms[i + 2]
            f, h = value(i), value(i + 2)
            length = (x - y) * (f / x + h / y) / 2
            angle = (x + y) * (f / x - h / y) / 2
            np.testing.assert_allclose(f - h, length + angle, rtol=0, atol=1e-12)
            parts.append(
                np.stack([(w * t).sum(1) for t in (f, h, length, angle)], axis=1)
            )
        q, p, length, direction = ((parts[0] + parts[1]) / 2).T
        for name, v in (
            ("sketch", q),
            ("photo", p),
            ("change", q - p),
            ("length", length),
            ("direction", direction),
            ("direction_minus_length", direction - length),
        ):
            term[probe + "_" + name] = v
    return term


def report():
    z, zm = load("zero")
    w = (
        np.vstack(
            [
                np.ones(25),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=5000),
            ]
        )
        / 25
    )
    rows, path = [], []
    splits = []
    for kind in ("patch", "cls"):
        a, m = load("disjoint-" + kind)
        _, ref = load("gap-" + kind)
        for key in (
            "branch",
            "base_commit",
            "coverage",
            "checkpoint",
            "stages",
            "inputs",
            "seed",
            "seen",
        ):
            assert m[key] == ref[key], key
        assert zm["seen"] == 0 and m["keys"] == ["qA", "qB", "pA", "pB", "extra"]
        for key in ("class_id", "source_id", "photo_class"):
            np.testing.assert_array_equal(a[key], z[key])
        gl, fold = a["photo_class"], a["fold"]
        splits.append(fold)
        count = np.stack([np.bincount(gl[fold == j]) for j in (0, 1, 0, 1, 2)])
        assert (count[:4] == 50).all() and count[4].sum() == 14600
        assert np.array_equal(np.flatnonzero(fold < 2), np.unique(a["source_id"]))
        # Reconstruct the source split from the seed without reading an embedding.
        rng = np.random.default_rng(42)
        for k in range(25):
            ids = rng.permutation(np.flatnonzero((gl == k) & (fold < 2)))
            np.testing.assert_array_equal(fold[ids], np.repeat([0, 1], 50))
        print(kind, "fixed exact overlaps", m["overlap"])
        for stage, g in zip(m["stages"], a["gram"], strict=True):
            if kind == "cls" and stage == "input":  # identical CLS at initialization
                continue
            mat = g.reshape(125, 125)
            assert np.linalg.eigvalsh(mat).min() > -1e-8
            final = (kind, stage) in (("patch", "mlp11"), ("cls", "mlp12"))
            terms = analysis(g, w if final else w[:1], count)
            positives = terms.pop("repeat_classes")
            if not path:
                fields = list(terms)
            assert list(terms) == fields
            path.append([kind, stage, positives, *[v[0] for v in terms.values()]])
            if final:
                print(kind, stage, "positive classes", positives)
                for key, v in terms.items():
                    stats = triples(v[:, None])[0]
                    rows.append([kind, stage, key, *stats])
                    if "direction" in key or key in (
                        "repeat",
                        "within_sketch",
                        "within_photo",
                        "cross_domain",
                    ):
                        print(key, stats.round(5))
                for key in ("other_photo", "extra_photo"):
                    if terms[key + "_change"].max() < 0:
                        frac = 100 * terms[key + "_direction"] / terms[key + "_change"]
                        print(key, "direction %", triples(frac[:, None])[0].round(3))
                        rows.append(
                            [
                                kind,
                                stage,
                                key + "_direction_percent",
                                *triples(frac[:, None])[0],
                            ]
                        )
    np.testing.assert_array_equal(*splits)
    save("disjoint", "kind stage contrast estimate low high", rows)
    save("disjoint-stages", "kind stage positive_classes " + " ".join(fields), path)


if __name__ == "__main__":
    report()
