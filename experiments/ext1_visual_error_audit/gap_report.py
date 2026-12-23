"""Exact empirical distance partition with cluster bootstrap, Sketchy Ext-1 only."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit.details import DIR, ci, load


def save(name, header, rows):
    with (DIR.parent / (name + ".csv")).open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([v if isinstance(v, str) else f"{v:.10f}" for v in row])


def quadratic(w, gram):
    return np.sum((w @ gram) * w, axis=1)


def triples(values):
    return np.column_stack((values[0], ci(values[1:])))


def means(kind, z, ref, w, count):
    a, m = load("gap-" + kind)
    assert m["kind"] == kind and m["seed"] == 42 and m["seen"] == 0
    assert m["coverage"] == ref["coverage"] and m["checkpoint"] == ref["checkpoint"]
    assert {u["role"]: u["input"] for u in m["inputs"]} == ref["tensors"]
    assert m["branch"] == "research/sbir-gate-covariance"
    assert m["base_commit"] == "e04f01ef40504c31c564b8cfdf6853175ac83488"
    for k in ("class_id", "source_id", "photo_class"):
        np.testing.assert_array_equal(a[k], z[k])
    length = 23 if kind == "patch" else 25
    assert a["energy"].shape == (length, 25, 4) and a["gram"].shape == (length, 25, 25)
    np.testing.assert_allclose(
        a["energy"][:, :, 0], a["energy"][:, :, 1:].sum(2), atol=1e-9
    )
    np.testing.assert_allclose(
        a["gram"].diagonal(axis1=1, axis2=2),
        a["energy"][:, :, 3] * count[None],
        atol=1e-8,
    )
    n = w @ count
    between_n = n**2 - (w**2) @ count**2
    assert between_n.min() > 0
    rows = []
    for stage, values, gram in zip(m["stages"], a["energy"], a["gram"], strict=True):
        energy = w @ values / n[:, None]
        common = quadratic(w, gram) / n**2
        other = (quadratic(w, gram) - (w**2) @ np.diag(gram)) / between_n
        energy[:, 3] -= common
        assert energy.min() >= -1e-10 and common.min() >= -1e-10
        all_parts = np.column_stack((energy[:, 1:], common, other))
        np.testing.assert_allclose(all_parts[:, :4].sum(1), energy[:, 0], atol=1e-9)
        pct = 100 * all_parts / np.where(energy[:, :1] > 1e-12, energy[:, :1], np.nan)
        intervals = triples(pct)
        if stage in ("mlp10", "attention11", "mlp11", "mlp12") and (
            kind == "patch" or stage == "mlp12"
        ):
            print(
                kind,
                stage,
                "D",
                round(energy[0, 0], 5),
                "shares",
                pct[0].round(2),
                "common CI",
                intervals[3, 1:].round(2),
            )
        rows.append([kind, stage, energy[0, 0], *all_parts[0], *intervals.flatten()])
    if kind == "patch":
        full, _ = load("full-source")
        np.testing.assert_allclose(
            rows[-1][2], 2 - 2 * full["zero"][:, 4].mean(dtype=float), atol=2e-6
        )
        steps = w @ (a["energy"][-1, :, 0] - a["energy"][-2, :, 0]) / n
        print("MLP11 squared distance change", triples(steps[:, None]))
        margins(a, m, w, count)
    return rows


def margins(a, m, w, count):
    h, _ = load("head-accounting")
    np.testing.assert_allclose(a["total"], h["total"], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(a["loss"], h["loss"])
    expected = np.zeros((25, 4))
    np.add.at(expected, a["class_id"], a["total"])
    np.testing.assert_allclose(
        a["by_class"].sum(-1) / count[:, None],
        expected / count[:, None],
        rtol=0,
        atol=4e-6,
    )
    n = w @ count
    terms = ["photo", "drawing", "source", "category", "common"]
    rows = []
    for k, name in enumerate(m["contrasts"]):
        contrib = w @ a["by_class"][:, k] / n[:, None]
        common = quadratic(w, a["inner"][k]) / n**2
        contrib[:, 3] -= common
        v = np.column_stack((contrib, common))
        np.testing.assert_allclose(v.sum(1), w @ expected[:, k] / n, rtol=0, atol=4e-6)
        assert v.sum(1).min() > 0
        raw = triples(v)
        frac = triples(v * 100 / v.sum(1)[:, None])
        print(
            name, "terms", raw[:, 0].round(6), "common fraction CI", frac[-1].round(2)
        )
        for j, key in enumerate(terms):
            rows.append([name, key, *raw[j], *frac[j]])
        if name == "inversions":
            denom = v[:, 1:].sum(1)
            assert denom.min() > 0
            fraction = triples(v[:, 1:] * 100 / denom[:, None])
            save(
                "gap-inversion",
                "term percent low high",
                [[t, *b] for t, b in zip(terms[1:], fraction, strict=True)],
            )
    save(
        "gap-margins",
        "contrast term contribution low high share_percent share_low share_high",
        rows,
    )


def report():
    ref, m = load("zero")
    count = np.bincount(ref["class_id"])
    draws = np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=5000)
    w = np.vstack((np.ones(25), draws))
    rows = []
    for kind in ("patch", "cls"):
        rows.extend(means(kind, ref, m, w, count))
    cols = ["drawing", "source", "category", "common", "different_class"]
    header = ["kind", "stage", "squared_distance", *cols]
    header += [k + "_" + field for k in cols for field in ("percent", "low", "high")]
    save(
        "gap",
        " ".join(header),
        [
            ["" if isinstance(v, float) and np.isnan(v) else v for v in row]
            for row in rows
        ],
    )


if __name__ == "__main__":
    report()
