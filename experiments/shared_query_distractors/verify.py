"""Check the common-positive sample and decompose paired AP differences across protocols."""

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, SPLITS, read, sha


FOLDER = ROOT / "docs/results/shared-query-distractors/results"
ORIGINAL = ROOT / "docs/results/local-lexical-agreement/results"


def audit():
    meta = read(FOLDER / "paired.json")
    assert sha(FOLDER / "paired.npz") == meta["npz_sha256"]
    for rel, h in meta["sources"].items():
        assert sha(ROOT / rel) == h
    assert meta["queries"] == 2231 and meta["shared_gallery"] == 2205 and meta["max_shared_score_delta"] < 2e-5
    keys = dict(B1="B1-601", plain="raw-word-times-B1", reflect="control", local="agree_first_before")
    with np.load(FOLDER / "paired.npz") as a:
        cats = a["shared_class"]
        positives = []
        for split in SPLITS[:2]:
            rec = meta["splits"][split]
            prev = read(ORIGINAL / f"comparison-{split}.json")
            assert prev["coverage"] == rec["coverage"] and prev["classes"] == rec["classes"]
            path = ORIGINAL / f"comparison-{split}.npz"
            assert sha(path) == prev["npz_sha256"]
            classes, sizes = rec["classes"], np.array(rec["photo_counts"])
            positives.append([int(sizes[classes.index(k)]) for k in meta["shared"]])
            with np.load(path) as old:
                ids = a[split + "/query_index"]
                assert np.all(np.diff(ids) > 0) and len(ids) == meta["queries"]
                np.testing.assert_array_equal(np.array(classes)[old["class_id"][ids]], np.array(meta["shared"])[cats])
                for tag, key in keys.items():
                    prefix = split + "/" + tag + "/"
                    values = a[prefix + "metrics"].astype(float)
                    np.testing.assert_allclose(100 * values.mean(0), rec["results"][tag], atol=1e-7, rtol=0)
                    own = values[:, :2] if split == "sketchy_1" else values[:, 2:4]
                    replay = own - old[key][ids]
                    print(split, tag, "max replay", np.abs(replay).max(0), "delta (pp)", 100 * replay.mean(0))
                    inv, counts = a[prefix + "inversions"], a[prefix + "errors_200"]
                    np.testing.assert_allclose(inv.sum(1) / (len(classes) - 1), values[:, 5], atol=1e-6)
                    np.testing.assert_allclose(1 - counts.sum(1) / 200, values[:, 3], atol=1e-6)
                    np.testing.assert_array_equal(counts.sum(1) == 200, values[:, 6])
                    pos = np.asarray(positives[-1])[cats]
                    divisor = np.minimum(pos, 200)
                    np.testing.assert_allclose(values[:, 2] * (200 - counts.sum(1)) / divisor,
                                               values[:, 4], atol=1e-6)
            for j, name in enumerate(meta["shared"]):
                sel = cats == j
                vals = []
                for tag in keys:
                    matrix = a[f"{split}/{tag}/metrics"][sel]
                    vals.append(100 * matrix.mean(0, dtype=float)[[0, 2, 3, 5]])
                print(split, name, int(sel.sum()), np.round(vals, 3).tolist())
        assert positives[0] == positives[1] and sum(positives[0]) == meta["shared_gallery"]
        for tag in ("plain", "local"):
            d1, d2 = [100 * (a[f"{s}/{tag}/metrics"].astype(float) - a[f"{s}/B1/metrics"]) for s in SPLITS[:2]]
            print(tag, "fixed cutoff, gallery changes", (d1 * d2 < 0).sum(0))
            print(tag, "fixed gallery, cutoff changes", [int((d[:, 0] * d[:, 2] < 0).sum()) for d in (d1, d2)])
            print(tag, "mean changes", d1.mean(0), d2.mean(0))


if __name__ == "__main__":
    audit()
