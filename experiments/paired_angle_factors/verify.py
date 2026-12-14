"""Verify angular exchange against direct pair outcomes and resample classes as units."""

import numpy as np

from experiments.cls_ranking_mechanism.verify import (DIR as OLD, ROOT, SPLITS, read, sha,
                                                       TAGS, comparison, equal)

DIR = ROOT / "docs/results/paired-angle-factors/results"


def check(split):
    p, prior = DIR/f"angles-{split}.json", OLD/f"pairs-{split}.json"
    m, ref = read(p), read(prior)
    assert m["branch"] == "research/paired-angle-factors" and m["commit"] == "61ec7c4e789ce088faf37fe0bbcbd84cb83ceb5d"
    for k in ("split", "queries", "photos", "device", "seed", "anchors", "coverage", "edges", "classes"):
        assert m[k] == ref[k]
    assert m["error"] < 1e-5 and m["replay"] < 1e-4
    assert m["cross"] == ["old", "spread_only", "orientation_only", "new"]
    assert m["events"] == ["both", "reverse", "collision"]
    assert m["npz_sha256"] == sha(p.with_suffix(".npz"))
    assert ref["npz_sha256"] == sha(prior.with_suffix(".npz"))
    for k, digest in m["sources"].items():
        assert digest == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as data, np.load(prior.with_suffix(".npz")) as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(data[k], b[k])
        labels = data["class_id"]
        arrays = {}
        for key, values in m["means"].items():
            d = data[key]
            assert np.isfinite(d).all()
            counts, z = d[:, :, 0], d[:, :, 1:]
            np.testing.assert_array_equal(counts.sum(0), m["counts"][key])
            equal((z*counts[:, :, None]).sum(0)/counts.sum(0)[:, None], values)
            arrays[key] = z
            if key in TAGS:
                np.testing.assert_array_equal(counts, b["counts"])
                equal(z[:, :, :3].sum(2), 1)
                assert (z[:, :, 5:7] >= 0).all() and (z[:, :, 5:7] <= 90).all()
                # Unit vectors are recomputed in float64 here. The prior used the original float32 norm.
                error = abs(b[key][:, :, [1, 3, 2, 4, 0]]-z[:, :, :5])
                assert error.mean((0, 1)).max() < 2e-5
                print(split, key, "half-angle, threshold, zero projection, undefined axes",
                      np.round(np.array(values)[:, 5:], 6).tolist(), "mean replay", error.mean())
        for x, y in m["edges"]:
            name = x+"__"+y
            z = arrays[name].reshape(len(labels), 2, 4, 3)
            counts = data[name][:, :, 0]
            assert (counts <= b["counts"]).all()
            equal(z.sum(3), 1)
            for i, k in ((0, x), (3, y)):
                unaffected = counts == b["counts"]
                equal(z[:, :, i][unaffected], arrays[k][:, :, :3][unaffected])
            a, h, o, v = z.transpose(2, 0, 1, 3)
            angle = ((h-a)+(v-o))*.5
            direction = ((o-a)+(v-h))*.5
            equal(angle+direction, v-a)
            for k, dif in (("spread", angle), ("orientation", direction), ("total", v-a)):
                equal(dif.sum(2), 0)
                def ci(j):
                    return comparison((dif[:, 0, j], np.ones(len(labels))), counts[:, 0], labels)
                across = np.average(dif[:, 1], weights=counts[:, 1], axis=0)
                print(split, name, k, "both", ci(0), "reverse", ci(1),
                      "across", np.round(100*across, 4))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
