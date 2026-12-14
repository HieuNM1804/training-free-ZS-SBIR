"""Compare shared sketch rows and split-specific rows after official full-gallery evaluation."""

import csv
import io
import sys

import numpy as np

from experiments.redistribution_text_transfer.verify import DIR, OLD, CLEAN, SPLITS, sha, read, effect
from experiments.static_patch_read.verify import DIR as STATIC
from experiments.last_query_specificity.verify import DIR as LABELS

FILES = [(CLEAN, "clean", ("b1", "overlap", "b1_overlap")),
         (OLD, "ar", ("cls_original", "cls_redistributed", "cls_static",
                      "patch_redistributed", "patch_static")),
         (STATIC, "full", ("visual_conditional", "visual_static",
                           "combined_conditional", "combined_static"))]
PILOT = ("word_00", "word_20", "word_22", "joint_00", "joint_22")
TARGET = DIR.parent / "overlap.csv"


def load_data(split):
    path = LABELS / f"specificity-{split}.json"
    ref = read(path)
    assert sha(path.with_suffix(".npz")) == ref["npz_sha256"]
    with np.load(path.with_suffix(".npz")) as a:
        group, sources, pilot, gallery = (a[k] for k in ("class_id", "source_id", "query_index", "gallery_class"))
    np.testing.assert_array_equal(group, gallery[sources])
    n = np.bincount(gallery)[group]
    classes = np.array(ref["classes"])[group]
    data = {}
    for d, tag, keys in [*FILES, (DIR, "text", PILOT)]:
        f = d / f"{tag}-{split}.json"
        m = read(f)
        for key in ("coverage", "classes", "queries", "photos", "split"):
            assert ref[key] == m[key]
        assert sha(f.with_suffix(".npz")) == m["npz_sha256"]
        ids = pilot if tag == "text" else np.arange(len(group))
        with np.load(f.with_suffix(".npz")) as a:
            np.testing.assert_array_equal(a["query_index"], ids)
            np.testing.assert_array_equal(a["source_id"], sources[ids])
            np.testing.assert_array_equal(a["class_id"], group[ids])
            if tag == "text":
                sketch = a["sketch"]
            for key in keys:
                x = data[key] = a[key].astype(float)
                assert x.shape == (len(ids), 9)
                np.testing.assert_allclose(1-(x[:, 6]-1)/(n[ids]-1), x[:, 5], atol=1e-7)
    return classes, sources, n, data, pilot, sketch


def audit():
    splits = [load_data(s) for s in SPLITS[:2]]
    shared = sorted(set(splits[0][0]) & set(splits[1][0]))
    assert len(shared) == 4
    print("Shared", shared)
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(("panel", "split", "classes", "method", "n", "AP", "P", "class_first",
                  "within_win", "within_top10", "source_top10", "other_before_source", "miss"))
    for panel in ("full", "pilot"):
        rows = []
        for s, (labels, src, size, methods, pilot, desc) in zip(SPLITS[:2], splits, strict=True):
            ids = np.arange(len(labels)) if panel == "full" else pilot
            labels = labels[ids]
            source = src[ids]
            count = size[ids]
            keys = [k for k in methods if (k in PILOT) == (panel == "pilot")]
            index = np.concatenate([np.flatnonzero(labels == name) for name in shared])
            assert len(index) == (2231 if panel == "full" else 128)
            rows.append((labels[index], ids[index], source[index], count[index],
                         {k: methods[k][index] for k in keys}, desc))
            for state in ("shared", "exclusive"):
                mask = np.isin(labels, shared) == (state == "shared")
                group = np.unique(labels[mask], return_inverse=True)[1]
                print(panel, s, state, "classes", len(set(labels[mask])), "n", mask.sum())
                for key in keys:
                    x = methods[key][mask]
                    # Midrank - within-class midrank counts unrelated photos that beat
                    # the source, awarding half a unit per tie. Keep every duplicate.
                    other = x[:, 7]-x[:, 6]
                    assert np.all(other >= 0) and np.all(other <= len_gallery(s)-count[mask])
                    stats = 100*x[:, [0, 1, 8, 5]].mean(0)
                    out.writerow((panel, s, state, key, len(x), *[f"{v:.6f}" for v in stats],
                                  (x[:, 6] < 11).sum(), (x[:, 7] < 11).sum(),
                                  f"{other.mean():.6f}", (x[:, 1] == 0).sum()))
                contrast = [("combined_static", "b1"), ("combined_static", "combined_conditional"),
                            ("cls_static", "cls_redistributed")] if panel == "full" else [
                            ("word_22", "word_00"), ("joint_22", "joint_00")]
                for end, base in contrast:
                    delta = (methods[end]-methods[base])[mask]
                    print(end, base, "AP", effect(delta[:, 0], group),
                          "within", effect(delta[:, 5], group))
            if panel == "pilot":
                kept = desc[:, 2, 2] == 1
                sharp = desc[:, 2, 0] < desc[:, 0, 0]
                for label, flag in (("kept", kept), ("changed", ~kept)):
                    group = np.unique(labels[flag], return_inverse=True)[1]
                    x = (methods["word_20"]-methods["word_00"])[flag]
                    print(s, label, flag.sum(), sharp[flag].sum(),
                          "AP", effect(x[:, 0], group), "class first", effect(x[:, 8], group))
        a, b = rows
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[3], b[3])
        for name in shared:
            selection = a[0] == name
            for field in (1, 2):
                assert np.ptp((a[field]-b[field])[selection]) == 0
        for k, x in a[4].items():
            y = b[4][k]
            np.testing.assert_allclose(x[:, [2, 3]], y[:, [2, 3]], atol=1e-6, rtol=0)
            np.testing.assert_array_equal(x[:, [5, 6]], y[:, [5, 6]])
        if panel == "pilot":
            idx = [np.concatenate([np.flatnonzero(labels[pilot] == name) for name in shared])
                   for labels, _, _, _, pilot, _ in splits]
            np.testing.assert_array_equal(a[5][idx[0]], b[5][idx[1]])
    return buf.getvalue()


def len_gallery(s):
    return {"sketchy_1": 17100, "sketchy_2": 12552}[s]


if __name__ == "__main__":
    result = audit()
    if sys.argv[1:] == ["--write"]:
        TARGET.write_bytes(result.encode("utf-8"))
    else:
        assert not sys.argv[1:] and result == TARGET.read_text(encoding="utf-8")
    print("Verified matched source ranks and the complete overlap table.")
