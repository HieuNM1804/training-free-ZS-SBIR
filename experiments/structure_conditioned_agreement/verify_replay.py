"""Audit the pre-transfer lock, independent image replay and the matched strong baseline."""

import numpy as np

from experiments.static_patch_read.verify import CANONICAL
from experiments.structure_conditioned_agreement.verify import (
    ROOT, DIR, OLD, SPLITS, read, sha, effect, summary, gate, transfer,
)

LOCK = DIR/"posterior-transfer-lock.json"
DIGEST = "7d7b520d69710280206c84027bf5a3740b6e2b7f41bbd8fe9e4547d2bae824d3"


def verify_lock():
    assert sha(LOCK) == DIGEST
    frozen = read(LOCK)
    assert frozen["commit"] == "f5df855862dad226e0127afda0c2891e0a7b922e"
    assert frozen["config"] == "601/10/601/30" and frozen["seed"] == 42 and frozen["anchors"] == 4096
    assert frozen["branch"] == "research/structure-conditioned-agreement" and frozen["method"] == "posterior"
    assert len(frozen["reports"]) == 4
    for phase in ("pilot", "full"):
        panel = []
        for s in SPLITS[:2]:
            name = f"post-{phase}-{s}.json"
            m = read(DIR/name)
            assert sha(DIR/name) == frozen["reports"][name] and m["plan"] == frozen["plan"]
            assert m["npz_sha256"] == sha((DIR/name).with_suffix(".npz"))
            assert m["phase"] == phase and m["split"] == s
            assert all(frozen["sources"][k] == v for k, v in m["sources"].items())
            panel.append({k: np.array([v["ap_p"][0], v["win"], v["source"]/m["panel"], v["misses"]])
                          for k, v in m["results"].items()})
        assert (gate(panel, True) if phase == "pilot" else transfer(panel))
    return frozen


def check(s, frozen):
    tu = s == "tuberlin"
    file, old, strong = DIR/f"pixel-{s}.json", OLD/f"replay-{s}.json", CANONICAL/f"strict-{s}.json"
    m, b, ref = read(file), read(old), read(strong)
    assert m["lock"] == (DIGEST if tu else None) and max(m["errors"].values()) < 1e-4
    for path in (file, old, strong):
        assert sha(path.with_suffix(".npz")) == read(path)["npz_sha256"]
    for key in ("classes", "queries", "photos", "split", "bank", "coverage", "anchors", "device", "seed"):
        assert m[key] == b[key], key
    for k in ("anchors", "commit", "seed", "branch", "sources"):
        assert m[k] == frozen[k]
    for k, v in m["sources"].items():
        assert v == (b["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(file.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as base, np.load(
            strong.with_suffix(".npz")) as reference:
        for key in ("class_id", "query_index"):
            np.testing.assert_array_equal(a[key], base[key])
            np.testing.assert_array_equal(a[key], reference[key])
        q, y, x = a["class_id"], a["original"].astype(float), a["posterior"].astype(float)
        assert len(q) == m["queries"] and x.shape == y.shape and len(x) == len(q)
        np.testing.assert_array_equal(y, base["combined_static"])
        b1 = reference["B1-601"].astype(float)
        scores = b1[:, :2].mean(0)*100
        np.testing.assert_allclose(scores, ref["results"]["B1-601"]["scores"])
        for tag in ("original", "posterior"):
            summary(a[tag], m["results"][tag], not tu)
        print(s, "B1", scores, m["results"])
        for name, previous in (("B1", b1), ("static", y)):
            print(s, name, "delta AP", effect(x[:, 0]-previous[:, 0], q),
                  "delta precision", effect(x[:, 1]-previous[:, 1], q))
        if not tu:
            assert sha(strong) == frozen["reference_sha256"][s]
            np.testing.assert_allclose(scores[0], frozen["strong"][s])
            with np.load(DIR/f"post-full-{s}.npz") as experiment:
                np.testing.assert_array_equal(a["source_id"], base["source_id"])
                for key in ("source_id", "query_index", "class_id"):
                    np.testing.assert_array_equal(a[key], experiment[key])
                for tag in ("original", "posterior"):
                    z, r = a[tag], experiment[tag]
                    err = abs(z[:, :2]-r[:, :2])
                    assert err.mean(0).max() < 2e-5 and err.max() < .010001
                    np.testing.assert_array_equal(z[:, -2] < 11, r[:, -2] < 11)
                    np.testing.assert_array_equal(z[:, 1] == 0, r[:, 1] == 0)
                    print(s, tag, "mean and max absolute error", err.mean(0), err.max(0))
            assert x[:, 0].mean() > .75 and (x[:, 0]-b1[:, 0]).mean() >= .05
            assert (x[:, -2]<11).sum() > (y[:, -2]<11).sum()
            print(s, "source wins", effect(x[:, 5]-y[:, 5], q),
                  "top ten", effect((x[:, -2]<11)*1.-(y[:, -2]<11), q))
        else:
            assert "source_id" not in a
        return np.array([scores[0], y[:, 0].mean()*100, x[:, 0].mean()*100])


if __name__ == "__main__":
    lock = verify_lock()
    result = [check(s, lock) for s in SPLITS[:2]]
    assert np.mean([x[2]-x[1] for x in result]) > 0
    result.append(check(SPLITS[2], lock))
    print("equal-weight mean B1, static, posterior", np.mean(result, axis=0))
