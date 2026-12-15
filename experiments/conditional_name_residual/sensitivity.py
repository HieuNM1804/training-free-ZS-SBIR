"""Sensitivity of three-protocol means to class sampling and repeated class names."""

import csv
import io
import sys

import numpy as np

from experiments.conditional_name_residual.verify import ROOT, DIR, read, sha, SPLITS
from experiments.static_patch_read.verify import CANONICAL


KEYS = ("B1-601", "WG", "structure")


def load(s):
    paths = (DIR/f"pixel-{s}.npz", CANONICAL/f"strict-{s}.npz",
             ROOT/f"docs/results/structure-conditioned-agreement/results/pixel-{s}.npz")
    data = read(paths[0].with_suffix(".json"))
    for f in paths:
        m = read(f.with_suffix(".json"))
        assert m["npz_sha256"]==sha(f) and m["coverage"]==data["coverage"]
        if "classes" in m:
            assert m["classes"]==data["classes"]
    with np.load(paths[0]) as a, np.load(paths[1]) as b, np.load(paths[2]) as c:
        for key in ("query_index", "class_id"):
            np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a[key], c[key])
        names = np.asarray(data["classes"])[a["class_id"]]
        methods = [b["B1-601"], a["original"], c["posterior"], a["outside"]]
        metrics = np.stack([np.column_stack((x[:, 0], x[:, 1], x[:, 1]==0)) for x in methods], axis=1)
        return names, (metrics[:, 3:4].astype(float)-metrics[:, :3])*100


def table():
    data = [load(s) for s in SPLITS]
    output = io.StringIO()
    out = csv.writer(output, lineterminator="\n")
    out.writerow(["sharing", "classes", "before", "metric", "change", "ci_low", "ci_high",
                  "min_after_one_class_removed", "max_after_one_class_removed"])
    for scheme in ("within_sketchy", "same_name"):
        by_protocol = [np.array([(f"tu/{x}" if j==2 and scheme=="within_sketchy" else x) for x in names])
                       for j, (names, _) in enumerate(data)]
        keys = np.unique(np.concatenate(by_protocol))
        n = len(keys)
        assert n==(72 if scheme=="within_sketchy" else 66)
        draw = np.random.default_rng(42).multinomial(n, np.ones(n)/n, size=5000)
        weights = np.concatenate((np.ones((1, n)), 1-np.eye(n), draw))
        estimates = []
        for labels, (_, effects) in zip(by_protocol, data, strict=True):
            idx = np.searchsorted(keys, labels)
            sizes = np.bincount(idx, minlength=n)
            sums = np.zeros((n, 9))
            np.add.at(sums, idx, effects.reshape(len(labels), 9))
            denominator = weights@sizes
            assert denominator.min()>0
            estimates.append(((weights@sums)/denominator[:, None]).reshape(-1, 3, 3))
        stats = np.mean(estimates, axis=0)
        np.testing.assert_allclose(stats[0], np.mean([v.mean(0) for _,v in data], axis=0), atol=1e-9)
        dropped = stats[1:n+1]
        lo, hi = np.quantile(stats[n+1:], [.025, .975], axis=0)
        for i, tag in enumerate(KEYS):
            for j, metric in enumerate(("mAP", "P", "miss_rate")):
                values = (stats[0, i, j], lo[i, j], hi[i, j], dropped[:, i, j].min(), dropped[:, i, j].max())
                out.writerow([scheme, n, tag, metric, *[f"{v:.7f}" for v in values]])
                if metric=="mAP":
                    print(scheme, tag, np.round(values, 5))
    return output.getvalue()


if __name__=="__main__":
    target = DIR.parent/"sensitivity.csv"
    results = table()
    if "--write" in sys.argv:
        target.write_bytes(results.encode("utf8"))
    assert target.read_text(encoding="utf8")==results
