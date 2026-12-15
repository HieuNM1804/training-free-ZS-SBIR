"""Report matched API differences from strong B1, WG and the structural extension."""

import argparse
import csv
import io

import numpy as np

from experiments.conditional_name_residual.verify import DIR, SPLITS, ROOT, effect, read, sha
from experiments.static_patch_read.verify import CANONICAL


def table():
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["split", "reference", "queries", "photos", "reference_mAP", "candidate_mAP",
                     "candidate_precision", "gain", "lower95", "upper95", "positive_classes",
                     "reference_misses", "candidate_misses", "new_hits", "new_misses"])
    means = []
    for s in SPLITS:
        structural = ROOT/f"docs/results/structure-conditioned-agreement/results/pixel-{s}.npz"
        current = DIR/f"pixel-{s}.npz"
        strict = CANONICAL/f"strict-{s}.npz"
        m = read(current.with_suffix(".json"))
        for f in (structural, current, strict):
            meta = read(f.with_suffix(".json"))
            assert m["coverage"]==meta["coverage"] and sha(f)==meta["npz_sha256"]
        with np.load(current) as a, np.load(structural) as b, np.load(strict) as c:
            for k in ("query_index", "class_id"):
                np.testing.assert_array_equal(a[k], b[k])
                np.testing.assert_array_equal(a[k], c[k])
            np.testing.assert_array_equal(a["original"], b["original"])
            target = a["outside"].astype(float)
            result = target[:, :2].mean(0)*100
            hit = target[:, 1]>0
            row = []
            for name, before in (("B1-601", c["B1-601"]), ("WG", a["original"]), ("structure", b["posterior"])):
                gain = effect(target[:, 0]-before[:, 0], a["class_id"])
                ref = 100*before[:, 0].mean(dtype=float)
                active = before[:, 1]>0
                row.append(ref)
                writer.writerow([s, name, len(target), m["photos"], f"{ref:.6f}", f"{result[0]:.6f}",
                                 f"{result[1]:.6f}", *gain[:3], int(gain[3]), int((~active).sum()),
                                 int((~hit).sum()), int((hit & ~active).sum()), int((~hit & active).sum())])
            means.append([*row, result[0]])
    averages = np.mean(means, axis=0)
    print("mean", averages, "mean gain", averages[-1]-averages[:-1])
    return output.getvalue()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    path = DIR.parent/"comparison.csv"
    body = table()
    if p.parse_args().write:
        path.write_bytes(body.encode("utf8"))
    assert body==path.read_text(encoding="utf8")
    print(body.strip())
