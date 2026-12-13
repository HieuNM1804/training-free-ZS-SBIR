"""Within-photo analysis. Give each discordant source photo one vote, independent of redraw count."""

import numpy as np

from experiments.layernorm_fiber.verify import RESULTS, SPLITS, paired, sha, read
from experiments.lexical_miss_channel.verify import FOLDER


def data(path):
    assert sha(path) == read(path.with_suffix(".json"))["npz_sha256"]
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def summarize():
    for split in SPLITS[:2]:
        matched = data(RESULTS / f"matched-sphere-{split}.npz")
        miss, ctrl, adj = [data(FOLDER / f"{name}-{split}.npz") for name in ("miss", "assignment", "adjusted")]
        for archive in (miss, ctrl, adj):
            np.testing.assert_array_equal(archive["query_index"], matched["query_index"])
            np.testing.assert_array_equal(archive["class_id"], matched["class_id"])
        actual = ctrl["support_actual"].astype(float)
        chance = ctrl["support_average"].astype(float)
        maximum = ctrl["support_best"].astype(float)
        excess = actual - chance
        adjusted = adj["weight_calibrated"]
        labels = matched["class_id"]
        group = matched["source_row_id"]
        assert np.array_equal(group, group[matched["permutation/instance"]])
        predictors = dict(raw=actual, exchangeable=chance, excess=excess, capacity=maximum - chance,
                          corrected=adjusted, entropy=miss["entropy"], concentration=miss["concentration"])
        # Each source is counted once. For sources with both outcomes, enumerate
        # all pairs of a failed sketch and a successful sketch of that photo.
        bad = miss["accepted"][:, 1] == 0
        by_source = []
        for ix in np.split(group.argsort(), np.cumsum(np.unique(group, return_counts=True)[1])[:-1]):
            assert np.unique(labels[ix]).size == 1 and np.unique(group[ix]).size == 1
            if bad[ix].any() and not bad[ix].all():
                by_source.append((ix[bad[ix]], ix[~bad[ix]]))
        cls = np.array([labels[f[0]] for f, _ in by_source])
        print(split, "paired photos", len(by_source), "classes", len(np.unique(cls)))
        metrics = {}
        near = []
        for failed, ok in by_source:
            gap = np.abs(miss["entropy"][failed, None] - miss["entropy"][None, ok])
            i, j = np.unravel_index(np.argmin(gap), gap.shape)
            near.append((failed[i], ok[j]))
        left, right = np.asarray(near).T
        print("Median difference in entropy", np.median(abs(miss["entropy"][left] - miss["entropy"][right])))
        for name, score in predictors.items():
            delta, win = [], []
            for failed, ok in by_source:
                diff = score[failed, None].astype(float) - score[None, ok]
                delta.append(diff.mean())
                win.append((diff > 0).mean() + .5 * (diff == 0).mean())
            metrics[name] = np.array(delta)
            auc = paired(100 * np.asarray(win), cls)
            gap = score[left] - score[right]
            matched = paired(100 * ((gap > 0).astype(float) + .5 * (gap == 0)), cls)
            print(name, "higher on failure (%)", round(auc["mean"], 4), np.round(auc["class_ci"], 4),
                  "difference", np.round(paired(np.array(delta), cls)["mean"], 6),
                  "closest entropy", round(matched["mean"], 3), np.round(matched["class_ci"], 3))
        np.testing.assert_allclose(metrics["raw"], metrics["exchangeable"] + metrics["excess"], rtol=0, atol=1e-10)


if __name__ == "__main__":
    summarize()
