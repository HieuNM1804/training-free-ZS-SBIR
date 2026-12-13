"""Check first-hit reachability and the ability of each signal to detect lexical failure."""

import numpy as np

from experiments.layernorm_fiber.verify import SPLITS, read
from experiments.lexical_miss_channel.verify import FOLDER, LOCAL, archive, comparison, sha


def auc(score, event):
    if not event.any() or event.all():
        return np.nan
    ref = np.sort(score[~event])
    x = score[event]
    left = np.searchsorted(ref, x, side="left")
    right = np.searchsorted(ref, x, side="right")
    return float((left + right).mean() / (2 * len(ref)))


def audit():
    for split in SPLITS[:2]:
        prev = read(LOCAL / f"comparison-{split}.json")
        info, a = archive(FOLDER / f"miss-{split}.json", split, prev)
        rec, y = archive(FOLDER / f"envelope-{split}.json", split, prev)
        _, null = archive(FOLDER / f"assignment-{split}.json", split, prev)
        adj, w = archive(FOLDER / f"adjusted-{split}.json", split, prev)
        assert adj["reference"] == sha(FOLDER / f"assignment-{split}.npz")
        assert adj["bank"] == rec["bank"] == info["bank"]
        labels = a["class_id"]
        for tab in (y, null, w):
            np.testing.assert_array_equal(labels, tab["class_id"])
        np.testing.assert_allclose(a["support"], y["support"], rtol=0, atol=1e-6)
        expected = np.clip((null["support_actual"] - null["support_average"]) /
                           np.maximum(null["support_best"] - null["support_average"], 1e-6), 0., 1.)
        np.testing.assert_allclose(w["weight_calibrated"], expected, atol=1e-5, rtol=0)
        k = rec["k"]
        assert k == (200 if split == "sketchy_2" else 100)
        for method in ("plain", "local"):
            rows = y[method]
            failed = rows[:, 0] >= k
            viable = failed & (rows[:, 2] < k)
            observed = rec["results"][method]
            assert observed["failed"] == int(failed.sum())
            assert observed["possible"] == int(viable.sum())
            assert observed["end"] == int((failed & (rows[:, 1] < k)).sum())
            assert observed["restored"] == int((failed & (rows[:, 7] < k)).sum())
            assert observed["final_misses"] == int((rows[:, 7] >= k).sum())
            assert np.all((rows[:, 4] > 0) == viable)
            np.testing.assert_allclose(np.quantile(rows[viable, 3], [.1, .5, .9]), observed["recoverable_threshold"])
            print(split, method, observed, "impossible", int((failed & ~viable).sum()),
                  "endpoint failures", int((rows[:, 1] >= k).sum()), "multiple intervals", int((rows[:, 5] > 1).sum()))
        print("Official vs strict crossings", int(((y["local"][:, 7] >= k) != (a["retained"][:, 1] == 0)).sum()))
        for key in ("calibrated", "concentration", "inverted"):
            comparison(w[key], a["accepted"], labels, key)
        miss = a["accepted"][:, 1] == 0
        for key, predictor in (("affinity", a["support"]), ("pooled", a["pooled_support"]),
                               ("entropy", a["entropy"]), ("concentration", a["concentration"]),
                               ("calibrated", w["weight_calibrated"])):
            scores = []
            for j in np.unique(labels):
                group = labels == j
                scores.append(auc(predictor[group], miss[group]))
            print(key, "AUC predicting misses", auc(predictor, miss), "within class", np.nanmean(scores),
                  "above chance", np.count_nonzero(np.array(scores) > .5))


if __name__ == "__main__":
    audit()
