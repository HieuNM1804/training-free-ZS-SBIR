"""Reconcile the new conditional probabilities with the pilot and archived word events."""

import numpy as np

from experiments.word_role_trajectory.verify import (ROOT, DIR as TRAJECTORY, OLD, SPLITS, read, sha,
                                                      bracket, differences, effect)
from experiments.visual_word_choice.verify import DIR

NAMES = ("fixed", "current", "text", "visual_delta", "visual_text_delta", "fixed_minus_current",
         "first", "second", "shuffled", "unconditional")


def check(s):
    f = DIR/f"diagnose-{s}.json"
    pilot, earlier, events = DIR/f"choice-pilot-{s}.json", TRAJECTORY/f"trajectory-{s}.json", OLD/f"deletions-{s}.json"
    m, ref, old = read(f), read(pilot), read(events)
    assert m["names"] == list(NAMES) and m["error"] < 1e-5
    assert m["commit"] == "662d17ad90346aa656212d828ed6dc1fa7032fdc" and m["deletions"] == ref["deletions"] == old["npz_sha256"]
    for path in (f, pilot, earlier, events):
        assert sha(path.with_suffix(".npz")) == read(path)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "seed", "anchors", "branch", "bank", "device", "coverage"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with (np.load(f.with_suffix(".npz")) as a, np.load(pilot.with_suffix(".npz")) as b,
          np.load(earlier.with_suffix(".npz")) as c, np.load(events.with_suffix(".npz")) as d):
        hits = d["local_counts"][:, 0] < old["k"]
        delta = np.unpackbits(d["local_bits"], axis=1, count=601).astype(bool) != hits[:, None]
        i, w = np.nonzero(delta)
        needed, single = hits[i], delta.sum(1)[i]==1
        for key, match in (("needed", needed), ("query_index", i), ("word", w), ("class_id", d["class_id"][i])):
            np.testing.assert_array_equal(a[key], match)
            np.testing.assert_array_equal(a[key][single], c["local_"+key])
        np.testing.assert_array_equal(a["single"], single)
        z = a["comparisons"]
        assert z.shape == (len(i), len(NAMES)) and np.isfinite(z).all()
        assert abs(z).max() <= 1.000001 and np.delete(z, 5, axis=1).min()>=0
        np.testing.assert_allclose(z[:, 0]-z[:, 1], z[:, 5], atol=1e-10)
        shared = np.isin(i, b["query_index"])
        np.testing.assert_array_equal(i[shared], b["query_index"][b["events"]])
        np.testing.assert_array_equal(w[shared], b["word"])
        error = abs(z[shared, 0]-b["probability"])
        print(s, "replay errors", error.mean(), error.max())
        assert error.max() < 1e-3 and error.mean() < 1e-4
        for group in (True, False):
            sel = needed == group
            print(s, "role", group, "centers", np.round(z[sel].mean(0), 5))
            print(s, "role", group, "above .5", np.round((z[sel]>.5).mean(0), 5))
        odds = c["local_evidence"][:, 0]
        prob = a["lexical"][single].astype(float)
        assert abs(prob-1/(1+np.exp(-odds))).max() < 1e-4
        for reverse in (False, True):
            ids = bracket(w[single], needed[single], odds, reverse)
            terms = differences(z[single], ids, reverse)
            group = w[single][ids[0]]
            for name, value in zip((*NAMES, "fixed_text"), (*terms.T, terms[:, 0]-terms[:, 2]), strict=True):
                print(s, reverse, name, effect(value, group))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
