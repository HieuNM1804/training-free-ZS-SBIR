"""Factor shared spatial preference and conditional name evidence in saved rankings."""

import numpy as np

from experiments.word_spatial_agreement.verify_condition import DIR, SPLITS, ARMS, sha, read, effect


def fields(x):
    return np.column_stack((x[:, 0], x[:, 5], x[:, -2]<11, x[:, 1]==0, x[:, -1]))


def check(split, phase="pilot"):
    p = DIR/f"condition-{phase}-{split}.npz"
    assert sha(p)==read(p.with_suffix(".json"))["npz_sha256"]
    with np.load(p) as data:
        labels = data["class_id"]
        for arm in ARMS:
            a, b, c, d = [fields(data[arm+"_"+key].astype(float))
                          for key in ("own", "shared", "conditional", "joint")]
            generic = ((b-a)+(d-c))/2
            specific = ((c-a)+(d-b))/2
            interaction = d-b-c+a
            np.testing.assert_allclose(generic+specific, d-a, atol=1e-12)
            print(split, arm, phase)
            for k, metric in enumerate(("AP", "win", "source", "miss", "class_top")):
                print(metric, "joint", effect(d[:, k]-a[:, k], labels),
                      "generic", effect(generic[:, k], labels), "specific", effect(specific[:, k], labels),
                      "interaction", effect(interaction[:, k], labels))
            print("generic fraction of win", generic[:, 1].mean()/(d[:, 1]-a[:, 1]).mean())
            for j, name in ((2, "top10"), (3, "miss")):
                flags = np.stack([t[:, j] for t in (a, b, c, d)], 1).astype(int)
                count = np.bincount(flags@np.array([8, 4, 2, 1]), minlength=16)
                print(name, "ABCD counts", count)
                assert count.sum()==len(a)
                matches = flags[:, 3]>flags[:, 0]
                print(name, "new for joint", int(matches.sum()), "also common", int(flags[matches, 1].sum()),
                      "also conditional", int(flags[matches, 2].sum()))


if __name__=="__main__":
    for s in SPLITS[:2]:
        check(s)
