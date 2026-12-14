"""Are the pivotal event and its sign stable under the two existing evaluation protocols?"""

import numpy as np

from experiments.withheld_word_context.verify import OLD, SPLITS, read, sha
from experiments.shared_query_distractors.verify import FOLDER


def check():
    f = FOLDER/"paired.npz"
    meta = read(f.with_suffix(".json"))
    assert meta["queries"] == 2231 and meta["shared_gallery"] == 2205
    assert sha(f) == meta["npz_sha256"]
    with np.load(f) as pair:
        for method in ("plain", "local"):
            signed, initial, extents = [], [], []
            for s in SPLITS[:2]:
                audit = OLD/f"deletions-{s}.npz"
                m = read(audit.with_suffix(".json"))
                assert sha(audit) == m["npz_sha256"]
                with np.load(audit) as data:
                    idx = pair[s+"/query_index"]
                    assert len(idx) == meta["queries"] and (np.diff(idx)>0).all()
                    np.testing.assert_array_equal(np.array(m["classes"])[data["class_id"][idx]],
                                                  np.array(meta["shared"])[pair["shared_class"]])
                    hit = data[method+"_counts"][idx, 0]<m["k"]
                    after = np.unpackbits(data[method+"_bits"][idx], axis=1, count=601).astype(bool)
                    signed.append(hit[:, None].astype(int)-after)
                    initial.append(hit)
                    counts = data[method+"_counts"][idx]
                    # A unique pivotal removal must attain the minimum/maximum wrong count.
                    single = (hit[:, None] != after).sum(1) == 1
                    changed = np.where(hit, counts[:, 2], counts[:, 1])
                    other_cut = 200 if m["k"] == 100 else 100
                    persists = ((counts[:, 0] < other_cut) != (changed < other_cut))
                    assert np.all((changed[single] < m["k"]) != hit[single])
                    extents.append((single, persists))
            left, right = signed
            same = (left*right)>0
            opposite = (left*right)<0
            one = (left!=0) != (right!=0)
            total = (left!=0) | (right!=0)
            np.testing.assert_array_equal(total, one|same|opposite)
            assert np.all((initial[0] != initial[1])[opposite.any(1)])
            print(method, "initial disagreement", int((initial[0]!=initial[1]).sum()),
                  "left/right", int((left!=0).sum()), int((right!=0).sum()))
            for cardinality, origin, target, (single, persists) in zip((100, 200), (left, right),
                    (right, left), extents, strict=True):
                unique = single[:, None] & (origin!=0)
                survives = unique & persists[:, None]
                print(method, cardinality, "single, persists at other cutoff, destroyed by gallery alone",
                      int(unique.sum()), int(survives.sum()), int((survives & (target==0)).sum()),
                      "reversed by gallery alone", int((survives & (target*origin<0)).sum()))
            for group, mask in (("any", total), ("one", one), ("same", same), ("opposite", opposite)):
                print(method, group, int(mask.sum()), "queries", int(mask.any(1).sum()),
                      "words", int(mask.any(0).sum()))


if __name__ == "__main__":
    check()
