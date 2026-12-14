"""Interpolate evidence within a word at the same final log odds in the opposite role."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect
from experiments.single_word_fragility.verify import DIR as OLD

DIR = ROOT/"docs/results/word-role-trajectory/results"


def bracket(word, needed, odds, anchor=False):
    rows = []
    for w in np.unique(word):
        i = np.flatnonzero((word == w) & (needed == anchor))
        j = np.flatnonzero((word == w) & (needed != anchor))
        if len(j) < 2:
            continue
        j = j[np.argsort(odds[j], kind="stable")]
        for a in i:
            l = np.searchsorted(odds[j], odds[a])
            if l == 0 or l == len(j):
                continue
            b, c = j[l-1], j[l]
            assert odds[b] < odds[a] <= odds[c]
            rows.append((a, b, c))
    i, j, k = np.asarray(rows).T
    t = (odds[i]-odds[j]) / (odds[k]-odds[j])
    assert ((t >= 0) & (t <= 1)).all()
    return i, j, k, t


def differences(x, ids, anchor=False):
    i, j, k, t = ids
    predicted = (1-t[:,None])*x[j]+t[:,None]*x[k]
    return (1 if anchor else -1)*(x[i]-predicted)


def audit(s, detail=True):
    path = DIR/f"trajectory-{s}.json"
    ref = OLD/f"deletions-{s}.npz"
    m = read(path)
    prev = read(ref.with_suffix(".json"))
    assert m["seed"] == 42 and m["device"] == "Tesla T4"
    assert m["branch"] == "research/word-role-trajectory" and m["diagnostic"]
    assert re.fullmatch("[0-9a-f]{40}", m["commit"])
    for k, h in m["sources"].items():
        assert h == (prev["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert m["deletion_file"] == sha(ref) and m["npz_sha256"] == sha(path.with_suffix(".npz"))
    assert (m["queries"], m["photos"]) == PROTOCOL[s]
    assert m["trace_error"] < 1e-4 and m["replay"] < 1e-4 and m["b1_error"] < 2e-6
    for k in ("split", "classes", "coverage", "bank"):
        assert m[k] == prev[k]
    with np.load(ref) as b, np.load(path.with_suffix(".npz")) as a:
        for name in ("plain", "local"):
            def field(k):
                return a[name+"_"+k]
            w, needed, rows = field("word"), field("needed"), field("query_index")
            metric, centered, contrast = field("evidence"), field("centered"), field("contrast")
            result = m["results"][name]
            assert result["error"] < 1e-8
            cols = result["columns"]
            hit = b[name+"_counts"][:, 0] < prev["k"]
            flips = np.unpackbits(b[name+"_bits"], axis=1, count=601).astype(bool) != hit[:,None]
            np.testing.assert_array_equal(rows, np.flatnonzero(flips.sum(1) == 1))
            np.testing.assert_array_equal(w, flips[rows].argmax(1))
            np.testing.assert_array_equal(needed, hit[rows])
            for key in ("class_id", "source_id"):
                np.testing.assert_array_equal(field(key), b[key][rows])
            assert needed.sum() == result["necessary"] and (~needed).sum() == result["harmful"]
            assert centered.shape == contrast.shape == (len(rows), 26)
            np.testing.assert_allclose(centered.sum(1), metric[:, cols.index("native_support")], atol=1e-10)
            np.testing.assert_allclose(contrast.sum(1), metric[:, cols.index("support_gap")], atol=1e-10)
            if name == "plain":
                np.testing.assert_allclose(metric[:,0] + metric[:,1], metric[:,6], atol=1e-4)
            print(s, name, "needed harmful", needed.sum(), (~needed).sum(),
                  "distinct harmful", len(np.unique(w[~needed])),
                  "also necessary elsewhere", np.isin(w[~needed], w[needed]).sum())
            for anchor in (False, True):
                ids = bracket(w, needed, metric[:,0], anchor)
                i,j,k,t = ids
                d = differences(metric, ids, anchor)
                np.testing.assert_allclose(d[:,0], 0., atol=1e-11)
                split = w[i]
                print("anchor needed" if anchor else "anchor harmful", len(i), len(np.unique(split)),
                      "distinct controls", len(np.unique(np.r_[j,k])),
                      "bracket widths", np.round(np.quantile(metric[k,0]-metric[j,0],[.5,.9]),3))
                a1 = differences(centered, ids, anchor)
                a2 = differences(contrast, ids, anchor)
                if detail:
                    for r, col in enumerate(cols[1:], 1):
                        print(col, effect(d[:,r], split, 1), "fraction positive", round(np.mean(d[:,r]>0),3))
                    print("support", np.round(a1.mean(0),3))
                    print("gap", np.round(a2.mean(0),3))
                else:
                    print("means", np.round(d.mean(0),3))
                    print("tail", np.round(a1.mean(0)[-9:],3), np.round(a2.mean(0)[-9:],3))


def controls(s, detail=True):
    path = DIR/f"controls-{s}.json"
    f = DIR/f"trajectory-{s}.npz"
    source = read(f.with_suffix(".json"))
    m = read(path)
    assert m["seed"] == 42 and m["device"] == "Tesla T4"
    assert m["branch"] == "research/word-role-trajectory" and m["diagnostic"]
    assert re.fullmatch("[0-9a-f]{40}", m["commit"]) and m["trace_error"] < 1e-4
    for k, h in m["sources"].items():
        assert h == (source["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert m["original"] == sha(f) and m["npz_sha256"] == sha(path.with_suffix(".npz"))
    assert m["parts"] == source["parts"] and s == m["split"]
    with np.load(path.with_suffix(".npz")) as data, np.load(f) as a, np.load(OLD/f"deletions-{s}.npz") as b:
        for name in ("plain", "local"):
            z = a[name+"_evidence"]
            word, needed = a[name+"_word"], a[name+"_needed"]
            q, files = a[name+"_class_id"], a[name+"_source_id"]
            n = data[name+"_size"]
            np.testing.assert_array_equal(n[:,1]+1, np.bincount(b["source_id"])[files])
            np.testing.assert_array_equal(n[:,2]+n[:,1]+1, np.bincount(b["class_id"])[q])
            assert (n[:,0]==1).all() and (n[:,3]==1).all() and (n[:,5]==99).all()
            assert (n[:,4] >= n[:,5]).all()
            src, tgt = data[name+"_source"], data[name+"_target"]
            np.testing.assert_allclose(src[:,0], a[name+"_centered"], atol=1e-5)
            np.testing.assert_allclose(tgt[:,3].sum(1), z[:,-2], atol=1e-4)
            ok = n[:,1]>0
            for role in (False, True):
                ids = bracket(word[ok], needed[ok], z[ok,0], role)
                groups = word[ok][ids[0]]
                print(s, name, "needed" if role else "harm", len(groups), len(np.unique(groups)))
                for label, x in (("draw", src), ("photo", tgt)):
                    changes = differences(x[ok].reshape(ok.sum(),-1), ids, role).reshape(-1,6,26)
                    gap = changes.sum(2)
                    print(label, "mean", np.round(gap.mean(0),3))
                    if detail:
                        for j, site in enumerate(m["sites"]):
                            print(label, site, effect(gap[:,j], groups, 1))
                        for j,k in ((1,2),(3,4),(3,5),(4,2)):
                            print(label, m["sites"][j], "-", m["sites"][k], effect(gap[:,j]-gap[:,k],groups,1))
                        print(label, "same class photo - draw",
                              np.round((changes[:,4]-changes[:,2]).mean(0),3))
                        diff = changes[:,4]-changes[:,2]
                        for lo, hi in ((21,23),(23,25),(21,25)):
                            print(label, "writes", lo, hi, effect(diff[:,lo:hi].sum(1),groups,1))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        audit(split)
        controls(split)
