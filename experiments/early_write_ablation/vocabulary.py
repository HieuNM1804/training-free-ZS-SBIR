"""Post-hoc spelling audit on frozen retrieval results. Never used for word or prompt selection."""

import argparse
import csv
import io

import numpy as np

from experiments.early_write_ablation.verify import ROOT, DIR, CANONICAL, SPLITS, read, sha, effect


def normalize(name):
    return name.casefold().replace("_"," ")


def check():
    path = ROOT/"baselines/text601_k8_sum/words.json"
    assert sha(path)=="040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3"
    words = {normalize(name) for name in read(path)}
    assert len(words)==601
    old = read(ROOT/"docs/results/baseline1-image-image-75/original-rows.json")
    buf = io.StringIO()
    rows = csv.writer(buf,lineterminator="\n")
    rows.writerow(["split","category","same_spelling","sketches","B1","B1_times_word","local",
                   "withheld","B1_misses","withheld_misses"])
    for s in SPLITS:
        inputs = (DIR/f"replay-{s}.npz",CANONICAL/f"strict-{s}.npz",CANONICAL/f"comparison-{s}.npz")
        first = read(inputs[0].with_suffix(".json"))
        for f in inputs:
            r = read(f.with_suffix(".json"))
            assert r["npz_sha256"]==sha(f) and r["coverage"]==first["coverage"]
        assert first["bank"]==old["support"]["initial"]["bank_sha256"]
        for role in ("sketch","photo"):
            prior = old["benchmark"]["splits"][s][role]
            assert first["coverage"][role]["path_sha256"]==prior["historical_order_sha256"]
            assert prior["rows_excluded"]==0 and prior["rows"]==first["coverage"][role]["count"]
        with np.load(inputs[0]) as a,np.load(inputs[1]) as b,np.load(inputs[2]) as c:
            for k in ("class_id","query_index"):
                np.testing.assert_array_equal(a[k],b[k])
                np.testing.assert_array_equal(a[k],c[k])
            vals = [b["B1-601"], c["raw-word-times-B1"], a["combined_original"],a["combined_withheld"]]
            q = a["class_id"]
            hits = np.array([normalize(label) in words for label in first["classes"]])
            assert np.array_equal(np.unique(q),np.arange(len(hits)))
            for i,name in enumerate(first["classes"]):
                select = q==i
                rows.writerow([s,name,int(hits[i]),int(select.sum()),
                               *[f"{100*x[select,0].mean(dtype=float):.6f}" for x in vals],
                               *[int((x[select,1]==0).sum()) for x in (vals[0],vals[-1])]])
            for same in (True, False):
                mask = hits[q]==same
                print(s,"same" if same else "different",int((hits==same).sum()),int(mask.sum()),
                      np.round([100*x[mask,0].mean(dtype=float) for x in vals],5))
                for name,base in zip(("B1","B1 x W","local"),vals[:3],strict=True):
                    print(name,effect(vals[-1][mask,0].astype(float)-base[mask,0],q[mask]))
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    table = check()
    file = DIR.parent/"vocabulary.csv"
    if p.parse_args().write:
        file.write_bytes(table.encode("utf8"))
    assert table==file.read_text(encoding="utf8")
    print("Verified spelling strata and all historical row signatures.")
