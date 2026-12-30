"""Post-hoc paired audit of saved AP. No inference and no rank selection."""

import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--v114", type=Path, default=P.parent / "visual-2/V114/full1")
V = parser.parse_args().v114
rows, checks = [], []


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


for i, n in enumerate((14179, 12694)):
    s = i + 1
    root = V / f"split{s}"
    f = root / f"{n}.npz"
    assert sha(f.read_bytes()) == read(f.with_suffix(".json"))["sha"]
    a = np.load(f, allow_pickle=False)
    b = np.load(P / f"P1052/p1052{i}.npz", allow_pickle=False)
    d = P / f"P1054/derived{i}.npz"
    assert sha(d.read_bytes()) == read(d.parent / "sha256.json")[d.name]
    c = np.load(d, allow_pickle=False)
    m = read(P / "P630/expected.json")[i]
    ids = read(root / "check.json")["ids_sha"]
    assert ids == [m["psha"], m["qsha"]] and str(b["sha"]) == m["gallery"]
    assert (
        sha((P / f"P1052/p1052{i}.npz").read_bytes())
        == read(P / "P1054/checks.json")["inputs"][f"../P1052/p1052{i}.npz"]
    )
    assert (
        str(b["code"])
        == "54c0fb8d9163dff68a61ca89f83070e90aa9ef1e548bd7222675d8643a8f3e37"
    )
    y = a["label"]
    assert np.array_equal(a["index"], np.arange(n))
    for other in [b, c]:
        np.testing.assert_array_equal(other["y"], y)
    visual = a["metrics"][:, :, 2 * i].astype(float) * 100
    raw = b["ap"][:, 0, :].astype(float) * 100
    assert a["modes"][:2].tolist() == ["CLIP", "FP"]
    replay = abs(visual[:, 0] - raw[:, 0])
    assert replay.max() < 0.25 and replay.mean() < 0.001
    v10 = visual[:, [17, 1, 2, 5, 18, 21, 22, 23, 24, 7]].max(1)
    t25 = c["oracle25"]
    assert (v10 <= a["bounds"][:, i] * 100 + 0.0001).all()
    z, text = c["z"], raw[:, 23]
    assert (t25 >= np.maximum(z, text) - 0.0001).all()
    import io,zipfile
    p={};ind=None
    for tag in ('1083a','1084a','1087a','1088a'):
        file=P/('P'+tag[:4])/f'ph{tag}-{s}.zip'
        with zipfile.ZipFile(file) as zf:
            root=f'split{s}/{[300,252][i]:05}'
            r=zf.read(root+'.npz');assert sha(r)==json.loads(zf.read(root+'.json'))['sha']
            r=np.load(io.BytesIO(r),allow_pickle=False)
            if ind is None:ind=r['index'];Y=y[ind];src=r['src']
            np.testing.assert_array_equal(r['index'],ind);np.testing.assert_array_equal(r['src'],src);np.testing.assert_array_equal(r['label'],Y)
            vals=r['metrics'][:,:,2*i].astype(float)*100
            np.testing.assert_allclose(vals[:,25],text[ind],atol=.05)
            p[tag]=vals[:,28];print(tag,r['modes'][28],round(p[tag].mean(),3))
    hard=(np.maximum(v10,t25)[ind]<50);prev=text[ind]
    C=len(np.unique(Y));W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
    for key,base in [('P376',prev),('best35',np.maximum(v10,t25)[ind])]:
        best=np.maximum(base,np.max(list(p.values()),axis=0));gain=best-base
        g=np.bincount(Y,weights=gain)/12;ci=np.percentile(W@g/C,[2.5,97.5]);r=[s,key,len(Y),hard.sum(),base.mean(),best.mean(),gain.mean(),*ci,gain[hard].sum()/len(Y),(best[hard]>=50).sum()];rows.append(r);print(key,np.round(r[2:],4))
with (HERE/'summary.csv').open('w',newline='')as f:
    z=csv.writer(f);z.writerow('split baseline n hard map oracle gain lo hi hard_contribution escaped'.split());z.writerows(rows)
