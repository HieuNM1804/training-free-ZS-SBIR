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
    ref=np.load(P/f'P301/{i}.npz');w=ref['w'];np.testing.assert_array_equal(ref['y'],y)
    assert np.all(w>=-1);np.testing.assert_array_equal(c['rank']==0,w[y]<0)
    hard=(np.maximum(v10,t25)<50);names=read(root/'check.json')['names']
    h=np.load(P/f'P1028/p1028{i}.npz');np.testing.assert_array_equal(h['y'],y)
    dd,_,_,_,r,_,_,_,word=h['out'].T
    assert dd.max()<=1.0001;np.testing.assert_array_equal(word,w[y]);np.testing.assert_array_equal(r==0,w[y]<0)
    z=np.load(P/f'P302/{i}.npz');np.testing.assert_array_equal(z['y'],y);a=z['ap'].min(0)>=.5
    ok=(r>32);ids=ref['h'];assert not (ids[ok]==word[ok,None]).any()
    W=np.random.default_rng(42).multinomial(len(w),np.ones(len(w))/len(w),10000)
    for key in ('full','equal'):
        cnt=[]
        for h0 in z['ap']:
            valid=h0>=.5;take=int(valid.sum(0).min());assert take>0
            if key=='equal':
                v=np.zeros_like(valid);np.put_along_axis(v,np.argsort(-h0,axis=0,kind='stable')[:take],True,axis=0);valid=v
            cnt.append(valid[ids].sum(1))
        scores=[]
        for left,right in [cnt,cnt[::-1]]:
            select=left.copy();select[np.arange(n),y]=-1
            winners=(select==select.max(1,keepdims=True));weight=winners/winners.sum(1,keepdims=True)
            diff=right[np.arange(n),y,None]-right
            scores.append(np.stack([(weight*(diff>0)).sum(1),(weight*(diff==0)).sum(1),(weight*(diff<0)).sum(1),(weight*np.sign(diff)).sum(1),(np.sign(diff).sum(1)/(len(w)-1))]))
        for group,g in [('late',ok),('late_hard',ok&hard)]:
            den=W@np.bincount(y[g],minlength=len(w));p0=den>0
            for label,vals in zip(('win','tie','loss','net','random_net'),100*np.mean(scores,0)):
                v=vals[g];tot=W@np.bincount(y[g],weights=v,minlength=len(w));ci=np.percentile(tot[p0]/den[p0],[2.5,97.5]);row=[s,key,group,label,g.sum(),v.mean(),*ci];rows.append(row)
                if group=='late_hard':print(s,key,label,np.round(row[-3:],2))
with (HERE/'summary.csv').open('w',newline='')as f:
    out=csv.writer(f);out.writerow('split rule group metric n mean lo hi'.split());out.writerows(rows)
