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
    pilot=np.load(P/f'P1078/words{s}.npz');idx=pilot['idx'];Y=y[idx];u=np.load(HERE/f'words{s}.npz');A=u['auc'].astype(float)
    for field in ('idx','src'):np.testing.assert_array_equal(u[field],pilot[field])
    np.testing.assert_array_equal(u['fold'],z['group'][pilot['src']]);np.testing.assert_array_equal(Y,pilot['y'])
    assert A.shape==(2,len(idx),len(w),4) and np.isfinite(A).all()
    obs=[];unif=[]
    for side in range(2):
        count=(z['ap'][side]>=.5)[ids[idx]].sum(1);count[np.arange(len(idx)),Y]=-1
        rival=count==count.max(1,keepdims=True);weight=rival/rival.sum(1,keepdims=True)
        obs.append((A[side]*weight[:,:,None]).sum(1));unif.append((A[side]*(count>=0)[:,:,None]).sum(1)/(len(w)-1))
    for label,x in [('rival',np.mean(obs,0)),('random',np.mean(unif,0))]:
        for group,g in [('all',np.ones(len(idx),bool)),('late',ok[idx]),('hard_late',(ok&hard)[idx])]:
            den=W@np.bincount(Y[g],minlength=len(w));t0=den>0
            for name,v in zip(['CLIP','FP','AR','P376','FP_minus_P376'],[*x.T,x[:,1]-x[:,3]]):
                tot=W@np.bincount(Y[g],weights=v[g],minlength=len(w));row=[s,label,group,name,g.sum(),np.unique(Y[g]).size,v[g].mean(),*np.quantile(tot[t0]/den[t0],[.025,.975])];rows.append(row)
                if group=='hard_late':print(s,label,name,g.sum(),np.round(row[-3:],3))
with (HERE/'summary.csv').open('w',newline='')as f:
    out=csv.writer(f);out.writerow('split opponent group method n classes mean lo hi'.split());out.writerows(rows)
