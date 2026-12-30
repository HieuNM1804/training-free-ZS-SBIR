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
    pilot=np.load(P/f'P1078/words{s}.npz');idx=pilot['idx'];Y=y[idx];I=pilot['ids'].astype(int)
    out0=np.load(P/f'P1100/words{s}.npz');np.testing.assert_array_equal(out0['idx'],idx);np.testing.assert_array_equal(pilot['y'],Y)
    v=out0['v'].astype(float);assert v.shape==(len(Y),2,2,48,4) and np.isfinite(v).all()
    ids0=I[:,np.r_[0:64,480:512]];np.testing.assert_array_equal(ids0,out0['ids'])
    a1=np.load(HERE/f'words{s}.npz');np.testing.assert_array_equal(a1['ids'],ids0);np.testing.assert_array_equal(a1['idx'],idx)
    q=a1['v'].astype(float);assert q.shape==(len(Y),48,2) and np.isfinite(q).all()
    def contrast(X):
        aa,ba,ab,bb=np.moveaxis(X,-1,0);return (aa-ba+ab-bb)/2,ab-ba
    raw,rawrole=contrast(v[:,0]);res,role=contrast(v[:,0]-v[:,1]*q[:,None,:,0,None]);textual,_=contrast(v[:,1]);assert np.allclose(res,raw-textual*q[:,None,:,0])
    scores=dict(projected=res[:,0],raw=raw[:,0],projected_role=role[:,0],next_to=res[:,1],DD=q[:,:,1],DD_order=np.ones_like(q[:,:,1]),role=rawrole[:,0])
    ap=z['ap'][:,ids0,Y[:,None]].astype(float)*100;gap=ap[:,:,::2]-ap[:,:,1::2]
    use=(gap.min(0)>=5)|(gap.max(0)<=-5)
    for t,tag in enumerate(['top','middle','tail']):
        valid=use.copy();valid[:,np.arange(48)//16!=t]=False
        count=valid.sum(1);sel=count>0;den=W@np.bincount(Y[sel],minlength=len(w));k=den>0
        acc={name:50+50*(np.sign(X)*np.sign(gap[0])*valid).sum(1)/count.clip(1) for name,X in scores.items()}
        for name,vec in list(acc.items())+[(f'vs_{u}',acc['projected']-acc[u])for u in acc if u!='projected']:
            tot=W@np.bincount(Y[sel],weights=vec[sel],minlength=len(w));r=[s,tag,name,sel.sum(),valid.sum(),vec[sel].mean(),*np.quantile(tot[k]/den[k],[.025,.975])];rows.append(r)
            if tag=='top' or name in ['projected','DD_order']:print(*r[:5],np.round(r[5:],3))
with (HERE/'summary.csv').open('w',newline='')as f:
    o=csv.writer(f);o.writerow('split group method n pairs mean lo hi'.split());o.writerows(rows)
