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
    aa,ba,ab,bb=v.transpose(4,0,1,2,3)
    away=(ba>aa)&(ab>bb);toward=(ba<aa)&(ab<bb)
    assert not (away&toward).any()
    ap0=z['ap'][:,ids0,Y[:,None]].astype(float)*100;gap=ap0[:,:,::2]-ap0[:,:,1::2]
    use=(gap.min(0)>=5)|(gap.max(0)<=-5);sg=np.sign(gap[0]);dd=50*(1+sg)
    for left,right in [(0,1),(1,16),(32,48)]:
        mask=(np.arange(48)>=left)&(np.arange(48)<right)
        for k,name in enumerate(['shape','next']):
            for lab,vec,g0 in [('both',away[:,0,k]*100,True),('B_replaced',(ab[:,0,k]>bb[:,0,k])*100,True),('vs_text',100*(away[:,0,k].astype(float)-away[:,1,k]),True),('gain_B',50*(1+sg*np.sign(ab[:,0,k]-bb[:,0,k]))-dd,use),('gain_A',50*(1+sg*np.sign(aa[:,0,k]-ba[:,0,k]))-dd,use)]:
                a=np.broadcast_to(mask&g0,vec.shape);sel=a.any(1);x=((vec*a).sum(1)/a.sum(1).clip(1))[sel];n=len(w);q0=Y[sel]
                m=W@np.bincount(q0,minlength=n);u=W@np.bincount(q0,weights=x,minlength=n);rows.append([s,left,name,lab,len(x),x.mean(),*np.percentile(u[m>0]/m[m>0],[2.5,97.5])])
                if name=='shape':print(s,left,lab,len(x),np.round(rows[-1][-3:],3))
with (HERE/'summary.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('split start syntax metric n mean lo hi'.split());w.writerows(rows)
