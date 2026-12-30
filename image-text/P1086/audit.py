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
    v10 = visual[:,[17,1,2,5,18,21,22,23,24,7]].max(1)
    x=np.load(P/f'P1027/p1027{i}.npz');h=np.load(P/f'P1028/p1028{i}.npz')
    assert x['ref']==h['ref']
    for a in [x,h]:
        np.testing.assert_array_equal(a['y'],y);np.testing.assert_array_equal(a['idx'],np.arange(n))
    v,u,r,w,t=x['out'].T;dd,na,oth,nat,rd,rn,_,_,w2=h['out'].T
    for col in [r,rn,c['rank']]: np.testing.assert_array_equal(r,col)
    np.testing.assert_array_equal(w,w2);assert abs(v-nat).max()<1e-5
    hard=(v10<50)&(c['oracle25']<50);z=(v-u)*100
    assert hard.sum()==[1982,1660][i]
    W=np.random.default_rng(42).multinomial(y.max()+1,np.ones(y.max()+1)/(y.max()+1),10000)
    data=np.load(P/f'P1078/words{s}.npz');idx=data['idx'];ids=data['ids'].astype(int);q=np.load(P/f'P301/{i}.npz');b=np.load(P/f'P302/{i}.npz');Y=data['y'];ap=b['ap']*100.
    assert np.array_equal(Y,y[idx]) and np.array_equal(y,b['y']) and np.array_equal(y,q['y'])
    first=q['h'][idx];assert np.array_equal(np.sort(ids[:,:32]),np.sort(first))
    print('order mismatch',np.sum((ids[:,:32]!=first).any(1)));ids[:,:32]=first
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    print('all shared',hard.sum(), 'in pilot',hard[idx].sum())
    data=np.load(HERE/f'words{s}.npz');np.testing.assert_array_equal(data['idx'],idx)
    assert data['ids_sha']==sha(np.load(P/f'P1078/words{s}.npz')['ids'].tobytes())
    for group,mask in [('shared',hard[idx]),('all',Y>=0)]:
        H=ids[mask,32:];L=Y[mask];A=data['val'][mask].astype(float);R=np.arange(33,513)
        assert A.shape==H.shape and A.min()>=0 and A.max()<=32
        F=np.full_like(A,np.nan);key=1024*H+R
        for label in np.unique(L):
            u=L==label;v=key[~u].ravel();o=v.argsort();v=v[o];cumsum=np.r_[0,A[~u].ravel()[o].cumsum()]
            lo=v.searchsorted(H[u]*1024+(10*R+10)//11);hi=v.searchsorted(H[u]*1024+11*R//10+1)
            F[u]=np.where(hi>lo,(cumsum[hi]-cumsum[lo])/(hi-lo).clip(1),np.nan)
        ok=ap[:,H,L[:,None]].min(0)>=50;valid=H!=q['w'][L,None]
        def auc(use,score):
            out=[]
            for pos,keep,x in zip(ok,use,score):
                a=np.flatnonzero(pos&keep);j=32*(a[:,None]//32)+np.arange(32);m=keep[j]&~pos[j]
                out.append(50+50*np.sign(x[a,None]-x[j])[m].mean() if m.any() else np.nan)
            return np.array(out)
        common=valid&np.isfinite(F);own=auc(common,A);foreign=auc(common,F)
        for name,x in [('unpaired',auc(valid,A)),('own',own),('other',foreign),('delta',own-foreign),('DD',auc(common,np.broadcast_to(-R,H.shape)))]:
            z=np.isfinite(x);y0=L[z];n=W.shape[1];den=W@np.bincount(y0,minlength=n);tot=W@np.bincount(y0,weights=x[z],minlength=n);sel=den>0
            r=[s,group,name,z.sum(),len(L),np.unique(y0).size,x[z].mean(),*np.percentile(tot[sel]/den[sel],[2.5,97.5])];rows.append(r);print(*r[:6],np.round(r[6:],3))
with (HERE/'summary.csv').open('w',newline='')as f:
    z=csv.writer(f);z.writerow('split group condition n total classes mean lo hi'.split());z.writerows(rows)
