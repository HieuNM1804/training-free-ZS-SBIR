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
    for group,ok in [('all',v>=0),('shared',hard),('top1',r==1),('2-32',(r>=2)&(r<=32)),('33+',r>32),('missing',w<0),('shared33+',hard&(r>32)),('other33+',~hard&(r>32)),('shared512+',hard&(r>512))]:
        pool=np.bincount(y[ok],minlength=W.shape[1]);weights=W@pool
        total=np.bincount(y[ok],weights=z[ok],minlength=W.shape[1]);lo,hi=np.quantile((W@total)[weights>0]/weights[weights>0],[.025,.975]);r0=[s,group,ok.sum(),hard[ok].sum(),100*v[ok].mean(),100*u[ok].mean(),z[ok].mean(),lo,hi,100*(1-v[ok]).sum()/(1-v).sum(),100*np.mean(z[ok]>1),100*np.mean(z[ok]<-1)];rows.append(r0);print(*r0[:4],np.round(r0[4:],2))
    for radius in [2,1,5]:
        pair=[]
        for lab in np.unique(y):
            ix=np.flatnonzero((r>32)&(y==lab)&hard)
            jx=np.flatnonzero((r>32)&(y==lab)&~hard)
            # Greedy maximum cardinality matching on sorted AP with a fixed caliper.
            ix=ix[np.argsort(v[ix])];jx=jx[np.argsort(v[jx])];i0=j0=0
            while i0<len(ix) and j0<len(jx):
                aa,bb=ix[i0],jx[j0];delta=(v[aa]-v[bb])*100
                if abs(delta)<=radius:pair.append((aa,bb));i0+=1;j0+=1
                elif delta<0:i0+=1
                else:j0+=1
        A,B=np.asarray(pair).T;assert len(set(A))==len(set(B))==len(A) and np.all(y[A]==y[B]);labels=y[A]
        wt=W@np.bincount(labels,minlength=W.shape[1]);dt=z[A]-z[B];total=W@np.bincount(labels,weights=dt,minlength=W.shape[1]);ci=np.percentile(total[wt>0]/wt[wt>0],[2.5,97.5]);rec=[s,radius,len(A),len(set(labels)),100*abs(v[A]-v[B]).mean(),z[A].mean(),z[B].mean(),dt.mean(),*ci];checks.append(rec);print('matched',np.round(rec,3))
with open(HERE/'matches.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('split caliper pairs classes mean_abs_diff shared other delta lo hi'.split());w.writerows(checks)
with open(HERE/'results.csv','w',newline='')as f:
    rep=csv.writer(f);rep.writerow('split group n n_shared AP removed name_delta lo hi loss_share helped_gt1 hurt_gt1'.split());rep.writerows(rows)
