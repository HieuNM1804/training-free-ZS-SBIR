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
    pilot=np.load(P/f'P1078/words{s}.npz');idx=pilot['idx'];Y=y[idx];u=np.load(P/f'P1094/words{s}.npz');A=u['auc'].astype(float)
    for field in ('idx','src'):np.testing.assert_array_equal(u[field],pilot[field])
    np.testing.assert_array_equal(u['fold'],z['group'][pilot['src']]);np.testing.assert_array_equal(Y,pilot['y'])
    assert A.shape==(2,len(idx),len(w),4) and np.isfinite(A).all()
    b=np.load(HERE/f'words{s}.npz');print('replay',b['err']);assert b['err']<2e-6
    for k0 in ['idx','src','y']:np.testing.assert_array_equal(b[k0],pilot[k0])
    np.testing.assert_array_equal(b['w'],w)
    X=b['sketch'];F=b['photo'];N=len(Y);C=len(w);ar=np.arange(N)
    def score(v):return (1+np.sign(v))*50.
    ss=score(X[ar,:,Y][:,:,None]-X).transpose(0,2,1)
    valid=(w[Y,None]>=0)&(w[None,:]>=0)&(Y[:,None]!=np.arange(C))
    U=[];R=[]
    for side in range(2):
        t=z['group'][b['src']]!=side
        cnt=(z['ap'][side]>=.5)[ids[idx]].sum(1);cnt[ar,Y]=-1
        best=cnt==cnt.max(1,keepdims=True);R.append(best/best.sum(1,keepdims=True))
        pos=score(F[ar,Y,None]-F);G=np.eye(C)[Y]*t[:,None];g=G.sum(0);M=G.T@pos
        pp=(M[Y]-t[:,None]*pos)/(g[Y]-t)[:,None];nn=(M/g[:,None]).T[Y];photo=(pp+nn)/2
        U.append(np.stack([ss[:,:,2],ss[:,:,3],photo,photo-ss[:,:,2],A[side,:,:,3],A[side,:,:,1],pp,nn],2))
    U=np.stack(U);R=np.stack(R);vals=['N49','F49','photo','gap','P376_AUC','FP_AUC','pos','neg']

    assert np.isfinite(U).all() and (photo>=0).all() and (photo<=100).all()
    for kind,Z in [('rival',R),('random',np.ones_like(R))]:
        for region,mask in [('all',True),('loses',U[:,:,:,4]<50),('wins_or_ties',U[:,:,:,4]>=50)]:
            H=Z*valid[None]*mask;den=H.sum((0,2));value=np.einsum('snj,snjm->nm',H,U)/np.where(den>0,den,1)[:,None]
            for group,sel in [('all',np.ones(N,bool)),('late',ok[idx])]:
                t0=sel&(den>0);label=Y[t0];tot=W@np.bincount(label,minlength=C);each=tot>0
                for name,v in zip(vals,value[t0].T):
                    z1=W@np.bincount(label,weights=v,minlength=C);ci=np.quantile(z1[each]/tot[each],[.025,.975]);rows.append([s,kind,region,group,name,t0.sum(),sel.sum(),np.unique(label).size,v.mean(),*ci])
                print(s,kind,region,group,t0.sum(),sel.sum(),np.round(value[t0].mean(0),2),'gapCI',np.round(rows[-5][-2:],2))
with (HERE/'summary.csv').open('w',newline='')as f:
    o=csv.writer(f);o.writerow('split opponent region group measure n total classes mean lo hi'.split());o.writerows(rows)
