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
    X=b['sketch'];F=b['photo'];L=b['gy'];N=len(Y);C=len(w);ar=np.arange(N);src=b['src']
    base=np.load(P/f'P1110/words{s}.npz');np.testing.assert_array_equal(X,base['sketch']);np.testing.assert_allclose(F[src],base['photo'],atol=2e-6)
    assert str(b['rgb'])==str(base['rgb']);np.testing.assert_array_equal(Y,L[src])
    t=np.load(P/f'P609/assess609v{i}.npz');np.testing.assert_array_equal(L[t['src']],t['y']);is_src=np.isin(np.arange(len(F)),t['src']);assert is_src.sum()==100*C
    score=lambda v:50.*(1+np.sign(v))
    S=score(X[ar,2,Y,None]-X[:,2]);valid=(w[Y,None]>=0)&(w[None,:]>=0)&(Y[:,None]!=np.arange(C))
    for tag,mask in [('all',L>=0),('source',is_src),('extra',~is_src)]:
        obs=[];R=[]
        for side in range(2):
            keep=mask&(z['group']!=side);cnt=(z['ap'][side]>=.5)[ids[idx]].sum(1);cnt[ar,Y]=-1
            top=cnt==cnt.max(1,keepdims=True);R.append(top/top.sum(1,keepdims=True)*valid)
            U=np.zeros((N,C,4));U[:,:,0]=S
            for j,k in zip(*np.where(R[-1]>0)):
                q=Y[j];p=keep&(L==q);p[src[j]]=False;r=keep&(L==k)
                pos=F[p,q]-F[p,k];neg=np.sort(F[r,q]-F[r,k]);assert min(len(pos),len(neg))>0
                U[j,k,1]=(score(pos).mean()+score(-neg).mean())*.5
                U[j,k,2]=50*(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/len(neg)
                U[j,k,3]=U[j,k,1]-S[j,k]
            obs.append(U)
        H=np.stack(R);den=H.sum((0,2));x=np.einsum('snc,sncv->nv',H,np.stack(obs))/np.where(den>0,den,1)[:,None]
        for group,sel in [('all',np.ones(N,bool)),('late',ok[idx])]:
            gg=sel&(den>0);labels=Y[gg];n0=W@np.bincount(labels,minlength=C);good=n0>0
            for name,v in zip(['N49','photo','photo_auc','gap'],x[gg].T):
                total=W@np.bincount(labels,weights=v,minlength=C);ci=np.percentile(total[good]/n0[good],[2.5,97.5]);rows.append([s,tag,group,name,gg.sum(),sel.sum(),np.unique(labels).size,mask.sum(),v.mean(),*ci])
            print(s,tag,group,gg.sum(),mask.sum(),np.round(x[gg].mean(0),3),np.round(rows[-1][-2:],3))
with (HERE/'summary.csv').open('w',newline='')as f:
    o=csv.writer(f);o.writerow('split gallery group measure n total classes photos mean lo hi'.split());o.writerows(rows)
