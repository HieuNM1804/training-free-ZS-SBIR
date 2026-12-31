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
    import zipfile,io
    with zipfile.ZipFile(P/f'P1104/ph1104a-{s}.zip') as F:
        N=(300,252)[i];r=np.load(io.BytesIO(F.read(f'split{s}/{N:05}.npz')));idx=r['index'];src=np.load(P/f'P609/assess609v{i}.npz')['src'];assert src.shape==(n,) and len(np.unique(src))==100*len(np.unique(y));np.testing.assert_array_equal(src[idx],r['src']);assert len(set(src[idx]))==N
    cl=np.unique(y);assert (np.bincount(y[idx])==12).all()
    assert sha(src.tobytes())==['2a87cade3199a91abacfb21a26f1cdd760d21bceac9f6f619873673c7020e44f', '7dca7235c42b553c5febad9d5feb210778c23c2101349b10f35fcc4ed98b5a95'][i]
    np.testing.assert_array_equal(y,np.load(P/f'P609/assess609v{i}.npz')['y'])
    assert np.all(src>=0)
    for j in np.unique(src):assert len(set(y[src==j]))==1
    dd=np.load(P/f'P1028/p1028{i}.npz')['out'][:,0]*100.
    q=np.load(P/f'P301/{i}.npz');g=np.load(P/f'P302/{i}.npz')
    for res in [q,g]:np.testing.assert_array_equal(y,res['y'])
    C=len(cl);views=[];W=np.random.default_rng(42).multinomial(C,np.ones(C)/C,10000)
    for side in g['ap']:
        counts=(side>=.5)[q['h']].sum(1);counts[np.arange(n),y]=-1
        top=(counts==counts.max(1,keepdims=True))&(counts>0)
        views.append(top/top.sum(1,keepdims=True).clip(1))

    for group in ('gap30','low_low'):
        out=[]
        for c0 in cl:
            ii=np.flatnonzero(y==c0);ids=src[ii];x=text[ii];A,B=[v[ii] for v in views]
            for j in np.flatnonzero(x<50):
                eligible=(x>=x[j]+30) if group=='gap30' else (x<50)
                peers=np.flatnonzero((ids==ids[j])&eligible&(ii!=ii[j]));vals=[]
                for h in peers:
                    other=(ids!=ids[j])&(abs(x-x[h])<=2)&eligible
                    for L,R in ((A,B),(B,A)):
                        if L[j].sum()==0 or R[h].sum()==0:continue
                        use=other&(R.sum(1)>0)
                        if not use.any():continue
                        vals.append([L[j]@R[h],R[use].mean(0)@L[j],x[h]-x[j],x[use].mean()-x[h]])
                if vals:out.append([c0,ii[j],*np.mean(vals,0)])
        obs=np.array(out);np.savez_compressed(HERE/f's{s}_{group}.npz',obs=obs)
        k=obs[:,0].astype(int);idx0=obs[:,1].astype(int);den=W@np.bincount(k,minlength=C);p=den>0
        assert len(set(idx0))==len(obs)
        for name,v in [('same',100*obs[:,2]),('other',100*obs[:,3]),('diff',100*(obs[:,2]-obs[:,3])),('gap',obs[:,4]),('mismatch',obs[:,5])]:
            num=W@np.bincount(k,weights=v,minlength=C);r=[s,group,name,len(k),len(set(k)),(100-text[idx0]).sum()/n,v.mean(),*np.quantile(num[p]/den[p],[.025,.975])];rows.append(r);print(*r[:5],np.round(r[5:],3))
with (HERE/'summary.csv').open('w',newline='')as f:
    o=csv.writer(f);o.writerow('split group metric n classes loss_points mean lo hi'.split());o.writerows(rows)
