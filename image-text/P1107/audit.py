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
    rng=np.random.default_rng(42);sims=10000
    order=np.argsort(src,kind='stable');size=np.bincount(src);begin=size.cumsum()-size
    def draws(q):return order[begin[q]+(rng.random(q.shape)*size[q]).astype(int)]
    conditional=draws(np.broadcast_to(src[idx],(sims,N)))
    resampled=draws(np.hstack([np.unique(src[y==k])[rng.random((sims,100)).argpartition(11,axis=1)[:,:12]]for k in cl]))
    if i==0:drawrows=[]
    for name,X in [('P376',text),('Z',z),('FP',visual[:,1]),('DD',dd),('P376-Z',text-z),('P376-DD',text-dd)]:
        x=X.astype(float);av=np.bincount(src,weights=x)/np.bincount(src).clip(1)
        macro=np.mean([x[y==k].mean()for k in cl]);source=np.mean([av[np.unique(src[y==k])].mean()for k in cl]);sel=av[src[idx]].mean();pilot=x[idx].mean()
        for role,sample in [('same_sources',conditional),('new_sources',resampled)]:
            sim=x[sample].mean(1);drawrows.append([s,name,role,pilot,sim.mean(),*np.quantile(sim,[.025,.975]),100*(sim>=pilot).mean()])
        vals=[x.mean(),macro,source,sel,pilot];effects=np.diff(vals);rows.append([s,name,*vals,*effects]);print(s,name,np.round(vals,3),np.round(effects,3))
with (HERE/'summary.csv').open('w',newline='')as f:
    wr=csv.writer(f);wr.writerow('split mode full macro source selected pilot class_mix source_weights source_selection sketch_choice'.split());wr.writerows(rows)

with (HERE/'sampling.csv').open('w',newline='')as f:
    wr=csv.writer(f);wr.writerow('split method draw observed expected lo hi pct_ge_observed'.split());wr.writerows(drawrows)
