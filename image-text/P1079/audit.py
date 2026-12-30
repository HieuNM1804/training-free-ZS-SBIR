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
    a0=np.load(HERE/f'words{s}.npz');np.testing.assert_array_equal(a0['idx'],idx)
    F=a0['val'].astype(float);assert np.isfinite(F).all()
    outcome=ap[:,ids[:,32:],Y[:,None]].astype(float)
    gain=outcome[:,:,::2]-outcome[:,:,1::2]
    keep=(gain.min(0)>=5)|(gain.max(0)<=-5);count=keep.sum(1)
    pref=np.sign(F[:,:,::2]-F[:,:,1::2])
    hit=(1+pref*np.sign(gain[0])[:,None])/2
    rate=100*(hit*keep[:,None]).sum(2)/count[:,None].clip(1)
    pick=F.argmax(2);value=np.take_along_axis(outcome.mean(0),pick,1)
    for tag,mask in [('shared',hard[idx]),('all',Y>=0)]:
        print('no pairs',s,tag,mask.sum(),(mask&(count==0)).sum())
        def report(metric,values,G):
            m=W@np.bincount(Y[G],minlength=W.shape[1]);tot=W@np.bincount(Y[G],weights=values[G],minlength=W.shape[1]);rec=[s,tag,metric,G.sum(),values[G].mean(),*np.percentile(tot[m>0]/m[m>0],[2.5,97.5])];rows.append(rec);print(*rec[:4],np.round(rec[4:],3))
        good=mask&(count>0)
        for j,name in enumerate(['leader','witness','residual','null']):
            report(name,rate[:,j],good);report(name+'_AP',value[:,j],mask)
        report('delta',rate[:,2]-rate[:,3],good)
        report('rank',100*((gain[0]>0)*keep).sum(1)/count.clip(1),good)
        report('rank33_AP',outcome.mean(0)[:,0],mask)
with open(HERE/'summary.csv','w',newline='') as f:
    out=csv.writer(f);out.writerow('split group metric n mean lo hi'.split());out.writerows(rows)
