"""Post-hoc analysis of saved AP only. No inference or re-ranking."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
root=Path(__file__).resolve().parent
src=root.parent/'records/apfive31_ap.npz'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((root.parent/'apfive31.audit.json').read_text(encoding='utf-8-sig'))['sha256']
ens={(r['split'],r['method']):r for r in csv.DictReader((root/'ensemble49.csv').open())}
rows=[]
with np.load(src,allow_pickle=False) as data:
 for j,n in [('1',14179),('2',12694)]:
    assert list(data[j+'names'][:6])==['FP']+['top'+str(k) for k in range(1,6)]
    x=data[j+'ap'][:,:6].astype(float);fp=x[:,0];p=x[:,1:];ids=np.arange(n)
    assert x.shape==(n,6) and np.isfinite(x).all()
    _,y=np.unique(data[j+'y'],return_inverse=True);y=y.ravel();m=np.bincount(y);k=len(m)
    best=x.max(1)-fp;hard=fp<50
    r=p.copy();r[ids,r.argmax(1)]=-np.inf
    second=np.maximum(r.max(1),fp)-fp
    assert np.allclose(second,np.maximum(np.sort(p,axis=1)[:,-2]-fp,0))
    cls=np.array([x[y==i].sum(0).argmax() for i in range(k)])
    e=ens[j,'FP+att5_max'];gate=float(e['gain']);base=float(ens[j,'FP']['mAP'])
    assert abs(base-fp.mean())<.001 and abs(float(e['mAP'])-float(e['loss'])-base-gate)<1e-6
    wins=(p>fp[:,None]).sum(1)
    minority=(wins==1)|(wins==2)
    assert np.allclose(best[minority].sum(),np.bincount(wins,weights=best,minlength=6)[1:3].sum())
    row=dict(split=j,n=n,classes=k,FP=fp.mean(),FP_max5_switch_oracle=base+gate,
       fixed_choice_per_class=x[ids,cls[y]].mean(),per_sketch_oracle=x.max(1).mean(),
       drop_one_best_per_sketch=fp.mean()+second.mean(),fraction_gain_lost=(best-second).sum()/best.sum(),
       n_below50=hard.sum(),gain_from_below50=best[hard].sum()/n,gain_from_others=best[~hard].sum()/n,
       below50_share=best[hard].sum()/best.sum(),one_or_two_wins=minority.sum(),
       minority_share=best[minority].sum()/best.sum(),minority_gain=best[minority].sum()/n,
       majority_gain=best[wins>=3].sum()/n)
    assert abs(row['minority_gain']+row['majority_gain']-best.mean())<1e-8
    assert abs(row['gain_from_below50']+row['gain_from_others']-best.mean())<1e-8
    rows.append(row)
with (root/'selection_budget.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
