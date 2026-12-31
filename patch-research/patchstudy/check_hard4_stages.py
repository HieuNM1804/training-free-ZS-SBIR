"""Threshold sensitivity on frozen AP arrays. Source groups and choices are label oracles."""
from pathlib import Path
import csv, numpy as np
root=Path(__file__).resolve().parent
old=list(csv.DictReader((root/'hard4_stages.csv').open()))
a,b,c,d=[np.load(root.parent/'records'/(f+'_ap.npz'),allow_pickle=False) for f in ('apfive31','replica80','headkd31','cap9all')]
rows=[]
for j in '12':
    def col(z,key):return z[j+'ap'][:,list(z[j+'names']).index(key)].astype(float)
    fp=col(a,'FP')
    for z in (a,b,c,d):
        assert np.array_equal(z[j+'y'],a[j+'y']) and np.abs(col(z,'FP')-fp).mean()<.001
        if j+'ids' in z:assert np.array_equal(z[j+'ids'],np.arange(len(fp)))
    g=np.maximum.reduce([fp,col(b,'V105'),col(b,'global'),col(c,'q_reverse')]);hard=g<50
    early=np.maximum(g,d[j+'ap'][:,1:].max(1));p=a[j+'ap'][:,1:6].max(1);r=a[j+'ap'][:,11:16].max(1)
    pre=col(d,'p_a10');post=col(d,'p_m10')
    for tag,m in [('all',np.ones_like(hard)),('hard4',hard)]:
        v=next(o for o in old if o['split']==j and o['group']==tag)
        for name,x in [('photo_pre10',pre),('photo_post10',post),('delta',post-pre),('base4',g),('add5',np.maximum(g,p)),('add12early',early),('add_both',np.maximum(early,p)),('add_early_rot',np.maximum(early,r))]:
            assert abs(float(v[name])-x[m].mean())<1.e-6
    base=np.maximum(early,g)
    for t in [40,50,60,70,80]:
        at_risk=hard&(base<t);hit=at_risk&(p>=t);sham=at_risk&(r>=t)
        rows.append([j,t,int(hard.sum()),int(at_risk.sum()),int(hit.sum()),int(sham.sum())]);print(rows[-1])
        if t==50:assert int(v['patch50_only'])==hit.sum()
    print(j,'delta oracle above early + four',np.maximum(p-base,0).mean(),np.maximum(r-base,0).mean())
with (root/'hard4_thresholds.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('split threshold hard4_below50 still_below true5_cross rotate5_cross'.split());w.writerows(rows)
