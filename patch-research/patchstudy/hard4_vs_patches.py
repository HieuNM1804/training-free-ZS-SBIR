"""Post-hoc only. All group membership and oracles use labeled AP."""
from pathlib import Path
import numpy as np,csv
r=Path(__file__).resolve().parent
sources=[np.load(r.parent/'records'/(name+'_ap.npz'),allow_pickle=False) for name in ('apfive31','replica80','headkd31')]
rows=[]
for j in '12':
    def col(a,key):return a[j+'ap'][:,a[j+'names'].tolist().index(key)].astype(float)
    a,b,c=sources;fp=col(a,'FP');n=len(fp)
    for v in sources:
        assert np.array_equal(a[j+'y'],v[j+'y']) and np.array_equal(v.get(j+'ids',np.arange(n)),np.arange(n))
        assert abs(col(v,'FP')-fp).mean()<.001
    base=np.maximum.reduce([fp,col(b,'V105'),col(b,'global'),col(c,'q_reverse')])
    def best(key):return np.stack([col(a,key+str(i)) for i in range(1,6)]).max(0)
    p=best('top');ctrl=best('rotate');hard=base<50
    assert sum(hard)==[2920,2989][int(j)-1] and abs(base.mean()-[75.224964,73.957516][int(j)-1])<.001
    gc=np.maximum(base,ctrl);g=np.maximum(base,p)
    _,y=np.unique(a[j+'y'],return_inverse=True);y=y.ravel();k=y.max()+1
    w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    for name,m in [('all',np.ones(n,dtype=bool)),('hard4',hard),('rest',~hard)]:
        d=(g-gc)[m];den=np.bincount(y[m],minlength=k);num=np.bincount(y[m],weights=d,minlength=k)
        ci=np.quantile((w@num)/(w@den),[.025,.975]);assert np.allclose(g[m],np.maximum(p[m],base[m]))
        rows.append([j,name,int(sum(m)),base[m].mean(),g[m].mean(),gc[m].mean(),d.mean(),*ci,int((p[m]>=50).sum()),int((ctrl[m]>=50).sum()),int((p[m]>=80).sum()),int((g[m]-base[m]>10).sum())])
with (r/'hard4_vs_patches.csv').open('x',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow('split subset n oracle4 plus5 plus5rot real_minus_rot lo95 hi95 patch50 rot50 patch80 gain_gt10'.split());w.writerows(rows)
