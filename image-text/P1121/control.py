from pathlib import Path
from io import BytesIO
import numpy as np,csv,hashlib,json,zipfile
D=Path(__file__).resolve().parent
R=D.parent
rows=[]
cls=list(range(4,14))+[28,14,29,15,0]
patch=list(range(16,28))
edges=[(x,y) for seq in (cls,patch) for x,y in zip(seq,seq[1:])]

def report(family,ids,values):
    assert np.isfinite(values).all() and values.shape==(len(ids),30)
    names=list(modes)+[modes[x]+'->'+modes[y] for x,y in edges]
    x=np.column_stack([values]+[values[:,b]-values[:,a] for a,b in edges])
    counts=np.bincount(Y[ids],minlength=C)
    sums=np.zeros((C,x.shape[1]));np.add.at(sums,Y[ids],x)
    total=W@counts;valid=total>0
    stats=(W[valid]@sums)/total[valid,None];avg=x.mean(0)
    margin=np.quantile(np.abs(stats-avg).max(1),.975)
    lo,hi=np.percentile(stats,[2.5,97.5],axis=0)
    for j,label in enumerate(names):
        rows.append((i,family,len(ids),int((counts>0).sum()),label,avg[j],avg[j]-margin,avg[j]+margin,lo[j],hi[j]))
    record[family+'_ids']=c['idx'][ids];record[family]=values

for i in (1,2):
    b=np.load(R/f'P1095/words{i}.npz');c=np.load(R/f'P1111/words{i}.npz')
    g=np.load(R/f'P1120/mean{i}.npz');Y=c['y'];w=c['w'];N=len(Y);C=len(w);fold=b['fold'];record={}
    W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
    with zipfile.ZipFile(R/f'P1095/ph1095a-{i}.zip') as arc:
        h=f'split{i}/{N:05}';s=arc.read(h+'.npz')
        assert hashlib.sha256(s).hexdigest()==json.loads(arc.read(h+'.json'))['sha']
        raw=np.load(BytesIO(s));modes=raw['modes'].tolist()
    assert modes[:4]==['CLIP','FP','AR','P376'] and [modes[j] for j in cls[-6:]]==['cls10','preMLP11','cls11','preMLP12','cls12','CLIP']
    for key in ('idx','src'):
        np.testing.assert_array_equal(b[key],c[key]);np.testing.assert_array_equal(raw[key],c[key])
    assert b['err'].max()<2e-6 and len(np.unique(c['src']))==N
    V=np.where(w>=0,c['sketch'][:,2],-np.inf);F=V.argmax(1)
    V[np.arange(N),Y]=-np.inf;K=V.argmax(1)
    assert ((V==V.max(1,keepdims=True)).sum(1)==1).all()
    E=100-b['auc'].astype(float);avg=E.mean(0)
    for kind in ['strict','loose']:
        kept=[];raw=[];specific=[];pairs=[]
        for n in np.flatnonzero((w[Y]>=0)&(Y!=F)):
            valid=(fold==fold[n])&(Y==Y[n])&(F==Y)
            if kind=='strict':valid&=(K==K[n])
            js=np.flatnonzero(valid)
            if not len(js):continue
            Q=E[fold[n]];k=K[n];other=(w>=0)&(np.arange(C)!=k)&(np.arange(C)!=Y[n])
            delta=Q[n]-Q[js].mean(0);raw.append(delta[k]);specific.append(delta[k]-delta[other].mean(0))
            kept.append(n);pairs.extend((n,j,k)for j in js)
        report(kind,np.array(kept),np.array(raw))
        report(kind+'_specific',np.array(kept),np.array(specific))
        record[kind+'_pairs']=pairs
    np.savez_compressed(D/f'control{i}.npz',**record,modes=modes)
with (D/'control.csv').open('w',newline='') as f:
    t=csv.writer(f);t.writerow('split group n classes probe mean simultaneous_lo simultaneous_hi paired_lo paired_hi'.split());t.writerows(rows)
