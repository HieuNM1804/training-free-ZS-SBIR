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
    ids=np.flatnonzero(np.isin(c['idx'],g['idx']));np.testing.assert_array_equal(c['idx'][ids],g['idx'])
    ctrl=[]
    for n in ids:
        links=g['links'][g['links'][:,0]==n];assert len(links)>0 and (links[:,2]==K[n]).all() and K[n]==F[n] and F[n]!=Y[n]
        ctrl.append(avg[n,links[:,3]].mean(0))
    ctrl=np.stack(ctrl);own=avg[ids,K[ids]]
    np.testing.assert_allclose(np.c_[own[:,:2],ctrl[:,:2]],g['values'][:,:4],atol=1e-6)
    report('triplet',ids,own-ctrl);report('rival',ids,own);report('matched',ids,ctrl)
    for group,m in [('all',w[Y]>=0),('miss',(w[Y]>=0)&(Y!=F))]:
        ids=np.flatnonzero(m);report(group+'_rival',ids,avg[ids,K[ids]])
        kept=[];diff=[]
        for n in ids:
            sib=ids[(fold[ids]==fold[n])&(Y[ids]==Y[n])&(ids!=n)]
            if len(sib)==0:continue
            T=E[fold[n],n];kept.append(n);diff.append(T[K[n]]-T[K[sib]].mean(0))
        report(group+'_sibling',np.array(kept),np.stack(diff))
    np.savez_compressed(D/f'queries{i}.npz',**record,modes=modes)
with (D/'summary.csv').open('w',newline='') as f:
    t=csv.writer(f);t.writerow('split group n classes probe mean simultaneous_lo simultaneous_hi paired_lo paired_hi'.split());t.writerows(rows)
for g in ('triplet','rival','miss_rival','all_sibling','miss_sibling'):
    print(g)
    for i in (1,2):
        f=[z for z in rows if z[0]==i and z[1]==g];u=50 if 'rival' in g else 0
        print(i,f[0][2],[(z[4],round(z[5],2),round(z[6],2)) for z in f if z[4] in ('cls09','cls10','cls11','cls12','preMLP11','preMLP12','CLIP','FP','patch09','patch10','patch11','patch12')]);print('positive',[z[4]for z in f if z[6]>(0 if '->' in z[4] else u)])
