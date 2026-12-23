"""One-domain-at-a-time path attribution for AP under the frozen other endpoint."""
from pathlib import Path
import numpy as np,hashlib,json
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d.parent/'ext1-visual-error-audit/results/zero.npz';z=np.load(f);r=np.load(d/'readgate.npz')
assert r['code']==sha(here.with_name('readgate.py')) and r['zero']==sha(f)
x=r['x'].astype(float);assert x.shape==(8,14179,5) and np.isfinite(x).all()
np.testing.assert_array_equal(x[3],x[7]); np.testing.assert_allclose(x[3,:,:2],z['ap_p'],rtol=0,atol=1e-6)
y=z['class_id'];boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('GPU',r['gpu'],'AP P100 margin ahead_source source_margin')
for side,arr in zip(['sketch','photo'],np.split(x,2)):
    a,k,v,b=arr
    K=(k-a+b-v)/2;V=(v-a+b-k)/2;I=b+a-v-k
    np.testing.assert_allclose(K+V,b-a,rtol=0,atol=1e-11)
    print(side,'00 10 01 11',np.round(arr.mean(1)*[100,100,1,1,1],6),sep='\n')
    for key,t in [('K',K),('V',V),('interaction',I),('K given V',b-v),('V given K',b-k)]:
        totals=np.stack([np.bincount(y,weights=c) for c in t.T],1)
        ci=np.quantile((boot@totals)/(boot@np.bincount(y))[:,None],[.025,.975],axis=0)
        print(key,'AP',*(f'{u*100:.5f}' for u in [t[:,0].mean(),*ci[:,0]]),'positive',sum(totals[:,0]>0))
        print('margin',*(f'{u:.6f}' for u in [t[:,2].mean(),*ci[:,2]]))

assert sha(d/'readgate.npz')=='2d1fb8ef82b59d2c98738b5329a9728de2f31f9c41f482255b7378e667c95a6d'
prov=d/'provenance';meta=json.loads(f.with_suffix('.json').read_bytes());angles=np.load(d/'angles.npz')
for role,h in zip(['sketch','photo'],r['cache'],strict=True):
    m=json.loads((prov/f'kv-{role}.json').read_bytes())
    assert m['source']==sha(prov/'kv.py.txt') and m['plan']==sha(prov/'kv-protocol.md')
    assert m['sha256']==h and m['role']==role and m['original']['sha256']==angles[role]
    assert m['reference']==meta['tensors'][role] and max(m['errors'].values())==0
    assert m['original']['seen']==0 and m['original']['split']=='sketchy_1'
ap=x[:4,:,0];N=len(y);src=z['source_id'];print('oracle, fixed gallery, NOT a method')
for key,g in [('class',y),('source',src),('query',np.arange(N))]:
    sums=np.stack([np.bincount(g,row) for row in ap]);pick=sums.argmax(0)[g]
    best=ap[pick,np.arange(N)];assert abs(best.sum()-sums.max(0).sum())<1e-8
    total=np.bincount(y,best-ap[3]);ci=np.quantile((boot@total)/(boot@np.bincount(y)),[.025,.975])
    print(key,'mAP gain CI',*(f'{v*100:.5f}' for v in [best.mean(),(best-ap[3]).mean(),*ci]))
print('00/11 sketch margin, fixed gallery using full or split rivals')
print(x[[0,3],:,2].mean(1),np.load(d/'axis.npz')['values'][...,21:,0].mean((0,1,2)))

for label,pair in [('only K',[2,3]),('only V',[1,3]),('both',[0,1,2,3])]:
    best=ap[pair].max(0);gain=best-ap[3];required=(.7139-ap[3].mean())/gain.mean()
    print(label,'oracle mAP, required fraction',round(best.mean()*100,5),round(required,5))
for side,arr in zip(['sketch','photo'],np.split(x,2)):
    a,k,v,b=arr
    for key,t in [('K',b-v),('V',b-k)]:
        score=np.array([np.bincount(y,weights=c)/np.bincount(y) for c in t.T]);assert score.shape==(5,25)
        print(side,key,'classes with margin up / AP down despite margin up / source closer despite AP down',((score[2]>0).sum(),((score[2]>0)&(score[0]<0)).sum(),((score[3]<0)&(score[0]<0)).sum()))
        print('class cor margin / AP',round(np.corrcoef(score[2],score[0])[0,1],5))
        pos=t[:,2]>0;print('frac margin up, AP loss while margin up, AP gain while margin up',np.round([pos.mean(),-100*np.minimum(t[:,0],0)[pos].sum()/N,100*np.maximum(t[:,0],0)[pos].sum()/N],5))
