from pathlib import Path
import json,numpy as np
p=Path(__file__).resolve().parent/'P203'/'segments'
m=json.loads((p/'0/00100.json').read_bytes());i,j=map(m['modes'].index,['Best202','FP']);k=m['pairs'].index([i,j]);fields=m['pair_fields'];A=[]
for f in sorted(p.glob('*/*.npz')):
 with np.load(f) as x:
  A.append(np.column_stack([x['class_ids'],x['ap_all'][:,[i,j]]*100,x['ap200'][:,[i,j]]*100,x['hits200'][:,[i,j]],x['pair_changes'][:,k,:]]))
z=np.vstack(A);assert len(A)==142 and len(z)==14179
c,t,v,t2,v2,ht,hv=z[:,:7].T;c=c.astype(int);assert len(set(c))==25
p=dict(zip(fields,z[:,7:].T));out=p['left200'];inn=p['entered200'];np.testing.assert_array_equal(ht-hv,inn-out)
print('AP',t.mean(),v.mean(),t2.mean(),v2.mean());print('wins', (v>t).sum(),(v2>t2).sum(),(hv>ht).sum(),((v<t)&(v2>t2)).sum(),((v<t)&(out>0)).sum());print('flow',[(k,int(a.sum()))for k,a in p.items()]);print('any',sum(out>0),sum(inn>0),sum((out>0)&(inn>0)),sum((v<t)&(hv>ht)));print('hits',ht.mean(),hv.mean(),out.mean(),inn.mean(),np.minimum(ht+out,200).mean());print('ub',np.maximum(t,v).mean(),np.maximum(t2,v2).mean());w=np.bincount(c);r=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
for n,a in [('switch',np.maximum(v-t,0)),('other',np.maximum(v2-t2,0)),('headroom',np.minimum(out,200-ht)),('visual_only',out)]:
 print(n,a.mean(),np.percentile((r@np.bincount(c,weights=a))/(r@w),[2.5,97.5]))
