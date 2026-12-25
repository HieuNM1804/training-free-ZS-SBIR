from transfer import d,rd,sha,lock
import numpy as np,json
meta=rd(d/'result.json');assert sha((d/'agg.npz').read_bytes())==meta['sha'];assert rd(d/'lock.json')==lock
with np.load(d/'agg.npz') as z: n=z['n'];s=100*z['s'];ap=z['ap'];assert n.sum()==14179 and len(n)==25
np.testing.assert_allclose(ap*100,[30.16071,69.158985,63.73882,66.870,66.661],atol=.001)
assert abs(meta['mass']+ap[0]-1)<1e-6
b=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
def ci(t):
 x=b@t/(b@n);l=(t.sum()-t)/(n.sum()-n)
 return [float(t.sum()/n.sum()),*np.quantile(x,[.025,.975]).tolist(),int((t>0).sum()),float(l.min()),float(l.max())]
a={};gates={}
for j,k in enumerate(['nearest','uniform']):
 v=s[:,j];names='fix break flip double cross jointly_correct tie cross_strict joint_strict margin'.split();effects=a[k]={}
 for tag,arr in [('Qfix',v[:,:,0]),('Pfix',v[:,:,1]),('FP',v[:,:,2]),('QminusP',v[:,:,0]-v[:,:,1])]:
  h={name:ci(arr[:,0,i]) for i,name in enumerate(names)};effects[tag]=h
  h['wrong_class']=ci(arr[:,1,4]);h['excess']=ci(arr[:,0,4]-arr[:,1,4])
  for name in ['cross','jointly_correct']+(['excess'] if tag=='QminusP' else []):
   if tag in ('Qfix','QminusP'):gates[f'{k}_{tag}_{name}']=h[name][1]>0
  print(k,tag,*(x+str(np.round(h[x][:3],4)) for x in ('cross','jointly_correct','excess')))
print(ap*100,meta,gates);(d/'decision.json').write_text(json.dumps(dict(effects=a,gates=gates,pass_all=all(gates.values()),ap=ap.tolist()),indent=2))
