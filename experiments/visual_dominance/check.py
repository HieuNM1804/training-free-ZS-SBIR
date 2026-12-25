from transfer import d,rd,sha,lock
import numpy as np,json
r=rd(d/'result.json');assert sha((d/'agg.npz').read_bytes())==r['sha'] and rd(d/'lock.json')==lock
z=np.load(d/'agg.npz');n=z['n'];e=z['e'];v=z['z'];assert n.sum()==14179 and v.shape==(300,5,2,3,2)
old=np.load(d.parent/'P141/agg.npz');np.testing.assert_array_equal(old['e'],e)
assert np.isfinite(v).all() and v.min()>-1.e-9
assert np.all(v[:,:,:,2]+1.e-8>=old['z'][:,:,:,2])
assert np.all(v[:,:,:,2]<=v[:,:,:,0]+1.e-8)
a=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,size=10000),1-np.eye(25)])
w=100*a[:,e[:,0]]*a[:,e[:,1]]/(a@n)[:,None]
def ci(t):
 x=w@t.mean(-1);return [float(y) for y in [x[0],*np.quantile(x[1:-25],[.025,.975]),x[-25:].min(),x[-25:].max(),*t.sum(0)*100/n.sum()]]
out={};good=lambda t:min(t[1],t[3],t[5],t[6])>0
for k,key in enumerate(('rank','uniform')):
 q=v[:,:,k];g=out[key]={name:{f:ci(q[:,i,j]) for j,f in enumerate(('errors_inc_ties','min','L'))} for i,name in enumerate(('CLIP','FP','NP','Qfix','Pfix'))}
 for j,name in enumerate(['CLIP','NP','Pfix']):g['delta'+name]=ci(q[:,[1,1,3][j],2]-q[:,[0,2,4][j],2])
 print(key,{x:np.round(y['L'][:3] if isinstance(y,dict) else y[:3],5).tolist() for x,y in g.items()})
out['gates']={k:(bool(max(out['uniform']['deltaCLIP'][i] for i in [2,4,5,6])<0) if k=='CLIP' else good(out['uniform']['delta'+k])) for k in ('CLIP','NP','Pfix')};print(out['gates']);(d/'decision.json').write_text(json.dumps(out,indent=2))
