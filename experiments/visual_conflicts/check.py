from transfer import d,rd,sha,lock
import numpy as np,json
r=rd(d/'result.json');assert sha((d/'agg.npz').read_bytes())==r['sha'] and rd(d/'lock.json')==lock
z=np.load(d/'agg.npz');e=z['e'];n=z['n'];v=z['z'];assert e.shape==(300,2) and v.shape==(300,2,10,2) and n.sum()==14179
rng=np.random.default_rng(42);draw=rng.multinomial(25,[.04]*25,size=10000)
flat=np.vstack([np.ones(25),draw,1-np.eye(25)]);w=flat[:,e[:,0]]*flat[:,e[:,1]]
def ci(u):return [u[0],*np.quantile(u[1:-25],[.025,.975]),u[-25:].min(),u[-25:].max()]
a=100*v.mean(-1);L=(w@a[:,1])/(w@a[:,0])*100
res={}
for j,k in enumerate(['CLIP','NP','FP','CLIP_FP','NP_Qfix','NP_Pfix','NP_FP']):
 half=100*v[:,1,j].sum(0)/v[:,0,j].sum(0)
 t=dict(bound=ci(L[:,j]),half=half.tolist(),mass=a[:,0,j].sum()/n.sum(),excluded=a[:,1,j].sum()/n.sum())
 if j<3:
  t.update(tie=a[:,0,7+j].sum()/n.sum(),KD=100*(1-z['ap'][[0,2,1][j]]))
  assert abs(t['mass']-t['KD'])<1
 res[k]=t;print(k,{h:np.round(u,5).tolist() for h,u in t.items()})
res['FP_minus_CLIP']=ci(L[:,2]-L[:,0]);res['gates']=dict(H1=bool(min(res['CLIP_FP']['half']+[res['CLIP_FP']['bound'][1]])>5),H2=bool(res['FP_minus_CLIP'][1]>0));print(res['FP_minus_CLIP'],res['gates']);(d/'decision.json').write_text(json.dumps(res,indent=2))
