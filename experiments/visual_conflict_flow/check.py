from transfer import d,rd,sha,lock
import numpy as np,json
r=rd(d/'result.json');assert sha((d/'agg.npz').read_bytes())==r['sha'] and rd(d/'lock.json')==lock
z=np.load(d/'agg.npz');e=z['e'];n=z['n'];v=z['z'];assert e.shape==(300,2) and v.shape==(300,2,2,5,6,2) and n.sum()==14179
old=np.load(d.parent/'P136/agg.npz');np.testing.assert_array_equal(old['e'],e)
for k,j,m in [(0,0,0),(1,1,3),(2,0,3)]:np.testing.assert_allclose(v[:,:,0,j,m],old['z'][:,:,k],atol=1e-8)
assert (v[:,1,:,:,2]+v[:,1,:,:,4]<=v[:,1,:,:,3]+1e-8).all()
rng=np.random.default_rng(42);draw=rng.multinomial(25,[.04]*25,size=10000)
a=np.vstack([np.ones(25),draw,1-np.eye(25)]);w=a[:,e[:,0]]*a[:,e[:,1]];w*=100/(a@n)[:,None]
def ci(u):
 x=w@u.mean(1);return [x[0],*np.quantile(x[1:-25],[.025,.975]),x[-25:].min(),x[-25:].max(),*np.sum(u,axis=0)*100/n.sum()]
res={}
for t,tag in enumerate(['strict','kd']):
 out=res[tag]={}
 for j,k in enumerate(['CLIP_FP','CLIP_NP','NP_Qfix','NP_Pfix','NP_FP']):
  b,c,l,f,g,o=v[:,1,t,j].transpose(1,0,2)
  x=out[k]={m:ci(arr) for m,arr in dict(old=b,keep=c,reweighted=l,after=f,new_only=g,old_new_w=o,remove=c-b,weight=l-c,add=f-l,cross=f-l-g,H1=f-b,H2=f-2*l,H3=g-l+c).items()}
  print(tag,k,dict((m,np.round(x[m][:3],4).tolist()) for m in ['old','remove','weight','add','new_only','cross','H1','H2','H3']))
 x=v[:,1,t];out['QminusP']=ci(x[:,2,3]-x[:,3,3]);out['gates']={h:bool(min(out['CLIP_FP'][h][i] for i in [1,5,6])>0) for h in ['H1','H2','H3']};print(out['gates'])
(d/'decision.json').write_text(json.dumps(res,indent=2))
