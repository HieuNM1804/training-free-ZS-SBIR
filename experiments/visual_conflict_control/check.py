from transfer import d,rd,sha,lock
import numpy as np,json
assert rd(d/'lock-b.json')==lock and rd(d/'result.json')['sha']==sha((d/'agg.npz').read_bytes())
z=np.load(d/'agg.npz');e=z['e'];n=z['n'];v=z['z'];assert v.shape==(300,4,4,3,2)
old=np.load(d.parent/'P137/agg.npz');np.testing.assert_array_equal(e,old['e'])
for j in range(2):np.testing.assert_allclose(v[:,0,j],old['z'][:,1,0,j][:,[2,4,3]],atol=1e-8)
A=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,size=10000),1-np.eye(25)])
w=A[:,e[:,0]]*A[:,e[:,1]]*100/(A@n)[:,None]
def ci(u):
 x=w@u.mean(1);return [x[0],*np.quantile(x[1:-25],[.025,.975]),x[-25:].min(),x[-25:].max(),*np.sum(u,axis=0)*100/n.sum()]
t=v[:,:,:,2]-v[:,:,:,0]-v[:,:,:,1];assert t.min()>-1e-8
a,b,c,l=t.transpose(1,0,2,3);f=a-b-c+l
res={k:{s:ci(x[:,j]) for s,x in dict(both=a,p=b,n=c,none=l,gp=a-b,gn=a-c,gnone=a-l,interaction=f).items()} for j,k in enumerate(['FP','NP','Qfix','Pfix'])}
res['H2']=ci(f[:,0]-f[:,1]);good=lambda h:min(h[1],h[3],h[5],h[6])>0
res['passed']=[bool(all(good(res['FP'][k]) for k in ('gp','gn','gnone','interaction'))),bool(good(res['H2']))];print(res['FP'],res['H2'],res['passed']);(d/'decision.json').write_text(json.dumps(res,indent=2))
