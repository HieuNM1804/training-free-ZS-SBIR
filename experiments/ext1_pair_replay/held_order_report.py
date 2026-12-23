from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'omission-plan.md')=='ef6feb4058d6219ed85d85bc61fec6143817220d1a80ed41383559b00baed5ac'
a=np.load(d/'omission.npz');b=np.load(d/'single_ray.npz');x=a['x'].astype(float);z=b['x']*100;y=np.load(d/'word_collision.npz')['y'];I=np.arange(len(y))
assert a['cache']==b['cache'] and a['code']==sha(p.with_name('omission.py')) and x.shape==(14179,4,49) and np.isfinite(x).all() and a['err']<1e-8
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v,h=y>=0):
 n=np.bincount(y[h],minlength=25);t=np.bincount(y[h],v[h],minlength=25);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(key,n.sum(),'%.6f [%.6f %.6f] %d/%d'%(v[h].mean(),*ci,(t>0).sum(),(n>0).sum()))
R,A,E,L=x.transpose(1,0,2);L=L*100;C=np.load(d/'ray_angle.npz')['x'][:,49:];fix=z[:,49:98];ap=z[:,147:196]
assert sha(d/'self_pull-plan.md')=='df6b28e5a8440d4806245632030739dc7946b7e257e4af1ea350334733b8cdf9'
g=np.load(d/'self_pull.npz');K=g['x'];assert g['code']==sha(p.with_name('self_pull.py')) and g['cache']==a['cache'] and g['err']<1e-5
N=K.diagonal(axis1=1,axis2=2).astype(float);m=K.sum(2,dtype=float);q=np.sqrt(N);print(g['gpu'],g['err'],np.max(abs(m/q-C)));assert abs(m/q-C).max()<1e-5
D=(m-N)/q/np.sqrt(1-2*m+N);show('own out',ap[I,D.argmax(1)]);show('own out - F',ap[I,D.argmax(1)]-z[:,197])
i,j=np.triu_indices(49,k=1);r,u=np.where((abs(fix[:,i]-fix[:,j])<=.1)&(E[:,i]>0)&(E[:,j]>0));l,g=i[u],j[u];diff=lambda t:t[r,l]-t[r,g];s=np.sign(diff(A));k=K[r,l,g].astype(float)
T=np.sqrt(1-2*m[r,l]-2*m[r,g]+N[r,l]+N[r,g]+2*k)
G=((m[r,l]-N[r,l]-k)/q[r,l]-(m[r,g]-N[r,g]-k)/q[r,g])/T
assert sha(d/'held_order-plan.md')=='45c385cf245dd6ffa23cf205630b541922d37cf8b6e3c7bc7e003a7b77200fbd'
def measure(k):
 n=k.diagonal(axis1=1,axis2=2);q=np.sqrt(n);m=k.sum(2);F=m/q
 i=np.arange(49)[:,None];j,h=np.triu_indices(49,1);j,h=[np.array([v[(j!=a)&(h!=a)] for a in range(49)]) for v in [j,h]]
 a,b,c=k[:,i,j],k[:,i,h],k[:,j,h];t=a/q[:,j]-b/q[:,h];p0=F[:,j]-F[:,h]
 p1=p0-t-q[:,j]+q[:,h]+c*(1/q[:,h]-1/q[:,j]);norm=np.sqrt(m.sum(1)[:,None,None]-(2*m-n)[:,i]-(2*m-n)[:,j]-(2*m-n)[:,h]+2*(a+b+c))
 cs=(m[:,i]-n[:,i]-a-b)/q[:,i]/norm
 return np.stack([(np.sign(t)*np.sign(u)).mean(2) for u in (p1,p0)]+[1-2*np.arccos(cs.clip(-1,1)).mean(2)/np.pi],1)
O=np.concatenate([measure(K[b:b+32].astype(float)) for b in range(0,len(y),32)])
for k0 in [0,39]:
 M=K[0].astype(float);X=M/q[0,:,None];js,ks=np.triu_indices(49,1);a0=(js!=k0)&(ks!=k0);js=js[a0];ks=ks[a0];proj=(X[js]-X[ks]);proj[np.arange(len(js)),js]=0;proj[np.arange(len(js)),ks]=0;proj[:,k0]=0
 np.testing.assert_allclose(O[0,0,k0],(np.sign(proj.sum(1))*np.sign(X[js,k0]-X[ks,k0])).mean())
mask=abs(G)<=.01;n=np.bincount(r,mask,minlength=len(y));h=n>0;res=[]
for label,u in zip(['held','F','angle'],O.transpose(1,0,2)):
 w0=np.sign(diff(u))*mask
 avg=lambda t:np.bincount(r,w0*diff(t),minlength=len(y))/np.maximum(n,1)
 show(label+' max',ap[I,u.argmax(1)]);show(label+' saving',avg(-L),h);show(label+' AP',avg(ap),h);res.append(avg(-L))
for v in res[1:]:show('held minus control',res[0]-v,h)