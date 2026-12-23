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
stats=[]
for title,gap in [('F',diff(C)),('own',diff(D)),('both',G)]:
 mask=abs(gap)<=.01;n=np.bincount(r,mask,minlength=len(y));h=n>0;print(title,mask.sum())
 avg=lambda v:np.bincount(r,mask*v,minlength=len(y))/np.maximum(n,1)
 vals=[avg(s*(diff(C)-G)),avg(-s*diff(L)),avg(s*diff(ap)),avg(-np.sign(G)*diff(L)),avg(np.sign(G)*diff(ap))]
 for name,v0 in zip(['pull','cost saving','AP','rest saving','rest AP'],vals):show(name,v0,h)
 stats.append((h,vals))
base,v0=stats[0]
for h,vals in stats[1:]:
 show('pull old',v0[0],base&h);show('saving diff',vals[1]-v0[1],base&h);show('AP diff',vals[2]-v0[2],base&h)