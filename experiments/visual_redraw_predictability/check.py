import json,numpy as np,hashlib
from pathlib import Path
r=Path('ket-qua/anh-anh/P197');p=r/'agg.npz'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='8bdb1b57e56f2938c475ed6bfe6f43ffb933c3b205dd7a4e341f4589b027219e'
with np.load(p)as z:x,n,m=z['data'],z['n'],z['z']
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)])
ci=lambda a:np.array([a[0],*np.percentile(a[1:],[2.5,97.5])]).round(7).tolist()
assert x.shape==(25,3,4) and tuple(n.sum(0)[:2])==(2499,14179)
u=(w@x[:,0])/(w@x[:,1]);assert np.isfinite(u).all()
cap=(w@n[:,2])/(w@n[:,1]);out={'gain_limit':ci(cap),'percent_flip':[ci(a*100)for a in (w@x[:,2]/25).T],'repeat':[ci(a)for a in u.T],'photo_minus_sketch':ci(u[:,2]-u[:,3])}
checks=dict(H1=min(ci(u[:,0])[1],ci(u[:,1])[1])>0,H2=out['photo_minus_sketch'][1]>0,H5=cap[0]<2.)
for b,tag,h in zip(m,['P154','P157'],['H3','H4']):
 M=np.einsum('ab,bcd->acd',w,b);P=M-M[:,:,1:2]*M[:,1:2,:]/M[:,1:2,1:2]
 def cor(i):return P[:,0,i]/np.sqrt(P[:,0,0]*P[:,i,i])
 k,l=cor(2),cor(3);out[tag]=dict(sketch=ci(k),photo=ci(l),difference=ci(k-l),Psham=ci(cor(4)))
 checks[h]=min(ci(k)[1],ci(k-l)[1])>0
print(out,checks)
f=r/'decision.json';a=json.dumps(dict(checks=checks,results=out),indent=2,allow_nan=False,default=bool).encode()
if f.exists():assert f.read_bytes()==a
else:f.write_bytes(a)
