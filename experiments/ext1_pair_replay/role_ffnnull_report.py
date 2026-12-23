from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_ffnnull-plan.md')=='04e8caae3053245ded57b6c8f13148c680d19123b7198a38a1c35c5da64ba0a3'
f=np.load(d/'role_ffnnull.npz');r=np.load(d/'native_support.npz');a=f['a']
assert f['code']==sha(p.with_name('role_ffnnull.py')) and f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck']
assert a.shape==(15,2,2,2,25,25) and np.isfinite(a).all() and a.min()>=0 and a.max()<1.00001 and max(f['err'])<1e-8
print(f['gpu'],sha(d/'role_ffnnull.npz'),f['err'],f['sv'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
i,j=np.triu_indices(25,1);W=w[:,i]*w[:,j];W=W/W.sum(1)[:,None]
A=100*a;X=A[:,:,0].diagonal(axis1=-2,axis2=-1);D=(A[:,:,1][...,i,j]+A[:,:,1][...,j,i])/2
assert D.shape==(15,2,2,300) and np.allclose(D.mean(-1),(A[:,:,1].sum((-1,-2))-A[:,:,1].diagonal(axis1=-2,axis2=-1).sum(-1))/600)
Y=np.einsum('xy,abcy->abcx',w/25,X);Z=np.einsum('xy,abcy->abcx',W,D)
print('raw,unit each single,source mean then independent class')
for name,y,z in zip(f['tags'],Y,Z):print(name,np.round(y[:,:,0].flatten(),5),np.round(z[:,:,0].flatten(),5))
for k in [0,6]:
 for j in [1,2,3,4,5,12-k,13-k,14-k]:
  v=Y[k]-Y[k+j];print(f['tags'][k],'-',f['tags'][k+j],np.round(np.stack([v[:,:,0],*np.quantile(v[:,:,1:],[.025,.975],axis=-1)],-1).reshape(4,3),4).tolist())
 for tag,v in [('src',Y),('class',Z)]:print(tag,f['tags'][k],np.round(np.quantile(v[k,:,:,1:],[.025,.975],axis=-1),5).flatten())

for name,V in [('source',Y),('across',Z)]:
 for i,j in [(12,13),(12,14),(13,14)]:
  v=V[i]-V[j];print(name,f['tags'][i],f['tags'][j],np.round(np.stack([v[:,:,0],*np.quantile(v[:,:,1:],[.025,.975],axis=-1)],-1).reshape(4,3),4).tolist())
