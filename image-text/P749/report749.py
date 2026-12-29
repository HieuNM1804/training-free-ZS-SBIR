from audit import *
H=['2db4570330331424903bcfb2e2b25d4e77c50d11e64869eaabff9b9fc186eb4f','e3c2161ecba80d367ced6cf8242e7cec14215a4b4060d3969e3e89fc5069bb39','ea0a9087fab16c8fea61ae801c1d89886a9ee382687b7c39d17bacce5a946de6','6c5d3700af81d595cc47dfb3dc918895da435e701e57f95014bf3bed70ebd81f']
V=np.empty((83,16,2,6));Y=np.empty((83,16,2,3));rows=[['outcome','group','predictor','n','mean','lo','hi','wins','classes']]
for k in range(2):
 f=A/f'p749{k}.npz';g=A/f'p749eval{k}.npz';assert sha(f)==H[k] and sha(g)==H[2+k];s=np.load(f);z=np.load(g);t=np.load(A.parent/f'P724/p724{k}.npz');I=s['ids'];assert np.array_equal(I,z['ids']) and np.array_equal(I,t['ids']) and np.array_equal(z['hashes'],s['hashes'][1:]) and s['err']<5e-5
 V[I]=s['v'].reshape(-1,16,2,6);Y[I]=np.stack([z[n] for n in ('ap','peer','own')],-1).reshape(-1,16,2,3);e=abs(z['ap']-t['ap'][:,0,1]);print(k,s['err'],e.mean(),e.max());assert e.mean()<.0001
assert np.isfinite(V).all() and np.isfinite(Y).all() and np.allclose(Y[...,0],(Y[...,1]*15+Y[...,2])/16)
x=V[:,:,1]-V[:,:,0];d=Y[:,:,1]-Y[:,:,0];c=np.arange(83)[:,None].repeat(16,1)
for j,t in enumerate(('ap','peer','own')):
 for label,mask in [('gap20',abs(d[...,0])>.2),('all',c>=0)]:
  v=50+50*np.sign(d[:,:,j,None]*x);names=['text','image','negentropy','pmax','energyT','energyI'];v=np.concatenate([v,v[:,:,:1]-v[:,:,1:3]],axis=2)
  for name,u in zip(names+['text-image','text-entropy'],v.transpose(2,0,1)):
   r=[t,label,name,int(mask.sum()),*ci(u[mask],c[mask])[:5]];rows.append(r)
   if label=='gap20' or t=='ap':print(*r[:4],np.round(r[4:7],3))
table(A/'results749.csv',rows)
