from audit import *
H=['288bc44b1d9cff8414ee3ef5ce15390a6f737a6c9f1be6c68dc34e68e2ee15a2','fdd939eb1cd0dc70e174d7d8680bcedf6249dc9c6bf9e0713b1566ab588ea92d']
V=np.empty((83,16,2,3,3));N=np.empty((83,16,2));rows=[['outcome','group','contrast','n','mean','lo','hi','wins','classes']]
for k in range(2):
 p=A/f'p750fix{k}.npz';assert sha(p)==H[k];z=np.load(p);s=np.load(f'p749{k}.npz');u=np.load(f'p749eval{k}.npz');I=z['ids'];assert np.array_equal(I,u['ids']) and np.array_equal(z['hashes'],u['hashes']);err=abs(z['v'][:,0,0]-u['ap']);print(k,'replay',err.max());assert err.max()<1e-6 and np.allclose(z['negH'],s['v'][:,2],atol=1e-5)
 V[I]=100*z['v'].reshape(-1,16,2,3,3);N[I]=z['negH'].reshape(-1,16,2)
assert np.isfinite(V).all() and np.allclose(V[...,0],(15*V[...,1]+V[...,2])/16)
c=np.arange(83)[:,None].repeat(16,1);d=(V[:,:,1]-V[:,:,0])*np.sign(N[:,:,1]-N[:,:,0])[...,None,None];gap=abs(d[:,:,0,0])>20;assert gap.sum()==513
for j,t in enumerate(('ap','peer','own')):
 b,x,cos=d[:,:,:,j].transpose(2,0,1);rank=(b+x)/2;shape=(b-x)/2;assert np.allclose(rank+shape,b)
 for label,mask in [('all',c>=0),('gap20',gap)]:
  for name,v in [('raw',b),('rank',rank),('shape',shape),('rank_minus_shape',x),('cosine',cos),('win_cos',50*(1+np.sign(cos)))]:
   r=[t,label,name,int(mask.sum()),*ci(v[mask],c[mask])[:5]];rows.append(r)
   if label=='all' or t=='ap':print(*r[:4],np.round(r[4:7],3))
table(A/'results750.csv',rows)
