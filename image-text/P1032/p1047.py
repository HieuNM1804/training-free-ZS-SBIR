from pathlib import Path
import numpy as np,torch as t,hashlib,sys,time
import torch.nn.functional as F
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
prior='1039b' if k==0 else '1039'
tag='1041'
a=np.load('p1032.npz');b=np.load(f'p{tag}.npz');p=np.load('labels.npz')['p'];N=len(p);y=b['y'];M=N+len(y)
assert sha(f'scores{tag}.npy')==str(b['scores']) and sha(f'mu{tag}.bin')==str(b['mu']) and sha(f'R{tag}.bin')==str(b['patchhash'])
S=np.load('scores1041.npy',mmap_mode='c');assert np.array_equal(b['idx'],np.setdiff1d(np.arange(len(a['y'])+len(y)),a['idx']))
Z=np.memmap('R1041.bin',mode='c',dtype='<f2').reshape(M,49,768);old=np.memmap(f'R{prior}.bin',mode='c',dtype='<f2').reshape(-1,49,768)
assert np.array_equal(old[:N],Z[:N]);assert np.array_equal(np.memmap('mu1041.bin',mode='c',dtype='<f4',shape=(N,2636)),np.memmap(f'mu{prior}.bin',mode='c',dtype='<f4',shape=(N,2636)));print('verified gallery');err=[0.,0.]
meta=t.from_numpy(np.fromfile(f'mu{tag}.bin','<f4').reshape(M,2636)).cuda();mean=F.normalize(meta[:,:768]);final=F.normalize(meta[:,-512:]);assert (meta[:,1536:-512].reshape(-1,12,49).sum(2)-1).abs().max()<1e-5
ref=np.load('p1042.npz');assert str(ref['pairs'])==sha('matches1042.npz');d=np.load('matches1042.npz');R=d['R'];X=d['X']
ids,inv=np.unique(np.column_stack([R[:,0]+N,R[:,1:]]),return_inverse=True);reduced=inv.reshape(-1,3);V=t.from_numpy(Z[ids]).cuda().float().reshape(-1,49,12,64);meta=meta[ids];mu=meta[:,:768].reshape(-1,12,64);delta=mu-meta[:,768:1536].reshape(-1,12,64)
def rotate(a):
 z=a.reshape(-1,12,32,2);return t.stack([-z[...,1],z[...,0]],-1).flatten(2)
axis=F.normalize(mu,dim=-1);B=len(V);rng=np.random.default_rng(42)
flips=rng.integers(2,size=(8,12,49)).astype('f8')*2
axes=t.empty((8,B,12,64),device='cuda');print('n',B)
for i in range(0,B,128):
 z=V[i:i+128].transpose(1,2).cpu().numpy().astype('f8');a=axis[i:i+128].cpu().numpy().astype('f8')
 vh=np.linalg.svd(z,full_matrices=False)[2];c=(vh@a[...,None])[...,0]
 ax=a[None]-(flips[:,None]*c[None])[...,None,:].__matmul__(vh[None])[...,0,:]
 axes[:,i:i+len(z)]=t.from_numpy(ax).float().cuda()
 if i%4096==0:print('svd',i,time.time()-start)
res=[];energy=[];align=[]
base=V.flatten(2)
D0=t.cat([((x@x.transpose(1,2)).square().sum((1,2))).sqrt()for x in base.split(128)])
for ax in [axis,F.normalize(rotate(mu),dim=-1),*axes.unbind()]:
 assert (ax.norm(dim=2)-1).abs().max()<1e-5
 align.append((ax*axis).sum(-1).abs().mean().item());pieces=[];r=[]
 for v,w in zip(V.split(192),ax.split(192)):
  a=w[:,None];l=(v*a).sum(-1,keepdim=True);r.append(l.square().sum((1,3))/v.square().sum((1,3)));pieces.append((v-l*a).flatten(2))
 energy.append(t.cat(r).cpu().numpy());U=t.cat(pieces);del pieces
 D=t.cat([((x@x.transpose(1,2)).square().sum((1,2))).sqrt()for x in U.split(128)]);assert D.min()>0
 L=[]
 for z in t.tensor(reduced,device='cuda').split(128):
  q=z[:,0];h=z[:,1:];a=U[h]@base[q,None].transpose(-2,-1);l=(base[h]-U[h])@base[q,None].transpose(-2,-1)
  A=a.square().sum((-1,-2));B2=l.square().sum((-1,-2));C=2*(a*l).sum((-1,-2))
  K=t.stack([(A+(0 if j&1 else B2)+(0 if j&2 else C))/((D if j&4 else D0)[h]*D0[q,None])for j in range(8)],-1)
  K[:,:,7]=A/(D[h]*D0[q,None]);L.append(K.cpu().numpy())
 res.append(np.concatenate(L));del U
G=np.stack(res,-1);assert np.isfinite(G).all();err=abs(G[:,:,0,:]-d['G'][:,:,0,None]).max();assert err<1e-5
G[:,:,0,:]=d['G'][:,:,0,None];W=.5+.5*np.sign(G[:,0]-G[:,1]);out=np.zeros((len(y),3,8,10))
for j,m in enumerate([np.ones(len(R),bool),X[:,0]<0,X[:,0]>0]):np.add.at(out[:,j],R[m,0],W[m])
target=np.load('p1045.npz');assert np.array_equal(target['out'][:,:,1,:],out[:,:,7,:]);print('verified',err)
np.savez_compressed('p1047.npz',idx=b['idx'],y=y,out=out,n=target['n'],err=err,code=sha(__file__),ref=sha('p1045.npz'),elapsed=time.time()-start);print('done')
