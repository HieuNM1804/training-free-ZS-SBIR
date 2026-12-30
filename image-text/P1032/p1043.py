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
def parts(A,B):
 H=A.transpose(1,2)@B.transpose(1,2).transpose(2,3)
 diag=H.square().sum((1,2,3));total=H.sum(1).square().sum((1,2));return t.stack((total,diag,total-diag),1)
res=[]
for axis in (None,mu,rotate(mu)):
 if axis is None:U=V
 else:
  ax=F.normalize(axis,dim=-1)[:,None];U=V-(V*ax).sum(-1,keepdim=True)*ax
 D=t.cat([parts(x,x)for x in U.split(128)]);assert D.min()>0
 L=[]
 for z in t.tensor(reduced,device='cuda').split(128):
  q=z[:,0].repeat_interleave(2);h=z[:,1:].flatten();K=parts(U[q],U[h])/(D[q]*D[h]).sqrt();L.append(K.reshape(-1,2,3).cpu().numpy())
 res.append(np.concatenate(L));del U
G=np.stack(res,-1);err=abs(G[:,:,0]-d['G'][:,:,:3]).max();print('err',err);assert err<1e-5 and np.isfinite(G).all()
W=.5+.5*np.sign(G[:,0]-G[:,1]);out=np.zeros((len(y),3,10))
for j,m in enumerate([np.ones(len(R),bool),X[:,0]<0,X[:,0]>0]):np.add.at(out[:,j],R[m,0],np.column_stack([np.ones(len(R)),W.reshape(len(R),9)])[m])
np.savez_compressed('p1043.npz',idx=b['idx'],y=y,out=out,err=err,code=sha(__file__),ref=sha('p1042.npz'),elapsed=time.time()-start);print('done')
