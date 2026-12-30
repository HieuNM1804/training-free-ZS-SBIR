from pathlib import Path
import numpy as np,torch as t,hashlib,sys,time
import torch.nn.functional as F
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
tag='1039b' if k==0 else '1039'
a=np.load('p1032.npz');b=np.load(f'p{tag}.npz');p=np.load('labels.npz')['p'];N=len(p);y=b['y'];M=N+len(y)
assert sha(f'scores{tag}.npy')==str(b['scores']) and sha(f'mu{tag}.bin')==str(b['mu']) and sha(f'R{tag}.bin')==str(b['patchhash'])
S=np.load(f'scores{tag}.npy');err=[abs(S-np.load('scores1032.npy')).max(),abs(b['ap']-a['ap']).max()];assert max(err)<1e-5
Z=np.memmap(f'R{tag}.bin',mode='c',dtype='<f2').reshape(M,49,768);old=np.memmap('patch1032.bin',mode='c',dtype='<f2').reshape(M,4,49,768)
assert np.array_equal(old[:,3],Z);print('verified',err)
meta=t.from_numpy(np.fromfile(f'mu{tag}.bin','<f4').reshape(M,2636)).cuda();mean=F.normalize(meta[:,:768]);final=F.normalize(meta[:,-512:]);assert (meta[:,1536:-512].reshape(-1,12,49).sum(2)-1).abs().max()<1e-5
R=[];X=[]
for i,(s,c)in enumerate(zip(S,y)):
 z=((t.from_numpy(s)+1)*.5).topk(200).indices.numpy();z=z[p[z]!=c];v=np.where(p==c)[0]
 l=np.log(s.astype(float));u=(mean[:N]@mean[N+i]).cpu().numpy();f=(final[:N]@final[N+i]).cpu().numpy()
 D=np.stack([l,u,f],1);d=(D[v,None]-D[z])/np.array([.05,.005,.005]);j=np.where((abs(d)<=1).all(2),(d*d).sum(2),np.inf).argmin(0);ok=(abs(d)<=1).all(2).any(0);g=v[j[ok]]
 R.extend([[i,r,h]for r,h in zip(g,z[ok])]);X.extend(D[g]-D[z[ok]])
R=np.asarray(R,dtype=np.int64);X=np.asarray(X);print('matched',len(R));assert R.ndim==2
V=t.from_numpy(Z).cuda().float().reshape(M,49,12,64);mu=meta[:,:768].reshape(-1,12,64);delta=mu-meta[:,768:1536].reshape(-1,12,64)
def rotate(a):
 z=a.reshape(-1,12,32,2);return t.stack([-z[...,1],z[...,0]],-1).flatten(2)
res=[];agg=[]
for axis in (None,mu,rotate(mu),delta,rotate(delta)):
 if axis is None:U=V.flatten(2)
 else:
  ax=F.normalize(axis,dim=-1)[:,None];U=(V-(V*ax).sum(-1,keepdim=True)*ax).flatten(2)
 D=t.cat([((x@x.transpose(1,2)).square().sum((1,2))).sqrt()for x in U.split(128)]);assert D.min()>0
 L=[]
 for z in t.tensor(R,device='cuda').split(128):
  q=N+z[:,0];h=z[:,1:];K=(U[h]@U[q,None].transpose(-2,-1)).square().sum((-1,-2))/(D[h]*D[q,None]);L.append(K.cpu().numpy())
 res.append(np.concatenate(L));agg.append((D[:N].mean().item(),D[N:].mean().item()))
G=np.stack(res,-1);base=np.load('cov1034.npy');er=abs(G[:,:,0]-base[R[:,0,None],R[:,1:]]).max();assert er<1e-5
win=.5+.5*np.sign(G[:,0]-G[:,1]);out=np.zeros((len(y),3,9))
for j,sel in enumerate([np.ones(len(R),bool),X[:,0]<0,X[:,0]>0]):
 np.add.at(out[:,j],R[sel,0],np.column_stack([np.ones(len(R)),win,X])[sel])
np.savez_compressed('p1040.npz',idx=b['idx'],y=y,out=out,err=[*err,er],agg=agg,code=sha(__file__),ref=sha(f'p{tag}.npz'),elapsed=time.time()-start);print('done')
