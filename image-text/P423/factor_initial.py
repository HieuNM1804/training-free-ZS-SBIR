"""P423. Post-hoc analysis of held-out photo classes only."""
import numpy as np,sys,torch as t
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False);t.manual_seed(42)
k=int(sys.argv[1]);src=Path('/kaggle/working/wrong308a')/str(k)
e=np.load(src/'eval.npz');b=np.load('p422.npz');ix=b['ix'];y=b['y'];g=e['p'];group=b['g'];C=len(e['w']);assert np.array_equal(e['q'][ix],y)
q=np.memmap(src/'posterior_q.bin',dtype='<f4',mode='r',shape=(len(e['q']),32875))
h=t.from_numpy(q[ix]).topk(512).indices[:,:32].numpy();assert np.array_equal(h[:,0],b['h'])
p=t.from_numpy(np.fromfile(src/'posterior_p.bin','<f4').reshape(len(g),32875)).T.contiguous().cuda()
rng=np.random.default_rng(42);split=np.full((C,C),-1,int);out=np.empty((2,2,len(y),32),np.float32)
for c in range(C):
 a=rng.permutation(np.flatnonzero(np.arange(C)!=c));split[c,a]=np.arange(len(a))%2
 J=np.flatnonzero(y==c)
 if not len(J):continue
 ids,rev=np.unique(h[J].flatten(),return_inverse=True);rev=rev.reshape(-1,32)
 for side in [0,1]:
  ip=np.flatnonzero((g==c)&(group==side));ineg=np.flatnonzero((g!=c)&(group==side));G=g[ineg];n=len(ip)
  mix=t.from_numpy((np.eye(C)[G]/np.maximum(1,np.bincount(G,minlength=C))).astype('f8')).cuda()
  def auc(pos,neg):
   pp=pos.sort(1).values.contiguous();nn=neg.contiguous();wins=2*n-t.searchsorted(pp,nn)-t.searchsorted(pp,nn,right=True)
   return (wins.double()@mix/(2*n)).cpu().numpy()
  data=[]
  for r in range(0,len(ids),256):
   z=p[ids[r:r+256]];u,v=z[:,ip],z[:,ineg];a=auc(u,v);data.append(a)
   if r==0:assert np.allclose(a,auc(u.double()*7+1,v.double()*7+1),atol=1e-9,rtol=0)
  a=np.concatenate(data)
  for j in (0,1):out[side,j,J]=a[:,split[c]==j].mean(1)[rev]
assert np.isfinite(out).all() and out.min()>=0 and out.max()<=1
np.savez_compressed('p423.npz',ix=ix,y=y,h=h,group=group,split=split,auc=out);print('done',out.shape,flush=True)
