import torch as t,numpy as np,sys
from torch.nn import functional as F
t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);perm=t.randperm(49);xy=t.cartesian_prod(t.arange(-3,4),t.arange(-3,4)).float().cuda()
X=t.from_numpy(np.memmap('ref.bin',dtype='<f4',mode='c',shape=(83,16,2,53*512+49))[k::2].copy()).cuda()
ids=t.sort(xy.abs(),dim=1).values
G=(ids[:,None]==ids[None,:]).all(-1).float();G/=G.sum(1,keepdim=True)
swap=t.arange(49)
for v in ids.unique(dim=0):
 I=(ids==v).all(1).nonzero().ravel().cpu();swap[I]=I[t.randperm(len(I))]
assert t.equal(ids[swap],ids) and t.allclose(G@G,G)
def score(a,b):
 def parts(u):
  z=u[:,:-49].reshape(-1,53,512);f=z[:,3];L=z[:,4:];w=u[:,-49:];m=F.normalize((w[:,:,None]*L).sum(1));c=F.normalize((L-L.mean(1,keepdim=True)).flatten(1)).view_as(L)
  return f,L,w,m,c
 f,x,u,m,c=parts(a);g,y,v,n,d=parts(b)
 def pool(v,w):return F.normalize((w[:,:,None]*v).sum(1))
 def orbit(w):
  return w@G
 r=pool(x,u.flip(1));s=pool(y,v.flip(1));p=pool(x,u[:,swap]);q=pool(y,v[:,swap]);l=pool(x,orbit(u));h=pool(y,orbit(v))
 return t.stack([f@g.T,m@n.T,l@h.T,r@s.T,p@q.T,r@n.T,m@s.T,l@n.T,m@h.T])
from pathlib import Path
import time
for _ in range(180):
 if Path('photos585.json').exists():break
 time.sleep(1)
Y=t.from_numpy(np.memmap('refs585.bin',dtype='<f4',mode='c',shape=(len(X),16,53*512+49))).cuda()
# For each slot keep the positive and take 15 targets from other classes in this partition.
rows=[]
for i in range(len(X)):
 q=X[i,:,0];r=[]
 for target in (X[:,:,1],Y):
  same=score(q,target[i]);slots=t.arange(16,device='cuda');cross=t.stack([score(q[j:j+1],target[(i+slots)%len(X),j])[:,0] for j in range(16)],1)
  assert (cross[:,:,0]-same.diagonal(dim1=1,dim2=2)).abs().max()<.001
  r.append(t.stack([same,cross]))
 rows.append(t.stack(r))
R=t.stack(rows);assert R.isfinite().all()
pos=R[:,:,0].diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
W=((pos>R[:,:,0]).float()+.5*(pos==R[:,:,0])).sum(-1)-.5
neg=R[:,:,1,...,1:];D=((pos>neg).float()+.5*(pos==neg)).sum(-1)
s=R[:,:,0];mask=~t.eye(16,dtype=t.bool,device='cuda')
other=s[...,mask].reshape(*s.shape[:-1],15,1)
compare=neg.unsqueeze(-2)
otherwins=((other>compare).float()+.5*(other==compare)).mean(-1).sum(-1)
np.savez_compressed('d589.npz',wins=t.stack([D,otherwins],dim=2).cpu().numpy(),ids=np.arange(83)[k::2]);print('done')
