import torch as t,numpy as np,sys
from torch.nn import functional as F
t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);perm=t.randperm(49);xy=t.cartesian_prod(t.arange(-3,4),t.arange(-3,4)).float().cuda()
X=t.from_numpy(np.memmap('ref.bin',dtype='<f4',mode='c',shape=(83,16,2,53*512+49))[k::2].copy()).cuda()
def score(a,b):
 def parts(u):
  z=u[:,:-49].reshape(-1,53,512);f=z[:,3];L=z[:,4:];w=u[:,-49:];m=F.normalize((w[:,:,None]*L).sum(1));c=F.normalize((L-L.mean(1,keepdim=True)).flatten(1)).view_as(L)
  return f,L,w,m,c
 f,x,u,m,c=parts(a);g,y,v,n,d=parts(b)
 logits=100.00000763*t.einsum('nif,mjf->nmij',x,y)+v.log()[None,:,None,:]
 B=(logits.logsumexp(-1)*u[:,None,:]).sum(2)/100.00000763
 edge=logits.softmax(-1)*u[:,None,:,None];dx=xy[None,:,:]-(u@xy)[:,None,:];V=(u*dx.square().sum(-1)).sum(1)
 def A(grid):
  h=edge.sum(2);Z=h@grid.square().sum(1)-(h@grid).square().sum(-1);return ((edge@grid)*dx[:,None,:,:]).sum((2,3))/(V[:,None]*Z.clamp_min(1e-10)).sqrt()
 return t.stack([f@g.T,m@n.T,B,A(xy),A(xy[perm]),c.flatten(1)@d.flatten(1).T,c.flatten(1)@d[:,perm].flatten(1).T])
R=t.stack([score(*z.unbind(1))for z in X]);assert R.isfinite().all();np.savez_compressed('d584.npz',S=R.cpu().numpy(),ids=np.arange(83)[k::2]);print('done')
