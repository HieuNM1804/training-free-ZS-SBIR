import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].float().cuda();n=len(T);assert n==32875
R=t.empty(n,n,dtype=t.int32,device='cuda');v=t.arange(1,n+1,device='cuda',dtype=t.int32)[None,:]
for i in range(0,n,256):
 s=T[i:i+256]@T.T;s[:,i:i+len(s)].fill_diagonal_(-t.inf);ind=t.argsort(s,dim=1,stable=True,descending=True);R[i:i+len(s)].scatter_(1,ind,v.expand_as(s))
R=R.T.contiguous();out=[]
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,n)
N=n-1
j=t.arange(33,dtype=t.float64)[:,None];u=t.arange(N+1,dtype=t.float64)[None,:]
def C(n,k):return (n+1).lgamma()-(k+1).lgamma()-(n-k+1).lgamma()
logp=C(u,j)+C(N-u,32-j)-C(t.tensor(float(N),dtype=t.float64),t.tensor(32.,dtype=t.float64))
assert t.logsumexp(logp,0).abs().max()<1.e-7
lookup=logp[1:].flip(0).logcumsumexp(0).flip(0).float().cuda()
ix=t.arange(32,device='cuda')[None,:,None]
def predict(h):
 a=R[h].sort(1).values.clamp_max_(N).long();d=lookup[ix,a].amin(1);single=a[:,0].float()
 for x in (d,single):x.scatter_(1,h,t.inf)
 return t.stack([t.argsort(x,dim=1,stable=True)[:,:32] for x in (d,single)],1).cpu().numpy().astype('u2')
for i in range(0,len(q),48):
 h=t.from_numpy(q[i:i+48].copy()).topk(512).indices[:,:32].cuda();res=predict(h)
 if not i:assert np.array_equal(res,predict(h.flip(0))[::-1]) and np.array_equal(res[:1],predict(h[:1]))
 out.append(res)
np.savez_compressed('clues323.npz',x=np.vstack(out));print(len(q))
