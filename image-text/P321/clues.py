import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].float().cuda();n=len(T);assert n==32875
R=t.empty(n,n,device='cuda');v=t.arange(1,n+1,device='cuda',dtype=t.float32).log()[None,:]
for i in range(0,n,256):
 s=T[i:i+256]@T.T;s[:,i:i+len(s)].fill_diagonal_(-t.inf);ind=t.argsort(s,dim=1,stable=True,descending=True);R[i:i+len(s)].scatter_(1,ind,v.expand_as(s))
R=R.T.contiguous();out=[]
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,n)
def predict(h):
 a=R[h].sum(1);b=-(T[h].sum(1)@T.T)
 for x in (a,b):x.scatter_(1,h,t.inf)
 return t.stack([x.topk(32,largest=False).indices for x in (a,b)],1).cpu().numpy().astype('u2')
for i in range(0,len(q),48):
 h=t.from_numpy(q[i:i+48].copy()).topk(512).indices[:,:32].cuda();res=predict(h)
 if not i:assert np.array_equal(res,predict(h.flip(0))[::-1]) and np.array_equal(res[:1],predict(h[:1]))
 out.append(res)
np.savez_compressed('clues321.npz',x=np.vstack(out));print(len(q))
