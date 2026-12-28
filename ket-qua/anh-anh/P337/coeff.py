import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cuda().double();M=T.mean(0);u=M/M.norm();D=T-M;W=t.linalg.solve(D.T@D,D.T).T
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,len(T));p=t.from_numpy(np.fromfile('posterior_p.bin','<f4').reshape(-1,len(T))).T.contiguous().cuda()
def predict(a):
 y=a.double().log();x=y@W;b=x-(x@u)[:,None]*u;c=(x.norm(dim=-1)/b.norm(dim=-1))[:,None];z=(b@T.T).float();return t.stack([(a.log()*c.float()).softmax(-1),z.softmax(-1),(b*c@T.T).float().softmax(-1)]),c.float()
A=[];J=[];score=[]
x=t.cat([t.from_numpy(q[i:i+512].copy()).cuda().double().log()@W for i in range(0,len(q),512)])
h=x@u;v=x-h[:,None]*u;c=x.norm(dim=1)/v.norm(dim=1);idx=np.random.default_rng(42).permutation(len(q));perm=np.empty_like(idx);perm[idx]=np.roll(idx,1);assert np.all(perm!=np.arange(len(q)))
H=t.stack([h,h[perm],h.mean().expand_as(h)]);C=t.stack([c,c[perm],c.mean().expand_as(c)])
np.savez('coeff337.npz',value=H[0].cpu(),scale=c.cpu(),perm=perm);print(len(h))
