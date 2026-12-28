import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].float().cuda();n=len(T);assert n==32875
T=T.double();diag=(T*T).sum(-1);mu=(T@T.sum(0)-diag)/(n-1);var=((T@(T.T@T)*T).sum(-1)-diag**2)/(n-1)-mu**2
assert (var>0).all();out=[]
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,n)
def predict(h):
 a=T[h].mean(1)@T.T-mu;b=a/var.sqrt()
 for x in (a,b):x.scatter_(1,h,-t.inf)
 return t.stack([x.topk(32).indices for x in (a,b)],1).cpu().numpy().astype('u2')
for i in range(0,len(q),48):
 h=t.from_numpy(q[i:i+48].copy()).topk(512).indices[:,:32].cuda();res=predict(h)
 if not i:assert np.array_equal(res,predict(h.flip(0))[::-1]) and np.array_equal(res[:1],predict(h[:1]))
 out.append(res)
np.savez_compressed('center324.npz',x=np.vstack(out));print(len(q))
